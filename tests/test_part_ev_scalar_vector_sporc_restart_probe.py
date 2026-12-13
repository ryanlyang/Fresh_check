"""Actual CPU math/checkpoints and adversarial raw proof; no fake GPU admission."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from part_ev_scalar_vector_sporc.context import Context
from part_ev_scalar_vector_sporc import verification as V,runtime as RM
from part_ev_scalar_vector_sporc import restart_packets as P,restart_evidence as E
from part_ev_scalar_vector_sporc.restart_policy import PROFILE,VERSION
from part_ev_scalar_vector_sporc.restart_probe import summary

torch.set_num_threads(2)

def make_proof(root,*,emulate=False,injected=False,always=False):
    ctx=Context();R=ctx.runtime;original=R.fresh
    def fresh(*a,**kw):
        base,ddp,opt,_=original(*a,**kw)
        return base,ddp,opt,torch.amp.GradScaler('cpu',enabled=True)
    with pytest.MonkeyPatch.context() as patch:
        prior_threads=torch.get_num_threads();torch.set_num_threads(2)
        patch.setattr(R,'fresh',fresh)
        if emulate:
            original_audit=RM.audit_precision
            @contextmanager
            def precision(model,device,*,training):
                with torch.autocast('cpu',dtype=torch.float16,enabled=training):yield
            patch.setattr(RM,'model_precision',precision)
            patch.setattr(RM,'audit_precision',lambda m,expected_dtype:original_audit(m,expected_dtype=torch.float16))
        try:
            base,ddp,opt,scaler,learned=V.learning(ctx,torch.device('cpu'),0,1)
            if injected or always:
                original_step=R.step
                def step(*a,**kw):
                    # Actual native CPU scaler overflow, only in disposable tests.
                    kw['inject_overflow']=always or a[6]==learned['attempts']+3
                    return original_step(*a,**kw)
                patch.setattr(R,'step',step)
            result=V.continuation(ctx,base,ddp,opt,scaler,learned,torch.device('cpu'),0,1,root)
        finally:torch.set_num_threads(prior_threads)
    identity=P.local_binding(1,True,fp16=emulate)
    return root,identity,learned,result

@pytest.fixture(scope='module')
def actual(tmp_path_factory):return make_proof(tmp_path_factory.mktemp('native-fp16'),emulate=True)

def read_case(case):
    root,identity,learned,row=case;path=root/row['packet']['file']
    return json.loads(path.read_text()),path

def test_native_cpu_fp16_skip_and_all_four_full_state_reconstructions(actual):
    root,identity,learned,row=actual
    assert learned['attempts']==16 and all(r['skipped']==0 for r in learned['history'])
    assert all(t['attempts']==13 and t['successful_updates']==12 and t['skips']==1 for t in row['trials'])
    trace,_=read_case(actual)
    assert trace['trials'][0]['updates'][0]['skipped']==1
    assert trace['trials'][0]['updates'][0]['scale']==32768
    assert all(t['max_tolerance_ratio']==0 for t in row['trials'])
    assert len(list((root/'states').glob('*.npz')))==13  # Skips and exact repeats reuse complete banks.
    assert E.validate([row],root,identity,[learned])
    assert E.validate([row],root,identity,[learned])  # Independent summary/dispatch reads.
    with pytest.raises(ValueError,match='Actual two-A100'):E.validate([row],root,identity,[learned],actual=True)

def test_overflow_after_disk_boundary_retains_exact_optimizer_and_scaler(tmp_path):
    root,identity,learned,row=make_proof(tmp_path,injected=True)
    trace,_=read_case((root,identity,learned,row));trial=trace['trials'][3]
    assert trial['split']['at_attempt']==learned['attempts']+3
    assert trial['updates'][3]['skipped']==1 and trial['updates'][3]['lookahead']==1
    assert all(t['attempts']==13 and t['skips']==1 for t in row['trials'])
    assert E.validate([row],root,identity,[learned])

def reseal(case,edit):
    root,identity,learned,original=case;trace,path=read_case(case);before=path.read_bytes()
    edit(trace)
    path.write_text(json.dumps(trace,separators=(',',':')),encoding='utf-8')
    row=summary(trace,dict(file=path.name,sha256=P.sha(path),bytes=path.stat().st_size))
    return row,before,path

@pytest.mark.parametrize('fault',['scale','growth','skip','lr','input','counter','lookahead','rng','split','health','validation','short','long','restore','policy','source'])
def test_resealed_bad_histories_and_states_are_rejected(actual,fault):
    def edit(t):
        first=t['trials'][0]['updates'][0]
        if fault=='scale':first['scale']=65536.
        elif fault=='growth':first['growth_tracker']=1
        elif fault=='skip':first['skipped']=0
        elif fault=='lr':first['learning_rate']=.002
        elif fault=='input':first['input_sha256']='0'*64
        elif fault=='counter':first['attempt']+=1
        elif fault=='lookahead':first['lookahead']=5
        elif fault=='rng':
            p=t['trials'][3]['split']['restored'];s=P.unpack(p['metadata']);s['rank_states'][0]['rng']['torch'][0]^=1;p['metadata']=P.pack(s)
        elif fault=='split':t['trials'][3]['split']['at_attempt']+=1
        elif fault=='health':
            p=first['snapshot'];s=P.unpack(p['metadata'])
            for g in s['rank_states'][0]['last_health']['gradients'].values():g.update(finite=True,norm=0.)
            p['metadata']=P.pack(s)
        elif fault=='validation':t['trials'][0]['validation']['successes']=3
        elif fault=='short':
            for trial in t['trials']:trial['updates'].pop()
        elif fault=='long':
            for trial in t['trials']:trial['updates']*=5
        elif fault=='restore':t['trials'][1]['restored']=deepcopy(t['trials'][1]['updates'][1]['snapshot'])
        elif fault=='policy':t['profile']['max_attempts']=65
        elif fault=='source':t['binding']['source_sha256']='forged'
    row,before,path=reseal(actual,edit)
    try:
        with pytest.raises((ValueError,KeyError,TypeError)):E.validate([row],actual[0],actual[1],[actual[2]])
    finally:path.write_bytes(before)

@pytest.mark.parametrize('bank',['model','optimizer'])
def test_even_tiny_changed_weights_or_moments_on_skip_are_rejected(actual,bank):
    root,identity,learned,original=actual;trace,path=read_case(actual);old=path.read_bytes();store=P.Store(root,identity)
    point=trace['trials'][0]['updates'][0]['snapshot'];value=deepcopy(store.read(point['numeric']))
    tensor=value['model']['embed1.weight'] if bank=='model' else value['optimizer']['inner']['state'][0]['exp_avg']
    tensor.reshape(-1)[0]+=1e-6  # Within a recomputed tolerance, forbidden on an exact skip.
    descriptor=store.write(value);point['numeric']=descriptor
    path.write_text(json.dumps(trace,separators=(',',':')),encoding='utf-8')
    row=summary(trace,dict(file=path.name,sha256=P.sha(path),bytes=path.stat().st_size))
    try:
        with pytest.raises(ValueError,match='Exact tensor'):E.validate([row],root,identity,[learned])
    finally:
        path.write_bytes(old);(root/descriptor['file']).unlink()

@pytest.mark.parametrize('fault',['missing_transcript','missing_state','checkpoint','green_summary','missing_rank','cpu_as_gpu'])
def test_missing_proof_and_green_flags_cannot_admit(actual,fault):
    root,identity,learned,original=actual;row=deepcopy(original);trace,_=read_case(actual);held=None;restore=None
    if fault in ('missing_transcript','missing_state'):
        file=row['packet']['file'] if fault=='missing_transcript' else trace['initial']['numeric']['file']
        path=root/file;held=path.with_suffix('.held');path.rename(held);restore=path
    elif fault=='checkpoint':
        path=root/'initial.pt';held=path.read_bytes();path.write_bytes(held+b'changed');restore=path
    elif fault=='green_summary':row['trials'][0]['skips']=0
    elif fault=='missing_rank':row['rank']=1
    elif fault=='cpu_as_gpu':row['execution']='actual_A100_local'
    try:
        with pytest.raises((ValueError,OSError)):E.validate([row],root,identity,[learned])
    finally:
        if isinstance(held,Path):held.rename(restore)
        elif held is not None:restore.write_bytes(held)

def test_native_skip_cap_fails_closed_with_failure_context(tmp_path):
    with pytest.raises(ValueError,match='64 attempts'):make_proof(tmp_path,always=True)
    trace=json.loads((tmp_path/'rank_0.json').read_text())
    assert not trace['complete'] and len(trace['trials'])==1 and len(trace['trials'][0]['updates'])==64
    assert trace['failure_context']['trial']=='uninterrupted' and trace['failure_context']['offset']==63
    assert trace['error'].startswith('ValueError: Restart did not reach')
    assert len(list((tmp_path/'states').glob('*.npz')))==1
    packet=P.Store(tmp_path,trace['binding']).descriptor(tmp_path/'rank_0.json')
    with pytest.raises(ValueError,match='Incomplete'):P.read_transcript(tmp_path,packet,trace['binding'],0)

def test_typed_state_codec_preserves_rng_integer_keys_and_rejects_nonfinite():
    value={'rng':np.arange(4,dtype=np.uint32),'tensor':torch.tensor([1.,2.]),'cache':{0:(None,1,True,1.25)}}
    from part_ev_scalar_vector.restart import compare
    compare(P.unpack(P.pack(value)),value,exact=True)
    with pytest.raises(ValueError,match='Nonfinite'):P.pack(torch.tensor([float('nan')]))
    with pytest.raises(ValueError):P.unpack(dict(kind='dict',items=[['x',1],['x',2]]))

def test_content_identity_fast_path_matches_original_comparator(tmp_path):
    from part_ev_scalar_vector_sporc.restart import compare
    value=dict(model={'w':torch.tensor([1.,2.])},optimizer={'moment':torch.tensor([.1,.2]),'cache':(1,.5)})
    identity=P.local_binding(1,False);store=P.Store(tmp_path,identity)
    a=dict(shared=value,state={'count':1},rank_states=[])
    point=store.point(a,store.write(value));b=store.snapshot(point)
    native_errors={};compare(a,b,errors=native_errors)
    fast_errors={};P.compare_points(compare,a,b,point,point,fast_errors)
    assert native_errors==fast_errors=={'max_tolerance_ratio':0.}
    changed=deepcopy(value);changed['model']['w'][0]+=.01
    other=store.point(dict(a,shared=changed),store.write(changed))
    with pytest.raises(ValueError,match='Rolling state bound'):P.compare_points(compare,store.snapshot(other),b,other,point,{})

def test_one_rank_overflow_requires_joint_skip_while_healthy_peer_stays_finite():
    healthy=dict(skipped=1,gradient_overflow=False,gradients={'fixture':dict(finite=True)})
    bad=dict(skipped=1,gradient_overflow=True,gradients={'fixture':dict(finite=False)})
    assert E.joint_gradient_health([bad,healthy],1)==[True,False]
    assert E.joint_gradient_health([healthy,bad],1)==[False,True]
    with pytest.raises(ValueError):E.joint_gradient_health([dict(bad,skipped=0),dict(healthy,skipped=0)],0)
    with pytest.raises(ValueError):E.joint_gradient_health([healthy,healthy],1)
    with pytest.raises(ValueError):E.joint_gradient_health([bad,dict(healthy,skipped=0)],1)

@pytest.mark.parametrize('fault',['compressed','missing','extra','nonfinite','identity','alias'])
def test_resealed_raw_numeric_packet_is_not_a_green_summary(tmp_path,fault):
    identity=P.local_binding(1,False);store=P.Store(tmp_path,identity)
    record=store.write(dict(model={'w':torch.ones(2)},optimizer={'m':torch.zeros(2)}));path=tmp_path/record['file']
    with np.load(path,allow_pickle=False) as r:arrays={k:r[k].copy() for k in r.files}
    header=json.loads(arrays['header'].tobytes())
    if fault=='missing':arrays.pop('a0000')
    elif fault=='extra':arrays['extra']=np.ones(2)
    elif fault=='nonfinite':arrays['a0000'][0]=np.inf
    elif fault=='identity':header['binding']['source_sha256']='changed'
    elif fault=='alias':
        header['tree']['items'][1][1]['items'][0][1]['array']='a0000'
    arrays['header']=np.frombuffer(json.dumps(header).encode(),dtype=np.uint8)
    with path.open('wb') as f:(np.savez_compressed if fault=='compressed' else np.savez)(f,**arrays)
    record.update(bytes=path.stat().st_size,sha256=P.sha(path))
    with pytest.raises((ValueError,KeyError)):store.read(record)

def test_numeric_cache_does_not_authenticate_a_different_filename(tmp_path):
    store=P.Store(tmp_path,P.local_binding(1,False))
    record=store.write(dict(model={'w':torch.ones(2)},optimizer={'m':torch.zeros(2)}));store.read(record)
    path=tmp_path/'states'/('0'*64+'.npz');path.write_bytes((tmp_path/record['file']).read_bytes())
    with pytest.raises(ValueError):store.read(store.descriptor(path))

def test_distinct_numeric_bank_limit_and_json_ambiguity_are_rejected(tmp_path):
    store=P.Store(tmp_path,P.local_binding(1,False))
    for i in range(49):store.write(dict(model={'w':torch.tensor([float(i)])},optimizer={'m':torch.zeros(1)}))
    with pytest.raises(ValueError,match='distinct-state'):store.write(dict(model={'w':torch.tensor([50.])},optimizer={'m':torch.zeros(1)}))
    for text in ['{"x":1,"x":2}','{"x":NaN}']:
        with pytest.raises(ValueError):P.strict_json(text)

def test_huge_npy_shape_is_rejected_before_array_allocation(tmp_path):
    import io,zipfile
    store=P.Store(tmp_path,P.local_binding(1,False))
    record=store.write(dict(model={'w':torch.ones(2)},optimizer={'m':torch.zeros(2)}));path=tmp_path/record['file']
    with zipfile.ZipFile(path) as archive:files={r.filename:archive.read(r) for r in archive.infolist()}
    blob=io.BytesIO()
    np.lib.format.write_array_header_1_0(blob,dict(descr='<f4',fortran_order=False,shape=(2**60,)))
    files['a0000.npy']=blob.getvalue()+b'00000000'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED) as archive:
        for name,data in files.items():archive.writestr(name,data)
    record.update(bytes=path.stat().st_size,sha256=P.sha(path))
    with pytest.raises(ValueError,match='NPY shape'):store.read(record)

def test_stopped_probe_keeps_gate_closed_without_another_update(actual,tmp_path):
    from part_ev_fullscale.checkpoint import trusted_load
    from part_ev_scalar_vector_sporc.restart_policy import AUTHORITY
    ctx=Context();base,ddp,opt,_=ctx.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
    scaler=torch.amp.GradScaler('cpu',enabled=True)
    saved=trusted_load(actual[0]/'initial.pt')
    ctx.restart.restore(saved,base,opt,scaler,AUTHORITY,rank=0,world=1,apply_rng=True)
    ctx.runtime.STOP=True
    with pytest.raises(TimeoutError,match='stopped/deadline'):
        V.continuation(ctx,base,ddp,opt,scaler,actual[2],torch.device('cpu'),0,1,tmp_path)
    trace=json.loads((tmp_path/'rank_0.json').read_text())
    assert not trace['complete'] and trace['failure_context']['attempt']==actual[2]['attempts']+1
    assert not trace['trials'][0]['updates']
    assert opt.step_counter==16%6 and scaler.get_scale()==65536.
