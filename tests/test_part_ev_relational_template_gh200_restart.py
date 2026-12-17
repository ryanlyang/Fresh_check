"""Real CPU continuation and adversarial independent proof reconstruction; no GPU admission."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from part_ev_relational_template_gh200.context import Context
from part_ev_relational_template_gh200 import verification as V,runtime as RM,execution as X
from part_ev_relational_template_gh200 import restart_packets as P,restart_evidence as E
from part_ev_relational_template_gh200.restart_probe import summary
from part_ev_relational_template_gh200.restart_policy import PROFILE,AUTHORITY
torch.set_num_threads(2)


def make_proof(root,*,emulate=False,always=False):
    ctx=Context();R=ctx.runtime;original=R.fresh
    def fresh(*a,**kw):
        base,model,opt,_=original(*a,**kw)
        return base,model,opt,torch.amp.GradScaler('cpu',enabled=True)
    with pytest.MonkeyPatch.context() as patch:
        threads=torch.get_num_threads();torch.set_num_threads(2)
        patch.setattr(R,'fresh',fresh)
        if emulate:
            audit=RM.audit_precision
            @contextmanager
            def precision(model,device,*,training):
                previous=model.mod.use_amp
                try:
                    model.mod.use_amp=training
                    with torch.autocast('cpu',dtype=torch.float16,enabled=training):yield
                finally:model.mod.use_amp=previous
            patch.setattr(RM,'model_precision',precision)
            patch.setattr(RM,'audit_precision',lambda m,expected_dtype,**kw:audit(m,expected_dtype=torch.float16,**kw))
        try:
            with X.Session(root,backend='aot_eager',cpu_test=True) as session:
                ctx.execution=session
                base,model,opt,scaler,learned=V.learning(ctx,torch.device('cpu'),0,1,_repeat=False)
                original_step=R.step
                def step(*a,**kw):
                    kw['inject_overflow']=always or a[6]==learned['attempts']+3
                    return original_step(*a,**kw)
                patch.setattr(R,'step',step)
                row=V.continuation(ctx,base,model,opt,scaler,learned,torch.device('cpu'),0,1,root)
        finally:torch.set_num_threads(threads)
    return root,P.local_binding(1,True,fp16=emulate),learned,row


@pytest.fixture(scope='module')
def actual(tmp_path_factory):return make_proof(tmp_path_factory.mktemp('relational-restart'))


def trace(case):
    root,identity,learned,row=case;path=root/row['packet']['file']
    return json.loads(path.read_text()),path


def test_actual_skip_after_split_reconstructs_every_state_and_native_buffers(actual):
    root,identity,learned,row=actual
    t,_=trace(actual);store=P.Store(root,identity)
    assert all(r['attempts']==13 and r['successful_updates']==12 and r['skips']==1 for r in row['trials'])
    trial=t['trials'][3];assert trial['split']['at_attempt']==learned['attempts']+3
    a,b=(store.snapshot(trial['updates'][i]['snapshot']) for i in (2,3))
    assert trial['updates'][3]['skipped']==1 and trial['updates'][3]['scale']==32768
    assert trial['updates'][2]['snapshot']['numeric']==trial['updates'][3]['snapshot']['numeric']
    assert int(b['shared']['model']['mod.embed.input_bn.num_batches_tracked'])==int(a['shared']['model']['mod.embed.input_bn.num_batches_tracked'])+1
    assert not torch.equal(a['shared']['model']['mod.embed.input_bn.running_mean'],b['shared']['model']['mod.embed.input_bn.running_mean'])
    assert E.validate([row],root,identity,[learned])
    assert E.validate([row],root,identity,[learned])
    with pytest.raises(ValueError,match='Actual two-GH200'):E.validate([row],root,identity,[learned],actual=True)


def reseal(case,edit):
    root,identity,learned,row=case;t,path=trace(case);original=path.read_bytes()
    edit(t);path.write_text(json.dumps(t,separators=(',',':')))
    return summary(t,dict(file=path.name,sha256=P.sha(path),bytes=path.stat().st_size)),original,path


@pytest.mark.parametrize('fault',['scale','growth','skip','lr','input','counter','lookahead','rng','split',
    'health','validation','short','restore','policy','source','bypass','raw','loader','frozen_bn'])
def test_resealed_wrong_attempts_or_private_state_reject(actual,fault):
    def edit(t):
        row=t['trials'][0]['updates'][3]
        if fault=='scale':row['scale']=65536.
        elif fault=='growth':row['growth_tracker']=1
        elif fault=='skip':row['skipped']=0
        elif fault=='lr':row['learning_rate']=.002
        elif fault=='input':row['input_sha256']='0'*64
        elif fault=='counter':row['attempt']+=1
        elif fault=='lookahead':row['lookahead']=5
        elif fault in ('rng','health','loader','frozen_bn'):
            point=row['snapshot'];s=P.unpack(point['metadata'])
            if fault=='rng':s['rank_states'][0]['rng']['torch'][0]^=1
            elif fault=='health':
                for g in s['rank_states'][0]['last_health']['gradients'].values():g.update(finite=True,norm=0.)
            elif fault=='loader':s['rank_states'][0]['loader_generators'].pop('train')
            else:
                before=P.unpack(t['trials'][0]['updates'][2]['snapshot']['metadata'])
                s['shared']['forward_buffers']=before['shared']['forward_buffers']
            point['metadata']=P.pack(s)
        elif fault=='split':t['trials'][3]['split']['at_attempt']+=1
        elif fault=='validation':t['trials'][0]['validation']['successes']=3
        elif fault=='short':
            for trial in t['trials']:trial['updates'].pop()
        elif fault=='restore':t['trials'][1]['restored']=deepcopy(t['trials'][1]['updates'][1]['snapshot'])
        elif fault=='policy':t['profile']['max_attempts']=65
        elif fault=='source':t['binding']['source_sha256']='forged'
        elif fault=='bypass':row['solver_execution']['backend_calls']=0
        elif fault=='raw':row['raw_predicates']=P.pack([])
    row,old,path=reseal(actual,edit)
    try:
        with pytest.raises((ValueError,KeyError,TypeError)):E.validate([row],actual[0],actual[1],[actual[2]])
    finally:path.write_bytes(old)


@pytest.mark.parametrize('bank',['parameter','optimizer','buffer','bn_counter'])
def test_tiny_skip_mutations_and_hidden_forward_buffer_changes_reject(actual,bank):
    root,identity,learned,original=actual;t,path=trace(actual);old=path.read_bytes();store=P.Store(root,identity);new=None
    point=t['trials'][0]['updates'][3]['snapshot']
    if bank in ('parameter','optimizer'):
        values=deepcopy(store.read(point['numeric']))
        tensor=next(iter(values['model'].values())) if bank=='parameter' else values['optimizer']['inner']['state'][0]['exp_avg']
        tensor.reshape(-1)[0]+=1e-6;new=store.write(values);point['numeric']=new
    else:
        s=P.unpack(point['metadata']);name='mod.embed.input_bn.'+('running_mean' if bank=='buffer' else 'num_batches_tracked')
        s['shared']['forward_buffers'][name]+=1 if bank=='bn_counter' else .01
        point['metadata']=P.pack(s)
    path.write_text(json.dumps(t,separators=(',',':')))
    row=summary(t,dict(file=path.name,sha256=P.sha(path),bytes=path.stat().st_size))
    try:
        with pytest.raises(ValueError):E.validate([row],root,identity,[learned])
    finally:
        path.write_bytes(old)
        if new is not None:(root/new['file']).unlink()


@pytest.mark.parametrize('fault',['transcript','state','checkpoint','green','rank'])
def test_missing_proof_cannot_be_replaced_by_green_summary(actual,fault):
    root,identity,learned,original=actual;row=deepcopy(original);t,_=trace(actual);path=None;old=None
    if fault in ('transcript','state','checkpoint'):
        path=root/(row['packet']['file'] if fault=='transcript' else t['initial']['numeric']['file'] if fault=='state' else 'initial.pt')
        old=path.read_bytes();path.write_bytes(old+b'changed')
    elif fault=='green':row['trials'][0]['skips']=0
    elif fault=='rank':row['rank']=1
    try:
        with pytest.raises((ValueError,OSError)):E.validate([row],root,identity,[learned])
    finally:
        if old is not None:path.write_bytes(old)


def test_joint_local_health_requires_a_real_any_rank_overflow():
    healthy=dict(skipped=1,gradient_overflow=False,gradients={'p':{'finite':True}})
    bad=dict(skipped=1,gradient_overflow=True,gradients={'p':{'finite':False}})
    assert E.joint_gradient_health([healthy,bad],1)==[False,True]
    with pytest.raises(ValueError):E.joint_gradient_health([healthy,healthy],1)


def test_real_cpu_fp16_keeps_native_scaler_and_full_reconstruction(tmp_path):
    root,identity,learned,row=make_proof(tmp_path,emulate=True)
    assert learned['initial_scale']==65536. and identity['execution']=='cpu_fp16_emulation'
    assert all(t['successful_updates']==12 and 12<=t['attempts']<=64 and t['skips']>=1 for t in row['trials'])
    assert E.validate([row],root,identity,[learned])


@pytest.mark.parametrize('stopped',[False,True])
def test_attempt_exhaustion_or_stop_retains_non_admitting_failure(actual,tmp_path,monkeypatch,stopped):
    from part_ev_fullscale.checkpoint import trusted_load
    ctx=Context();R=ctx.runtime
    base,model,opt,_=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    scaler=torch.amp.GradScaler('cpu',enabled=True)
    payload=trusted_load(actual[0]/'initial.pt')
    ctx.restart.restore(payload,base,opt,scaler,AUTHORITY,rank=0,world=1,apply_rng=True)
    original=R.step
    def step(*a,**kw):
        kw['inject_overflow']=True
        return original(*a,**kw)
    monkeypatch.setattr(R,'step',step);R.STOP=stopped
    with X.Session(tmp_path,backend='aot_eager',cpu_test=True) as session:
        ctx.execution=session
        with pytest.raises((ValueError,TimeoutError),match='64 attempts|stopped/deadline'):
            V.continuation(ctx,base,model,opt,scaler,actual[2],torch.device('cpu'),0,1,tmp_path)
    failure=json.loads((tmp_path/'rank_0.json').read_text())
    assert failure['complete'] is False and failure['failure_context']['trial']=='uninterrupted'
    assert len(failure['trials'][0]['updates'])==(0 if stopped else 64)
    assert failure['failure_context']['offset']==(0 if stopped else 63)
    assert opt.step_counter==4 and len(list((tmp_path/'states').glob('*.npz')))==1


def test_packet_size_and_duplicate_json_limits_remain_substantive(actual,monkeypatch):
    with pytest.raises(ValueError,match='Duplicate'):P.strict_json('{"a":1,"a":2}')
    with pytest.raises(ValueError,match='Nonfinite'):P.strict_json('{"a":NaN}')
    store=P.Store(actual[0],actual[1]);t,_=trace(actual);descriptor=t['initial']['numeric']
    monkeypatch.setitem(PROFILE,'max_state_bytes',descriptor['bytes']-1)
    with pytest.raises(ValueError,match='Missing/changed'):store.read(descriptor)


def test_cross_process_health_witness_order_is_canonical_without_dropping_values():
    a={'health_differences':[dict(actual={'fixed':1},reference={'fixed':2},differences=[{'path':'b','actual':1.},{'path':'a','actual':2.}])]}
    b=deepcopy(a);b['health_differences'][0]['differences'].reverse()
    assert P.canonical_errors(a)==P.canonical_errors(b)
    b['health_differences'][0]['differences'][0]['actual']+=1e-8
    assert P.canonical_errors(a)!=P.canonical_errors(b)
    code="""import json
from part_ev_relational_template_gh200.restart_packets import canonical_errors
values={'a':1.,'b':2.,'c':3.}
row={'health_differences':[{'differences':[{'path':k,'actual':values[k]} for k in set(values)]}]}
print(json.dumps(canonical_errors(row),sort_keys=True))
"""
    results=[]
    for seed in ('1','17'):
        r=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,timeout=60,
            env=dict(os.environ,PYTHONHASHSEED=seed,PYTHONDONTWRITEBYTECODE='1'))
        assert r.returncode==0,r.stderr
        results.append(r.stdout)
    assert results[0]==results[1]
