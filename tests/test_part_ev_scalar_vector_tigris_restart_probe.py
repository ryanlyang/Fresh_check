"""Real CPU scaler/state proofs; no synthetic GH200 admission evidence."""
from contextlib import contextmanager
from copy import deepcopy
import json
import pytest
import torch
from part_ev_scalar_vector import runtime as R,verification as V,restart as S
from part_ev_scalar_vector import restart_packets as P,restart_evidence as E
from part_ev_scalar_vector.restart_probe import run,summary

torch.set_num_threads(2)


def make_proof(root,*,emulate=False,always=False,injected=False):
    with pytest.MonkeyPatch.context() as patch:
        original_fresh=R.fresh;original_step=R.step
        def fresh(*a,**kw):
            model,opt,_=original_fresh(*a,**kw)
            return model,opt,torch.amp.GradScaler('cpu',enabled=True)
        patch.setattr(R,'fresh',fresh)
        if emulate:
            original_audit=R.audit_precision
            @contextmanager
            def mp(model,device,*,training):
                with torch.autocast('cpu',dtype=torch.float16,enabled=training):yield
            patch.setattr(R,'model_precision',mp)
            patch.setattr(R,'audit_precision',lambda model,expected_dtype:original_audit(model,expected_dtype=torch.float16))
            def step(*a,**kw):kw['amp']=True;return original_step(*a,**kw)
            patch.setattr(R,'step',step)
        model,opt,scaler,learned=V.learning(torch.device('cpu'))
        if always or injected:
            def step(*a,**kw):
                kw['inject_overflow']=always or a[5]==learned['attempts']+3
                return original_step(*a,**kw)
            patch.setattr(R,'step',step)
        identity=P.local_binding(1,True,fp16=emulate)
        row=run(model,opt,scaler,torch.device('cpu'),root,learned,proof_binding=identity)
    return root,identity,learned,row


@pytest.fixture(scope='module')
def actual(tmp_path_factory):return make_proof(tmp_path_factory.mktemp('native_tigris_restart'),emulate=True)


def read(case):
    root,identity,learned,row=case;path=root/row['packet']['file']
    return json.loads(path.read_text()),path


def test_native_fp16_skip_reaches_twelve_successes_and_independent_raw_reconstruction(actual):
    root,identity,learned,row=actual
    assert row['passed'] and all(t['successful_updates']==12 for t in row['trials'])
    assert any(t['skips'] for t in row['trials'])
    assert all(12<=t['attempts']<=64 for t in row['trials'])
    assert E.validate(row,root,identity,learned)
    assert E.validate(row,root,identity,learned)
    with pytest.raises(ValueError,match='Actual single-GH200'):E.validate(row,root,identity,learned,actual=True)


@pytest.mark.parametrize('fault',['scale','growth','skip','lr','input','attempt','lookahead','rng','split','validation','short','restore','policy','source'])
def test_resealed_changed_history_and_state_are_rejected(actual,fault):
    root,identity,learned,row=actual;trace,path=read(actual);before=path.read_bytes()
    first=trace['trials'][0]['updates'][0]
    if fault=='scale':first['scale']*=2
    elif fault=='growth':first['growth_tracker']+=1
    elif fault=='skip':first['skipped']=1-first['skipped']
    elif fault=='lr':first['learning_rate']=.002
    elif fault=='input':first['input_sha256']='0'*64
    elif fault=='attempt':first['attempt']+=1
    elif fault=='lookahead':first['lookahead']=(first['lookahead']+1)%6
    elif fault=='rng':
        p=trace['trials'][3]['split']['restored'];s=P.unpack(p['metadata']);s['rng']['torch'][0]^=1;p['metadata']=P.pack(s)
    elif fault=='split':trace['trials'][3]['split']['at_attempt']+=1
    elif fault=='validation':trace['trials'][0]['validation']['successes']=3
    elif fault=='short':
        for trial in trace['trials']:trial['updates'].pop()
    elif fault=='restore':trace['trials'][1]['restored']=deepcopy(first['snapshot'])
    elif fault=='policy':trace['profile']['max_attempts']=65
    elif fault=='source':trace['binding']['profile']='forged'
    path.write_text(json.dumps(trace))
    changed=summary(trace,dict(file=path.name,sha256=P.sha(path),bytes=path.stat().st_size))
    try:
        with pytest.raises((ValueError,KeyError,TypeError)):E.validate(changed,root,identity,learned)
    finally:path.write_bytes(before)


def test_actual_overflow_after_resumed_disk_boundary_preserves_ranger(tmp_path):
    case=make_proof(tmp_path,injected=True);root,identity,learned,row=case;trace,_=read(case)
    assert trace['trials'][3]['split']['at_attempt']==learned['attempts']+3
    assert trace['trials'][3]['updates'][3]['skipped']==1
    assert all(t['attempts']==13 and t['skips']==1 for t in row['trials'])
    assert E.validate(row,root,identity,learned)


@pytest.mark.parametrize('bank',['model','optimizer'])
def test_resealed_tiny_parameter_or_moment_change_on_skip_is_rejected_exactly(actual,bank):
    root,identity,learned,row=actual;trace,path=read(actual);before=path.read_bytes();store=P.Store(root,identity)
    record=next(r for r in trace['trials'][0]['updates'] if r['skipped'])
    value=deepcopy(store.read(record['snapshot']['numeric']))
    tensor=value['model']['embed1.weight'] if bank=='model' else value['optimizer']['inner']['state'][0]['exp_avg']
    tensor.reshape(-1)[0]+=1e-6
    descriptor=store.write(value);record['snapshot']['numeric']=descriptor
    path.write_text(json.dumps(trace));changed=summary(trace,dict(file=path.name,sha256=P.sha(path),bytes=path.stat().st_size))
    try:
        with pytest.raises(ValueError,match='Exact tensor'):E.validate(changed,root,identity,learned)
    finally:
        path.write_bytes(before);(root/descriptor['file']).unlink()


def test_excessive_native_skips_fail_and_preserve_failure_transcript(tmp_path):
    with pytest.raises(ValueError,match='64 attempts'):make_proof(tmp_path,always=True)
    trace=json.loads((tmp_path/'rank_0.json').read_text())
    assert not trace['complete'] and len(trace['trials'][0]['updates'])==64
    assert trace['failure_context']['offset']==63
    assert len(list((tmp_path/'states').glob('*.npz')))==1


@pytest.mark.parametrize('artifact',['transcript','numeric','checkpoint'])
def test_missing_or_changed_raw_files_block_even_a_green_summary(actual,artifact):
    root,identity,learned,row=actual;trace,path=read(actual)
    target=path if artifact=='transcript' else root/trace['initial']['numeric']['file'] if artifact=='numeric' else root/'initial.pt'
    original=target.read_bytes();target.write_bytes(original+b'changed')
    try:
        with pytest.raises((ValueError,OSError)):E.validate(row,root,identity,learned)
    finally:target.write_bytes(original)
