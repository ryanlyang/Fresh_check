"""Typed exception/counter fixtures only; no real CUDA allocations or RC jobs."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import pytest
import torch
from part_ev_axial_memory import oom as O,policy as K,protocol as P,evidence as E,measure as M,coordinator as C
from part_ev_measurement_axial_sporc.context import context
from tests.test_part_ev_axial_memory_evidence import publish,identities


def raw_header(rank=0):
    return dict(rank=rank,gpu={'total_memory':40*2**30},world_size=2,authorizes_training=False)


def readback():return dict(allocated=38*2**30,reserved=39*2**30,allocation_retries=2,ooms=1)


def raise_oom():raise torch.cuda.OutOfMemoryError('synthetic typed OOM; no CUDA allocation')


def test_guard_intercepts_before_the_actual_native_wrapper_erases_type():
    native=context().runtime.all_call;seen=[]
    with pytest.raises(RuntimeError,match='OutOfMemoryError'):native(raise_oom,1)
    def handler(error):seen.append(type(error));raise SystemExit(42)
    guarded=O.guarded_all_call(native,handler)
    with pytest.raises(SystemExit) as stopped:guarded(raise_oom,1)
    assert stopped.value.code==42 and seen==[torch.cuda.OutOfMemoryError]
    assert context().runtime.all_call is native  # Original/shared context was never patched.


def test_success_preserves_return_value_gradients_rng_and_one_original_call():
    calls=[];observed=[]
    def native(action,world):calls.append(world);return action()
    guarded=O.guarded_all_call(native,observed.append)
    x=torch.tensor([2.,-3.],requires_grad=True);state=torch.get_rng_state().clone()
    result=guarded(lambda:x.square().sum(),1);result.backward()
    assert torch.equal(x.grad,2*x.detach()) and torch.equal(state,torch.get_rng_state())
    assert calls==[1] and observed==[]


def test_actual_axial_ranger_step_is_exactly_unchanged_on_the_success_path():
    from part_ev_axial_memory.runtime import ExecutionContext
    from part_ev_fullscale.checkpoint import capture_rank_state
    torch.set_num_threads(2);native=context()
    def take(guard):
        c=ExecutionContext(native,'half');runtime=c.runtime
        objects=runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
        try:
            raw=native.source('fixtures').batch(4,3,seed=101)
            values,truth=runtime.tensors(raw,torch.device('cpu'))
            if guard:
                runtime.all_call=O.guarded_all_call(runtime.all_call,lambda error:(_ for _ in ()).throw(AssertionError('Unexpected OOM')))
            runtime.seed_everything(17101)
            row=runtime.step(*objects,values,truth,0,1,amp=False)
            return deepcopy(dict(row=row,model=objects[0].state_dict(),optimizer=objects[2].state_dict(),
                gradients={n:p.grad for n,p in objects[0].named_parameters()},scaler=objects[3].state_dict(),rank=capture_rank_state(objects[0])))
        finally:c.model.close(objects[0])
    native.restart.compare(take(False),take(True),exact=True)


@pytest.mark.parametrize('error',[ValueError('invalid gradients'),RuntimeError('CUDA out of memory'),MemoryError('host memory'),RuntimeError('OutOfMemoryError: merely text')])
def test_unrelated_errors_and_oom_text_are_not_intercepted(error):
    seen=[];guarded=O.guarded_all_call(context().runtime.all_call,seen.append)
    with pytest.raises(RuntimeError):guarded(lambda:(_ for _ in ()).throw(error),1)
    assert not seen


def test_a_returning_handler_cannot_allow_training_to_continue():
    with pytest.raises(RuntimeError,match='returned without terminating'):
        O.guarded_all_call(context().runtime.all_call,lambda error:None)(raise_oom,1)


@pytest.mark.parametrize('origin',O.ORIGINS)
def test_raw_local_counters_are_persisted_before_exit(tmp_path,monkeypatch,origin):
    monkeypatch.setattr(M,'peaks',lambda device:readback());calls=[]
    def exit(code):calls.append(code);raise SystemExit(code)
    monkeypatch.setattr(O.os,'_exit',exit)
    with pytest.raises(SystemExit) as stopped:
        O.terminate(torch.cuda.OutOfMemoryError('synthetic'),directory=tmp_path/'results/phases/test',
            header=raw_header(),device=torch.device('cuda',0),origin=origin)
    assert stopped.value.code==42 and calls==[42]
    row=P.checked(tmp_path/'results/phases/test/error_rank0.json')
    assert O.validate_record(row)==row and row['peaks']==readback() and row['origin']==origin


@pytest.mark.parametrize('failure',['zero_counter','bad_counter','bad_device','ordinary_error','write_failure','sampling_failure'])
def test_missing_untrustworthy_or_unwritten_evidence_is_fatal(tmp_path,monkeypatch,failure):
    peaks=readback()
    if failure=='zero_counter':peaks['ooms']=0
    if failure=='bad_counter':peaks['ooms']=True
    monkeypatch.setattr(M,'peaks',lambda device:peaks)
    if failure=='sampling_failure':monkeypatch.setattr(M,'peaks',lambda device:(_ for _ in ()).throw(RuntimeError('cannot sample')))
    if failure=='write_failure':monkeypatch.setattr(P,'write',lambda *a:(_ for _ in ()).throw(OSError('no space')))
    monkeypatch.setattr(O.os,'_exit',lambda code:(_ for _ in ()).throw(SystemExit(code)))
    device=torch.device('cpu') if failure=='bad_device' else torch.device('cuda',0)
    error=ValueError('not OOM') if failure=='ordinary_error' else torch.cuda.OutOfMemoryError('synthetic')
    with pytest.raises(SystemExit) as stopped:O.terminate(error,directory=tmp_path,header=raw_header(),device=device,origin=O.ORIGINS[0])
    assert stopped.value.code==1 and not (tmp_path/'error_rank0.json').exists()


@pytest.mark.parametrize('change',['untyped','no_policy','bad_origin','peer_device','missing_counter','zero_counter','negative_counter','oversized','noninteger'])
def test_cpu_review_rejects_unproven_or_forged_memory_exclusions(tmp_path,change):
    req,base=identities();item=publish(tmp_path,'eager',0,status='cuda_oom')
    path=tmp_path/'results/phases'/item['phase_id']/'error_rank0.json';row=P.checked(path);row.pop('content_hash')
    if change=='untyped':row['error_type']='RuntimeError'
    elif change=='no_policy':row.pop('oom_evidence_policy')
    elif change=='bad_origin':row['origin']='parsed_exception_string'
    elif change=='peer_device':row['local_device_index']=1
    elif change=='missing_counter':row['peaks'].pop('ooms')
    elif change=='zero_counter':row['peaks']['ooms']=0
    elif change=='negative_counter':row['peaks']['allocation_retries']=-1
    elif change=='oversized':row['peaks']['reserved']=41*2**30
    else:row['peaks']['allocated']=1.0
    path.write_text(json.dumps(P.sealed(row)))
    with pytest.raises(ValueError,match='Unexplained'):E.phase_result(tmp_path,item,req,base,'901')


@pytest.mark.parametrize('phase',['math','qualification','continuation'])
def test_oom_in_selected_proofs_is_fatal_without_a_fallback(tmp_path,phase):
    req,base=identities();source=publish(tmp_path,'eager',0,status='cuda_oom')
    template=P.checked(tmp_path/'results/phases'/source['phase_id']/'error_rank0.json');template.pop('content_hash')
    item=dict(phase=phase,phase_id=K.phase_id(phase,'eager'),mode='eager',repeat=None)
    directory=tmp_path/'results/phases'/item['phase_id']
    common=dict(template,**item)
    from part_ev_axial_memory.worker import command
    P.write(directory/'intent.json',P.sealed(dict(common,command=command(tmp_path,req['python'],phase,'eager'))))
    P.write(directory/'exit.json',P.sealed(dict(common,returncode=1,timeout=False)))
    P.write(directory/'started.json',P.sealed(dict(common,status='phase_started')))
    P.write(directory/'error_rank0.json',P.sealed(common))
    with pytest.raises(ValueError,match='Unexplained'):E.phase_result(tmp_path,item,req,base,'901')


def failing_rank(rank,uri,directory,mode):
    from datetime import timedelta
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=25))
    runtime=context().runtime;root=Path(directory)
    M.peaks=lambda device:readback()
    def handler(error):
        O.terminate(error,directory=root/'results',header=raw_header(rank),
            device=torch.device('cuda',rank),origin=O.ORIGINS[0])
    runtime.all_call=O.guarded_all_call(runtime.all_call,handler)
    def action():
        if mode=='both' or rank==0:raise_oom()
        return 'peer reaches original error gather'
    runtime.all_call(action,2)
    raise AssertionError('OOM unexpectedly returned')


@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Two-rank CPU backend unavailable')
@pytest.mark.parametrize('mode',['one','both'])
def test_real_two_rank_children_persist_local_evidence_and_retire(tmp_path,mode):
    # Actual Gloo/process exits, synthetic typed exceptions/counter fixtures.
    # FileStore is supported on this Windows CPU build; its torchrun TCP store
    # lacks libuv. Actual standalone torchrun/NCCL retirement remains a remote
    # check. No installed library or RC launch/environment is changed.
    import torch.multiprocessing as mp
    old_children={p.pid for p in mp.active_children()}
    with pytest.raises((mp.ProcessExitedException,mp.ProcessRaisedException)):
        mp.spawn(failing_rank,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path),mode),nprocs=2,join=True)
    records=list((tmp_path/'results').glob('error_rank*.json'))
    assert records
    if mode=='one':assert any(P.checked(p)['rank']==0 for p in records)
    for p in records:O.validate_record(P.checked(p))
    assert not ({p.pid for p in mp.active_children()}-old_children)
    outcome=C.execute(tmp_path,[sys.executable,'-B','-c',"print('surviving schedule starts in a fresh child')"],
        'survivor',deadline=time.monotonic()+10,alive=lambda:None)
    assert outcome['returncode']==0 and not outcome['timeout']
