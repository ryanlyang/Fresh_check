"""Native/generated ROOT and real CPU restart checks; no A100 admission claim."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
import random
import numpy as np
import pytest
import torch
from part_ev_fullscale import data as native
from part_ev_relational_compiled_sporc import loaders as L,benchmark as B,evidence as E,protocol as P
from part_ev_relational_compiled_sporc.context import Context
from part_ev_screen.data import batch_fingerprint
from tests.test_part_ev_particle_field_benchmark import synthetic_root


class Calls:
    def all_call(self,action,world):return action()
    def root_call(self,action,rank,world):
        if rank:return None
        with ThreadPoolExecutor(max_workers=1) as executor:return executor.submit(action).result()


@pytest.mark.parametrize('split,workers,batch,rank,world',[('train',1,256,0,2),('train',1,256,1,2),('val',2,512,0,1)])
def test_native_prefix_full_batches_private_generator_and_parent_rng_are_exact(synthetic_root,split,workers,batch,rank,world):
    settings=dict(workers=workers,seed=101,rank=rank,world_size=world)
    source,_=native.build_loader(split,synthetic_root,batch,**settings)
    try:
        iterator=iter(source);expected=[batch_fingerprint(next(iterator)) for _ in range(20)]
        generator=source.generator.get_state().clone()
    finally:native.shutdown_loader(source)
    global_rng=torch.get_rng_state().clone();python_rng=random.getstate();numpy_rng=deepcopy(np.random.get_state())
    loader,_=L.build_loader(split,synthetic_root,batch,**settings)
    try:
        iterator=iter(loader);logical=SimpleNamespace(consumed=0,hashes=[])
        for _ in range(20):
            logical.hashes.append(batch_fingerprint(next(iterator)));logical.consumed+=1
        assert logical.hashes==expected and torch.equal(loader.generator.get_state(),generator)
        before=deepcopy(vars(logical));row=L.shutdown_loader(loader)
        L.validate_shutdown(row,workers,cuda=False)
        assert vars(logical)==before and torch.equal(loader.generator.get_state(),generator)
        assert torch.equal(torch.get_rng_state(),global_rng)
        assert random.getstate()==python_rng
        current=np.random.get_state()
        assert current[0]==numpy_rng[0] and np.array_equal(current[1],numpy_rng[1]) and current[2:]==numpy_rng[2:]
        assert L.shutdown_loader(loader)['started'] is False  # Idempotent cleanup only.
    finally:
        if loader._iterator is not None:L.shutdown_loader(loader)


def test_wrapper_copies_all_native_settings_and_the_same_generator(synthetic_root):
    source,config=native.build_loader('train',synthetic_root,256,workers=1,seed=101)
    loader=L.cooperative_loader(source)
    for name in ('batch_size','num_workers','collate_fn','pin_memory','drop_last','timeout','worker_init_fn',
                 'multiprocessing_context','generator','prefetch_factor','persistent_workers','pin_memory_device'):
        assert getattr(loader,name) is getattr(source,name) or getattr(loader,name)==getattr(source,name)
    assert loader.dataset.native is source.dataset and loader.generator is source.generator
    assert L.shutdown_loader(loader)['started'] is False
    with pytest.raises(ValueError,match='approved continuous'):L.build_loader('test',None,512)


class Worker:
    pid=123
    def __init__(self):self.exitcode=None
    def is_alive(self):return self.exitcode is None


def fake_loader(fault=None):
    generator=torch.Generator().manual_seed(101);worker=Worker()
    class Iterator:
        _workers=[worker];_workers_status=[False]
        def __iter__(self):
            if fault=='error':raise RuntimeError('Injected worker ABRT')
            if fault=='generator':generator.manual_seed(999)
            yield from range(3 if fault=='excess' else 1)
    iterator=Iterator()
    if fault=='exhaustion':iterator._workers_status=[True]
    if fault=='inventory':iterator._workers=[]
    iterator._pin_memory_thread=SimpleNamespace(is_alive=lambda:fault=='pin')
    return SimpleNamespace(_iterator=iterator,generator=generator,prefetch_factor=2,num_workers=1,
                           _relational_retirement=threading.Event()),worker


@pytest.mark.parametrize('fault',['error','generator','excess','exhaustion','aborted','surviving','pin','inventory','shutdown'])
def test_failure_is_never_suppressed_and_native_release_is_always_attempted(monkeypatch,fault):
    loader,worker=fake_loader(fault);released=[]
    def release(value):
        released.append(value)
        if fault=='shutdown':raise RuntimeError('Injected native shutdown failure')
        worker.exitcode=-6 if fault=='aborted' else None if fault=='surviving' else 0
        value._iterator=None
    monkeypatch.setattr(L,'native_shutdown',release)
    with pytest.raises((RuntimeError,ValueError)):L.shutdown_loader(loader)
    assert released==[loader]


def test_background_shutdown_is_rejected_and_all_local_loaders_are_attempted(monkeypatch):
    loader,worker=fake_loader();second,other=fake_loader('error');released=[]
    def release(value):
        released.append(value);worker.exitcode=other.exitcode=0;value._iterator=None
    monkeypatch.setattr(L,'native_shutdown',release)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ValueError,match='main thread'):executor.submit(L.shutdown_loader,loader).result()
    assert not released
    with pytest.raises(RuntimeError,match='ABRT'):
        L.shutdown_loaders({'val':second,'train':loader},Calls(),1)
    assert released==[second,loader]


def test_production_loader_failure_is_durable_and_blocks_completion(tmp_path,monkeypatch):
    from part_ev_relational_compiled_sporc import engine
    ctx=Context();spec=dict(content_hash='a'*64);run=P.run_directory(tmp_path)
    monkeypatch.setattr(engine,'shutdown_loaders',lambda *a:(_ for _ in ()).throw(RuntimeError('worker aborted')))
    with pytest.raises(RuntimeError,match='worker aborted'):
        engine.close_training_loaders({},Calls(),0,1,run,spec)
    failure=P.checked(run/'loader_failure.json')
    assert failure['production_sha256']==spec['content_hash'] and failure['requires_review'] is True
    P.write(run/'training_complete.json',P.hashed(dict(complete=True)))
    with pytest.raises(ValueError,match='shutdown failure requires review'):ctx.engine.audit_training(tmp_path,spec)


def test_actual_generated_root_stream_and_replay_timing_cleanup_uses_main_thread(synthetic_root,monkeypatch):
    ctx=Context();R=ctx.runtime;calls=Calls();monkeypatch.setattr(R,'root_call',calls.root_call)
    row=ctx.benchmark.stream_replay(dict(inventory=synthetic_root),torch.device('cpu'),0,1)
    for split,proof in row['splits'].items():
        assert proof['next_input_sha256']==proof['reference_input_sha256']
        for cleanup in proof['loader_shutdown']:L.validate_shutdown(cleanup,1 if split=='train' else 2,cuda=False)
    replay=R.replay;counts=[]
    def short(iterator,count,*args,**kwargs):
        counts.append(count);return replay(iterator,min(count,2),*args,**kwargs)
    monkeypatch.setattr(R,'replay',short)
    # Reduced replay counts exercise the real threaded validation/cleanup path;
    # this returned local row is never presented as complete remote timing.
    # Retain the arm's primary streams while the extra replay-timing streams
    # open/close, matching the lifecycle at the failed benchmark location.
    primary={}
    primary['train'],_=L.build_loader('train',synthetic_root,256,workers=1,seed=101)
    iter(primary['train'])
    def primary_val():
        primary['val'],_=L.build_loader('val',synthetic_root,512,workers=2,seed=101)
        iter(primary['val'])
    R.root_call(primary_val,0,1)
    private={s:l.generator.get_state().clone() for s,l in primary.items()}
    try:
        timing=B.replay_timing(ctx,dict(inventory=synthetic_root),torch.device('cpu'),0,1)
        for split,loader in primary.items():
            assert not loader._relational_retirement.is_set()
            assert torch.equal(loader.generator.get_state(),private[split])
    finally:L.validate_group(L.shutdown_loaders(primary,R,1),0,cuda=False)
    assert counts==[20,64,128,64]*2
    assert len(timing['loader_shutdown'])==1
    L.validate_group(timing['loader_shutdown'][0],0,cuda=False)


def test_native_and_cooperative_populated_model_checkpoint_and_restarts_are_exact(synthetic_root,tmp_path,monkeypatch):
    from part_ev_fullscale.checkpoint import trusted_load
    from part_ev_relational_compiled_sporc import execution as X
    ctx=Context();R=ctx.runtime;original=R.tensors
    def three_constituents(raw,device):
        values,truth=original(raw,device)
        return tuple(v[...,:3] for v in values),truth
    # Full model/Ranger and full native loader batches, with the generated
    # fixture's three real constituents only in CPU model compute. This is
    # not production-shape/CUDA admission evidence.
    monkeypatch.setattr(R,'tensors',three_constituents)
    spec=dict(inventory=synthetic_root);device=torch.device('cpu')
    # Both calls execute actual full-model/Ranger/loader snapshots and their
    # resumed trajectories on this explicitly limited CPU fixture.
    def native_close(loaders,runtime,world):
        for loader in loaders.values():native.shutdown_loader(loader)
        return {}
    with X.Session(tmp_path/'cpu_compile',backend='aot_eager',cpu_test=True) as session:
        ctx.execution=session
        with monkeypatch.context() as baseline:
            baseline.setattr(B,'build_loader',native.build_loader);baseline.setattr(B,'shutdown_loaders',native_close)
            reference=B.real_boundary(ctx,spec,tmp_path/'native',device,0,1,audit_health=False)
        actual=B.real_boundary(ctx,spec,tmp_path/'cooperative',device,0,1,audit_health=False)
    a=trusted_load(tmp_path/'cooperative/probes/root_resume.pt');b=trusted_load(tmp_path/'native/probes/root_resume.pt')
    ctx.restart.compare(a,b,exact=True)
    for key in ('validation_input_sha256','first_input_sha256'):
        assert actual[key]==reference[key]
    assert len(actual['loader_shutdown'])==2
    for row in actual['loader_shutdown']:L.validate_group(row,0,cuda=False)


def shutdown_fixture(workers):
    # Explicit synthetic metadata for validator rejection tests, not GPU proof.
    return dict(policy=L.POLICY,started=True,main_thread=True,seconds=.1,worker_count=workers,
        workers=[dict(pid=i+10,alive=False,exitcode=0) for i in range(workers)],
        pin_thread_present=True,pin_thread_alive=False,drained_batches=1,prefetch_bound=2*workers,
        all_workers_exhausted=True,private_generator_exact=True)


def group(rank):return {s:shutdown_fixture(w) for s,w in [('train',1)]+([('val',2)] if rank==0 else [])}


def evidence_fixture():
    checks=dict(stream_replay=[dict(splits={s:dict(loader_shutdown=[None,None] if s=='val' and rank else
        [shutdown_fixture(w),shutdown_fixture(w)]) for s,w in [('train',1),('val',2)]}) for rank in (0,1)],
        actual_model_continuation=[dict(loader_shutdown=[group(rank),group(rank)]) for rank in (0,1)])
    models={arm:dict(loader_shutdown=[group(0),group(1)]) for arm in ('control','candidate')}
    models['candidate'].update(io=dict(restart_seconds=.5),replay_timing=dict(loader_shutdown=[group(0),group(1)]))
    return dict(checks=checks,models=models)


@pytest.mark.parametrize('fault',['missing','not_started','wrong_policy','background','unbounded','bad_generator','no_exhaustion',
    'missing_worker','duplicate_pid','aborted','surviving','missing_pin','live_pin','bad_time','over_allowance','peer_val',
    'restart_missing','timing_missing','arm_missing'])
def test_admission_reconstructs_cleanup_and_rejects_missing_or_forged_evidence(fault):
    row=evidence_fixture();E.validate_loader_evidence(row)
    p=row['models']['candidate']['loader_shutdown'][0]['val']
    if fault=='missing':p.clear()
    elif fault=='not_started':p['started']=False
    elif fault=='wrong_policy':p['policy']='native_abort'
    elif fault=='background':p['main_thread']=False
    elif fault=='unbounded':p['drained_batches']=p['prefetch_bound']+1
    elif fault=='bad_generator':p['private_generator_exact']=False
    elif fault=='no_exhaustion':p['all_workers_exhausted']=False
    elif fault=='missing_worker':p['workers'].pop()
    elif fault=='duplicate_pid':p['workers'][1]['pid']=p['workers'][0]['pid']
    elif fault=='aborted':p['workers'][0]['exitcode']=-6
    elif fault=='surviving':p['workers'][0]['alive']=True
    elif fault=='missing_pin':p['pin_thread_present']=False
    elif fault=='live_pin':p['pin_thread_alive']=True
    elif fault=='bad_time':p['seconds']=float('nan')
    elif fault=='over_allowance':p['seconds']=901
    elif fault=='peer_val':row['checks']['stream_replay'][1]['splits']['val']['loader_shutdown'][0]=shutdown_fixture(2)
    elif fault=='restart_missing':row['checks']['actual_model_continuation'][1]['loader_shutdown'].pop()
    elif fault=='timing_missing':row['models']['candidate']['replay_timing']['loader_shutdown'][0].pop('val')
    elif fault=='arm_missing':row['models']['control'].pop('loader_shutdown')
    with pytest.raises((ValueError,KeyError)):E.validate_loader_evidence(row)


def test_observed_loader_failure_blocks_reviewed_resume_before_any_sbatch(tmp_path,monkeypatch):
    from part_ev_relational_compiled_sporc import submission as submit
    from tests.test_part_ev_relational_compiled_sporc_recovery import resume_fixture
    _,spec,_=resume_fixture(tmp_path,monkeypatch)
    P.write(P.run_directory(tmp_path)/'loader_failure.json',P.hashed(dict(
        production_sha256=spec['content_hash'],error='observed ABRT',requires_review=True)))
    monkeypatch.setattr(submit,'command',lambda *a,**kw:pytest.fail('Failed cleanup reached sbatch'))
    with pytest.raises(ValueError,match='Loader shutdown failure requires review'):
        submit.resume(tmp_path,allocation_hours=480)
    assert not (tmp_path/'resume_001_submissions.json').exists()
