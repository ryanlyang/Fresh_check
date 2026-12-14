"""Local loader ownership/exit tests; synthetic ROOT, no CUDA/Linux admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import threading
import pytest
import torch
from scripts import diagnose_part_ev_particle_field_loader as D
from scripts import submit_part_ev_particle_field_loader_diagnostic as L
from part_ev_particle_field_sporc.context import Context
from tests.test_part_ev_particle_field_benchmark import synthetic_root


class LocalCalls:
    """Execute real actions locally; background root ownership, no fake GPU."""
    def all_call(self,action,world):return action()
    def root_call(self,action,rank,world):
        if rank:return None
        with ThreadPoolExecutor(max_workers=1) as executor:return executor.submit(action).result()
    def agree(self,value,device,world):return value


class Worker:
    pid=123
    def __init__(self):self.exitcode=None
    def is_alive(self):return self.exitcode is None


@pytest.mark.parametrize('split,mode,main_thread',[
    ('val','original',False),('val','main_thread_close',True),
    ('train','original',True),('train','main_thread_close',True)])
def test_cleanup_dispatch_changes_only_validation_ownership(split,mode,main_thread):
    worker=Worker();loader=SimpleNamespace(_iterator=SimpleNamespace(_workers=[worker]));events=[]
    def shutdown(value):
        assert value is loader
        assert (threading.current_thread() is threading.main_thread()) is main_thread
        worker.exitcode=0;loader._iterator=None
    row=D.close_loader(LocalCalls(),loader,split,None,0,2,mode,shutdown,lambda **v:events.append(v))
    assert row['clean'] and row['after']==[dict(pid=123,alive=False,exitcode=0)]
    assert next(e for e in events if e['stage']=='shutdown_action')['main_thread'] is main_thread


@pytest.mark.parametrize('fault',['aborted','surviving','exception','pin_thread'])
def test_abort_or_incomplete_teardown_is_never_reported_clean(fault):
    worker=Worker();iterator=SimpleNamespace(_workers=[worker])
    if fault=='pin_thread':iterator._pin_memory_thread=SimpleNamespace(is_alive=lambda:True)
    loader=SimpleNamespace(_iterator=iterator);events=[]
    def shutdown(value):
        if fault=='exception':raise RuntimeError('Worker killed by signal Aborted')
        worker.exitcode=-6 if fault=='aborted' else None if fault=='surviving' else 0
        value._iterator=None
    with pytest.raises((ValueError,RuntimeError),match='clean zero exits|signal Aborted'):
        D.close_loader(LocalCalls(),loader,'val',None,0,2,'main_thread_close',shutdown,lambda **v:events.append(v))
    assert events[0]['stage']=='shutdown_begin'


def test_peer_validation_has_no_loader_and_never_runs_root_shutdown():
    def shutdown(_):pytest.fail('Peer cannot own a validation loader')
    for mode in D.MODES:
        row=D.close_loader(LocalCalls(),None,'val',None,1,2,mode,shutdown,lambda **_:None)
        assert row['clean'] and row['after']==[]


def test_fingerprinting_preserves_every_batch_and_does_not_advance_rng():
    state=torch.get_rng_state().clone();seen=[]
    stream=D.FingerprintedIterator(iter(range(276)),lambda batch:seen.append(batch) or str(batch))
    assert list(stream)==list(range(276))
    assert seen==[0,19,83,211,275] and stream.consumed==276
    assert stream.hashes=={str(i+1):str(i) for i in seen}
    assert torch.equal(torch.get_rng_state(),state)


@pytest.mark.parametrize('mode',D.MODES)
def test_actual_generated_root_two_cycles_preserve_streams_and_clean_workers(synthetic_root,monkeypatch,mode):
    # Native CPU spawn processes and worker counts, but reduced replay counts.
    # Windows has no Linux SIGCHLD path or CUDA pin thread: not remote proof.
    ctx=Context();calls=LocalCalls();monkeypatch.setattr(ctx.runtime,'root_call',calls.root_call)
    events=[];rows=[]
    for _ in range(2):
        rows.append(D.run_cycle(ctx,dict(inventory=synthetic_root),torch.device('cpu'),0,1,
            mode,lambda **v:events.append(v),counts=(2,3),held=True))
    for split in ('train','val'):
        assert rows[0][split]['consumed']==rows[1][split]['consumed']==5
        for key in ('hashes','generator_sha256'):assert rows[0][split][key]==rows[1][split][key]
        assert rows[0][split]['hashes'] and all(len(v)==64 for v in rows[0][split]['hashes'].values())
    closed=[e for e in events if e['stage']=='shutdown_returned']
    assert len(closed)==8 and {e['role'] for e in closed}=={'replay','retained'}
    assert all(not w['alive'] and w['exitcode']==0 for e in closed for w in e['workers'])
    for e in events:
        if e['stage']=='shutdown_action':
            assert e['main_thread'] is (e['role']=='retained' or e['split']=='train' or mode!='original')
    if mode=='cooperative':
        exhausted=[e for e in events if e['stage']=='retirement_exhausted']
        assert len(exhausted)==8 and all(e['drained_batches']<=e['prefetch_bound'] for e in exhausted)
        assert all(e['all_workers_exhausted'] and e['private_generator_exact'] for e in exhausted)


def campaign(tmp_path):
    root=tmp_path/'repo';old=root/'checkpoints/part_ev_particle_field_sporc/old';source=old/'source'
    source.mkdir(parents=True);(source/'fixture.py').write_text('# source identity fixture only\n')
    P=L.P;P.write(old/'source_manifest.json',P.inventory(source))
    P.write(old/'launch.json',P.hashed(dict(python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python',
        account='reu-aisocial',source_sha256=P.verify_snapshot(old))))
    return root,old


def test_preview_is_read_only_and_requests_only_a_short_diagnostic(tmp_path,monkeypatch,capsys):
    root,old=campaign(tmp_path);output=root/'diagnostics/loader'
    monkeypatch.setattr(L,'ROOT',root);monkeypatch.setattr(L.S,'command',lambda *a,**kw:pytest.fail('No Slurm in preview'))
    assert L.main(['--campaign',str(old),'--output',str(output)])==0
    assert not output.exists() and '"authorizes_training": false' in capsys.readouterr().out
    argv=L.request(output,L.P.checked(old/'launch.json'))
    assert all(v in argv for v in ('--gres=gpu:a100:2','--time=15','--mem=128G','--cpus-per-task=8'))
    assert not any('dependency' in v or 'train' in v or 'evaluate' in v for v in argv)


@pytest.mark.parametrize('answer',['unknown','22230000;sporc'])
def test_frozen_payload_durable_intent_and_no_duplicate_submission(tmp_path,monkeypatch,answer):
    live=L.ROOT;root,old=campaign(tmp_path);output=root/'diagnostics/loader'
    worker=root/'scripts/diagnose_part_ev_particle_field_loader.py';worker.parent.mkdir()
    shutil.copyfile(live/'scripts'/worker.name,worker)
    monkeypatch.setattr(L,'ROOT',root);monkeypatch.setattr(L.platform,'system',lambda:'Linux')
    monkeypatch.setattr(L.platform,'machine',lambda:'x86_64');monkeypatch.setattr(L.S,'preflight',lambda *a,**kw:None)
    calls=[]
    def submit(*a,**kw):calls.append(a);return answer
    monkeypatch.setattr(L.S,'command',submit)
    args=['--campaign',str(old),'--output',str(output),'--mode','main_thread_close','--submit']
    if answer=='unknown':
        with pytest.raises(ValueError,match='Unknown sbatch'):L.main(args)
        assert not (output/'submission.json').exists()
    else:
        assert L.main(args)==0 and L.P.read(output/'submission.json')['job_id']=='22230000'
    with pytest.raises(FileExistsError):L.main(args)
    assert len(calls)==1 and L.P.read(output/'submission_intent.json')['status']=='unknown'
    identity=L.P.read(output/'request.json')
    assert identity['cycles']==2 and identity['replay_windows']==[20,64,128,64]
    assert identity['retained_primary_streams'] and identity['train_val_payloads_opened']
    assert not identity['authorizes_training'] and not identity['independent_test_opened']
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        expected,name=line.split('  ');assert L.P.sha(output/name)==expected
    wrapper=(output/'worker.sh').read_bytes()
    assert b'\r\n' not in wrapper and b'--mode main_thread_close' in wrapper
    assert b'--max_restarts=0' in wrapper and b'sha256sum --quiet -c diagnostic.sha256' in wrapper
    assert not (old/'production.json').exists() and L.P.verify_snapshot(old)==L.P.checked(old/'launch.json')['source_sha256']


class CounterDataset(torch.utils.data.IterableDataset):
    def __iter__(self):
        for i in range(100):yield i


def test_retiring_wrapper_has_exact_active_prefix_and_stops_only_on_request():
    event=threading.Event();stream=iter(D.RetiringDataset(CounterDataset(),event))
    assert [next(stream) for _ in range(13)]==list(range(13))
    event.set()
    with pytest.raises(StopIteration):next(stream)


@pytest.mark.parametrize('split,workers,batch',[('train',1,256),('val',2,512)])
def test_cooperative_native_generated_root_prefix_generator_and_rng_are_exact(synthetic_root,split,workers,batch):
    from part_ev_fullscale.data import build_loader,shutdown_loader
    from part_ev_screen.data import batch_fingerprint
    def build():return build_loader(split,synthetic_root,batch,workers=workers,seed=101)[0]
    native=build()
    try:
        iterator=iter(native);expected=[batch_fingerprint(next(iterator)) for _ in range(20)]
        generator=native.generator.get_state().clone()
    finally:shutdown_loader(native)
    original=build();global_rng=torch.get_rng_state().clone();loader=D.cooperative_loader(original)
    assert loader.generator is original.generator
    for name in ('batch_size','num_workers','pin_memory','drop_last','prefetch_factor','persistent_workers','worker_init_fn','collate_fn'):
        assert getattr(loader,name)==getattr(original,name)
    events=[]
    try:
        raw=iter(loader);logical=D.FingerprintedIterator(raw,batch_fingerprint)
        assert [batch_fingerprint(next(logical)) for _ in range(20)]==expected
        assert torch.equal(loader.generator.get_state(),generator)
        row=D.close_loader(LocalCalls(),loader,split,torch.device('cpu'),0,1,'cooperative',shutdown_loader,
            lambda **v:events.append(v),logical=logical)
        assert logical.consumed==20 and row['retirement']['all_workers_exhausted']
        assert row['retirement']['private_generator_exact'] and row['clean']
        assert all(w['exitcode']==0 for w in row['after'])
        assert torch.equal(torch.get_rng_state(),global_rng)
    finally:shutdown_loader(loader)


@pytest.mark.parametrize('fault',['unbounded','generator','missing_exhaustion','worker_error'])
def test_cooperative_retirement_never_accepts_missing_or_faulty_evidence(fault):
    generator=torch.Generator().manual_seed(101)
    class Iterator:
        _workers_status=[False]
        def __iter__(self):
            if fault=='worker_error':raise RuntimeError('Injected worker ABRT')
            if fault=='generator':generator.manual_seed(999)
            if fault=='unbounded':yield from range(3)
    iterator=Iterator()
    if fault=='missing_exhaustion':iterator._workers_status=[True]
    loader=SimpleNamespace(_iterator=iterator,generator=generator,prefetch_factor=2,num_workers=1,
        _diagnostic_retirement=threading.Event())
    with pytest.raises((ValueError,RuntimeError)):D.retire(loader,lambda **_:None)


def baseline(tmp_path,old):
    P=L.P;output=old.parents[2]/'diagnostics/baseline';output.mkdir(parents=True)
    identity=dict(campaign=str(old),output=str(output),source_sha256=P.verify_snapshot(old),mode='main_thread_close',
        replay_windows=[20,64,128,64],model_updates=0)
    P.write(output/'request.json',identity);P.write(output/'submission.json',dict(identity,status='recorded',job_id='22227261'))
    for name in ('worker.py','worker.sh'):(output/name).write_text('# frozen identity fixture only\n')
    (output/'diagnostic.sha256').write_text(''.join(P.sha(output/n)+'  '+n+'\n' for n in ('worker.py','worker.sh','request.json')))
    for rank in (0,1):
        row=dict(rank=rank,stage='all_replay_windows_complete',split='train',stream=dict(consumed=276,
            hashes={str(i):'a'*64 for i in (1,20,84,212,276)},generator_sha256='b'*64))
        (output/f'rank_{rank}_events.jsonl').write_text(json.dumps(row)+'\n')
    return output


def test_cooperative_baseline_requires_exact_old_source_payload_and_complete_prefix(tmp_path):
    _,old=campaign(tmp_path);path=baseline(tmp_path,old)
    identity=D.baseline_identity(path,old,L.P)
    assert identity['job_id']=='22227261' and set(identity['files'])>={'rank_0_events.jsonl','rank_1_events.jsonl'}
    assert D.baseline_train(path,0)['consumed']==276
    (path/'worker.py').write_text('# modified old evidence\n')
    with pytest.raises(ValueError,match='Baseline frozen payload changed'):D.baseline_identity(path,old,L.P)


def test_cooperative_freeze_records_45_minute_request_baseline_and_no_model_updates(tmp_path,monkeypatch):
    live=L.ROOT;root,old=campaign(tmp_path);path=baseline(tmp_path,old);output=root/'diagnostics/cooperative'
    worker=root/'scripts/diagnose_part_ev_particle_field_loader.py';worker.parent.mkdir()
    shutil.copyfile(live/'scripts'/worker.name,worker);monkeypatch.setattr(L,'ROOT',root)
    identity=L.freeze(old,output,L.P.checked(old/'launch.json'),'cooperative',path)
    assert identity['model_updates']==0 and not identity['authorizes_training']
    assert '--time=45' in identity['request'] and identity['baseline_identity']==D.baseline_identity(path,old,L.P)
    assert '--baseline' in (output/'worker.sh').read_text()
    assert '--time=15' in L.request(output,L.P.checked(old/'launch.json'),'main_thread_close')
    assert D.baseline_identity(path,old,L.P)==identity['baseline_identity']


@pytest.mark.parametrize('fault',['missing_rank_prefix','bad_generator','short_prefix'])
def test_incomplete_preserved_baseline_blocks_freeze_before_any_job_or_output(tmp_path,monkeypatch,fault):
    root,old=campaign(tmp_path);path=baseline(tmp_path,old);output=root/'diagnostics/new'
    event=path/'rank_1_events.jsonl';row=json.loads(event.read_text())
    if fault=='missing_rank_prefix':row['stage']='diagnostic_failed'
    elif fault=='bad_generator':row['stream']['generator_sha256']='bad'
    else:row['stream']['consumed']=275
    event.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError):L.freeze(old,output,L.P.checked(old/'launch.json'),'cooperative',path)
    assert not output.exists()
