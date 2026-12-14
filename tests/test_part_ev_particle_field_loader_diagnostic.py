"""Local loader ownership/exit tests; synthetic ROOT, no CUDA/Linux admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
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
            assert e['main_thread'] is (e['role']=='retained' or e['split']=='train' or mode=='main_thread_close')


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
