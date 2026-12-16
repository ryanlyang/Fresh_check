"""Inherited substantive baseline checks, applied to the independent stem variant."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from part_ev_fullscale.optimizer import Ranger
from part_ev_particle_field_stem_classifier import engine as E,protocol as P,restart as S,runtime as R
from part_ev_particle_field_stem_classifier.retention import CheckpointStore
from part_ev_particle_field_stem_classifier.config import TASK


def fixture_run(output,checks,phase):
    run=P.run_directory(output);(run/'selected').mkdir(parents=True)
    spec=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256='c'*64,
              runtime=dict(gpu=dict(cuda_rng_state_bytes=16)),inventory={})
    state=E.initial_state();state.update(step=1000000,successful_updates=1000000,
        validated_checks=checks,validation_batches_consumed=checks*2500,train_batches_consumed=1000000,phase=phase,
        best_check=checks,best_accuracy=.8+checks*.001,best_file=f'selected/check_{checks:02d}.pt')
    for i in range(1,checks+1):
        row=P.hashed(dict(check=i,step=i*20000,events=1280000,task=TASK,
            production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256'],model_state_sha256='d'*64,accuracy=.8+i*.001))
        path=run/f'validation/check_{i:02d}.json';P.write(path,row)
        state['checks'].append(dict(file=f'validation/check_{i:02d}.json',sha256=P.sha(path)))
    torch.save(dict(model={'weight':torch.tensor(1.)}),run/state['best_file'])
    state['best_checkpoint_sha256']=P.sha(run/state['best_file'])
    generator=torch.Generator().manual_seed(123)
    payload=dict(model={},state=state,loader_generators={k:generator.get_state() for k in ('train','val')})
    CheckpointStore(run,spec['content_hash']).publish(payload)
    return run,spec,state


def mock_engine(monkeypatch):
    model=torch.nn.Linear(2,2);opt=Ranger(model.parameters());scaler=torch.amp.GradScaler('cpu',enabled=False)
    monkeypatch.setattr(R,'fresh',lambda *a,**kw:(model,opt,scaler))
    monkeypatch.setattr(S,'restore',lambda row,*a,**kw:deepcopy(row['state']))
    monkeypatch.setattr(S,'restore_rng_modes',lambda *a:None)
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(R,'stopped',lambda:False)
    monkeypatch.setattr(S,'snapshot',lambda model,opt,scaler,state,auth,loader_generators=None:
        dict(model={},optimizer={},scaler={},state=deepcopy(state),loader_generators=loader_generators))


@pytest.mark.parametrize('phase',['complete','train'])
def test_completion_crash_finalizes_without_replaying_million_batches(monkeypatch,tmp_path,phase):
    run,spec,state=fixture_run(tmp_path,50,phase);mock_engine(monkeypatch)
    monkeypatch.setattr(E,'build_loader',lambda *a,**kw:pytest.fail('Completed budget must not construct/replay streams'))
    E.train(tmp_path,spec,torch.device('cpu'))
    done=P.checked(run/'training_complete.json')
    state['phase']='complete'
    assert done['state']==state
    assert P.sha(run/'best_model_val.pt')==state['best_checkpoint_sha256']==done['best_checkpoint_sha256']
    # Recovering again is idempotent and cannot serialize a different deployment file.
    E.finalize(run,CheckpointStore(run,spec['content_hash']),state,spec)
    assert P.checked(run/'training_complete.json')==done


def test_interrupted_validation_restarts_from_committed_cursor(monkeypatch,tmp_path):
    run,spec,state=fixture_run(tmp_path,49,'validation_pending');mock_engine(monkeypatch)
    class Loader:
        def __init__(self):self.generator=torch.Generator().manual_seed(123)
        def __iter__(self):return iter(())
    monkeypatch.setattr(E,'build_loader',lambda *a,**kw:(Loader(),None))
    monkeypatch.setattr(E,'shutdown_loader',lambda *a:None)
    replays=[];monkeypatch.setattr(R,'replay',lambda stream,count:replays.append(count))
    monkeypatch.setattr(E,'validate',lambda *a,**kw:None)
    with pytest.raises(SystemExit) as exc:E.train(tmp_path,spec,torch.device('cpu'))
    assert exc.value.code==75 and not (run/'validation/check_50.json').exists()
    pointer=CheckpointStore(run,spec['content_hash']).load()
    assert pointer['state']['validated_checks']==49 and pointer['state']['validation_batches_consumed']==122500
    assert not (run/'training_complete.json').exists()
    monkeypatch.setattr(E,'validate',lambda *a,**kw:dict(accuracy=.9,events=1280000,seconds=1.,model_state_sha256='d'*64))
    E.train(tmp_path,spec,torch.device('cpu'))
    assert replays==[1000000,122500,1000000,122500]
    done=P.checked(run/'training_complete.json')
    assert done['state']['validated_checks']==50 and done['state']['best_check']==50
    assert len(list((run/'restart').glob('*.pt')))==2


def test_last_planned_boundary_commits_fiftieth_check_before_stop(monkeypatch,tmp_path):
    run,spec,_=fixture_run(tmp_path,49,'validation_pending');mock_engine(monkeypatch)
    monkeypatch.setattr(R,'ATTEMPT_LIMIT',1000000)
    class Loader:
        def __init__(self):self.generator=torch.Generator().manual_seed(123)
        def __iter__(self):return iter(())
    monkeypatch.setattr(E,'build_loader',lambda *a,**kw:(Loader(),None))
    monkeypatch.setattr(E,'shutdown_loader',lambda *a:None)
    monkeypatch.setattr(R,'replay',lambda *a:None)
    monkeypatch.setattr(E,'validate',lambda *a,**kw:dict(accuracy=.95,events=1280000,seconds=1.,model_state_sha256='d'*64))
    E.train(tmp_path,spec,torch.device('cpu'))
    assert P.checked(run/'training_complete.json')['state']['validated_checks']==50


@pytest.mark.parametrize('kind',['attempts','checks','cursor','success','phase','selection','hash','forged_optimizer'])
def test_full_completion_gate_rejects_short_or_forged_runs(tmp_path,monkeypatch,kind):
    run,spec,state=fixture_run(tmp_path,50,'complete')
    if kind=='attempts':state['step']=999999
    if kind=='checks':state['validated_checks']=49
    if kind=='cursor':state['validation_batches_consumed']=122500
    if kind=='success':state['successful_updates']=999999
    if kind=='phase':state['phase']='train'
    if kind=='selection':state['best_check']=1
    if kind=='hash':(run/'validation/check_01.json').write_text('{}')
    if kind=='forged_optimizer':
        E.finalize(run,CheckpointStore(run,spec['content_hash']),state,spec)
        # A plausible completed marker and 50 records are insufficient without
        # the actual replacement/Ranger state. This fixture contains neither.
        with pytest.raises((ValueError,KeyError)):E.audit_training(tmp_path,spec)
    else:
        with pytest.raises((ValueError,KeyError)):E.verify_history(run,state,spec,complete=True)


def test_selection_retains_first_exact_accuracy_tie(tmp_path):
    run,spec,state=fixture_run(tmp_path,2,'train')
    first=P.checked(run/'validation/check_01.json');second=P.checked(run/'validation/check_02.json')
    second={k:v for k,v in second.items() if k!='content_hash'};second['accuracy']=first['accuracy']
    P.write(run/'validation/check_02.json',P.hashed(second))
    state['checks'][1]['sha256']=P.sha(run/'validation/check_02.json')
    state['best_accuracy']=first['accuracy']
    with pytest.raises(ValueError,match='first maximum'):E.verify_history(run,state,spec)
    state['best_check']=1
    import shutil
    shutil.copyfile(run/state['best_file'],run/'selected/check_01.pt');state['best_file']='selected/check_01.pt'
    assert len(E.verify_history(run,state,spec))==2


def test_completed_earlier_segment_does_not_replay_loaders(monkeypatch,tmp_path):
    run,spec,state=fixture_run(tmp_path,25,'train');mock_engine(monkeypatch)
    state.update(step=500000,successful_updates=500000,train_batches_consumed=500000)
    CheckpointStore(run,spec['content_hash']).publish(dict(model={},state=state,loader_generators={}))
    monkeypatch.setattr(R,'ATTEMPT_LIMIT',500000)
    monkeypatch.setattr(E,'build_loader',lambda *a,**kw:pytest.fail('No replay for committed earlier segment'))
    with pytest.raises(SystemExit) as exc:E.train(tmp_path,spec,torch.device('cpu'))
    assert exc.value.code==75


def test_observed_lost_tail_and_replay_are_recorded_separately(tmp_path,monkeypatch):
    state=E.initial_state();state.update(step=20000,train_batches_consumed=20000,validation_batches_consumed=2500)
    spec=dict(content_hash='a'*64);monkeypatch.setenv('SLURM_JOB_ID','123')
    (tmp_path/'logs').mkdir();(tmp_path/'logs/evparticlefieldsc_tigris_train_122.out').write_text(
        '{"stage":"training","step":20500}\n')
    E.continuation_record(tmp_path,state,spec)
    path=P.run_directory(tmp_path)/'continuations.json';row=P.checked(path)['sessions'][0]
    assert row['observed_uncommitted_attempts_lower_bound']==500 and row['exact_uncommitted_attempts'] is None
    assert row['train_batches_replayed'] is None
    E.continuation_record(tmp_path,state,spec,replay_seconds=10.)
    row=P.checked(path)['sessions'][0]
    assert row['train_batches_replayed']==20000 and row['validation_batches_replayed']==2500 and row['replay_seconds']==10.


def test_selected_load_cannot_silently_cast_precision_or_change_fixed_buffers():
    model=R.fresh('candidate',torch.device('cpu'),trim=False)[0]
    for kind in ('dtype','buffer','missing'):
        saved={n:v.detach().clone() for n,v in model.state_dict().items()}
        if kind=='dtype':saved['embed1.weight']=saved['embed1.weight'].half()
        if kind=='buffer':saved['basis_spec'][0]=2
        if kind=='missing':saved.pop('embed1.weight')
        with pytest.raises(ValueError):E.load_selected(model,saved)
        # Restore the constants after the deliberate invalid-buffer load.
        model.basis_spec[0]=.3


def test_fresh_production_rejects_wrong_initialization_before_reading_data(tmp_path,monkeypatch):
    spec=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256='c'*64,runtime=dict(fixture='local_cpu'),
              initial_parameter_sha256={'candidate':'wrong'})
    monkeypatch.setattr(E,'build_loader',lambda *a,**kw:pytest.fail('Wrong initialization must precede all input reads'))
    with pytest.raises(ValueError,match='fresh seed-101'):E.train(tmp_path,spec,torch.device('cpu'))


def test_fresh_initial_transaction_contains_complete_untrained_state(tmp_path,monkeypatch):
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'))
    spec=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256='c'*64,runtime=dict(fixture='actual_local_cpu'),inventory={},
              initial_parameter_sha256={'candidate':R.parameter_digest(model)})
    class Loader:
        def __init__(self):self.generator=torch.Generator().manual_seed(123)
        def __iter__(self):return iter(())
    monkeypatch.setattr(E,'build_loader',lambda *a,**kw:(Loader(),None))
    monkeypatch.setattr(E,'shutdown_loader',lambda *a:None)
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(R,'stopped',lambda:True)
    with pytest.raises(SystemExit) as exc:E.train(tmp_path,spec,torch.device('cpu'))
    assert exc.value.code==75
    row=CheckpointStore(P.run_directory(tmp_path),spec['content_hash']).load()
    S.validate_payload(row,model,E.authority(spec))
    S.compare(row['model'],S.cpu_copy(model.state_dict()),exact=True)
    assert row['state']['step']==0 and row['optimizer']['inner']['state']=={}
    assert set(row['loader_generators'])=={'train','val'}
