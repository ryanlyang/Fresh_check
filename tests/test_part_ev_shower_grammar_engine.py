from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from part_ev_fullscale.optimizer import Ranger
from part_ev_shower_grammar import engine as E,protocol as P,restart as S,runtime as R
from part_ev_shower_grammar.retention import CheckpointStore
from part_ev_shower_grammar.config import TASK


def fixture_run(output,checks,phase):
    run=P.run_directory(output);(run/'selected').mkdir(parents=True)
    spec=dict(content_hash='a'*64,source_sha256='b'*64,
              runtime=dict(gpu=dict(cuda_rng_state_bytes=16)),inventory={})
    state=E.initial_state();state.update(step=1000000,successful_updates=1000000,
        validated_checks=checks,validation_batches_consumed=checks*2500,train_batches_consumed=1000000,phase=phase,
        best_check=checks,best_accuracy=.8+checks*.001,best_file=f'selected/check_{checks:02d}.pt')
    for i in range(1,checks+1):
        row=P.hashed(dict(check=i,step=i*20000,events=1280000,task=TASK,
            production_sha256=spec['content_hash'],accuracy=.8+i*.001))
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
    monkeypatch.setattr(E,'validate',lambda *a,**kw:dict(accuracy=.9,events=1280000,seconds=1.))
    E.train(tmp_path,spec,torch.device('cpu'))
    assert replays==[1000000,122500,1000000,122500]
    done=P.checked(run/'training_complete.json')
    assert done['state']['validated_checks']==50 and done['state']['best_check']==50
    assert len(list((run/'restart').glob('*.pt')))==2


@pytest.fixture(scope='module',autouse=True)
def explicit_local_diagnostic_backend():
    from part_ev_shower_grammar.backend import ACTIVE_BACKEND,OracleBackend
    token=ACTIVE_BACKEND.set(OracleBackend())
    yield
    ACTIVE_BACKEND.reset(token)
