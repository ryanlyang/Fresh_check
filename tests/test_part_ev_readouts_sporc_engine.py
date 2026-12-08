"""Fault-injected engine transactions; full optimizer math is tested separately."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc.retention import CheckpointStore
from part_ev_fullscale.optimizer import Ranger
from part_ev_readouts_sporc.population import empty_counts


def population(n):return dict(empty_counts(),jets=n,method='origin' if n else None)


def replace_closure(monkeypatch,fn,name,value):
    cell=fn.__closure__[fn.__code__.co_freevars.index(name)]
    monkeypatch.setattr(cell,'cell_contents',value)


def setup(monkeypatch,tmp_path,*,step=1000000,checks=50,phase='train'):
    ctx=Context('origin');E=ctx.engine;P=ctx.protocol;R=ctx.runtime;S=ctx.restart
    run=P.run_directory(tmp_path);run.mkdir(parents=True)
    spec=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256='c'*64,inventory={},runtime=dict(gpu=dict(cuda_rng_state_bytes=16)))
    state=E.initial_state();state.update(step=step,successful_updates=step,train_batches_consumed=step,
        validated_checks=checks,validation_batches_consumed=checks*2500,phase=phase,
        physical_train=population(step*512),physical_validation=population(checks*1280000))
    for i in range(1,checks+1):
        record=P.hashed(dict(check=i,step=i*20000,events=1280000,task=ctx.config.TASK,production_sha256=spec['content_hash'],
            source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256'],model_state_sha256='e'*64,
            accuracy=.8+i*.001,physical_counts=population(1280000)))
        file=f'validation/check_{i:02d}.json';P.write(run/file,record);state['checks'].append(dict(file=file,sha256=P.sha(run/file)))
    if checks:
        file=f'selected/check_{checks:02d}.pt';(run/'selected').mkdir();torch.save(dict(model={}),run/file)
        state.update(best_check=checks,best_accuracy=.8+checks*.001,best_file=file,best_checkpoint_sha256=P.sha(run/file))
    generator=torch.Generator().manual_seed(123)
    def snapshot(base,opt,scaler,state,authority,*,loader_generators,world):
        return dict(state=deepcopy(state),shared=dict(model={},optimizer={},state=deepcopy(state)),
            rank_states=[dict(scaler={},loader_generators=deepcopy(loader_generators)) for _ in range(world)])
    payload=snapshot(None,None,None,state,{},loader_generators={s:generator.get_state() for s in ('train','val')},world=2)
    store=CheckpointStore(run,spec['content_hash']);store.publish(payload)
    base=torch.nn.Linear(2,2);opt=Ranger(base.parameters());scaler=torch.amp.GradScaler('cpu',enabled=False)
    monkeypatch.setattr(R,'fresh',lambda *a,**kw:(base,base,opt,scaler))
    monkeypatch.setattr(R,'root_call',lambda fn,*a:fn())
    monkeypatch.setattr(R,'all_call',lambda fn,*a:fn())
    monkeypatch.setattr(R,'agree',lambda value,*a:value)
    monkeypatch.setattr(R,'gather',lambda value,world:[value]*world)
    monkeypatch.setattr(R,'stopping',lambda *a:False)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(S,'restore',lambda payload,*a,**kw:deepcopy(payload['state']))
    monkeypatch.setattr(S,'restore_rank',lambda *a:None)
    monkeypatch.setattr(S,'snapshot',snapshot)
    monkeypatch.setattr(ctx.model,'close',lambda *a:None)
    class Loader:
        def __init__(self):self.generator=torch.Generator().manual_seed(123)
        def __iter__(self):return iter([object()])
    import part_ev_readouts_sporc.engine as module
    monkeypatch.setattr(module,'build_loader',lambda *a,**kw:(Loader(),None))
    monkeypatch.setattr(module,'shutdown_loader',lambda *a:None)
    return ctx,run,spec,state,store


@pytest.mark.parametrize('phase',('complete','train'))
def test_post_budget_crash_finalization_never_replays_million_batches(monkeypatch,tmp_path,phase):
    ctx,run,spec,state,store=setup(monkeypatch,tmp_path,phase=phase)
    monkeypatch.setattr(ctx.runtime,'replay',lambda *a,**kw:pytest.fail('Already complete: do not replay'))
    ctx.engine.train(tmp_path,spec,torch.device('cpu'),0,2)
    done=ctx.protocol.checked(run/'training_complete.json');state['phase']='complete'
    assert done['state']==state and ctx.protocol.sha(run/'best_model_val.pt')==state['best_checkpoint_sha256']
    assert store.load()['state']['phase']=='complete'
    ctx.engine.finalize(run,store,state,spec)
    assert ctx.protocol.checked(run/'training_complete.json')==done


def test_pending_validation_rolls_back_cursor_on_interruption_and_commits_once(monkeypatch,tmp_path):
    ctx,run,spec,state,store=setup(monkeypatch,tmp_path,checks=49,phase='validation_pending')
    replays=[];monkeypatch.setattr(ctx.runtime,'replay',lambda it,count,*a,**kw:replays.append((count,kw.get('root_only',False))))
    replace_closure(monkeypatch,ctx.engine.train,'validate',lambda *a,**kw:None)
    with pytest.raises(SystemExit) as exc:ctx.engine.train(tmp_path,spec,torch.device('cpu'),0,2)
    assert exc.value.code==75 and store.load()['state']['validation_batches_consumed']==122500
    assert not (run/'validation/check_50.json').exists() and not (run/'training_complete.json').exists()
    replace_closure(monkeypatch,ctx.engine.train,'validate',lambda *a,**kw:dict(accuracy=.99,events=1280000,seconds=1.,
        physical_counts=population(1280000),model_state_sha256='f'*64))
    ctx.engine.train(tmp_path,spec,torch.device('cpu'),0,2)
    assert replays==[(1000000,False),(122500,True)]*2
    done=ctx.protocol.checked(run/'training_complete.json')
    assert done['state']['validated_checks']==50 and done['state']['best_check']==50
    assert len(list((run/'restart').glob('*.pt')))==2


def test_skipped_attempt_and_signal_save_complete_consumption(monkeypatch,tmp_path):
    ctx,run,spec,state,store=setup(monkeypatch,tmp_path,step=19999,checks=0)
    R=ctx.runtime;monkeypatch.setattr(R,'replay',lambda *a,**kw:None)
    monkeypatch.setattr(R,'tensors',lambda *a:([],torch.zeros(256,dtype=torch.long)))
    stops=iter([False,True]);monkeypatch.setattr(R,'stopping',lambda *a:next(stops))
    monkeypatch.setattr(R,'step',lambda *a,**kw:dict(skipped=1,physical_counts=population(512),loss=2.,scale=128.,diagnostics={}))
    replace_closure(monkeypatch,ctx.engine.train,'validate',lambda *a:pytest.fail('Stop before validation'))
    with pytest.raises(SystemExit) as exc:ctx.engine.train(tmp_path,spec,torch.device('cpu'),0,2)
    assert exc.value.code==75
    saved=store.load()['state'];assert saved['step']==20000 and saved['successful_updates']==19999 and saved['amp_skipped_steps']==1
    assert saved['physical_train']['jets']==20000*512 and saved['validated_checks']==0 and saved['validation_batches_consumed']==0


def test_resume_refuses_generator_mismatch_before_next_model_update(monkeypatch,tmp_path):
    ctx,run,spec,state,store=setup(monkeypatch,tmp_path,step=10,checks=0)
    monkeypatch.setattr(ctx.runtime,'replay',lambda *a,**kw:None)
    saved=store.load();saved['rank_states'][0]['loader_generators']['train']=torch.Generator().manual_seed(999).get_state()
    store.publish(saved)
    monkeypatch.setattr(ctx.runtime,'step',lambda *a,**kw:pytest.fail('No update after generator mismatch'))
    with pytest.raises(ValueError,match='Exact tensor changed'):ctx.engine.train(tmp_path,spec,torch.device('cpu'),0,2)


def test_completion_gate_rejects_partial_checks_even_at_million_updates(monkeypatch,tmp_path):
    ctx,run,spec,state,store=setup(monkeypatch,tmp_path,checks=49)
    with pytest.raises(ValueError,match='Incomplete full'):ctx.engine.verify_history(run,state,spec,complete=True)
    assert not (run/'training_complete.json').exists()


@pytest.mark.parametrize('point',('before_payload','after_payload','before_pointer','after_pointer','after_reclaim'))
def test_two_generation_atomic_publication_and_crash_orphans(tmp_path,point):
    store=CheckpointStore(tmp_path,'fixture')
    def payload(i):return dict(state=dict(step=i,validated_checks=0,checks=[]),shared={'optimizer_step':i})
    store.publish(payload(1))
    def fault(label):
        if label==point:raise RuntimeError('power loss')
    store.event=fault
    with pytest.raises(RuntimeError):store.publish(payload(2))
    store.event=lambda _:None
    assert store.load()['state']['step']==(2 if point in ('after_pointer','after_reclaim') else 1)
    store.reclaim();store.publish(payload(3));assert store.load()['state']['step']==3
    assert len(list((tmp_path/'restart').glob('*.pt')))<=2


def test_corrupt_latest_needs_reviewed_previous_not_silent_fallback(tmp_path):
    store=CheckpointStore(tmp_path,'fixture')
    for i in (1,2):store.publish(dict(state=dict(step=i,validated_checks=0,checks=[])))
    (tmp_path/store.index()['latest']['file']).write_bytes(b'corrupt')
    with pytest.raises(ValueError):store.load()
    with pytest.raises(ValueError):store.select_previous()
    store.select_previous(reviewed=True);assert store.load()['state']['step']==1
