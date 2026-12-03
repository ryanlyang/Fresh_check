import copy
from types import SimpleNamespace
import pytest
import torch
from part_ev_depth_routing import engine as original,runtime as R,restart as S
from part_ev_routing_candidate import backend as B,protocol as P
from part_ev_fullscale.checkpoint import trusted_load


@pytest.fixture(autouse=True)
def threads(monkeypatch):
    before=torch.get_num_threads();torch.set_num_threads(2)
    monkeypatch.setattr(R,'STOP',False);monkeypatch.setattr(R,'DEADLINE',float('inf'))
    yield
    torch.set_num_threads(before)


def spec():
    return dict(content_hash='fixture',source_sha256='passed_source',runtime={'gpu':{'name':'CPU fixture'}},
        resources={'local_batch':8,'workers':0},inventory={},control_mode='candidate_only',
        production_arms=['routing'],authorizes_control_training=False)


def test_binding_reuses_exact_code_objects_without_original_global_mutation(tmp_path):
    original_protocol=original.P;original_train=original.train;original_validate=original.validate
    original_runtime=original.R;original_counts=dict(original.COUNTS)
    api=B.bind_engine(original,B.artifact_protocol(tmp_path,spec(),SimpleNamespace(P=original.P)))
    assert api.namespace['train'].__code__ is original.train.__code__
    assert api.namespace['restore'].__code__ is original.restore.__code__
    assert api.namespace['validate'].__code__ is original.validate.__code__
    assert api.namespace['R'] is original_runtime
    assert original.P is original_protocol and original.train is original_train and original.validate is original_validate
    assert original.COUNTS==original_counts and set(api.namespace['COUNTS'])=={'routing'}
    for method in (api.train,api.evaluate):
        with pytest.raises(ValueError,match='Only routing'):method(tmp_path,spec(),'control',torch.device('cpu'))
    with pytest.raises(ValueError):api.namespace['P'].task('control')
    with pytest.raises(ValueError):api.namespace['P'].run_directory(tmp_path/'foreign','routing')


def test_full_state_io_and_foreign_checkpoint_refusal_use_new_schema(tmp_path):
    contract=spec();api=B.bind_engine(original,B.artifact_protocol(tmp_path,contract,SimpleNamespace(P=original.P)))
    base,_,opt,scaler=R.fresh('routing',torch.device('cpu'),1,trim=False)
    path=tmp_path/'last.pt';state=api.initial_state('routing')
    api.save(path,base,opt,scaler,state,contract,0,1)
    assert trusted_load(path)['schema']==P.SCHEMA
    state,_=api.restore(path,base,opt,scaler,contract,'routing',0,1)
    assert state['train_batches_consumed']==0
    with pytest.raises(ValueError):api.restore(path,base,opt,scaler,dict(contract,content_hash='foreign'),'routing',0,1)


def test_interrupted_validation_replay_identical_to_uninterrupted(tmp_path):
    def setup(output):
        contract=spec();api=B.bind_engine(original,B.artifact_protocol(output,contract,SimpleNamespace(P=original.P)))
        recipe=copy.deepcopy(original.recipe());recipe.update(total_steps=4,steps_per_epoch=2,epochs=2,validation_events_per_epoch=512)
        api.namespace['recipe']=lambda:copy.deepcopy(recipe)
        class Loader:
            def __init__(self,batch):self.batch=batch
            def __iter__(self):
                i=0
                while True:
                    yield R.fixed_batch(self.batch,3+i%2);i+=1
        api.namespace['build_loader']=lambda split,*a,**kw:(Loader(8 if split=='train' else 512),None)
        api.namespace['shutdown_loader']=lambda *a:None
        api.namespace['audit_training']=lambda *a:{'fixture_only':True}
        return contract,api
    a,b=tmp_path/'reference',tmp_path/'resumed'
    contract,reference=setup(a);reference.train(a,contract,'routing',torch.device('cpu'),0,1)
    contract,resumed=setup(b);validate=resumed.namespace['validate']
    resumed.namespace['validate']=lambda *a,**kw:None
    with pytest.raises(SystemExit) as stopped:resumed.train(b,contract,'routing',torch.device('cpu'),0,1)
    assert stopped.value.code==75
    run=b/'production/runs'/P.TASK['run_id']/'seed_101'
    last=trusted_load(run/'last.pt')
    assert last['state']['step']==2 and last['state']['validated_checks']==0
    resumed.namespace['validate']=validate
    resumed.train(b,contract,'routing',torch.device('cpu'),0,1)
    expected=trusted_load(a/'production/runs'/P.TASK['run_id']/'seed_101/last.pt');actual=trusted_load(run/'last.pt')
    for key in ('model','optimizer','scaler','rank_states'):S.compare(actual[key],expected[key],exact=True)
    assert actual['state']['best_accuracy']==expected['state']['best_accuracy']
    assert P.read(run/'training_complete.json')['step']==4


def test_real_full_schedule_completion_audit_needs_no_control_run(tmp_path):
    from part_ev_depth_routing.config import recipe
    from part_ev_depth_routing.model import deployment
    from part_ev_fullscale.optimizer import optimizer_metadata
    from part_ev_fullscale.checkpoint import atomic_torch_save
    contract=dict(spec(),recipes={'ranger_full_v1':recipe()},parameters={'routing':P.PARAMETERS})
    contract.pop('content_hash');contract=P.hashed(contract)
    api=B.bind_engine(original,B.artifact_protocol(tmp_path,contract,SimpleNamespace(P=original.P)))
    run=api.namespace['P'].run_directory(tmp_path,'routing')
    P.write(tmp_path/'production/campaign.json',contract)
    base,_,opt,_=R.fresh('routing',torch.device('cpu'),1,trim=False)
    P.write(run/'optimizer.json',optimizer_metadata(base,opt))
    checks=[]
    for i in range(1,51):
        check=dict(check=i,step=i*20000,events=1280000,task=P.TASK,campaign_sha256=contract['content_hash'],
            accuracy=.8+.001*min(i,49))
        checks.append(check);P.write(run/'validation'/f'check_{i:02d}.json',check)
    selected=run/'selected/check_49.pt'
    atomic_torch_save(dict(model=base.state_dict(),task=P.TASK,deployment=deployment('routing'),
        source_sha256=contract['source_sha256'],runtime=api.namespace['expected_runtime'](contract),
        campaign_sha256=contract['content_hash'],validation=checks[48]),selected)
    import shutil
    shutil.copyfile(selected,run/'best_model_val.pt')
    state=api.initial_state('routing');state.update(step=1000000,validated_checks=50,best_check=49,
        best_accuracy=checks[48]['accuracy'],best_file='selected/check_49.pt',best_checkpoint_sha256=P.sha(selected),
        successful_updates=1000000,train_batches_consumed=1000000,validation_batches_consumed=125000)
    P.write(run/'training_complete.json',dict(state,campaign_sha256=contract['content_hash'],
        runtime=api.namespace['expected_runtime'](contract)))
    api.verify_completion(run,state,contract,'routing')
    result=api.audit_training(tmp_path,contract,'routing')
    assert result['best_check']==49 and len(result['validation_checks'])==50
    assert list((tmp_path/'production/runs').iterdir())==[run.parent]
    # Extra validation or any selected-check provenance change is still refused.
    P.write(run/'validation/check_51.json',checks[-1])
    with pytest.raises(ValueError):api.audit_training(tmp_path,contract,'routing')
