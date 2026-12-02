import copy
from pathlib import Path
import pytest
import torch
from part_ev_ideas_tigris.context import Context
from part_ev_ideas_tigris.config import REGISTRY
from part_ev_fullscale.checkpoint import trusted_load,atomic_torch_save

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_transactional_validation_stop_exact_replay_and_selection(method,tmp_path,monkeypatch):
    ctx=Context(method);small=ctx.config.recipe()
    small.update(total_steps=4,steps_per_epoch=2,epochs=2,validation_events_per_epoch=512)
    ctx.config.recipe=lambda:copy.deepcopy(small)
    E,R,P,S=ctx.engine,ctx.runtime,ctx.protocol,ctx.restart
    class Loader:
        def __init__(self,batch):self.batch=batch
        def __iter__(self):
            i=0
            while True:
                yield R.fixed_batch(self.batch,3+i%2);i+=1
    monkeypatch.setattr('part_ev_ideas_tigris.engine.build_loader',lambda split,*a,**k:(Loader(8 if split=='train' else 512),None))
    monkeypatch.setattr('part_ev_ideas_tigris.engine.shutdown_loader',lambda *a:None)
    monkeypatch.setattr(E,'audit_training',lambda *a:{'fixture_only':True})
    spec=dict(content_hash='fixture',source_sha256='fixture_source',runtime={'gpu':{'name':'CPU fixture'}},
        resources={'local_batch':8,'workers':0},inventory={})
    a,b=tmp_path/'uninterrupted',tmp_path/'resumed'
    E.train(a,spec,'candidate',torch.device('cpu'),0,1)
    real=E.validate;monkeypatch.setattr(E,'validate',lambda *a,**kw:None)
    with pytest.raises(SystemExit) as stopped:E.train(b,spec,'candidate',torch.device('cpu'),0,1)
    assert stopped.value.code==75
    run=P.run_directory(b,'candidate')
    assert trusted_load(run/'last.pt')['state']['validated_checks']==0
    assert not (run/'training_complete.json').exists()
    monkeypatch.setattr(E,'validate',real)
    E.train(b,spec,'candidate',torch.device('cpu'),0,1)
    expected=trusted_load(P.run_directory(a,'candidate')/'last.pt');actual=trusted_load(run/'last.pt')
    for key in ('model','optimizer','scaler','rank_states'):S.compare(actual[key],expected[key],exact=True)
    for key in ('step','validated_checks','best_accuracy','successful_updates','train_batches_consumed','validation_batches_consumed'):
        assert actual['state'][key]==expected['state'][key]
    assert len(list((run/'validation').glob('check_*.json')))==2
    assert P.read(run/'training_complete.json')['step']==4
    E.verify_completion(run,actual['state'],spec,'candidate')
    E.train(b,spec,'candidate',torch.device('cpu'),0,1)  # completed no-op, audited
    status=ctx.status.display(b)
    assert status['arms']['candidate']['training_complete_marker'] and status['arms']['candidate']['progress'] is None


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_latest_checkpoint_authenticates_identity_rng_cursor_and_selected_hash(method,tmp_path):
    ctx=Context(method);E,R,P=ctx.engine,ctx.runtime,ctx.protocol
    base,_,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    spec=dict(content_hash='campaign',runtime={})
    state=E.initial_state('candidate');path=tmp_path/'last.pt'
    E.save(path,base,opt,scaler,state,spec,0,1)
    restored,_=E.restore(path,base,opt,scaler,spec,'candidate',0,1)
    assert restored['train_batches_consumed']==0
    with pytest.raises(ValueError):E.restore(path,base,opt,scaler,dict(content_hash='changed',runtime={}), 'candidate',0,1)
    saved=trusted_load(path);saved['state']['train_batches_consumed']=1;atomic_torch_save(saved,path)
    with pytest.raises(ValueError,match='cursor'):E.restore(path,base,opt,scaler,spec,'candidate',0,1)
    saved['state']['train_batches_consumed']=0;saved['rank_states'][0]['torch']=torch.tensor([1.])
    atomic_torch_save(saved,path)
    with pytest.raises(ValueError,match='RNG'):E.restore(path,base,opt,scaler,spec,'candidate',0,1)


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_finite_file_prediction_probe_uses_all_100k_rows(method,tmp_path,monkeypatch):
    ctx=Context(method);B,R=ctx.benchmark,ctx.runtime
    class Model(torch.nn.Module):
        def forward(self,*xs):return torch.zeros(len(xs[0]),10)
    record=dict(name='fixture.root',num_entries=100000)
    spec={'inventory':{'splits':{'val':{'files':[record]}}}}
    def loader(*a,**k):
        for start in range(0,100000,512):yield R.fixed_batch(min(512,100000-start),1)
    monkeypatch.setattr('part_ev_screen.data.finite_validation_loader',loader)
    row=B.prediction_probe(Model(),spec,tmp_path,'candidate',torch.device('cpu'))
    assert row['verified'] and row['events']==100000 and row['processing_seconds']>=row['first_fetch_seconds']>0
    assert (tmp_path/'probes/candidate/io_predictions.npz').is_file()
    monkeypatch.setattr('part_ev_screen.data.finite_validation_loader',lambda *a,**k:[R.fixed_batch(8,1)])
    with pytest.raises(ValueError,match='100k'):B.prediction_probe(Model(),spec,tmp_path,'candidate',torch.device('cpu'))


def test_report_contains_only_candidate_and_no_matched_control_claim(tmp_path,monkeypatch):
    ctx=Context('routing');P,E=ctx.protocol,ctx.engine
    spec=dict(content_hash='science',launch_sha256='launch',benchmark_sha256='bench',resources=ctx.config.PLATFORMS['tigris'])
    result=dict(metrics=dict(accuracy=.86,macro_auc_ovo=.987,qcd_rejection={'Hbb':{'0.5':dict(rejection=None)}}),
                best_check=50,validation_checks=[dict(check=50,step=1000000,accuracy=.86)])
    monkeypatch.setattr(E,'audit_training',lambda *a:result)
    monkeypatch.setattr('part_ev_message_study.controls.validate_evaluation',lambda *a,**kw:(result,None))
    monkeypatch.setattr(ctx.status,'allocated_cost',lambda *a:dict(gpu_hours=None))
    row=E.report(tmp_path,spec)
    assert row['new_control_trained'] is False and row['production_arms']==['candidate']
    assert 'not a matched SPORC comparison' in row['note']
    assert (tmp_path/'production/reports/report.md').is_file()
