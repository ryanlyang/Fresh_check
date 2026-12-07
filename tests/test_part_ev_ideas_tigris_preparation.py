import copy
from pathlib import Path
import sys
import pytest
import torch
from part_ev_ideas_tigris.context import Context
from part_ev_ideas_tigris import protocol as module


@pytest.mark.parametrize('method',['routing','modes'])
def test_cpu_prepare_discovers_correct_shared_state_and_excludes_only_replaced_head(method,tmp_path,monkeypatch):
    ctx=Context(method);P,cfg=ctx.protocol,ctx.config
    repo=tmp_path/'repo';output=repo/'checkpoints/part_ev_ideas_tigris/campaign'
    source=output/'source';path=source/'part_ev_ideas_tigris/protocol.py'
    path.parent.mkdir(parents=True);path.write_text('# frozen fixture')
    manifest=P.inventory(source);P.write(output/'source_manifest.json',manifest)
    env={'torch_cuda':'fixture'}
    proposal=dict(schema=cfg.SCHEMA,method=method,science_sha256=cfg.science_hash(),platform='tigris',
        output=str(output),repo=str(repo),python=sys.executable,data=str(tmp_path/'data'),
        resources=cfg.PLATFORMS['tigris'],tasks=cfg.TASKS,policy=cfg.POLICY,environment=env,
        production_arms=['candidate'],auto_production=True,storage_policy=cfg.STORAGE_POLICY,
        max_train_hours=480,max_evaluate_hours=24,source_sha256=P.digest(manifest))
    P.write(output/'launch.json',P.hashed(proposal))
    monkeypatch.setattr(module,'__file__',str(path))
    monkeypatch.setattr(module.platform,'system',lambda:'Linux')
    monkeypatch.setattr(module.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(module,'runtime_environment',lambda:copy.deepcopy(env))
    data=dict(splits={'train':{'files':[]},'val':{'files':[]}})
    monkeypatch.setattr('part_ev_fullscale.data.inspect_dataset',lambda *a,**kw:copy.deepcopy(data))
    monkeypatch.setattr('part_ev_message_study.controls.verify_data_contents',lambda *a:{'fixture':'contents'})
    monkeypatch.setattr(module,'verify_data',lambda row:None)
    row=P.prepare(output)
    assert P.load(output,worker=True)==row
    layout=row['identity_inventory']
    assert layout['batchnorm_running_stats']
    assert all((not n.startswith('mod.fc.')) for n in layout['tensors'])==(method=='modes')
    for arm in ('control','candidate'):
        model=ctx.model.build_model(arm)
        from part_ev_gpu_scaling.benchmark import parameter_digest
        torch.manual_seed(101);model=ctx.model.build_model(arm)
        assert parameter_digest(model)==row['initial_parameter_sha256'][arm]
    assert row['parameters']['candidate']==cfg.COUNTS['candidate']
    assert row['production_arms']==['candidate'] and row['authorizes_training'] is False
    if method=='modes':
        assert row['active_probe_policy']==cfg.SCIENCE['active_probe']
        changed=copy.deepcopy(row);changed.pop('content_hash');changed['active_probe_policy']['version']='old'
        P.write(output/'campaign.json',P.hashed(changed))
        with pytest.raises(ValueError,match='Prepared Tigris contract'):P.load(output,worker=True)
    else:assert 'active_probe_policy' not in row
    with pytest.raises(FileExistsError):P.prepare(output)


def test_head_health_checked_before_checkpoint_and_optimizer_update(tmp_path):
    ctx=Context('modes');R,E=ctx.runtime,ctx.engine
    base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    with torch.no_grad():base.mod.fc.prototypes[0,0].zero_()
    xs,y=R.tensors(R.fixed_batch(8,7),torch.device('cpu'))
    with pytest.raises(FloatingPointError,match='prototype'):R.step(base,model,opt,scaler,xs,y,0,1,amp=False)
    with pytest.raises(ValueError,match='prototype'):E.save(tmp_path/'last.pt',base,opt,scaler,E.initial_state('candidate'),{},0,1)
    assert not (tmp_path/'last.pt').exists()


def test_multimode_validation_keeps_bounded_true_class_diagnostics():
    ctx=Context('modes');R=ctx.runtime;device=torch.device('cpu')
    previous=torch.get_num_threads();torch.set_num_threads(2)
    try:
        base,_,_,_=R.fresh('candidate',device,1,trim=False)
        metric=ctx.engine.validate(base,iter([R.fixed_batch(512,1)]),device,0,1,512,audit=True)
        diag=metric['mode_diagnostics']
        assert diag['events']==512 and sum(diag['true_class_counts'])==512
        assert len(diag['mean_responsibility'])==10 and len(diag['mean_responsibility'][0])==4
        assert metric['precision']['passed'] is True
    finally:torch.set_num_threads(previous)

