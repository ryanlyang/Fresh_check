import copy
import numpy as np
import pytest
import torch
from part_ev_depth_routing import control as C,protocol as P
from part_ev_depth_routing.config import SCOPED_NATIVE,PLATFORMS,recipe
from part_ev_depth_routing.model import build_model,deployment
from part_ev_fullscale.checkpoint import atomic_torch_save

def test_scoped_identity_ignores_unrelated_new_methods_not_native_code(tmp_path):
    source=tmp_path/'source'
    for name in SCOPED_NATIVE:
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('native source')
    spec=dict(environment={'version':'fixture'},data_config_sha256='yaml',data_contents_sha256='data',inventory={})
    expected=C.identity(source,spec,'initial')
    (source/'new_method.py').write_text('a new unrelated classifier')
    assert C.identity(source,spec,'initial')==expected
    (source/SCOPED_NATIVE[0]).write_text('changed native implementation')
    assert C.identity(source,spec,'initial')!=expected

def test_reuse_requires_identity_complete_audit_strict_native_weights_and_terminal_history(tmp_path,monkeypatch):
    output=tmp_path/'donor';root=output/'production';run=root/'runs/LW_STATE_EV_CONTROL/seed_101'
    run.mkdir(parents=True);source=output/'source'
    for name in SCOPED_NATIVE:
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('native source')
    contents={'fixture':'data'}
    donor_spec=dict(environment={'version':'fixture'},data_config_sha256='yaml',data_contents_sha256=P.digest(contents),inventory={})
    P.write(output/'data_contents.json',contents)
    native=C.identity(source,donor_spec,'initial');P.write(output/'native_control_identity.json',native)
    manifest=P.inventory(source);source_sha=P.digest(manifest)
    P.write(output/'source_manifest.json',manifest)
    P.write(output/'launch.json',P.hashed({'source_sha256':source_sha}))
    prepared=P.hashed(dict(donor_spec,source_sha256=source_sha));P.write(output/'campaign.json',prepared)
    P.write(output/'raw/control.json',P.hashed(dict(arm='control',parameters=2327462,finite_state=True)))
    P.write(output/'benchmark.json',P.hashed(dict(campaign_sha256=prepared['content_hash'],runtime={},
        raw_sha256={'control':P.sha(output/'raw/control.json')})))
    spec=P.hashed(dict(donor_spec,platform='sporc',resources=PLATFORMS['sporc'],tasks=[P.task('control')],runtime={},
        parameters={'control':2327462},
        source_sha256=source_sha,campaign_sha256=prepared['content_hash'],recipes={'ranger_full_v1':recipe()},
        benchmark_sha256=P.sha(output/'benchmark.json')))
    P.write(output/'production.json',spec)
    P.write(root/'campaign.json',spec)
    base=build_model('control',trim=False)
    atomic_torch_save({'model':base.state_dict(),'deployment':deployment('control')},run/'best_model_val.pt')
    P.write(output/'production_submissions.json',[dict(status='recorded',phase='train_control',job='101'),
        dict(status='recorded',phase='evaluate_control',job='102'),dict(status='recorded',phase='report',job='103')])
    trained=dict(training=dict(successful_updates=999998,amp_skipped_steps=2,train_batches_consumed=1000000,
        validation_batches_consumed=125000),validation_checks=[dict(task=P.task('control'),campaign_sha256=spec['content_hash'])]*50,
        artifact_sha256={'runs/LW_STATE_EV_CONTROL/seed_101/best_model_val.pt':P.sha(run/'best_model_val.pt')})
    calls=[]
    def validate_training(*a,**k):calls.append('training');return copy.deepcopy(trained)
    def validate_evaluation(*a,**k):calls.append('evaluation');return dict(a[3],metrics={}),np.arange(10)
    monkeypatch.setattr('part_ev_state_fullscale.reporting.validate_training',validate_training)
    monkeypatch.setattr('part_ev_message_study.controls.validate_evaluation',validate_evaluation)
    monkeypatch.setattr('part_ev_depth_routing.submission.job_states',lambda jobs:{j:'COMPLETED' for j in jobs})
    before=P.inventory(output)
    audit,labels=C.audit(run,native,recompute=True)
    assert calls==['training','evaluation'] and P.inventory(output)==before
    assert len(labels)==10 and audit['accounting']=={'101':'COMPLETED','102':'COMPLETED'}
    C.verify(audit)
    P.write(output/'launch.json',{'changed':True})
    with pytest.raises(ValueError,match='artifact changed'):C.verify(audit)
    P.write(output/'launch.json',P.hashed({'source_sha256':source_sha}))
    wrong=dict(native);wrong['initial_state_sha256']='not initial'
    with pytest.raises(ValueError,match='compatibility'):C.audit(run,wrong)
    monkeypatch.setattr('part_ev_depth_routing.submission.job_states',lambda jobs:{j:'RUNNING' for j in jobs})
    with pytest.raises(ValueError,match='accounting'):C.audit(run,native)

def test_legacy_completed_control_without_scoped_identity_not_silently_reused(tmp_path):
    run=tmp_path/'old/production/runs/LW_STATE_EV_CONTROL/seed_101';run.mkdir(parents=True)
    P.write(run/'training_complete.json',{'complete':True})
    with pytest.raises(FileNotFoundError):C.audit(run,{})

def test_gh200_native_bn_control_is_not_a_two_a100_control(tmp_path):
    run=tmp_path/'old/production/runs/LW_STATE_EV_CONTROL/seed_101';run.mkdir(parents=True)
    output=run.parents[2].parent
    expected=P.hashed(dict(fixture='platform_gate'))
    P.write(output/'native_control_identity.json',expected)
    P.write(output/'production.json',P.hashed(dict(platform='tigris',resources={})))
    with pytest.raises(ValueError,match='two same-node A100'):C.audit(run,expected)

def test_control_factory_cannot_be_replaced_by_candidate_code(monkeypatch):
    from part_ev_depth_routing import runtime as R
    monkeypatch.setattr(R,'build_model',lambda *a,**k:(_ for _ in ()).throw(AssertionError('candidate factory')))
    base,_,_,_=R.fresh('control',torch.device('cpu'),1,trim=False)
    assert sum(p.numel() for p in base.parameters())==2327462
    assert not hasattr(base.mod,'depth_routing')
