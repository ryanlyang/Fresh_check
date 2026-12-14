"""CPU full-model probes and fake submission fixtures; not GPU proof."""
from contextlib import contextmanager
from contextvars import Context as EmptyContext
import importlib
import hashlib
from pathlib import Path
import shutil
import pytest
import torch
from scripts import diagnose_part_ev_sporc_observers as D
from scripts import submit_part_ev_sporc_observer_diagnostic as L

torch.set_num_threads(2)


@pytest.fixture(params=['scalar_vector','particle_field'])
def frozen_observers(request,tmp_path,monkeypatch):
    family=request.param;ctx=importlib.import_module('part_ev_'+family+'_sporc.context').Context()
    runtime=importlib.import_module('part_ev_'+family+'_sporc.runtime');P=ctx.precision;O=ctx.observations
    suffix=hashlib.sha256(str(tmp_path).encode()).hexdigest()[:8]
    package=tmp_path/('isolated_'+family+'_'+suffix);package.mkdir();(package/'__init__.py').write_text('')
    shutil.copyfile(P.__file__,package/'precision.py');shutil.copyfile(O.__file__,package/'observations.py')
    monkeypatch.syspath_prepend(str(tmp_path))
    updated=importlib.import_module(package.name+'.precision');updated_O=importlib.import_module(package.name+'.observations')
    assert updated_O.PRECISION is not O.PRECISION
    @contextmanager
    def legacy_recomputation():
        token=O.PHASE.set('recompute')
        try:yield
        finally:O.PHASE.reset(token)
    monkeypatch.setattr(ctx.source('model'),'recomputation',legacy_recomputation)
    monkeypatch.setattr(P,'observed_phase',lambda:O.PHASE.get())
    backward=torch.autograd.backward
    monkeypatch.setattr(torch.autograd,'backward',lambda *a,**kw:EmptyContext().run(backward,*a,**kw))
    return ctx,runtime,updated,updated_O,legacy_recomputation


@pytest.mark.parametrize('arm',['control','candidate'])
def test_isolated_updated_bundle_corrects_both_arms_on_same_fresh_model_and_inputs(frozen_observers,arm):
    ctx,runtime,P,O,original=frozen_observers
    before=runtime.audit_precision
    row=D.run_case(ctx,runtime,P,O,arm,torch.device('cpu'),0,1)
    assert row['original_validation_error']=='ValueError: No actual backward GEMMs observed'
    assert row['updated_precision_audit_passed'] and row['updated_precision_audit_error'] is None
    assert row['same_fresh_initialization'] and row['same_inputs'] and not row['authorizes_training']
    assert row['updated']['optimizer_updates']==1 and row['updated']['trace']['kernels']['backward']
    assert runtime.audit_precision is before and ctx.source('model').recomputation is original


@pytest.mark.parametrize('arm',['control','candidate'])
def test_missing_updated_backward_evidence_still_fails_without_optimizer_update(frozen_observers,monkeypatch,arm):
    ctx,runtime,P,O,_=frozen_observers
    monkeypatch.setattr(P,'observed_phase',lambda:ctx.observations.PHASE.get())
    row=D.run_case(ctx,runtime,P,O,arm,torch.device('cpu'),0,1)
    assert not row['updated_precision_audit_passed'] and 'No actual backward' in row['updated_precision_audit_error']
    assert row['updated']['optimizer_updates']==0 and not row['authorizes_training']


def campaign(tmp_path,family):
    root=tmp_path/'repo';old=root/('checkpoints/part_ev_'+family+'_sporc')/'old';source=old/'source'
    source.mkdir(parents=True);(source/'fixture.py').write_text('# source identity fixture only\n')
    P=importlib.import_module('part_ev_'+family+'_sporc.protocol')
    P.write(old/'source_manifest.json',P.inventory(source))
    launch=P.hashed(dict(python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python',
        account='reu-aisocial',source_sha256=P.verify_snapshot(old)))
    P.write(old/'launch.json',launch);return root,old,P


@pytest.mark.parametrize('family',['scalar_vector','particle_field'])
def test_read_only_preview_never_calls_slurm_and_has_no_production_authority(tmp_path,monkeypatch,family):
    root,old,P=campaign(tmp_path,family);output=root/'diagnostics/observer'
    S=importlib.import_module('part_ev_'+family+'_sporc.submission')
    monkeypatch.setattr(L,'ROOT',root);monkeypatch.setattr(S,'command',lambda *a,**kw:pytest.fail('Preview must not call Slurm'))
    assert L.main(['--family',family,'--campaign',str(old),'--output',str(output)])==0
    assert not output.exists()
    argv=L.request(output,P.checked(old/'launch.json'),family)
    assert '--gres=gpu:a100:2' in argv and '--time=15' in argv and '--mem=128G' in argv
    assert not any('dependency' in a or 'evaluate' in a for a in argv)


@pytest.mark.parametrize('family',['scalar_vector','particle_field'])
def test_frozen_payload_and_unknown_submission_are_preserved_without_retry(tmp_path,monkeypatch,family):
    live=L.ROOT;root,old,P=campaign(tmp_path,family);output=root/'diagnostics/observer'
    precision_package='part_ev_particle_field_sporc' if family=='particle_field' else 'part_ev_scalar_vector'
    names=['scripts/diagnose_part_ev_sporc_observers.py',precision_package+'/precision.py','part_ev_'+family+'/observations.py']
    for name in names:
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(live/name,target)
    S=importlib.import_module('part_ev_'+family+'_sporc.submission')
    monkeypatch.setattr(L,'ROOT',root);monkeypatch.setattr(L.platform,'system',lambda:'Linux')
    monkeypatch.setattr(L.platform,'machine',lambda:'x86_64');monkeypatch.setattr(S,'preflight',lambda *a,**kw:None)
    calls=[]
    def submit(*a,**kw):calls.append(a);return 'unknown'
    monkeypatch.setattr(S,'command',submit)
    args=['--family',family,'--campaign',str(old),'--output',str(output),'--submit']
    with pytest.raises(ValueError,match='Unknown sbatch'):L.main(args)
    with pytest.raises(FileExistsError):L.main(args)
    assert len(calls)==1 and P.read(output/'submission_intent.json')['status']=='unknown'
    identity=P.read(output/'request.json')
    assert identity['attempts_per_rank']==4 and identity['arms']==['control','candidate'] and not identity['authorizes_training']
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        expected,name=line.split('  ');assert P.sha(output/name)==expected
    assert b'\r\n' not in (output/'worker.sh').read_bytes()
    assert not (old/'production.json').exists() and P.verify_snapshot(old)==P.checked(old/'launch.json')['source_sha256']
