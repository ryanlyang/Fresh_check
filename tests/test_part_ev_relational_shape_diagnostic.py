"""Actual CPU metadata/one-step probe and fake scheduler; no GPU admission."""
from contextlib import contextmanager
from contextvars import Context as EmptyContext
from copy import deepcopy
import importlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import pytest
import torch
from part_ev_relational_template_sporc import shape_audit as A,precision as P,runtime as RM
from part_ev_relational_template_sporc.context import Context
from scripts import diagnose_part_ev_relational_shape as D
from scripts import submit_part_ev_relational_shape_diagnostic as L

torch.set_num_threads(2)


def witness(x,operator):
    return dict(shape=list(x.shape),elements=x.numel(),dtype=str(x.dtype),operator=str(operator))


@pytest.mark.parametrize('dtype',[torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64,torch.bool,torch.float16,torch.float32,torch.float64])
@pytest.mark.parametrize('shape',[(),(17,)])
def test_real_scalar_and_work_buffer_metadata_are_well_formed(dtype,shape):
    x=torch.empty(shape,dtype=dtype)
    assert A.valid_tensor(witness(x,torch.ops.aten.empty.memory_format))


def test_non_aten_operators_must_be_registered_overloads():
    op=torch.ops.prims.convert_element_type.default
    x=op(torch.ones(3),torch.float64)
    assert A.valid_tensor(witness(x,op))
    # Registry checks are not a performed collective or a fake NCCL proof.
    assert A.registered_operator('_c10d_functional.all_reduce.default')
    assert not A.registered_operator('not_a_namespace.not_an_operator.default')
    assert not A.registered_operator('aten.zeros.not_an_overload')


@pytest.mark.parametrize('fault',['bool_dimension','negative_dimension','count','dtype','operator','not_a_mapping'])
def test_malformed_allocation_metadata_still_fails(fault):
    w=witness(torch.ones(3),torch.ops.aten.ones.default)
    if fault=='bool_dimension':w['shape']=[True]
    if fault=='negative_dimension':w['shape']=[-3]
    if fault=='count':w['elements']=2
    if fault=='dtype':w['dtype']='torch.not_a_dtype'
    if fault=='operator':w['operator']='aten.not_an_operator.default'
    if fault=='not_a_mapping':w=[]
    assert not A.valid_tensor(w)


@pytest.fixture(scope='module')
def local_probe():return D.run_case(Context(),RM,P,torch.device('cpu'),0,1)


def test_completed_local_probe_is_not_admission_and_opens_no_data(local_probe):
    row=local_probe
    assert row['original_error'] is None and row['updated_precision_audit_passed']
    assert row['optimizer_updates']==1 and row['world_size']==1
    assert row['schema']=='relational_shape_diagnostic_v2' and row['attempts']==2
    assert row['updated_optimizer_updates']==1 and row['same_fresh_initialization'] and row['same_inputs']
    assert row['updated_trace']['kernels']['backward'] and row['updated_trace']['sensitive']['recompute']
    assert row['diagnostic_only'] and not row['authorizes_training']
    assert not row['root_data_opened'] and not row['checkpoint_payloads_opened'] and not row['tensor_payloads_saved']
    json.dumps(row,allow_nan=False)


def test_probe_captures_rejected_metadata_before_optimizer_without_weakening_original_gate(monkeypatch):
    ctx=Context();_=ctx.runtime;original=RM.audit_precision
    def legacy_valid(w):
        return (bool(w.get('shape')) and w.get('dtype') in ('torch.float16','torch.float32','torch.float64','torch.int64','torch.int32','torch.bool')
            and w.get('operator','').startswith('aten.'))
    old_shape=SimpleNamespace(valid_tensor=legacy_valid)
    ctx.__dict__['precision']=SimpleNamespace(shape_audit=old_shape)
    @contextmanager
    def legacy_audit(*args,**kwargs):
        with original(*args,**kwargs) as row:
            yield row
            # Explicit local scratch fixture, not an alleged remote witness.
            # Dispatch records the real uint8 allocation without changing gradients.
            torch.empty(200000,dtype=torch.uint8)
        if D.inspect_trace(row,old_shape):raise ValueError('Malformed relational allocation witness')
    monkeypatch.setattr(RM,'audit_precision',legacy_audit)
    row=D.run_case(ctx,RM,P,torch.device('cpu'),0,1)
    assert row['optimizer_updates']==0 and 'Malformed relational' in row['original_error']
    assert row['original_invalid_records'] and row['original_invalid_records'][0]['witness']['dtype']=='torch.uint8'
    assert row['updated_precision_audit_passed'] and not row['authorizes_training']
    assert row['updated_optimizer_updates']==1 and row['same_fresh_initialization'] and row['same_inputs']
    assert RM.audit_precision is legacy_audit


@pytest.mark.parametrize('fault',['neural_bf16','solver_bf16'])
def test_work_buffer_metadata_does_not_waive_model_precision(local_probe,fault):
    row=deepcopy(local_probe['trace'])
    if fault=='neural_bf16':
        name=next(iter(row['observed_activations']['forward']))
        row['observed_activations']['forward'][name]='torch.bfloat16'
    else:row['sensitive']['forward']['solver']=['torch.bfloat16']
    with pytest.raises(ValueError):P.validate(row,'torch.float32',candidate=True,backward=True)


def test_isolated_updated_bundle_runs_fresh_and_propagates_original_snapshot_recorders(tmp_path,monkeypatch):
    package=tmp_path/'isolated_relational_observers';package.mkdir();(package/'__init__.py').write_text('')
    live=Path(__file__).resolve().parents[1]
    for name in ('precision.py','shape_audit.py'):
        shutil.copyfile(live/'part_ev_relational_template_sporc'/name,package/name)
    shutil.copyfile(live/'part_ev_relational_template/observations.py',package/'observations.py')
    monkeypatch.syspath_prepend(str(tmp_path))
    candidate=importlib.import_module('isolated_relational_observers.precision')
    candidate_observations=importlib.import_module('isolated_relational_observers.observations')
    ctx=Context();old=ctx.source('observations')
    assert candidate_observations.PRECISION is not old.PRECISION
    @contextmanager
    def legacy_recomputation():
        token=old.PHASE.set('recompute')
        try:yield
        finally:old.PHASE.reset(token)
    for name in ('head','matching'):monkeypatch.setattr(ctx.source(name),'recomputation',legacy_recomputation)
    backward=torch.autograd.backward
    monkeypatch.setattr(torch.autograd,'backward',lambda *a,**kw:EmptyContext().run(backward,*a,**kw))
    row=D.run_case(ctx,RM,candidate,torch.device('cpu'),0,1,updated_observations=candidate_observations)
    assert row['optimizer_updates']==0 and 'sensitive recomputation' in row['original_error']
    assert row['updated_validation_of_original_trace_error'] is not None
    assert row['updated_optimizer_updates']==1 and row['updated_precision_audit_passed']
    assert row['same_fresh_initialization'] and row['same_inputs'] and not row['authorizes_training']
    assert old.PRECISION.get() is None and old.PHASE.get()=='forward'
    for name in ('head','matching'):assert ctx.source(name).recomputation is legacy_recomputation


def campaign(tmp_path):
    root=tmp_path/'repo';old=root/'checkpoints/part_ev_relational_template_sporc/old'
    source=old/'source';source.mkdir(parents=True);(source/'fixture.py').write_text('# source identity fixture only\n')
    L.P.write(old/'source_manifest.json',L.P.inventory(source))
    launch=L.P.hashed(dict(python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python',account='reu-aisocial',source_sha256=L.P.verify_snapshot(old)))
    L.P.write(old/'launch.json',launch)
    return root,old,launch


def test_launcher_plan_is_read_only_and_requests_only_a_short_two_a100_probe(tmp_path,monkeypatch):
    root,old,launch=campaign(tmp_path);output=root/'diagnostics/shape_probe'
    monkeypatch.setattr(L,'ROOT',root)
    monkeypatch.setattr(L.S,'command',lambda *a,**kw:pytest.fail('Plan must not call Slurm'))
    assert L.main(['--campaign',str(old),'--output',str(output)])==0
    assert not output.exists()
    request=L.request(output,launch)
    assert '--gres=gpu:a100:2' in request and '--time=15' in request and '--mem=128G' in request
    assert not any('dependency' in a or 'train' in a or 'evaluate' in a for a in request)


def test_unknown_submission_is_durable_and_never_blindly_retried(tmp_path,monkeypatch):
    live=L.ROOT;root,old,_=campaign(tmp_path);output=root/'diagnostics/shape_probe'
    for name in ('scripts/diagnose_part_ev_relational_shape.py','part_ev_relational_template_sporc/precision.py','part_ev_relational_template_sporc/shape_audit.py','part_ev_relational_template/observations.py'):
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(live/name,target)
    monkeypatch.setattr(L,'ROOT',root);monkeypatch.setattr(L.platform,'system',lambda:'Linux');monkeypatch.setattr(L.platform,'machine',lambda:'x86_64')
    monkeypatch.setattr(L.S,'preflight',lambda *a,**kw:None)
    calls=[]
    def submit(*a,**kw):calls.append(a);return 'unknown'
    monkeypatch.setattr(L.S,'command',submit)
    args=['--campaign',str(old),'--output',str(output),'--submit']
    with pytest.raises(ValueError,match='Unknown sbatch'):L.main(args)
    assert L.P.read(output/'submission_intent.json')['status']=='unknown'
    with pytest.raises(FileExistsError):L.main(args)
    assert len(calls)==1
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        digest,name=line.split('  ');assert L.P.sha(output/name)==digest
    assert L.P.read(output/'request.json')['attempts']==2
    assert (output/'updated_audit/observations.py').is_file()
    assert not (old/'production.json').exists() and L.P.verify_snapshot(old)==L.P.read(old/'launch.json')['source_sha256']


def test_freeze_works_with_submit_host_write_text_signature_and_preserves_lf(tmp_path,monkeypatch):
    root,old,launch=campaign(tmp_path);output=root/'diagnostics/shape_probe'
    original=Path.write_text
    # Same missing-newline signature as the older submit-host Python. Real
    # file writes still execute; this does not simulate GPU/Slurm success.
    def old_write_text(self,data,encoding=None,errors=None):
        return original(self,data,encoding=encoding,errors=errors)
    monkeypatch.setattr(Path,'write_text',old_write_text)
    identity=L.freeze(old,output,launch)
    assert identity['authorizes_training'] is False
    for name in ('worker.sh','diagnostic.sha256'):
        data=(output/name).read_bytes()
        assert data.endswith(b'\n') and b'\r\n' not in data
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        digest,name=line.split('  ');assert L.P.sha(output/name)==digest


def test_partial_freeze_is_preserved_and_fresh_output_recovers_without_submission(tmp_path,monkeypatch):
    root,old,launch=campaign(tmp_path);partial=root/'diagnostics/shape_v1';partial.mkdir(parents=True)
    (partial/'worker.py').write_bytes(b'previous partial snapshot\n')
    monkeypatch.setattr(L.S,'command',lambda *a,**kw:pytest.fail('Freeze must not submit jobs'))
    with pytest.raises(FileExistsError):L.freeze(old,partial,launch)
    fresh=root/'diagnostics/shape_v2';L.freeze(old,fresh,launch)
    assert (partial/'worker.py').read_bytes()==b'previous partial snapshot\n'
    assert not (partial/'submission_intent.json').exists()
    assert (fresh/'diagnostic.sha256').is_file() and not (fresh/'submission_intent.json').exists()
    assert L.P.verify_snapshot(old)==launch['source_sha256']
