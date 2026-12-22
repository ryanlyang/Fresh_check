"""Approved eta-init variant and frozen diagnostic; synthetic fixtures only."""
import copy
import math
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
import torch
from part_ev_reciprocal_refinement import model as B,config as BC
from part_ev_reciprocal_refinement_v2 import model as M,config as C,protocol as P,verification as V
from part_ev_reciprocal_refinement_v2.diagnostic import all_checks
from part_ev_reciprocal_refinement_v2.policy import CORE_QUALIFICATION_POLICY,REQUEST_SCHEMA,REPORT_SCHEMA
from scripts.prepare_part_ev_reciprocal_v2_diagnostic import prepare

ROOT=Path(__file__).resolve().parents[1]

def test_exact_approved_initializer_and_unchanged_v1_control_and_rng():
    torch.set_num_threads(2);rng=torch.get_rng_state().clone()
    base=B.build_model(trim=False);v2=M.build_model(trim=False)
    a,b=base.state_dict(),v2.state_dict();changed=[n for n in a if not torch.equal(a[n],b[n])]
    assert set(changed)=={f'mod.macros.{i}.t_raw' for i in range(3)}
    assert all(torch.equal(m.t_raw.detach(),torch.tensor(math.log(1/7),dtype=m.t_raw.dtype)) for m in v2.mod.macros)
    assert all(float(.5*m.t_raw.detach().sigmoid())==pytest.approx(.0625,rel=0,abs=2*torch.finfo(torch.float32).eps*.0625) for m in v2.mod.macros)
    assert len(list(v2.parameters()))==147 and sum(p.numel() for p in v2.parameters())==1238324
    assert all(p.requires_grad for p in v2.parameters()) and len(v2.mod.blocks)==2 and len(v2.mod.cls_blocks)==2
    assert torch.equal(rng,torch.get_rng_state())
    assert all(float(m.t_raw)==0 for m in B.build_model(trim=False).mod.macros)
    control=M.build_model('control',trim=False).state_dict();native=B.build_model('control',trim=False).state_dict()
    assert all(torch.equal(value,native[name]) for name,value in control.items())
    assert BC.SCIENCE['eta_init']==.25 and C.SCIENCE['eta_init']==.0625
    assert C.recipe()==BC.recipe() and C.PARITY==BC.PARITY and C.science_hash()!=BC.science_hash()
    assert CORE_QUALIFICATION_POLICY['production_precision_and_scaler']=='unchanged'
    assert REQUEST_SCHEMA.endswith('_v2') and REPORT_SCHEMA.endswith('_v2')

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.p=torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(.5)) for _ in range(147)])

def test_exact_parameter_and_input_unscaling_and_rejection():
    m=Tiny();x=torch.ones(2,17,3,requires_grad=True)
    loss=sum(p.half().float()*2**-26 for p in m.p)+x.half().float().sum()*2**-26
    gradients,inputs,proof=V.fp16_backward(m,loss,x)
    row=dict(gradients=gradients,input_gradient=inputs,fp16_probe=proof)
    V.validate_unscale(row)
    assert all(float(g)==2**-26 for g in gradients.values()) and bool((inputs==2**-26).all())
    for bad in ('scale','master','input','missing','nonfinite'):
        wrong=copy.deepcopy(row)
        if bad=='scale':wrong['fp16_probe']['scale']=1
        elif bad=='master':wrong['gradients'][next(iter(gradients))]+=1e-4
        elif bad=='input':wrong['input_gradient'][0,0,0]+=1e-4
        elif bad=='missing':wrong['fp16_probe']['scaled'].pop(next(iter(gradients)))
        else:wrong['fp16_probe']['scaled_input_gradient'].fill_(float('inf'))
        with pytest.raises(ValueError):V.validate_unscale(wrong)

@pytest.mark.parametrize('n,seed',[(3,618),(7,1770),(128,4291)])
def test_v2_complete_gradient_cases(n,seed):
    torch.set_num_threads(2);raw,checks=V.gradient_case(n,seed,torch.device('cpu'))
    assert all_checks(checks)
    assert all(len(r['gradients'])==147 for r in raw['roles'].values())

def test_independent_full_program_and_parameter_input_gradients():
    raw,result=V.math_check()
    assert all_checks(result['checks']) and result['active_tensors']==147
    assert raw['state']['mod.macros.0.t_raw']==pytest.approx(math.log(1/7))

def test_unqualified_empty_or_false_comparison_cannot_pass():
    assert not all_checks({}) and not all_checks([])
    assert not all_checks({'a':{'passed':False},'b':{'passed':True}})
    assert all_checks({'a':{'passed':True},'b':[{'passed':True}]})

def test_conda_interpreter_alias_is_allowed_but_artifact_symlinks_stay_forbidden(tmp_path):
    binary=tmp_path/'python3.10';binary.write_bytes(b'executable identity fixture only')
    alias=tmp_path/'python'
    try:alias.symlink_to(binary.name)
    except OSError as error:pytest.skip('Local OS cannot create test symlinks: '+str(error))
    assert P.same_interpreter(alias,binary) and P.same_interpreter(binary,alias)
    assert P.interpreter_file(alias)==binary.resolve()
    with pytest.raises(ValueError,match='Symlink path forbidden'):P.plain(alias)
    with pytest.raises(ValueError,match='Source symlink forbidden'):P.inventory(tmp_path)

def test_other_missing_relative_or_directory_interpreter_is_rejected(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b';a.write_bytes(b'one');b.write_bytes(b'two')
    assert not P.same_interpreter(a,b)
    with pytest.raises(ValueError,match='Absolute recorded'):P.interpreter_file('relative/python')
    with pytest.raises(ValueError,match='Existing interpreter file'):P.interpreter_file(tmp_path)
    with pytest.raises(FileNotFoundError):P.interpreter_file(tmp_path/'missing')

def test_alias_identity_contract_without_os_symlink_privileges(tmp_path,monkeypatch):
    # Windows CI may forbid real symlink creation. Simulate only the OS path
    # interface for one alias; exercise the same identity and strict-artifact
    # functions, using an actual regular canonical target.
    binary=tmp_path/'python3.10';binary.write_bytes(b'identity fixture')
    alias=tmp_path/'python';original_resolve=Path.resolve;original_link=Path.is_symlink
    calls=[]
    def resolve(path,strict=False):
        if path==alias:calls.append(strict);return original_resolve(binary,strict=strict)
        return original_resolve(path,strict=strict)
    monkeypatch.setattr(Path,'resolve',resolve)
    monkeypatch.setattr(Path,'is_symlink',lambda path:path==alias or original_link(path))
    assert P.same_interpreter(alias,binary) and calls==[True]
    with pytest.raises(ValueError,match='Symlink path forbidden'):P.plain(alias)

def test_nonfinite_scaled_evidence_stays_a_failed_check_and_is_not_hidden():
    raw,_=V.gradient_case(3,618,torch.device('cpu'))
    raw['roles']['fp16']['fp16_probe']['scaled_input_gradient'].fill_(float('inf'))
    checks=V.gradient_checks(raw['roles'])
    assert not checks['fp16_unscale']['passed'] and not all_checks(checks)
    assert set(checks)>={'fp32_vs_fp64','fp16_vs_fp32','fp16_vs_fp64'}

def fixture_campaign(tmp_path):
    from part_ev_reciprocal_refinement_sporc.context import context
    old=context().protocol;campaign=tmp_path/'original';source=campaign/'source';source.mkdir(parents=True)
    names={p.relative_to(ROOT).as_posix() for package in old.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}|set(old.SOURCE_FILES)
    for name in sorted(names):
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    manifest=P.inventory(source);P.write(campaign/'source_manifest.json',manifest)
    launch=P.sealed(dict(schema='part_ev_reciprocal_refinement_sporc_v1',output=str(campaign.resolve()),source_sha256=P.digest(manifest),science_sha256='original',python=sys.executable))
    prepared=P.sealed(dict(schema=launch['schema'],source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],launch_sha256=launch['content_hash'],authorizes_training=False))
    P.write(campaign/'launch.json',launch);P.write(campaign/'campaign.json',prepared)
    return campaign,manifest

def test_snapshot_is_additive_complete_and_refuses_overwrite_or_tamper(tmp_path):
    campaign,manifest=fixture_campaign(tmp_path);output=tmp_path/'v2'
    prepare(campaign,output);request,_,_=P.load(output)
    assert P.inventory(campaign/'source')==manifest and set(request['overlay']).isdisjoint(manifest)
    assert request['authorizes_training'] is False and request['variant']['eta_init']==.0625
    assert request['core_qualification_policy']==CORE_QUALIFICATION_POLICY
    assert (output/'source/part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md').is_file()
    assert (output/'source/part_ev_reciprocal_refinement_v2/diagnostic.py').is_file()
    with pytest.raises(FileExistsError):prepare(campaign,output)
    with pytest.raises(ValueError):prepare(campaign,campaign/'bad_overlay')
    copied=output/'source/part_ev_reciprocal_refinement/refinement.py';copied.write_text('# changed\n')
    with pytest.raises(ValueError,match='source changed'):P.load(output)
    assert P.inventory(campaign/'source')==manifest


def test_changed_or_missing_adopted_policy_is_rejected_even_if_resealed(tmp_path):
    campaign,manifest=fixture_campaign(tmp_path);output=tmp_path/'v2';prepare(campaign,output)
    original=P.checked(output/'request.json')
    for change in ('missing','scale','bounds','old_schema'):
        request=copy.deepcopy(original);request.pop('content_hash')
        if change=='missing':request.pop('core_qualification_policy')
        elif change=='scale':request['core_qualification_policy']['loss_scale']=1.
        elif change=='bounds':request['core_qualification_policy']['scalar_force_output_outer']['atol']=.01
        else:request['schema']='reciprocal_eta00625_v2_diagnostic_request_v1'
        (output/'request.json').unlink();P.write(output/'request.json',P.sealed(request))
        with pytest.raises(ValueError,match='Fixed approved v2'):P.load(output)
    assert P.inventory(campaign/'source')==manifest

@pytest.mark.parametrize('module',['verification','precision','probe_runtime','core_probe','CORE_QUALIFICATION_POLICY.md'])
def test_missing_overlay_dependency_is_rejected_even_with_consistent_hashes(tmp_path,module):
    campaign,_=fixture_campaign(tmp_path);output=tmp_path/'v2';prepare(campaign,output)
    request=P.checked(output/'request.json');manifest=P.read(output/'source_manifest.json')
    missing='part_ev_reciprocal_refinement_v2/'+(module if module.endswith('.md') else module+'.py')
    (output/'source'/missing).unlink();manifest.pop(missing);request['overlay'].pop(missing)
    request['source_sha256']=P.digest(manifest)
    (output/'source_manifest.json').unlink();P.write(output/'source_manifest.json',manifest)
    request.pop('content_hash');(output/'request.json').unlink();P.write(output/'request.json',P.sealed(request))
    with pytest.raises(ValueError,match='Complete v2 overlay'):P.load(output)

def test_preparation_rejects_different_interpreter_before_creating_output(tmp_path):
    campaign,_=fixture_campaign(tmp_path);other=tmp_path/'different_python';other.write_bytes(b'not executed')
    launch=P.checked(campaign/'launch.json');launch['python']=str(other);launch.pop('content_hash');launch=P.sealed(launch)
    prepared=P.checked(campaign/'campaign.json');prepared.pop('content_hash');prepared['launch_sha256']=launch['content_hash']
    (campaign/'launch.json').unlink();P.write(campaign/'launch.json',launch)
    (campaign/'campaign.json').unlink();P.write(campaign/'campaign.json',P.sealed(prepared))
    output=tmp_path/'never_created'
    with pytest.raises(ValueError,match='original existing interpreter'):prepare(campaign,output)
    assert not output.exists()

def test_preflight_failure_has_owned_record_and_does_not_start_results(tmp_path):
    if torch.cuda.is_available():pytest.skip('This check exercises the local CPU/no-A100 preflight rejection')
    campaign,manifest=fixture_campaign(tmp_path);output=tmp_path/'v2';prepare(campaign,output)
    command=[sys.executable,'-B',str(output/'source/scripts/run_part_ev_reciprocal_v2_diagnostic.py'),'--output',str(output)]
    failed=subprocess.run(command,cwd=tmp_path,capture_output=True,text=True,timeout=60)
    assert failed.returncode!=0
    record=P.read(output/'preflight_error.json')
    assert record['stage']=='remote_preflight' and record['complete'] is False and record['authorizes_training'] is False
    assert 'A100' in record['error'] and not (output/'results').exists()
    identity=P.sha(output/'preflight_error.json')
    again=subprocess.run(command,cwd=tmp_path,capture_output=True,text=True,timeout=60)
    assert again.returncode!=0 and P.sha(output/'preflight_error.json')==identity
    assert P.inventory(campaign/'source')==manifest

def test_full_frozen_worker_collects_all_gates_and_never_authorizes_training(tmp_path):
    campaign,manifest=fixture_campaign(tmp_path);output=tmp_path/'v2';prepare(campaign,output)
    run=subprocess.run([sys.executable,'-B',str(output/'source/scripts/run_part_ev_reciprocal_v2_diagnostic.py'),
        '--output',str(output),'--device','cpu'],cwd=tmp_path,capture_output=True,text=True,timeout=300)
    assert run.returncode==0,run.stdout+run.stderr
    report=P.read(output/'results/report.json')
    assert report['complete'] and report['authorizes_training'] is False and report['production_enabled'] is False
    assert report['device']=='CPU_FP16_EMULATION_NOT_GPU_ADMISSION'
    checks=report['checks']
    assert set(checks)=={'initialization','independent_math','gradients','full_forward_bank','core_force_outer_bank','structural','checkpoint_recomputation','short_learning'}
    assert len(checks['gradients']['cases'])==3 and len(checks['full_forward_bank']['cases'])==16 and len(checks['core_force_outer_bank']['cases'])==80
    assert checks['independent_math']['passed'] and checks['gradients']['passed'] and checks['full_forward_bank']['passed']
    assert checks['checkpoint_recomputation']['passed'] and checks['short_learning']['passed']
    assert report['schema']==REPORT_SCHEMA and report['core_qualification_policy']==CORE_QUALIFICATION_POLICY
    core=checks['core_force_outer_bank']
    assert core['passed'] and core['case_count']==80 and len(core['cases'])==80
    assert core['replaces_original_gate'] is True and core['authorizes_training'] is False
    assert core['independent_reconstruction']['passed'] and core['independent_reconstruction']['scalar_reconstructed']
    legacy=report['investigations']['legacy_unscaled_core_force_outer_bank']
    # Adoption changes new qualification; it never erases the original failures.
    assert legacy['passed'] is False and len(legacy['cases'])==80
    assert legacy['required_for_new_v2_qualification'] is False
    assert 'prospective_core_probe' not in report['investigations']
    from part_ev_reciprocal_refinement_v2 import core_probe as CP
    reconstructed=CP.reconstruct_bank(core,output/'results',actual=False)
    assert reconstructed['passed'] and reconstructed['case_count']==80
    with pytest.raises(ValueError,match='qualification identity'):CP.reconstruct_bank(core,output/'results')
    assert report['diagnostic_passed'] is True  # CPU numerical pass is still not GPU/production admission.
    assert report['diagnostic_passed']==all(r['passed'] for r in checks.values())
    assert P.inventory(campaign/'source')==manifest
    for c in legacy['cases']:assert P.tensor_load(output/'results',c['raw'])['case']==c['case']
    again=subprocess.run([sys.executable,'-B',str(output/'source/scripts/run_part_ev_reciprocal_v2_diagnostic.py'),
        '--output',str(output),'--device','cpu'],cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert again.returncode!=0
