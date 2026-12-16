"""CPU synthetic packet/replay tests; no actual-GH200 evidence or admission."""
from copy import deepcopy
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
import torch
from scripts import diagnose_part_ev_particle_field_stem_replay as R
from tests.test_part_ev_particle_field_stem_packets import forward
from part_ev_particle_field_stem import forward_policy as Q,amp_policy as A

torch.set_num_threads(2)


@pytest.fixture(scope='module')
def bundle(forward):
    root,spec,identity,linears,row=forward
    return dict(campaign=root,source=Path(__file__).resolve().parents[1],spec=spec,summary=row,
        benchmark={'job_id':'123','runtime':{'gpu':{'label':'CPU not GPU'}}},evidence_sha256='a'*64,
        evidence_files_sha256={'fixture':'CPU_arrays_not_admitting'},source_manifest_sha256=None)


def test_saved_cpu_packets_are_reconstructed_without_seed_regeneration(bundle,monkeypatch):
    from part_ev_particle_field_stem import fixtures
    def forbidden(*a,**kw):pytest.fail('Saved replay must not regenerate inputs')
    monkeypatch.setattr(fixtures,'core',forbidden)
    inputs,saved=R.raw_inputs(bundle,Q,platform='cpu_test')
    assert tuple(inputs)==R.P.CASES and len(saved)==16
    for case in bundle['summary']['cases']:
        key=(case['fixture']['n'],case['fixture']['seed'])
        assert A.input_digest({k:v.numpy() for k,v in zip(('ordinary','momentum','valid'),inputs[key])})==case['fixture']['input_sha256']
        assert inputs[key][0].dtype==torch.float32 and saved[key]['amp'].dtype==torch.float16


def test_changed_green_saved_case_is_rejected_from_actual_raw_cpu_packets(bundle):
    bad=deepcopy(bundle);bad['summary']['cases'][0]['passed']=not bad['summary']['cases'][0]['passed']
    with pytest.raises(ValueError,match='summary disagrees'):R.raw_inputs(bad,Q,platform='cpu_test')


@pytest.fixture(scope='module')
def replay(bundle):
    # Only campaign transport is isolated. The original and persistent models,
    # all raw CPU packets, all four profiles and independent references execute.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(R.P,'evidence',lambda *a:bundle)
        load=R.raw_inputs
        patch.setattr(R,'raw_inputs',lambda b,p:load(b,p,platform='cpu_test'))
        result=R.run(bundle['campaign'],device='cpu')
    return result


def test_complete_cpu_replay_checks_persistent_profile_and_retains_every_outcome(replay):
    assert replay['diagnostic_complete'],[c['errors'] for c in replay['cases']]
    assert replay['full_predeclared_population_checked'] and len(replay['cases'])==16
    assert replay['approved_stem_equivalence_all']
    assert replay['execution']=='cpu_fp16_emulation_not_GPU_evidence'
    assert not replay['authorizes_training'] and replay['profile_selection']=='none'
    assert replay['optimizer_updates']==replay['backward_calls']==0
    assert replay['input_origin']=='authenticated_saved_qualification_arrays'
    assert replay['qualification_role'].startswith('development')
    for row in replay['cases']:
        assert set(row['profiles'])==set(R.P.DECLARATION['profiles'])
        assert row['approved_stem_persistent_matches_saved_native']
        assert row['profiles']['stem_fp32']['is_current_approved_profile']
        assert not row['profiles']['stem_fp32']['counterfactual_precision_exception']
        assert row['profiles']['current_amp']['counterfactual_precision_exception']
        assert row['profiles']['stem_classifier_fp32']['output_dtype']=='torch.float32'
        assert row['profiles']['stem_classifier_fp32']['beyond_current_approved_precision']
        assert row['profiles']['stem_fp32']['precision']['linear_gemms']
        assert row['parameters_and_buffers_unchanged'] and row['parameter_gradients_unpopulated']
    failures=R.I.brief(replay)['profiles']['stem_fp32']['fp32_forward_failures']
    assert any(c['n']==3 and c['seed']==8713 for c in failures)


@pytest.mark.parametrize('fault',['shape','dtype','nonfinite','order'])
def test_replay_api_rejects_changed_input_layout_or_population(bundle,fault):
    inputs,_=R.raw_inputs(bundle,Q,platform='cpu_test');first=R.P.CASES[0]
    if fault=='order':inputs=dict(reversed(list(inputs.items())))
    else:
        x,p,m=inputs[first]
        if fault=='shape':x=x[:,:,:18]
        elif fault=='dtype':x=x.double()
        else:x[0,0,0]=float('nan')
        inputs[first]=(x,p,m)
    with pytest.raises(ValueError):R.I.run(bundle['source'],device='cpu',cases=R.P.CASES,replay_inputs=inputs)


def test_submission_evidence_digest_drift_stops_before_source_import(bundle,monkeypatch):
    monkeypatch.setattr(R.P,'evidence',lambda *a:bundle)
    monkeypatch.setattr(R.I.D,'source_modules',lambda *a,**kw:pytest.fail('Changed evidence must stop before imports'))
    with pytest.raises(ValueError,match='changed since submission'):
        R.run(bundle['campaign'],expected_evidence_sha256='b'*64)


def test_exclusive_case_summary_publication_does_not_authorize_training(tmp_path,monkeypatch,replay,capsys):
    def run(*a,**kw):
        for row in replay['cases']:kw['case_sink'](row)
        return replay
    monkeypatch.setattr(R,'run',run);output=tmp_path/'new/report.json';threads=torch.get_num_threads()
    assert R.main(['--campaign',str(tmp_path/'old'),'--output',str(output),'--threads','1'])==0
    assert torch.get_num_threads()==threads
    assert len(list((output.parent/'cases').glob('*.json')))==16
    summary=json.loads((output.parent/'summary.json').read_text())
    assert summary==json.loads(capsys.readouterr().out)
    assert summary['report_sha256']==R.P.sha(output) and not summary['authorizes_training']
    assert summary['approved_stem_equivalence_all'] and summary['profiles']['stem_fp32']['fp32_forward_failures']
    with pytest.raises(FileExistsError):R.main(['--campaign',str(tmp_path/'old'),'--output',str(output)])
    calls=[n.func.attr for n in ast.walk(ast.parse(Path(R.__file__).read_text()))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert not {'backward','grad','step','DataLoader','load_state_dict'} & set(calls)


def test_full_cpu_saved_packet_replay_with_frozen_source_only(tmp_path,bundle):
    from part_ev_particle_field_stem import protocol as policy
    from scripts import submit_part_ev_particle_field_tigris_stem_replay as launcher
    old=tmp_path/'old';source=old/'source';source.mkdir(parents=True)
    live=Path(__file__).resolve().parents[1]
    for package in policy.SOURCE_PACKAGES:
        for path in (live/package).rglob('*.py'):
            target=source/path.relative_to(live);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    before=policy.inventory(source);policy.write(old/'source_manifest.json',before)
    shutil.copytree(bundle['campaign']/'probes',old/'probes')
    transport=dict(spec=bundle['spec'],summary=bundle['summary'],benchmark=bundle['benchmark'],
        evidence_sha256=bundle['evidence_sha256'],evidence_files_sha256=bundle['evidence_files_sha256'])
    policy.write(old/'cpu_transport_fixture.json',transport)
    output=tmp_path/'standalone';output.mkdir()
    for name in launcher.FILES:shutil.copyfile(live/'scripts'/name,output/name)
    # Only metadata transport/platform labels are fixture-injected. The driver,
    # source guard, exact raw packet reconstruction, references and four-profile
    # computation all execute with no live checkout in sys.path.
    code='''import json,sys
from pathlib import Path
import torch
import diagnose_part_ev_particle_field_stem_replay as R
torch.set_num_threads(2)
old=Path(sys.argv[1]);r=json.loads((old/'cpu_transport_fixture.json').read_text())
r.update(campaign=old,source=old/'source',source_manifest_sha256=R.P.sha(old/'source_manifest.json'))
R.P.evidence=lambda *a:r
raw=R.raw_inputs
R.raw_inputs=lambda b,p:raw(b,p,platform='cpu_test')
raise SystemExit(R.main(['--campaign',str(old),'--output',str(Path.cwd()/'report.json'),'--threads','2']))
'''
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    proc=subprocess.run([sys.executable,'-B','-s','-c',code,str(old)],cwd=output,env=env,text=True,capture_output=True,timeout=240)
    assert proc.returncode==0,proc.stdout+proc.stderr
    row=json.loads((output/'report.json').read_text())
    assert row['diagnostic_complete'] and row['approved_stem_equivalence_all']
    assert row['execution']=='cpu_fp16_emulation_not_GPU_evidence' and not row['authorizes_training']
    assert row['source_manifest_sha256']==R.P.sha(old/'source_manifest.json')
    assert len(row['cases'])==16 and row['full_predeclared_population_checked']
    assert all(v['cases']==16 for v in R.I.brief(row)['profiles'].values())
    assert before==policy.inventory(source)
