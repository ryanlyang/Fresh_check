"""Pinned public source evidence is NOT independent-test or producer attestation."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
import torch
from part_ev_origin_tracking.public_source_contract import ARTIFACTS,CONTRACT_SHA256,verify_sources
from part_ev_origin_tracking.public_audit import run,_tcl_probe
from part_ev_origin_tracking.public_oracle import propagate,conditional_prediction,fixtures
from part_ev_origin_tracking import audit,protocol as P
from part_ev_origin_tracking.geometry import physical


def test_pinned_sources_are_exact_offline_and_bound_to_science():
    from part_ev_origin_tracking.config import SCIENCE
    row=verify_sources()
    assert row['passed'] and len(row['files'])==13
    assert SCIENCE['measurement_public_source_contract']==CONTRACT_SHA256
    assert all(r['observed_sha256']==r['sha256'] and len(r['commit'])==40 for r in row['files'])
    assert all(P.source_allowed('part_ev_origin_tracking/public_sources/'+r['local']) for r in ARTIFACTS)


def test_source_tampering_and_missing_licence_are_rejected(tmp_path):
    source=Path(__file__).resolve().parents[1]/'part_ev_origin_tracking/public_sources'
    target=tmp_path/'sources'
    for row in ARTIFACTS:
        path=target/row['local'];path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/row['local'],path)
    assert verify_sources(target)['passed']
    path=target/'delphes_pre12/modules/ParticlePropagator.cc'
    path.write_bytes(path.read_bytes()+b'// unreviewed edit\n')
    with pytest.raises(ValueError,match='source changed'):verify_sources(target)
    shutil.copyfile(source/'delphes_pre12/modules/ParticlePropagator.cc',path)
    (target/'delphes_pre12/COPYING').unlink()
    with pytest.raises(FileNotFoundError):verify_sources(target)


def test_public_source_analysis_closes_known_questions_not_dataset_admission():
    row=run()
    assert row['public_source_checks_passed'] and all(row['semantic_checks'].values())
    assert not row['geometry_admitted'] and not row['dataset_convention_identified']
    assert not row['compiled_producer_chain_executed'] and not row['authorizes_training']
    comparison=row['synthetic_comparison']['source_hypotheses']
    assert comparison['pre09']['cases']==comparison['pre12']['cases']==480
    assert comparison['pre12']['max_abs_d0_mm']<1e-7 and comparison['pre12']['max_abs_dz_mm']<1e-7
    assert comparison['pre09']['max_abs_d0_mm']>.4
    assert comparison['pre09']['max_abs_processed_d0']>.01


def test_actual_existing_tcl_core_not_whitespace_guess():
    row=_tcl_probe('{ 0.0 }')
    if not row['executed']:pytest.skip(row['reason'])
    assert row['passed'] and row['value']==' 0.0 '
    assert row['equals_histogram_sentinel'] is False and row['numeric_literal_value']==0
    assert row['delphes_formula_execution'] is False


@pytest.mark.parametrize('literal',['{0.0}','{ exec danger }','0.0','{ 1.0 }'])
def test_tcl_probe_never_evaluates_untrusted_general_script(literal):
    with pytest.raises(ValueError):_tcl_probe(literal)


def test_current_torch_map_against_independent_source_arithmetic_all_fixture_axes():
    for case in fixtures():
        source=propagate(case['vertex_mm'],case['momentum'],case['charge'],'pre12')
        p=torch.tensor(source['momentum'],dtype=torch.float64);pt=p[:2].norm()
        u=torch.stack((p[0]/pt,p[1]/pt,p.new_tensor(0.)))
        normal=torch.stack((u[1],-u[0],p.new_tensor(0.)))
        v=torch.tensor(case['vertex_mm'],dtype=torch.float64)
        value,_=physical(v,u,normal,p[2]/pt,.299792458*3.8*case['charge']/(1000*pt))
        torch.testing.assert_close(value,v.new_tensor([source['d0_mm'],source['dz_mm']]),atol=1e-7,rtol=1e-8)


def test_hypothetical_momentum_rescaling_is_reported_not_hidden():
    row=run()['synthetic_comparison']['hypothetical_pf_rescale']
    assert row['1.0']['max_abs_d0_mm']<1e-7
    assert row['0.5']['max_abs_d0_mm']>.1 and row['2.0']['max_abs_d0_mm']>.1


def test_public_agreement_and_self_written_release_label_cannot_admit(tmp_path):
    path=tmp_path/'claim.json'
    path.write_text(json.dumps(dict(passed=True,tag='3.4.3pre12',public_source_contract=CONTRACT_SHA256)))
    row=audit.report(path)
    assert row['public_source_audit']['public_source_checks_passed'] and not row['passed']
    with pytest.raises(audit.ScientificAuditBlocked,match='historical'):audit.require(path)


def test_public_audit_cli_is_readonly_torch_free_and_non_admitting():
    root=Path(__file__).resolve().parents[1]
    code=('import sys,json;from part_ev_origin_tracking.public_audit import run; '
          'r=run();assert "torch" not in sys.modules;'
          'assert r["geometry_admitted"] is False;print(json.dumps(r["semantic_checks"]))')
    result=subprocess.run([sys.executable,'-B','-c',code],cwd=root,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert all(json.loads(result.stdout).values())
