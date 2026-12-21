"""Isolated force-error decomposition; no qualification gate is substituted."""
from importlib import import_module
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
import torch
from scripts import diagnose_part_ev_reciprocal_force_precision as S

D=S.D
ROOT=Path(__file__).resolve().parents[1]

def test_additive_split_with_strong_cancellation():
    ref=torch.ones(2,3,4,dtype=torch.float64)
    same=ref+1.;actual=ref+.01
    rows=S.decomposition(actual,same,ref)
    for row in rows:
        assert row['local_l2']>row['total_l2'] and row['propagated_l2']>row['total_l2']
        assert row['local_propagated_inner_product']<0 and row['additive_identity_residual_l2']<1e-12
        assert row['allowed_l2']==pytest.approx(.002+.002*ref[0].norm())

@pytest.mark.parametrize('kind',['shape','nonfinite'])
def test_invalid_decomposition_remains_fatal(kind):
    a=b=c=torch.ones(2,3,4)
    if kind=='shape':b=torch.ones(2,3,5)
    else:b=torch.full_like(b,float('nan'))
    with pytest.raises(ValueError):S.decomposition(a,b,c)

def test_original_forward_comparisons_keep_force_logit_and_ce_bounds():
    M,V,F,Obs=[import_module('part_ev_reciprocal_refinement.'+name) for name in ('model','verification','refinement','observations')]
    torch.set_num_threads(2);rng=torch.get_rng_state().clone();force=F.force
    raw=S.collect_case(M,V,Obs,torch.device('cpu'),3,2409)
    results,oracles=S.analyze_case(F,raw,torch.device('cpu'))
    assert len(results)==len(oracles)==6
    assert all(r['amp_replay']['passed'] and r['fp64_replay']['passed'] for r in results)
    assert all(r['additive_identity_residual_l2']<1e-12 for step in results for r in step['jets'])
    checks=S.original_bank_checks(raw)
    assert len(checks)==37 and {r['kind'] for r in checks}=={'force','logits','CE'}
    assert all(r['comparison']['rtol']==.002 and r['comparison']['atol']==.002 for r in checks if r['context']['pair'].startswith('fp16'))
    # Reducing numerical disagreement in a same-input oracle never erases a
    # full-trajectory failure: both original comparisons remain in the report.
    summary=S.summarize(results)
    assert summary['full_path_failed']==sum(r['total_ratio']>1 for step in results for r in step['jets'])
    assert F.force is force and torch.equal(torch.get_rng_state(),rng)

def fixture_campaign(tmp_path):
    ctx=import_module('part_ev_reciprocal_refinement_sporc.context').context();P=ctx.protocol
    campaign=tmp_path/'campaign';source=campaign/'source';source.mkdir(parents=True)
    for package in P.SOURCE_PACKAGES:
        for old in (ROOT/package).rglob('*.py'):
            new=source/old.relative_to(ROOT);new.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,new)
    manifest=D.inventory(source);D.write(campaign/'source_manifest.json',manifest)
    launch=dict(schema=ctx.C.SCHEMA,source_sha256=D.digest(manifest),science_sha256=ctx.C.science_hash(),output=str(campaign.resolve()),python=sys.executable)
    launch=dict(launch,content_hash=D.digest(launch));D.write(campaign/'launch.json',launch)
    prepared=dict(schema=ctx.C.SCHEMA,source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],launch_sha256=launch['content_hash'],authorizes_training=False)
    D.write(campaign/'campaign.json',dict(prepared,content_hash=D.digest(prepared)))
    return campaign,manifest

def test_complete_frozen_diagnostic_preserves_original_and_denies_admission(tmp_path):
    campaign,manifest=fixture_campaign(tmp_path);out=tmp_path/'diagnostic'
    run=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/diagnose_part_ev_reciprocal_force_precision.py'),
        '--campaign',str(campaign),'--output',str(out),'--device','cpu'],cwd=tmp_path,capture_output=True,text=True,timeout=180)
    assert run.returncode==0,run.stdout+run.stderr
    report=D.read(out/'report.json')
    assert report['complete'] and len(report['cases'])==16
    assert report['authorizes_training'] is False and report['production_precision_changed'] is False and report['qualification_bounds_changed'] is False
    assert report['device']=='CPU_FP16_EMULATION_NOT_GPU_ADMISSION'
    assert D.inventory(campaign/'source')==manifest
    for row in report['cases'].values():
        assert len(row['steps'])==6 and len(row['original_bank_checks'])==37
        assert row['raw']['sha256']==D.sha(out/row['raw']['file'])
        assert set(row['summary']['original_failed_by_kind'])=={'force','logits','CE'}
    assert (out/'diagnose.py').read_bytes()==(ROOT/'scripts/diagnose_part_ev_reciprocal_force_precision.py').read_bytes()
    assert (out/S.HELPER.name).read_bytes()==S.HELPER.read_bytes()
    again=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/diagnose_part_ev_reciprocal_force_precision.py'),
        '--campaign',str(campaign),'--output',str(out),'--device','cpu'],cwd=tmp_path,capture_output=True,text=True,timeout=20)
    assert again.returncode!=0 and 'Fresh diagnostic output' in again.stderr
