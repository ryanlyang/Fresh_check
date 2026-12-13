"""Diagnostic failure is retained; this tool cannot authorize production."""
import json
import hashlib
from pathlib import Path
import pytest
import torch
from scripts import diagnose_part_ev_scalar_vector_precision as D
from part_ev_scalar_vector import verification as V

torch.set_num_threads(1)

def test_diagnostic_witness_uses_original_comparison_arithmetic():
    a=torch.tensor([1.,2.]);b=torch.tensor([1.,2.])
    row=D.comparison(a,b,.01,.001);original=V.comparison(a,b,.01,.001)
    assert row['passed'] and all(row[k]==v for k,v in original.items())

def test_remote_failure_witness_is_failed_not_reclassified():
    row=D.comparison(torch.tensor([.08073985576629639]),torch.tensor([.06961750984191895]),.01,.001)
    assert row['passed'] is False
    assert row['maximum_tolerance_ratio']==pytest.approx(6.557309993964247)

@pytest.mark.parametrize('kind',['empty','shape','nan','missing'])
def test_incomplete_or_nonfinite_diagnostic_never_passes(kind):
    a=torch.ones(2);b=a.clone()
    if kind=='empty':a=b=torch.empty(0)
    if kind=='shape':b=b[:,None]
    if kind=='nan':a[0]=float('nan')
    if kind=='missing':a=None
    row=D.comparison(a,b,.01,.001)
    assert row['passed'] is False
    json.dumps(row,allow_nan=False)

def test_read_only_output_guard_preserves_campaign_and_existing_files(tmp_path):
    existing=tmp_path/'existing.json';existing.write_text('preserve')
    with pytest.raises(FileExistsError):D.safe_output(existing,tmp_path)
    for relative in ('checkpoints/run/new.json','source/new.json','part_ev_scalar_vector/new.json'):
        with pytest.raises(ValueError):D.safe_output(tmp_path/relative,tmp_path)
    assert existing.read_text()=='preserve' and not (tmp_path/'checkpoints').exists()

def test_original_frozen_manifest_is_required_and_authenticated_without_importing_or_editing(tmp_path):
    source=tmp_path/'source';source.mkdir();file=source/'fixture.py';file.write_bytes(b'# original\n')
    with pytest.raises(ValueError,match='manifest'):D.frozen_manifest(source)
    (tmp_path/'source_manifest.json').write_text(json.dumps({'fixture.py':hashlib.sha256(file.read_bytes()).hexdigest()}))
    assert len(D.frozen_manifest(source))==64
    file.write_bytes(b'# changed\n')
    with pytest.raises(ValueError,match='differs'):D.frozen_manifest(source)

def test_cli_nonfinite_diagnostics_are_json_safe_failures_and_restore_threads(tmp_path,monkeypatch,capsys):
    fixture=dict(execution='labelled_logic_fixture_not_GPU_evidence',all_comparisons_passed=False,
        cases=[dict(n=3,value=dict(passed=False),trials=[dict(loss_scale=1.,failed_tensors=['test'],
            gradients={'test':dict(passed=False,reason='nonfinite')})])])
    monkeypatch.setattr(D,'run',lambda *a,**kw:fixture)
    before=torch.get_num_threads();path=tmp_path/'diagnostic.json'
    assert D.main(['--output',str(path),'--threads','1'])==1
    assert torch.get_num_threads()==before and json.loads(path.read_text())==fixture
    assert json.loads(capsys.readouterr().out)['cases'][0]['trials'][0]['worst']['maximum_tolerance_ratio'] is None

def test_actual_cpu_emulation_checks_all_277_gradients_and_both_frozen_cases():
    previous=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    row=D.run(device='cpu',scales=(1.,16.))
    assert row['diagnostic_only'] and row['authorizes_training'] is False and row['optimizer_updates']==0
    assert row['root_data_opened'] is False and row['execution']=='cpu_fp16_emulation_not_GPU_evidence' and row['gpu_name'] is None
    assert [(r['n'],r['seed']) for r in row['cases']]==[(3,618),(7,1770)]
    for case in row['cases']:
        assert case['parameters']==2472074 and len(case['parameter_sha256'])==64
        for trial in case['trials']:
            assert trial['gradient_tensors']==len(trial['gradients'])==277
            assert trial['failed_tensors']==[n for n,r in trial['gradients'].items() if not r['passed']]
            assert trial['all_gradients_passed']==(not trial['failed_tensors'])
    assert previous==(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    json.dumps(row,allow_nan=False)
