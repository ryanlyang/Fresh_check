"""Read-only/frozen diagnostic controls and labelled hardware rejection fixtures."""
import json
from pathlib import Path
import shutil
import pytest
from scripts import submit_part_ev_particle_field_tigris_forward_diagnostic as L
from scripts import diagnose_part_ev_particle_field_forward as D


def campaign(tmp_path):
    root=tmp_path/'repo';old=root/'checkpoints/part_ev_particle_field/old';source=old/'source'
    (source/'part_ev_particle_field').mkdir(parents=True)
    (source/'part_ev_particle_field/model.py').write_text('# frozen source fixture, not executed\n')
    L.P.write(old/'source_manifest.json',L.P.inventory(source))
    launch=L.P.hashed(dict(python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python',account='reu-aisocial',
        source_sha256=L.P.verify_snapshot(old),platform='tigris',environment={'fixture':'not actual environment'},
        resources=dict(machine='aarch64',gpu='gh200',gpus=1)))
    L.P.write(old/'launch.json',launch)
    return root,old,launch


def test_preview_reads_only_metadata_and_requests_one_gh200(tmp_path,monkeypatch,capsys):
    root,old,launch=campaign(tmp_path);output=root/'diagnostics/forward'
    monkeypatch.setattr(L,'ROOT',root);monkeypatch.setattr(L.S,'command',lambda *a,**kw:pytest.fail('No Slurm during preview'))
    assert L.main(['--campaign',str(old),'--output',str(output)])==0
    assert not output.exists()
    argv=L.request(output,launch)
    assert all(v in argv for v in ('--gres=gpu:gh200:1','--partition=tigris','--time=30','--mem=128G'))
    assert not any('dependency' in v or 'train' in v or 'evaluate' in v for v in argv)
    assert '"optimizer_updates": 0' in capsys.readouterr().out


@pytest.mark.parametrize('response',['unknown','1429000;tigris'])
def test_frozen_manifest_unknown_ack_and_no_duplicate_submission(tmp_path,monkeypatch,response):
    live=L.ROOT;root,old,launch=campaign(tmp_path);output=root/'diagnostics/forward';(root/'scripts').mkdir()
    for name in L.FILES:shutil.copyfile(live/'scripts'/name,root/'scripts'/name)
    monkeypatch.setattr(L,'ROOT',root);monkeypatch.setattr(L.platform,'system',lambda:'Linux');monkeypatch.setattr(L.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(L.S,'preflight',lambda *a,**kw:None);calls=[]
    monkeypatch.setattr(L.S,'command',lambda *a,**kw:calls.append(a) or response)
    args=['--campaign',str(old),'--output',str(output),'--submit']
    if response=='unknown':
        with pytest.raises(ValueError,match='Unknown sbatch'):L.main(args)
        assert not (output/'submission.json').exists()
    else:
        assert L.main(args)==0 and L.P.read(output/'submission.json')['job_id']=='1429000'
    with pytest.raises(FileExistsError):L.main(args)
    assert len(calls)==1 and L.P.read(output/'submission_intent.json')['status']=='unknown'
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        digest,name=line.split('  ');assert L.P.sha(output/name)==digest
    script=(output/'worker.sh').read_bytes()
    assert b'--gpu-family GH200' in script and b'aarch64' in script and b'\r\n' not in script
    identity=L.P.read(output/'request.json')
    assert identity['optimizer_updates']==identity['backward_calls']==0 and not identity['authorizes_training']
    assert not identity['root_data_opened'] and identity['native_fp16_reduced_precision_reduction']
    assert not (old/'production.json').exists() and L.P.verify_snapshot(old)==launch['source_sha256']


def test_changed_source_blocks_diagnostic_before_any_new_output(tmp_path,monkeypatch):
    root,old,_=campaign(tmp_path);monkeypatch.setattr(L,'ROOT',root)
    (old/'source/part_ev_particle_field/model.py').write_text('# changed original\n')
    output=root/'diagnostics/new'
    with pytest.raises(ValueError,match='Frozen source'):L.main(['--campaign',str(old),'--output',str(output)])
    assert not output.exists()


@pytest.mark.parametrize('fault',['wrong_gpu','wrong_capability','two_visible','wrong_backend'])
def test_gh200_checks_reject_wrong_hardware_before_source_or_model(monkeypatch,fault):
    # Rejection-only metadata fixtures: no synthetic success is called GPU proof.
    monkeypatch.setattr(D.torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(D.torch.cuda,'set_device',lambda *a:None)
    monkeypatch.setattr(D.torch.cuda,'get_device_name',lambda *a:'A100' if fault=='wrong_gpu' else 'NVIDIA GH200 480GB')
    monkeypatch.setattr(D.torch.cuda,'get_device_capability',lambda *a:(8,0) if fault=='wrong_capability' else (9,0))
    monkeypatch.setattr(D.torch.cuda,'device_count',lambda:2 if fault=='two_visible' else 1)
    monkeypatch.setattr(D.D,'source_modules',lambda *a,**kw:pytest.fail('Invalid hardware must not reach source/model'))
    prior=D.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        D.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=fault!='wrong_backend'
        with pytest.raises(ValueError,match='GH200|remain True'):D.run(device='cuda',gpu_family='GH200',cases=((3,618),))
    finally:D.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=prior


def test_cpu_diagnostic_remains_explicitly_non_admitting_with_gh200_request():
    report=D.run(device='cpu',gpu_family='GH200',cases=((3,618),))
    assert report['execution']=='cpu_fp16_emulation_not_GPU_evidence' and report['requested_gpu_family']=='GH200'
    assert report['optimizer_updates']==report['backward_calls']==0 and not report['root_data_opened']
    assert not report['authorizes_training']
