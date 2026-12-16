"""Controller-only, non-admitting diagnostic fixtures; no synthetic GPU proof."""
import json
import os
from pathlib import Path
import pytest
import torch
from scripts import diagnose_part_ev_scalar_vector_saved_checks as D
from part_ev_scalar_vector import config as C,evidence as E,protocol as P


@pytest.fixture
def campaign(tmp_path):
    root=tmp_path/'repo';output=root/'checkpoints/part_ev_scalar_vector/controller_fixture'
    source=output/'source/part_ev_scalar_vector';source.mkdir(parents=True)
    (source/'evidence.py').write_text('# controller fixture, not executable frozen GPU proof\n')
    manifest=P.inventory(output/'source');P.write(output/'source_manifest.json',manifest)
    launch=P.hashed(dict(schema=C.SCHEMA,science_sha256=C.science_hash(),output=str(output),
        repo=str(root),platform='tigris',resources=C.PLATFORM,policy=C.POLICY,tasks=[C.TASK],
        source_sha256=P.digest(manifest),storage_policy='owned_remaining_plus_reserve_v1',
        auto_production=True,max_train_hours=480,max_evaluate_hours=24))
    P.write(output/'launch.json',launch)
    spec=P.hashed(dict(schema=C.SCHEMA,launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],
        science=C.SCIENCE,science_sha256=C.science_hash(),parameters=C.COUNTS,tasks=[C.TASK],
        recipes={'ranger_full_v1':C.recipe()},policy=C.POLICY,parity=C.PARITY,resources=C.PLATFORM,
        amp_gradient_policy=C.AMP_GRADIENT_POLICY,restart_probe_policy=C.RESTART_PROBE_POLICY,
        authorizes_training=False,data_contents_sha256='a'*64,environment={'fixture':'not_live_hardware'}))
    P.write(output/'campaign.json',spec)
    row=P.hashed(dict(schema=C.SCHEMA,campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],
        source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256'],
        data_contents_sha256=spec['data_contents_sha256'],environment_sha256=P.digest(spec['environment']),
        job_id='123',complete=False,error="NameError: name 'compare_observations' is not defined",
        checks={},runtime=dict(platform='tigris',resources=C.PLATFORM,global_batch=512,tf32=False,
            cudnn_benchmark=False,gpu={'name':'GH200_controller_fixture_not_actual_hardware'})))
    P.write(output/'benchmark.json',row)
    return root,output


def snapshot(root):return {str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_correctness_subset_can_never_admit_or_write(campaign,monkeypatch):
    root,output=campaign;before=snapshot(root);record=D.records(output,repo=root);calls=[]
    monkeypatch.setattr(D,'records',lambda path:record)
    def check(*args,**kwargs):
        calls.append((args,kwargs))
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and torch.get_num_threads()==2
    monkeypatch.setattr(E,'validate_checks',check)
    monkeypatch.setattr(E,'summarize',lambda *a,**kw:pytest.fail('Diagnostic must not admit'))
    monkeypatch.setattr(torch.cuda,'init',lambda *a,**kw:pytest.fail('No live CUDA'))
    old=(os.environ.get('CUDA_VISIBLE_DEVICES'),torch.get_num_threads())
    result=D.diagnose(output)
    assert len(calls)==1 and calls[0][1]['packet_root']==output and calls[0][1]['job_id']=='123'
    assert result['correctness_revalidation_passed'] and not result['authorizes_training']
    assert result['saved_benchmark_complete'] is False and result['original_error'].startswith('NameError')
    assert result['frozen_validator_sha256']!=result['current_validator_sha256']
    assert (os.environ.get('CUDA_VISIBLE_DEVICES'),torch.get_num_threads())==old
    assert snapshot(root)==before


@pytest.mark.parametrize('fault',['checksum','identity','source','runtime','science','outside'])
def test_missing_or_changed_identity_blocks_reconstruction(campaign,fault):
    root,output=campaign
    if fault=='source':(output/'source/part_ev_scalar_vector/evidence.py').write_text('changed')
    elif fault=='outside':output=output.parent.parent
    else:
        path=output/('campaign.json' if fault=='science' else 'benchmark.json')
        row=json.loads(path.read_text());row.pop('content_hash')
        if fault=='checksum':row['content_hash']='f'*64
        elif fault=='identity':row['campaign_sha256']='f'*64
        elif fault=='runtime':row['runtime']['platform']='sporc'
        else:row['science_sha256']='f'*64
        P.write(path,row if fault=='checksum' else P.hashed(row))
    with pytest.raises((ValueError,FileNotFoundError)):D.records(output,repo=root)


def test_failed_reconstruction_remains_nonadmitting_and_nonmutating(campaign,monkeypatch):
    root,output=campaign;record=D.records(output,repo=root);before=snapshot(root)
    monkeypatch.setattr(D,'records',lambda path:record)
    def reject(*a,**kw):raise ValueError('Missing or changed raw AMP packet')
    monkeypatch.setattr(E,'validate_checks',reject)
    result=D.diagnose(output)
    assert not result['correctness_revalidation_passed'] and not result['authorizes_training']
    assert result['errors']==['ValueError: Missing or changed raw AMP packet'] and snapshot(root)==before


def test_cli_returns_failure_for_unreadable_campaign(tmp_path,capsys):
    assert D.main(['--campaign',str(tmp_path/'missing')])==1
    row=json.loads(capsys.readouterr().out)
    assert not row['authorizes_training'] and row['errors'] and not list(tmp_path.iterdir())
