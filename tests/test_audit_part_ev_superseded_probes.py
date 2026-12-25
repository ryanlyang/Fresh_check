"""File attributes and synthetic queues only; no RC access or tensor loading."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
from scripts import audit_part_ev_superseded_probes as A
from scripts import cleanup_sporc_inactive_payloads as C


def put(repo,relative,data=b'preserve'):
    path=repo/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);return path


def fixture(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();(repo/'diagnostics').mkdir()
    probe=put(repo,'checkpoints/'+A.RUNS[0]+'/probes/math.pt')
    queue=dict(complete=True,errors=[],rows=[],commands=[])
    return repo,probe,queue


def test_inventory_never_opens_payloads_or_changes_campaigns(tmp_path,monkeypatch):
    repo,probe,queue=fixture(tmp_path)
    keep=[put(repo,'checkpoints/'+A.RUNS[0]+'/source/snapshot.pt'),
        put(repo,'checkpoints/'+A.RUNS[0]+'/production/last.pt'),
        put(repo,'checkpoints/'+A.RUNS[0]+'/probes/source/asset.pt'),
        put(repo,'checkpoints/'+A.RUNS[0]+'/probes/retained.json',b'{}'),
        put(repo,'checkpoints/part_ev_sparse_code_sporc/sparse_s101_geometry_mass_v1/probes/admission.pt'),
        put(repo,'checkpoints/part_ev_reciprocal_refinement_v2_sporc/failure/probes/core.pt'),
        put(repo,'datasets/sealed.root')]
    before={p:p.read_bytes() for p in repo.rglob('*') if p.is_file()};original=Path.open
    def guarded(path,*args,**kwargs):
        assert path.suffix not in C.PAYLOADS|{'.root'},'Opened tensor/dataset contents'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guarded)
    report=A.audit(repo,queue);row=report['runs'][0]
    assert report['complete'] and not report['authorizes_deletion'] and not report['deletion_supported']
    assert len(row['files'])==1 and row['files'][0]['path']==probe.relative_to(repo).as_posix()
    assert row['production_markers']==['production']
    assert row['logical_bytes']==len(b'preserve')
    monkeypatch.setattr(Path,'open',original)
    assert {p:p.read_bytes() for p in repo.rglob('*') if p.is_file()}==before
    assert all(p.exists() for p in keep)


def test_live_job_and_unqueued_diagnostic_reference_are_reported(tmp_path):
    repo,probe,queue=fixture(tmp_path);root=probe.parents[1]
    script=put(repo,root.relative_to(repo)/'source/run.sh',b'#!/bin/bash\n')
    queue['rows']=[dict(job_id='222',cluster='sporc',state='RUNNING',workdir=str(root),command=str(script))]
    request=put(repo,'diagnostics/retained/request.json',json.dumps({'original':str(root)}).encode())
    report=A.audit(repo,queue);row=report['runs'][0]
    assert report['complete'] and row['live_jobs']==[dict(job_id='222',cluster='sporc',state='RUNNING')]
    assert any(e['source']==request.relative_to(repo).as_posix() for e in row['external_references'])
    assert not report['authorizes_deletion']


def test_missing_controller_keeps_inventory_non_authoritative(tmp_path):
    repo,probe,queue=fixture(tmp_path);queue.update(complete=False,errors=['tigris unavailable'])
    report=A.audit(repo,queue)
    assert not report['complete'] and report['errors'] and probe.exists()
    with pytest.raises(ValueError,match='authority'):
        C.remove_reviewed(repo,report,C.preview(repo,queue),repo/'diagnostics/not_written.jsonl')


def test_hardlinks_never_count_as_reclaimable_space(tmp_path):
    import os
    repo,probe,queue=fixture(tmp_path);os.link(probe,repo/'diagnostics/keep.pt')
    report=A.audit(repo,queue);row=report['runs'][0]
    assert not row['files'] and row['logical_bytes']==0 and row['allocated_bytes']==0
    assert row['kept'] and probe.exists()


def test_fresh_report_is_only_written_artifact_and_cannot_be_applied(tmp_path,monkeypatch,capsys):
    repo,probe,queue=fixture(tmp_path);path=repo/'diagnostics/inspection.json'
    monkeypatch.setattr(C,'cli_repo',lambda:repo);monkeypatch.setattr(C,'queues',lambda:deepcopy(queue))
    before=set(repo.rglob('*'))
    assert A.main(['--output',str(path)])==0
    assert set(repo.rglob('*'))-before=={path}
    report=C.unseal(json.loads(path.read_text()));shown=json.loads(capsys.readouterr().out)
    assert shown['report']==str(path) and not shown['authorizes_deletion']
    with pytest.raises(ValueError,match='authority'):
        C.remove_reviewed(repo,report,C.preview(repo,queue),repo/'diagnostics/not_written.jsonl')
    assert probe.exists()
    def forbidden():raise AssertionError('No queue query before existing-file rejection')
    monkeypatch.setattr(C,'queues',forbidden)
    with pytest.raises(FileExistsError):A.main(['--output',str(path)])
    assert C.unseal(json.loads(path.read_text()))==report


def test_cli_has_no_delete_mode_or_unbounded_scope(tmp_path,monkeypatch):
    repo,probe,queue=fixture(tmp_path)
    def forbidden():raise AssertionError('Parsing must reject before host/queue work')
    monkeypatch.setattr(C,'cli_repo',forbidden)
    with pytest.raises(SystemExit):A.main(['--output',str(repo/'diagnostics/a.json'),'--apply'])
    with pytest.raises(SystemExit):A.main(['--output',str(repo/'diagnostics/a.json'),'--run','unrelated'])
    assert probe.exists()


def test_bounded_completed_diagnostic_metadata_can_block_complete_inventory(tmp_path,monkeypatch):
    repo,probe,queue=fixture(tmp_path)
    put(repo,'diagnostics/retained/request.json',b'x'*100)
    monkeypatch.setattr(C,'MAX_SCAN',32)
    report=A.audit(repo,queue)
    assert not report['complete'] and any('bound' in e for e in report['errors'])
    assert not report['authorizes_deletion'] and probe.exists()
