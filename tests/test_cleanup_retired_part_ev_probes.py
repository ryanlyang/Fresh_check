import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts import cleanup_retired_part_ev_probes as C


def fixture(tmp_path):
    repo=tmp_path/'repo';(repo/'diagnostics').mkdir(parents=True)
    target='checkpoints/'+C.RETIRED[0]
    campaign=repo/target;probe=campaign/'probes';probe.mkdir(parents=True)
    (campaign/'source').mkdir()
    frozen=repo/'checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1/source'
    frozen.mkdir(parents=True)
    (frozen/'worker.py').write_text('print("relational")\n')
    (probe/'restart.npz').write_bytes(b'fixture one')
    (probe/'middle.pt').write_bytes(b'fixture two')
    (probe/'packet.json').write_text('{"proof":"retained"}')
    selected=campaign/'production/runs/candidate/seed_101/best_model_val.pt'
    selected.parent.mkdir(parents=True);selected.write_bytes(b'selected weights retained')
    meta=campaign/'benchmark.json';meta.write_text('{"complete":false}')
    receipt=dict(protected_paths=[],retained_metadata_sha256={target+'/benchmark.json':hashlib.sha256(meta.read_bytes()).hexdigest()})
    queues=dict(complete=True,errors=[],commands=[],rows=[])
    return repo,campaign,probe,receipt,queues,frozen


def preview(args):
    repo,_,_,receipt,queues,_=args
    return C.plan(repo,receipt,queues)


def test_preview_does_not_open_tensor_payloads(tmp_path,monkeypatch):
    args=fixture(tmp_path);repo,campaign,probe,_,_,_=args
    original=Path.open
    def guarded(path,*a,**kw):
        assert path.suffix not in C.EXTENSIONS, 'Preview attempted payload access'
        return original(path,*a,**kw)
    monkeypatch.setattr(Path,'open',guarded)
    value=preview(args)
    assert value['ready_for_removal'] and len(value['files'])==2
    assert {r['path'] for r in value['files']}=={
        (probe/'restart.npz').relative_to(repo).as_posix(),(probe/'middle.pt').relative_to(repo).as_posix()}
    assert value['logical_bytes']==22
    assert (probe/'restart.npz').exists()


def test_remove_only_reviewed_probe_tensors_preserving_everything_else(tmp_path):
    args=fixture(tmp_path);repo,campaign,probe,_,_,_=args
    before={p:p.read_bytes() for p in repo.rglob('*') if p.is_file()}
    review=preview(args);current=preview(args)
    removed=C.remove_reviewed(repo,review,current,repo/'diagnostics/applied.jsonl')
    assert removed==22
    for path,data in before.items():
        if path in (probe/'restart.npz',probe/'middle.pt'):assert not path.exists()
        else:assert path.read_bytes()==data
    events=[json.loads(line) for line in (repo/'diagnostics/applied.jsonl').read_text().splitlines()]
    assert events[0]['event']=='begin' and events[-1]['event']=='complete'
    assert len([r for r in events if r['event']=='removed'])==2


@pytest.mark.parametrize('change',('modified','new','missing'))
def test_changed_fixture_set_blocks_entire_batch_before_removal(tmp_path,change):
    args=fixture(tmp_path);repo,_,probe,_,_,_=args
    review=preview(args)
    if change=='modified':(probe/'restart.npz').write_bytes(b'new bytes')
    elif change=='new':(probe/'new.npz').write_bytes(b'new fixture')
    else:(probe/'restart.npz').unlink()
    current=preview(args)
    with pytest.raises(ValueError):C.remove_reviewed(repo,review,current,repo/'diagnostics/applied.jsonl')
    assert (probe/'middle.pt').exists()
    assert not (repo/'diagnostics/applied.jsonl').exists()


def test_current_job_protects_previously_reviewed_campaign(tmp_path):
    args=fixture(tmp_path);repo,campaign,probe,receipt,queues,_=args
    review=preview(args)
    queues['rows']=[dict(job_id='1',workdir=str(campaign),command=str(campaign/'source/run.sh'))]
    current=preview(args)
    assert not current['files'] and not current['ready_for_removal']
    with pytest.raises(ValueError):C.remove_reviewed(repo,review,current,repo/'diagnostics/applied.jsonl')
    assert (probe/'middle.pt').exists()


def test_unknown_or_failed_cluster_check_cannot_authorize_removal(tmp_path):
    args=fixture(tmp_path);repo,_,probe,_,queues,_=args
    review=preview(args);queues.update(complete=False,errors=['sporc unreachable'])
    current=preview(args)
    assert current['blocking_errors'] and not current['ready_for_removal']
    with pytest.raises(ValueError):C.remove_reviewed(repo,review,current,repo/'diagnostics/applied.jsonl')
    assert (probe/'middle.pt').exists()


def test_frozen_source_dependency_keeps_old_probe(tmp_path):
    args=fixture(tmp_path);repo,_,probe,_,_,frozen=args
    (frozen/'worker.py').write_text('old_campaign = '+repr(Path(C.RETIRED[0]).name))
    value=preview(args)
    assert value['source_references'] and not value['files']
    assert any('Frozen source' in r['reason'] for r in value['kept'])
    assert (probe/'middle.pt').exists()


def test_hardlinks_are_not_removed_or_claimed_as_reclaimable(tmp_path):
    args=fixture(tmp_path);repo,_,probe,_,_,_=args
    os.link(probe/'restart.npz',repo/'keep_shared.npz')
    value=preview(args)
    assert not value['files']
    assert any('Multiply linked' in r['reason'] for r in value['kept'])
    assert (repo/'keep_shared.npz').exists()


def test_symlink_escape_is_not_followed(tmp_path):
    args=fixture(tmp_path);repo,_,probe,_,_,_=args
    outside=tmp_path/'outside.npz';outside.write_bytes(b'keep')
    try:(probe/'escape.npz').symlink_to(outside)
    except OSError:pytest.skip('symlink creation unavailable')
    value=preview(args)
    assert not value['files'] and outside.read_bytes()==b'keep'


def test_forged_production_target_is_rejected_before_any_removal(tmp_path):
    args=fixture(tmp_path);repo,campaign,probe,_,_,_=args
    value=preview(args);body={k:v for k,v in value.items() if k!='content_hash'}
    selected=campaign/'production/runs/candidate/seed_101/best_model_val.pt'
    row=dict(value['files'][0],path=selected.relative_to(repo).as_posix(),identity=C.identity(selected.stat()))
    body['files']=[row];forged=C.seal(body)
    with pytest.raises(ValueError,match='allowlisted probe'):C.remove_reviewed(repo,forged,forged,repo/'diagnostics/applied.jsonl')
    assert selected.exists() and (probe/'middle.pt').exists()


def test_preserved_source_change_blocks_application(tmp_path):
    args=fixture(tmp_path);repo,_,probe,_,_,frozen=args
    review=preview(args);current=preview(args)
    (frozen/'worker.py').write_text('changed after preflight')
    with pytest.raises(ValueError,match='Preserved source'):C.remove_reviewed(repo,review,current,repo/'diagnostics/applied.jsonl')
    assert (probe/'middle.pt').exists()


def test_current_metadata_must_match_verified_archive(tmp_path):
    args=fixture(tmp_path);_,campaign,probe,_,_,_=args
    (campaign/'benchmark.json').write_text('{"complete":true}')
    value=preview(args)
    assert not value['files']
    assert any('Retained metadata changed' in r['reason'] for r in value['kept'])
    assert (probe/'middle.pt').exists()


def test_queue_checks_are_bounded_and_cover_both_clusters(monkeypatch):
    calls=[]
    class Result:returncode=0;stderr='';stdout=''
    def run(argv,**kwargs):
        calls.append(argv)
        assert kwargs['timeout']==30 and argv[0]=='squeue'
        r=Result();r.stdout='10|candidate|PENDING|/home/run|/home/run/source/run.sh\n';return r
    monkeypatch.setattr(C.subprocess,'run',run)
    value=C.capture_queues()
    assert value['complete'] and len(value['rows'])==2
    assert {argv[1] for argv in calls}=={'--clusters=tigris','--clusters=sporc'}


def test_backup_receipt_and_history_identity_are_required(tmp_path):
    args=fixture(tmp_path);repo,campaign,_,receipt,_,_=args
    history=dict(warnings=[],metadata_capture_complete_within_scope=True,
                 files=[dict(path=p,sha256=v) for p,v in receipt['retained_metadata_sha256'].items()])
    history_path=repo/C.HISTORY;history_path.parent.mkdir(parents=True);history_path.write_text(json.dumps(history))
    receipt.update(schema=C.SCHEMA,retired_campaigns=list(C.RETIRED),
                   verified_backup_history_sha256=hashlib.sha256(history_path.read_bytes()).hexdigest())
    receipt_path=repo/C.RECEIPT;receipt_path.parent.mkdir(parents=True);receipt_path.write_text(json.dumps(C.seal(receipt)))
    verified,records=C.load_receipt(repo)
    assert len(records)==2 and verified['schema']==C.SCHEMA
    history_path.write_text('{}')
    with pytest.raises(ValueError,match='locally verified backup'):C.load_receipt(repo)
