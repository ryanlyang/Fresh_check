import json
import pytest
from part_ev_origin_tracking import audit,protocol as P,evidence
from scripts import submit_part_ev_origin_tracking as CLI


def test_measurement_blocker_precise_and_no_json_self_certification(tmp_path):
    row=audit.report()
    assert not row['passed'] and len(row['unresolved'])==4
    assert row['public_source_audit']['public_source_checks_passed']
    assert 'units' in row['resolved_public_facts']
    fake=tmp_path/'forged.json';fake.write_text(json.dumps(dict(passed=True,geometry_admitted=True,profile=audit.PROFILE)))
    with pytest.raises(audit.ScientificAuditBlocked,match='historical'):audit.require(fake)
    assert not audit.report(fake)['passed']


def test_audit_evidence_hash_not_equivalent_to_scientific_pass(tmp_path):
    fake=tmp_path/'assertions.json';fake.write_text('{}')
    with pytest.raises(audit.ScientificAuditBlocked,match='changed'):audit.require(fake,'0'*64)
    with pytest.raises(audit.ScientificAuditBlocked):audit.require(fake,P.sha(fake))


def test_plan_and_audit_are_readonly_and_never_submit(monkeypatch,tmp_path,capsys):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(CLI,'ROOT',repo)
    output=repo/'checkpoints/part_ev_origin_tracking/unprepared'
    monkeypatch.setattr(CLI.S,'command',lambda argv,**kw:'fixture_commit')
    monkeypatch.setattr(CLI.S,'dirty_relevant',lambda *a:[])
    for mode in ('audit','plan'):
        CLI.launch(CLI.parse(['--mode',mode,'--output',str(output),'--platform','tigris']))
        assert not output.exists()
    assert 'NOT_DATASET_CERTIFIED' in capsys.readouterr().out


def test_initial_pipeline_refuses_unresolved_audit_before_freeze_or_slurm(monkeypatch,tmp_path):
    args=CLI.parse(['--mode','pipeline','--output',str(tmp_path/'x'),'--reviewed'])
    monkeypatch.setattr(CLI,'proposal',lambda a:dict(environment={},data='native_only',audit_sha256=None))
    monkeypatch.setattr(CLI.S,'command',lambda *a,**kw:'fixture_commit')
    monkeypatch.setattr(CLI.S,'dirty_relevant',lambda *a:[])
    monkeypatch.setattr(CLI.S,'freeze',lambda *a:pytest.fail('Audit blocker must precede writes/submissions'))
    with pytest.raises(audit.ScientificAuditBlocked):CLI.launch(args)


def test_raw_evidence_and_even_forged_green_summary_cannot_admit_without_audit():
    with pytest.raises(audit.ScientificAuditBlocked):evidence.validate(dict(complete=True,passed=True),{},dict())
    row=evidence.summarize(dict(complete=True,passed=True),{},dict())
    assert not row['passed'] and row['authorizes_training'] is False and 'NOT admitted' in row['failures'][0]


def test_prepare_and_load_block_before_data_or_model_import(monkeypatch,tmp_path):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:dict())
    with pytest.raises(audit.ScientificAuditBlocked):P.prepare(tmp_path)
    with pytest.raises(audit.ScientificAuditBlocked):P.load(tmp_path)


def test_review_does_not_trust_edited_pass_flag(monkeypatch,tmp_path):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,authorizes_training=True)))
    row=P.review(tmp_path)
    assert not row['passed'] and not row['authorizes_training'] and not row['audit']['passed']
