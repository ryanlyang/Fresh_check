import pytest
from part_ev_origin_tracking import audit,protocol as P,evidence
from scripts import submit_part_ev_origin_tracking as CLI


def test_unknown_producer_is_a_declared_assumption_not_a_submission_blocker():
    row=audit.report()
    assert not row['passed'] and row['declared_contract_passed']
    assert row['historical_delphes_tag'] is None and row['dataset_geometry_certified'] is False
    assert len(row['physical_provenance_unknowns'])==4
    assert row['public_source_audit']['public_source_checks_passed']
    assert audit.require_contract(audit.CONTRACT_SHA256)==row
    assert row['input_contract_passed'] is None  # No data was opened by inspection.


def test_external_self_certification_and_waiver_flags_are_not_interfaces(tmp_path):
    for option in ('--audit-evidence','--force','--allow-unknown-producer'):
        with pytest.raises(SystemExit):CLI.parse(['--mode','pipeline','--output',str(tmp_path),
                                                 '--reviewed',option,'forged.json'])
    with pytest.raises(audit.ScientificAuditBlocked,match='changed'):audit.require_contract('0'*64)


def test_plan_and_audit_are_readonly_and_never_submit(monkeypatch,tmp_path,capsys):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(CLI,'ROOT',repo)
    output=repo/'checkpoints/part_ev_origin_tracking/unprepared'
    monkeypatch.setattr(CLI.S,'command',lambda argv,**kw:'fixture_commit')
    monkeypatch.setattr(CLI.S,'dirty_relevant',lambda *a:[])
    for mode in ('audit','plan'):
        CLI.launch(CLI.parse(['--mode',mode,'--output',str(output),'--platform','tigris']))
        assert not output.exists()
    text=capsys.readouterr().out
    assert 'declared_perigee_compatibility_v1' in text and 'nonblocking' in text


def test_initial_pipeline_refuses_changed_declared_contract_before_freeze_or_slurm(monkeypatch,tmp_path):
    args=CLI.parse(['--mode','pipeline','--output',str(tmp_path/'x'),'--reviewed'])
    monkeypatch.setattr(CLI,'proposal',lambda a:dict(environment={},data='native_only',measurement_contract_sha256='0'*64))
    monkeypatch.setattr(CLI.S,'command',lambda *a,**kw:'fixture_commit')
    monkeypatch.setattr(CLI.S,'dirty_relevant',lambda *a:[])
    monkeypatch.setattr(CLI.S,'freeze',lambda *a:pytest.fail('Audit blocker must precede writes/submissions'))
    with pytest.raises(audit.ScientificAuditBlocked):CLI.launch(args)


def test_raw_evidence_and_even_forged_green_summary_cannot_admit_without_prepared_evidence():
    with pytest.raises(ValueError):evidence.validate(dict(complete=True,passed=True),{},dict())
    row=evidence.summarize(dict(complete=True,passed=True),{},dict())
    assert not row['passed'] and row['authorizes_training'] is False and row['failures']


def test_prepare_blocks_changed_contract_before_data_or_model_import(monkeypatch,tmp_path):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:dict(measurement_contract_sha256='0'*64))
    with pytest.raises(audit.ScientificAuditBlocked):P.prepare(tmp_path)


def test_review_does_not_trust_edited_pass_flag(monkeypatch,tmp_path):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,authorizes_training=True)))
    row=P.review(tmp_path)
    assert not row['passed'] and not row['authorizes_training'] and 'Missing' in row['failures'][0]
