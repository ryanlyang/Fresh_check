import hashlib
import json
from pathlib import Path
import tarfile

import pytest

from scripts import collect_part_ev_research_history as C


def write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def fixture(tmp_path):
    repo = tmp_path / "repo"
    (repo / "diagnostics").mkdir(parents=True)
    campaign = "checkpoints/part_ev_example/candidate"
    task = dict(run_id="CANDIDATE", seed=101, architecture="new")
    state = dict(step=1000000, validated_checks=50, best_check=49,
                 best_checkpoint_sha256="selected-identity")
    model = dict(task=task, training=state, best_check=49, checkpoint_sha256="selected-identity",
        metrics=dict(events=5000000, accuracy=.863, macro_auc_ovo=.99, macro_auc_ovr=.98,
                     qcd_rejection={"Hbb": {"0.5": {"rejection": 1000, "qcd_accepted": 500}}}))
    write(repo, campaign + "/production/reports/report.json", dict(complete=True, models=[model], independent_test=False))
    run = campaign + "/production/runs/CANDIDATE/seed_101"
    write(repo, run + "/training_complete.json", dict(state=state))
    for check, accuracy in ((1, .70), (49, .863151), (50, .862643)):
        write(repo, run + f"/validation/check_{check:02d}.json", dict(check=check, step=check * 20000, accuracy=accuracy))
    write(repo, campaign + "/benchmark.json", dict(passed=False, error="correctness probe failed", authorizes_training=False))
    write(repo, campaign + "/production/reports/legacy_test_report.json", dict(metrics=dict(events=20000000, accuracy=.999)))
    write(repo, campaign + "/production/full_test/metrics.json", dict(metrics=dict(events=20000000, accuracy=.999)))
    write(repo, campaign + "/source/metrics.json", dict(secret="do not read"))
    write(repo, campaign + "/probes/report.json", dict(secret="proof bank must stay untouched"))
    (repo / run / "last.pt").write_bytes(b"no checkpoint load")
    return repo, campaign, run


def collect(repo, **kwargs):
    return C.collect(repo, repo / "diagnostics/archive", since="2026-11-25", until="2026-12-17",
        tz_name="UTC", scheduler={"complete": True, "recently_ended_jobs": [], "queue": []},
        reserve_bytes=0, **kwargs)


def test_archives_results_without_reading_payloads_or_changing_sources(tmp_path, monkeypatch):
    repo, campaign, run = fixture(tmp_path)
    before = {p: p.read_bytes() for p in (repo / "checkpoints").rglob("*") if p.is_file()}
    original = C.safe_read
    read = []
    def guarded(path, root, limit):
        relative = path.relative_to(root).as_posix()
        assert path.suffix in (".json", ".md")
        assert not any(part in relative.split("/") for part in ("source", "probes", "full_test"))
        assert "test_report" not in path.name
        read.append(relative)
        return original(path, root, limit)
    monkeypatch.setattr(C, "safe_read", guarded)
    history = collect(repo)
    assert history["cleanup_authorized"] is False
    assert history["schema"] == "part_ev_research_metadata_archive_v2"
    assert history["metadata_capture_complete_within_scope"] is True
    assert history["warning_counts"] == {}
    assert len(history["models"]) == 1
    row = history["models"][0]
    assert row["population"] == "full_validation_5M_reported"
    assert row["attempts"] == 1000000 and row["committed_checks"] == 50
    assert row["metrics"]["qcd_rejection"]["Hbb"]["0.5"]["qcd_accepted"] == 500
    curve = history["curves"][0]
    assert curve["best_check"] == 49 and curve["check_50_accuracy"] == .862643
    assert curve["recorded_checks"] == 3  # never invent the other checks
    assert any("correctness probe failed" in row["outcome"] for row in history["outcomes"])
    assert before == {p: p.read_bytes() for p in (repo / "checkpoints").rglob("*") if p.is_file()}
    output = repo / "diagnostics/archive"
    with tarfile.open(output / "metadata.tar.gz") as archive:
        assert set(archive.getnames()) == set(read)
        for record in history["files"]:
            assert hashlib.sha256(archive.extractfile(record["path"]).read()).hexdigest() == record["sha256"]
    for line in (output / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    overview = (output / "OVERVIEW.md").read_text(encoding="utf-8")
    assert "86.3151%" in overview and "not a full-5M score" in overview
    assert "99.9000%" not in overview
    with pytest.raises(ValueError, match="new directory"):
        collect(repo)


def test_size_and_integrity_failures_are_explicit(tmp_path):
    repo, campaign, _ = fixture(tmp_path)
    write(repo, campaign + "/summary.json", dict(passed=True, content_hash="forged"))
    write(repo, campaign + "/input_quality.json", "x" * 3000)
    write(repo, campaign + "/reports/prefix_report.json", dict(metrics=dict(events=1280000, accuracy=.4)))
    history = collect(repo, per_file_limit=2000)
    assert any("MISMATCH" in row for row in history["warnings"])
    assert any("per-file limit" in row for row in history["warnings"])
    assert any(row["population"] == "selection_check_1280000" for row in history["models"])
    assert not history["cleanup_authorized"]


def test_disposable_benchmark_metrics_do_not_become_final_results(tmp_path):
    repo, campaign, _ = fixture(tmp_path)
    write(repo, campaign + "/benchmark.json", dict(models={"candidate": {
        "metrics": {"events": 5000000, "accuracy": .999}}}, passed=True))
    history = collect(repo)
    assert len(history["models"]) == 1
    assert history["models"][0]["metrics"]["accuracy"] == .863


def test_content_hash_verification_is_only_a_metadata_check():
    value = dict(passed=True)
    value["content_hash"] = C.sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
    assert C.content_hash_status(value) == "verified"
    value["passed"] = False
    assert C.content_hash_status(value) == "MISMATCH"
    assert C.content_hash_status({}) == "not_present"


def test_continuation_metadata_is_preserved_even_with_no_live_generation(tmp_path):
    repo, campaign, run = fixture(tmp_path)
    write(repo, run + "/restart_index.json", dict(latest=None))
    write(repo, run + "/stops/1430000.json", dict(reason="time_limit", step=20))
    write(repo, run + "/fallback_00000001.json", dict(reason="incomplete_write"))
    history = collect(repo)
    names = {row["path"] for row in history["files"]}
    assert run + "/stops/1430000.json" in names
    assert run + "/fallback_00000001.json" in names
    assert not history["warnings"]


def test_total_cap_and_missing_scheduler_cannot_imply_cleanup_readiness(tmp_path):
    repo, _, _ = fixture(tmp_path)
    history = collect(repo, total_limit=5)
    assert history["files"] == [] and history["warnings"]
    assert not history["cleanup_authorized"]
    assert not history["metadata_capture_complete_within_scope"]
    assert history["warning_counts"]["total_byte_limit"] == len(history["warnings"])


def test_scientific_results_are_captured_before_large_benchmarks(tmp_path):
    repo, campaign, run = fixture(tmp_path)
    # This campaign sorts before the scientific results alphabetically. In v1
    # its benchmark exhausted the shared budget and starved later reports.
    large = write(repo, "checkpoints/part_aaa/old/benchmark.json", dict(padding="x" * 10000))
    history = collect(repo, total_limit=5000)
    names = {row["path"] for row in history["files"]}
    assert campaign + "/production/reports/report.json" in names
    assert run + "/validation/check_50.json" in names
    assert large.relative_to(repo).as_posix() not in names
    assert history["warning_counts"] == {"total_byte_limit": 1}
    assert history["metadata_capture_complete_within_scope"] is False
    overview = (repo / "diagnostics/archive/OVERVIEW.md").read_text(encoding="utf-8")
    assert "total_byte_limit: 1" in overview


def test_standalone_diagnostic_json_is_preserved_without_directory_warning(tmp_path):
    repo, _, _ = fixture(tmp_path)
    diagnostic = write(repo, "diagnostics/scalar_vector_22222490_22224052.json", dict(
        execution="actual_cuda", all_comparisons_passed=False, authorizes_training=False))
    history = collect(repo)
    relative = diagnostic.relative_to(repo).as_posix()
    assert any(row["path"] == relative for row in history["files"])
    assert history["warnings"] == []


def test_default_limits_cover_observed_large_diagnostics():
    assert C.PER_FILE_LIMIT >= 76883183
    assert C.TOTAL_LIMIT == 2 * 2**30
    assert C.TOTAL_LIMIT >= C.PER_FILE_LIMIT


def test_date_filter_uses_actual_end_not_job_start():
    columns = ["123", "candidate", "tigris", "COMPLETED", "0:0", "2026-11-01T00:00:00",
               "2026-11-02T00:00:00", "2026-12-01T01:00:00", "100", "/home/run", "tigris"]
    row = C.parse_accounting("|".join(columns))[0]
    assert C.in_window(row["End"], "2026-11-25", "2026-12-17")
    assert not C.in_window(row["Start"], "2026-11-25", "2026-12-17")
    assert not C.in_window("2026-12-17T00:00:00", "2026-11-25", "2026-12-17")
    assert not C.in_window("Unknown", "2026-11-25", "2026-12-17")
    with pytest.raises(ValueError):
        C.parse_accounting("truncated|row")


def test_scheduler_calls_are_bounded_read_only_and_single_per_controller(monkeypatch):
    calls = []
    class Result:
        returncode = 0
        stderr = ""
        stdout = ""
    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["timeout"] <= 45 and kwargs["check"] is False
        assert argv[0] in ("sacct", "squeue")
        assert "--state" not in argv and "--truncate" not in argv
        result = Result()
        if argv[0] == "squeue":
            result.stdout = "1432347|evrel_solver_eff_diag|PENDING|/home/run|/home/run/worker.sh\n"
        return result
    monkeypatch.setattr(C.subprocess, "run", run)
    result = C.capture_scheduler("2026-11-25", "2026-12-17", "UTC", "fixture")
    assert result["complete"] and len(calls) == 2
    assert result["queue"][0]["job_id"] == "1432347"


def test_report_shapes_and_test_labels():
    metric = dict(task=dict(run_id="X"), metrics=dict(events=5000000, accuracy=.8))
    for value in (dict(model=metric), dict(models=[metric]), dict(models={"X": metric}), metric):
        rows = list(C.extract_models(value))
        assert len(rows) == 1 and not rows[0][2]
    assert list(C.extract_models(dict(models=[metric], independent_test=True)))[0][2]


def test_existing_symlink_and_escape_outputs_are_refused(tmp_path):
    repo, campaign, _ = fixture(tmp_path)
    with pytest.raises(ValueError):
        C.collect(repo, tmp_path / "outside", since="2026-11-25", until="2026-12-17", tz_name="UTC")
    link = repo / campaign / "summary.json"
    try:
        link.symlink_to(repo / campaign / "benchmark.json")
    except OSError:
        pytest.skip("symlink creation unavailable")
    history = collect(repo)
    assert any("symlink" in row for row in history["warnings"])
    assert all(row["path"] != link.relative_to(repo).as_posix() for row in history["files"])
