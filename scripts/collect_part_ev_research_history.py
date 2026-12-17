#!/usr/bin/env python3
"""Archive JetClass result metadata before a separate storage cleanup review.

Standard library only. Never loads tensors, predictions or datasets, imports a
campaign, calls its audit/evaluation code, deletes files, or changes a job.
Stored metadata is evidence of what was reported, not a fresh payload audit.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fnmatch
import getpass
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
from zoneinfo import ZoneInfo


SCHEMA = "part_ev_research_metadata_archive_v2"
PER_FILE_LIMIT = 128 * 2**20
TOTAL_LIMIT = 2 * 2**30
PROTECTED = (
    "checkpoints/part_ev_latent_forest/forest_gh200_s101_hostsamplerfix1",
    "checkpoints/part_ev_scalar_vector/scalar_vector_s101_overflow_logpathfix1",
    "checkpoints/part_ev_particle_field_stem_classifier/stem_classifier_fp32_s101_inferenceaudit1",
    "checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1",
    "diagnostics/relational_gh200_scaling_1431309_v2",
    "diagnostics/relational_solver_efficiency_1431309_v1",
    "diagnostics/relational_solver_efficiency_1431309_v2",
    "checkpoints/part_ev_layerwise_ddp/layerwise_2g_20261029T162243Z",
)
PRUNE = {
    "source", "probes", "logs", "__pycache__", ".git", "compiler_cache",
    "predictions", "prediction_chunks", "datasets", "downloads", "test",
    "full_test", "independent_test", "test20m", "test_20m",
}
NAMES = {
    "campaign.json", "experiment_spec.json", "launch.json", "production.json",
    "summary.json", "benchmark.json", "training_complete.json",
    "evaluation_complete.json", "restart_index.json", "metrics.json",
    "optimizer.json", "source_manifest.json", "input_quality.json",
    "locked_checkpoints.json", "history.json", "validation_history.json",
    "report.json", "report.md", "results.json", "complete.json",
    "declaration.json", "comparison.json",
}
PATTERNS = ("*_report.json", "*_report.md", "*submissions*.json", "*submission*.json", "fallback_*.json")
DIAGNOSTIC_PREFIXES = ("relational_", "particle_field_", "scalar_vector_", "latent_forest_")
ACCOUNT_FIELDS = (
    "JobIDRaw", "JobName", "Partition", "State", "ExitCode", "Submit",
    "Start", "End", "ElapsedRaw", "WorkDir", "Cluster",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def content_hash_status(value):
    if not isinstance(value, dict) or "content_hash" not in value:
        return "not_present"
    body = {k: v for k, v in value.items() if k != "content_hash"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return "verified" if sha(encoded) == value["content_hash"] else "MISMATCH"


def selected_metadata(path):
    name = path.name.lower()
    # Explicitly exclude independent-test output names, including aggregate files.
    if test_name(name):
        return False
    if path.suffix.lower() not in (".json", ".md"):
        return False
    return (name in NAMES or any(fnmatch.fnmatch(name, pat) for pat in PATTERNS)
            or (path.parent.name == "validation" and fnmatch.fnmatch(name, "check_*.json"))
            or (path.parent.name == "full_validation" and fnmatch.fnmatch(name, "file_*.json"))
            or (path.parent.name == "stops" and path.suffix == ".json")
            or (path.parent.name == "reports" and path.suffix == ".json")
            or fnmatch.fnmatch(name, "world_*_summary.json"))


def test_name(name):
    name = name.lower()
    return name.startswith(("test", "independent_test", "full_test")) or "_test" in name


def regular_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def safe_read(path, repo, limit):
    # No symlinks in either files or ancestors, no escapes or special files.
    if path.resolve(strict=True) != path.absolute():
        raise ValueError("symlink or noncanonical path")
    path.relative_to(repo)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("not a regular file")
    if before.st_size > limit:
        raise ValueError(f"metadata exceeds per-file limit ({before.st_size} bytes)")
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        if regular_identity(before) != regular_identity(opened):
            raise ValueError("file changed before read")
        data = handle.read(limit + 1)
        after = os.fstat(handle.fileno())
    if (len(data) > limit or regular_identity(before) != regular_identity(after)
            or regular_identity(before) != regular_identity(path.lstat())):
        raise ValueError("file changed during read")
    return data, before


def parse_accounting(text):
    rows = []
    for line in text.splitlines():
        fields = line.split("|")
        if not line.strip():
            continue
        if len(fields) != len(ACCOUNT_FIELDS):
            raise ValueError(f"expected {len(ACCOUNT_FIELDS)} accounting columns")
        rows.append(dict(zip(ACCOUNT_FIELDS, fields)))
    return rows


def in_window(stamp, since, until):
    return isinstance(stamp, str) and since <= stamp[:10] < until


def capture_scheduler(since, until, tz_name, label):
    fmt = "JobIDRaw,JobName%120,Partition,State%80,ExitCode,Submit,Start,End,ElapsedRaw,WorkDir%1024,Cluster"
    commands = {
        "sacct": ["sacct", "--user", getpass.getuser(), "-X", "-n", "-P",
                  "--starttime", since + "T00:00:00", "--endtime", until + "T00:00:00",
                  "--format", fmt],
        "squeue": ["squeue", "--me", "-h", "-o", "%i|%j|%T|%Z|%o"],
    }
    evidence = {"controller_label": label, "timezone": tz_name, "commands": {}}
    env = dict(os.environ, TZ=tz_name, SLURM_TIME_FORMAT="standard")
    for name, argv in commands.items():
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=45, env=env, check=False)
            evidence["commands"][name] = dict(argv=argv, returncode=result.returncode,
                stdout=result.stdout, stderr=result.stderr)
        except (OSError, subprocess.TimeoutExpired) as error:
            evidence["commands"][name] = dict(argv=argv, error=str(error))
    raw = evidence["commands"]["sacct"]
    try:
        evidence["jobs"] = parse_accounting(raw.get("stdout", "")) if raw.get("returncode") == 0 else []
    except ValueError as error:
        evidence["parse_error"] = str(error)
        evidence["jobs"] = []
    evidence["recently_ended_jobs"] = [r for r in evidence["jobs"] if in_window(r["End"], since, until)]
    evidence["queue"] = []
    for line in evidence["commands"]["squeue"].get("stdout", "").splitlines():
        fields = line.split("|", 4)
        if len(fields) == 5:
            evidence["queue"].append(dict(zip(("job_id", "name", "state", "workdir", "command"), fields)))
        elif line.strip():
            evidence["parse_error"] = "Malformed squeue row; retain raw output"
    evidence["complete"] = (all(r.get("returncode") == 0 for r in evidence["commands"].values())
                            and "parse_error" not in evidence)
    return evidence


def discovery_roots(repo):
    roots = []
    checkpoints = repo / "checkpoints"
    if checkpoints.is_dir():
        roots.extend(p for p in sorted(checkpoints.iterdir()) if p.name.startswith("part_"))
    diagnostics = repo / "diagnostics"
    if diagnostics.is_dir():
        roots.extend(p for p in sorted(diagnostics.iterdir()) if p.name.startswith(DIAGNOSTIC_PREFIXES))
    return roots


def metadata_paths(repo, warnings):
    for root in discovery_roots(repo):
        if root.is_symlink():
            warnings.append(f"Skipped symlink discovery root: {root.relative_to(repo)}")
            continue
        if root.is_file() and root.parent.name == "diagnostics":
            if root.suffix == ".json" and not test_name(root.name):
                yield root
            continue
        if not root.is_dir():
            warnings.append(f"Skipped non-directory discovery root: {root.relative_to(repo)}")
            continue
        def walk_error(error):
            warnings.append(f"Directory traversal failed: {error}")
        for base, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
            base = Path(base)
            if len(base.relative_to(root).parts) > 12:
                warnings.append(f"Depth limit: {base.relative_to(repo)}")
                dirs[:] = []
                continue
            keep = []
            for name in sorted(dirs):
                p = base / name
                if p.is_symlink():
                    warnings.append(f"Skipped symlink directory: {p.relative_to(repo)}")
                elif name.lower() not in PRUNE and not test_name(name):
                    keep.append(name)
            dirs[:] = keep
            for name in sorted(files):
                p = base / name
                if selected_metadata(p):
                    yield p


def capture_priority(path, repo):
    """Scientific results precede bulky disposable benchmark/diagnostic JSON."""
    relative = path.relative_to(repo)
    if relative.parts[0] == "diagnostics" or path.name == "benchmark.json":
        tier = 2
    elif ("report" in path.name or path.parent.name == "validation"
            or (path.parent.name == "full_validation" and path.name == "metrics.json")
            or path.name in ("training_complete.json", "evaluation_complete.json", "results.json")):
        tier = 0
    else:
        tier = 1
    try:
        size = path.lstat().st_size
    except OSError:
        size = 0  # safe_read records the actual error; sorting cannot hide a file.
    return tier, size, relative.as_posix()


def warning_category(message):
    for text, category in (
        ("total metadata byte limit exceeded", "total_byte_limit"),
        ("metadata exceeds per-file limit", "per_file_byte_limit"),
        ("free-space reserve reached", "free_space_reserve"),
        ("content_hash MISMATCH", "stored_content_hash_mismatch"),
        ("symlink", "symlink_excluded"),
        ("Excluded explicitly marked test aggregate", "test_aggregate_excluded"),
        ("Scheduler capture", "scheduler_capture"),
    ):
        if text in message:
            return category
    return "other_coverage_error"


def warning_counts(messages):
    return dict(Counter(warning_category(message) for message in messages))


def campaign_for(relative):
    parts = Path(relative).parts
    if parts[0] == "diagnostics":
        return "/".join(parts[:2])
    # Some older families are campaigns themselves (runs/reports at family root).
    markers = {"runs", "reports", "selection", "production", "validation", "full_validation"}
    if len(parts) <= 3 or parts[2] in markers:
        return "/".join(parts[:2])
    return "/".join(parts[:3])


def extract_models(value, pointer="$", inherited_test=False):
    if not isinstance(value, dict):
        return
    test = inherited_test or value.get("independent_test") is True or value.get("population") in (
        "official_test_20M", "independent_test", "test")
    if isinstance(value.get("metrics"), dict) and "accuracy" in value["metrics"]:
        yield pointer, value, test
        return
    for key in ("model", "models", "controls"):
        child = value.get(key)
        if isinstance(child, list):
            for index, row in enumerate(child):
                yield from extract_models(row, f"{pointer}.{key}[{index}]", test)
        elif isinstance(child, dict):
            if "metrics" in child:
                yield from extract_models(child, f"{pointer}.{key}", test)
            else:
                for name, row in child.items():
                    yield from extract_models(row, f"{pointer}.{key}.{name}", test)


def brief_model(record, pointer, value, independent_test):
    metrics = value["metrics"]
    training = value.get("training", {})
    if not isinstance(training, dict):
        training = {}
    state = training.get("state", training)
    if not isinstance(state, dict):
        state = {}
    task = value.get("task", training.get("task", {}))
    if not task:
        parts = record["path"].split("/")
        if "runs" in parts:
            i = parts.index("runs")
            task = {"run_id": parts[i + 1], "seed_directory": parts[i + 2]}
    events = metrics.get("events", metrics.get("num_events"))
    population = ("independent_test_EXCLUDED" if independent_test else
                  "full_validation_5M_reported" if events == 5000000 else
                  "selection_check_1280000" if events == 1280000 else "other_or_unknown_population")
    return dict(campaign=campaign_for(record["path"]), path=record["path"], pointer=pointer,
        task=task, population=population, metrics=metrics,
        selected_check=value.get("best_check", value.get("selected_check", state.get("best_check"))),
        attempts=state.get("step"), committed_checks=state.get("validated_checks", state.get("validated_epochs")),
        checkpoint_sha256=value.get("checkpoint_sha256", state.get("best_checkpoint_sha256")),
        validation_checks=value.get("validation_checks", value.get("checks", [])),
        training_source=value.get("training_source"), stored_report_hash=record["content_hash_status"],
        mtime=record["mtime"], recent_metadata=record["recent_metadata"],
        report_claim=value.get("status", value.get("complete")), independent_test=independent_test)


def escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def display(value, percent=False):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{100 * value:.4f}%" if percent else f"{value:.7g}"
    return "--"


def overview(history):
    scheduler = history["scheduler"]
    lines = ["# Recent JetClass research record", "",
        f"Collection: {history['collected_at']}; controller: {history['controller_label']}.", "",
        f"Window: {history['since']} inclusive to {history['until_exclusive']} exclusive "
        f"({history['timezone']}). Metadata snapshot only; no checkpoint, prediction or dataset payload audit.", "",
        "No cleanup is authorized by this archive. Keep both an off-home copy and the original "
        "required source/checkpoint/proof files until a separate dependency review.", "",
        f"Captured {len(history['files'])} metadata files; {len(history['warnings'])} coverage/integrity warnings. "
        f"Scheduler capture complete: {scheduler.get('complete', False)}. "
        "Accounting covers this controller only; SPORC must be checked separately if it shares this home.", "",
        "The date of a stored file is only a discovery proxy. Actual job End times are listed "
        "separately. Reports can reuse older controls; paths/pointers identify duplicate appearances.", "",
        "## Stored evaluation results", "",
        "These rows include older reference metadata as context. A recorded 5M population does "
        "not authenticate completion or prove a matched comparison. The 5M validation population "
        "overlaps checkpoint selection. No automated architecture ranking or significance claim is made.", "",
        "| Campaign / model | Population | Accuracy | OVO AUC | OVR AUC | Selected check | Attempts / committed checks | Metadata |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for row in history["models"]:
        if row["independent_test"]:
            continue
        task = row["task"]
        name = task.get("run_id", task.get("architecture", "unknown")) if isinstance(task, dict) else str(task)
        metrics = row["metrics"]
        lines.append("| " + " | ".join(escape(x) for x in (
            row["campaign"] + " / " + name, row["population"], display(metrics.get("accuracy"), True),
            display(metrics.get("macro_auc_ovo")), display(metrics.get("macro_auc_ovr")),
            row["selected_check"], f"{row['attempts']} / {row['committed_checks']}",
            row["path"] + " " + row["pointer"])) + " |")
    if not history["models"]:
        lines.append("| No supported evaluation metadata found | -- | -- | -- | -- | -- | -- | -- |")
    lines += ["", "Full class-wise QCD rejection vectors, counts, achieved efficiencies, complete "
        "stored curves, checkpoint identities and provenance are retained in `history.json` and "
        "the verbatim metadata bundle. Missing metrics remain missing; no metrics are recomputed.", "",
        "## Training-time validation curves", "",
        "Selection maxima are descriptive and depend on the completed-check cutoff. A check "
        "means 20,000 attempted updates, not a dataset epoch. Do not compare unequal prefixes "
        "as finished experiments. Full per-check metadata is in the archive.", "",
        "| Run | Recorded checks | Best accuracy / check | Check 50 accuracy | Recent metadata? |",
        "| --- | ---: | --- | ---: | --- |"]
    for row in history["curves"]:
        lines.append("| " + " | ".join(escape(x) for x in (
            row["run"], row["recorded_checks"],
            display(row["best_accuracy"], True) + " / " + str(row["best_check"]),
            display(row["check_50_accuracy"], True), row["recent_metadata"])) + " |")
    lines += ["",
        "## Training records and operational outcomes", "",
        "Full-training completion claims, incomplete continuation state and benchmark/diagnostic "
        "outcomes are separate. A failed engineering/admission check is not a negative final "
        "classification result. A completed dispatcher is not completed training.", "",
        "| Campaign | Record | Recorded outcome | Attempts / checks | Recent metadata? |",
        "| --- | --- | --- | --- | --- |"]
    for row in history["outcomes"]:
        lines.append("| " + " | ".join(escape(x) for x in (
            row["campaign"], row["path"], row["outcome"],
            f"{row.get('attempts')} / {row.get('committed_checks')}", row["recent_metadata"])) + " |")
    lines += ["", "## Jobs ending inside the window", "",
        "All returned user allocations are retained, including failures. Job steps are not "
        "double-counted. Jobs outside the JetClass metadata scope need their own result collection.", "",
        "| Job | Name | State / exit | End | Working directory |",
        "| --- | --- | --- | --- | --- |"]
    for row in scheduler.get("recently_ended_jobs", []):
        lines.append("| " + " | ".join(escape(x) for x in (
            row["JobIDRaw"], row["JobName"], row["State"] + " / " + row["ExitCode"], row["End"], row["WorkDir"])) + " |")
    lines += ["", "## Protected current work", ""]
    lines += [f"- `{p}`" for p in history["protected_paths"]]
    lines += ["", "Every queued job's working directory and command is also protected pending "
        "dependency review; see `history.json`. Keep all four candidates' frozen source, "
        "benchmark proof banks, continuation generations, selected weights and required environment/data.", "",
        "## Coverage limitations", ""]
    if history["warnings"]:
        lines += ["Counts below summarize coverage warnings; every individual warning remains "
                  "in `history.json`. Missing metadata must be reviewed before cleanup.", ""]
        for category, count in warning_counts(history["warnings"]).items():
            lines.append(f"- {category}: {count}")
            examples = [w for w in history["warnings"] if warning_category(w) == category][:3]
            lines.extend(f"  - {escape(w)}" for w in examples)
    else:
        lines.append("- None encountered within the declared metadata scope.")
    lines += ["", "Comparisons require matching architecture identity, recipe, exposure, selection, "
        "population, metric definitions and runtime. The historical 86.3151% State-LW-EV "
        "selection maximum is not a full-5M score or a matched single-GH200 control. "
        "Keep preliminary prefixes, unknown outcomes and engineering failures distinct.", ""]
    return "\n".join(lines)


def collect(repo, output, *, since, until, tz_name="America/New_York", label="tigris",
            scheduler=None, per_file_limit=PER_FILE_LIMIT, total_limit=TOTAL_LIMIT,
            reserve_bytes=4 * 2**30):
    repo, output = Path(repo).absolute(), Path(output).absolute()
    if repo.resolve(strict=True) != repo:
        raise ValueError("Repository path must be canonical, without symlinks")
    output.relative_to(repo / "diagnostics")
    if output.exists() or output.parent.resolve(strict=True) != output.parent:
        raise ValueError("Output must be a new directory under canonical repo/diagnostics")
    datetime.strptime(since, "%Y-%m-%d")
    datetime.strptime(until, "%Y-%m-%d")
    if since >= until:
        raise ValueError("Require since < until (end exclusive)")
    tz = ZoneInfo(tz_name)
    warnings, models, outcomes, files, curves = [], [], [], [], {}
    if per_file_limit <= 0 or total_limit <= 0 or reserve_bytes < 0:
        raise ValueError("Require positive metadata limits and nonnegative reserve")
    scheduler = scheduler if scheduler is not None else capture_scheduler(since, until, tz_name, label)
    if not scheduler.get("complete"):
        warnings.append("Scheduler capture missing/failed: do not infer terminality from this archive.")
    if not (repo / "checkpoints").is_dir():
        warnings.append("No checkpoints directory: result collection is incomplete.")
    # Make a new owned directory only. Never overwrite an archive or campaign.
    output.mkdir()
    total = 0
    try:
        paths = sorted(metadata_paths(repo, warnings), key=lambda path: capture_priority(path, repo))
        with tarfile.open(output / "metadata.tar.gz", "w:gz") as archive:
            for path in paths:
                relative = path.relative_to(repo).as_posix()
                try:
                    data, info = safe_read(path, repo, per_file_limit)
                    if total + len(data) > total_limit:
                        raise ValueError("total metadata byte limit exceeded")
                    if shutil.disk_usage(output).free < reserve_bytes + len(data) + 8 * 2**20:
                        raise ValueError("free-space reserve reached")
                    value = json.loads(data) if path.suffix == ".json" else None
                    # Avoid treating historical test aggregates as development results.
                    if isinstance(value, dict) and (value.get("independent_test") is True
                            or value.get("population") in ("official_test_20M", "independent_test", "test")):
                        warnings.append(f"Excluded explicitly marked test aggregate: {relative}")
                        continue
                    status = content_hash_status(value)
                    stamp = datetime.fromtimestamp(info.st_mtime, tz).isoformat()
                    record = dict(path=relative, bytes=len(data), sha256=sha(data),
                        mtime=stamp, recent_metadata=in_window(stamp, since, until),
                        content_hash_status=status)
                    if status == "MISMATCH":
                        warnings.append(f"Stored content_hash MISMATCH: {relative}; no result authority")
                    if isinstance(value, dict):
                        # Disposable benchmark learning/timing arms are not final results.
                        evaluation_record = (path.name == "results.json"
                            or (path.name == "metrics.json" and path.parent.name == "full_validation")
                            or ("report" in path.name and not relative.startswith("diagnostics/")))
                        if evaluation_record:
                            for pointer, row, test in extract_models(value):
                                models.append(brief_model(record, pointer, row, test))
                        if path.parent.name == "validation" and path.name.startswith("check_"):
                            metric = value.get("metrics", value)
                            check, accuracy = value.get("check"), metric.get("accuracy")
                            if isinstance(check, int) and isinstance(accuracy, (int, float)):
                                run = path.parent.parent.relative_to(repo).as_posix()
                                curves.setdefault(run, []).append(dict(check=check, accuracy=accuracy,
                                    step=value.get("step"), path=relative, sha256=record["sha256"],
                                    recent_metadata=record["recent_metadata"], stored_hash=status))
                        name = path.name
                        diagnostic = relative.startswith("diagnostics/")
                        if (name in ("training_complete.json", "restart_index.json", "benchmark.json", "summary.json")
                                or (diagnostic and (name.endswith("summary.json") or name == "report.json"))):
                            state = value.get("state", value) if isinstance(value, dict) else {}
                            if name == "restart_index.json":
                                latest = value.get("latest")
                                state = latest.get("state", {}) if isinstance(latest, dict) else {}
                            if not isinstance(state, dict):
                                state = {}
                            summary = {k: value[k] for k in ("complete", "diagnostic_complete", "passed",
                                "authorizes_training", "error", "failures", "recommendation", "scope") if k in value}
                            outcomes.append(dict(campaign=campaign_for(relative), path=relative,
                                outcome=("training completion CLAIM" if name == "training_complete.json" else
                                         "continuation metadata" if name == "restart_index.json" else "operational/diagnostic")
                                        + ": " + json.dumps(summary, sort_keys=True),
                                attempts=state.get("step"), committed_checks=state.get("validated_checks", state.get("validated_epochs")),
                                recent_metadata=record["recent_metadata"], mtime=stamp))
                    entry = tarfile.TarInfo(relative)
                    entry.size, entry.mtime, entry.mode = len(data), int(info.st_mtime), 0o600
                    archive.addfile(entry, io.BytesIO(data))
                    total += len(data)
                    files.append(record)
                except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                    warnings.append(f"Not captured: {relative}: {type(error).__name__}: {error}")
        curve_rows = []
        for run, rows in sorted(curves.items()):
            rows.sort(key=lambda row: row["check"])
            best = max(rows, key=lambda row: row["accuracy"])
            curve_rows.append(dict(run=run, recorded_checks=len(rows),
                best_accuracy=best["accuracy"], best_check=best["check"],
                check_50_accuracy=next((row["accuracy"] for row in rows if row["check"] == 50), None),
                recent_metadata=any(row["recent_metadata"] for row in rows), checks=rows))
        history = dict(schema=SCHEMA, collected_at=datetime.now(timezone.utc).isoformat(),
            repo=str(repo), since=since, until_exclusive=until, timezone=tz_name,
            controller_label=label, cleanup_authorized=False, audit_level="stored metadata only; no payload authentication",
            scope="checkpoints/part_* plus named candidate diagnostic directories; no source/probes/logs/payloads",
            collector_sha256=file_sha(Path(__file__)),
            limits=dict(per_file_bytes=per_file_limit, total_bytes=total_limit, reserve_bytes=reserve_bytes),
            discovered_metadata_files=len(paths),
            metadata_capture_complete_within_scope=not warnings,
            warning_counts=warning_counts(warnings),
            metadata_bytes=total, files=files, models=models, outcomes=outcomes, curves=curve_rows,
            protected_paths=list(PROTECTED), scheduler=scheduler, warnings=warnings)
        (output / "history.json").write_bytes(json_bytes(history))
        (output / "OVERVIEW.md").write_text(overview(history), encoding="utf-8")
        sums = []
        for name in ("metadata.tar.gz", "history.json", "OVERVIEW.md"):
            sums.append(file_sha(output / name) + "  " + name)
        (output / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="ascii")
        return history
    except BaseException:
        # Do not delete even partial evidence. Make failure explicit for review.
        (output / "COLLECTION_FAILED.txt").write_text("Collection interrupted; this archive is incomplete.\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--since", default="2026-11-25")
    parser.add_argument("--until", default="2026-12-17", help="exclusive date")
    parser.add_argument("--timezone", default="America/New_York")
    parser.add_argument("--controller-label", default="tigris")
    parser.add_argument("--per-file-limit-mib", type=int, default=PER_FILE_LIMIT // 2**20)
    parser.add_argument("--total-limit-mib", type=int, default=TOTAL_LIMIT // 2**20)
    parser.add_argument("--accounting-only", action="store_true", help="capture a second controller without re-reading shared artifacts")
    args = parser.parse_args()
    if args.accounting_only:
        repo, output = args.repo.resolve(strict=True), args.output.absolute()
        output.relative_to(repo / "diagnostics")
        if output.exists() or output.parent.resolve(strict=True) != output.parent:
            raise ValueError("Require fresh canonical diagnostics output")
        datetime.strptime(args.since, "%Y-%m-%d")
        datetime.strptime(args.until, "%Y-%m-%d")
        if args.since >= args.until:
            raise ValueError("Require since < until")
        value = capture_scheduler(args.since, args.until, args.timezone, args.controller_label)
        output.mkdir()
        (output / "scheduler.json").write_bytes(json_bytes(value))
        print(json.dumps({"output": str(output), "scheduler_complete": value["complete"],
            "recently_ended_allocations": len(value["recently_ended_jobs"]), "cleanup_authorized": False}))
        return
    history = collect(args.repo, args.output, since=args.since, until=args.until,
                      tz_name=args.timezone, label=args.controller_label,
                      per_file_limit=args.per_file_limit_mib * 2**20,
                      total_limit=args.total_limit_mib * 2**20)
    print(json.dumps({"output": str(args.output), "metadata_files": len(history["files"]),
        "model_records": len(history["models"]), "warnings": len(history["warnings"]),
        "warning_counts": history["warning_counts"],
        "metadata_capture_complete_within_scope": history["metadata_capture_complete_within_scope"],
        "metadata_bytes": history["metadata_bytes"],
        "scheduler_complete": history["scheduler"]["complete"], "cleanup_authorized": False}))


if __name__ == "__main__":
    main()
