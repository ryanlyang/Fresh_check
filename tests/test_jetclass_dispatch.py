"""DAG, storage, accounting and scheduling test doubles. Never call a real scheduler."""

import io
import shlex
import tarfile
from pathlib import Path

import numpy as np
import pytest

from jetclass_embedding_distillation import benchmark as bench
from jetclass_embedding_distillation import queue as q
from jetclass_embedding_distillation import release
from jetclass_embedding_distillation import schedule as sc
from jetclass_embedding_distillation.report import interval, ratio, sorted_scores, survivors, weights
from jetclass_embedding_distillation.spec import ROWS, SPEC, TARGETS, digest


def config(tmp_path):
    return dict(
        output=str(tmp_path),
        spec=digest(SPEC),
        user="owner",
        cluster="sporc",
        qos="normal",
        account="example",
        limit_min=1440,
        windows=[],
        scratch=str(tmp_path / "scratch"),
    )


def test_independent_dag(tmp_path):
    graph = sc.plan(config(tmp_path))
    assert len(graph) == 62
    assert all("--test-only" in t["request"] for t in graph)
    for t in graph:
        if t["gpus"]:
            assert f"--gres=gpu:a100:{t['gpus']}" in t["request"]
    assert sc.ready({}, {}, False) == ["prepare"]
    assert set(sc.ready({"prepare", "mini"}, {}, False)) == {"replay", "shapes"}
    assert sc.ready(set(sc.QUALIFICATION), {}, False) == []
    assert set(sc.ready(set(sc.QUALIFICATION), {}, True)) == {
        "trees",
        "bench-P0",
        "bench-P",
        "bench-S",
        "bench-L0",
    }
    for name in ROWS:
        if TARGETS[name]:
            assert set(sc.DAG["bench-" + name].parents) == {
                "review",
                *("bank-" + k for k in TARGETS[name]),
            }
        assert sc.DAG["train-" + name].parents == ("dispatch-" + name,)
        assert sc.DAG["evaluate-" + name].parents == ("train-" + name,)
    assert sc.DAG["report"].parents == tuple("evaluate-" + n for n in ROWS)


def test_maintenance():
    assert sc.wall_seconds("2-12:30:00") == 217800
    assert sc.wall_seconds("UNLIMITED") is None
    assert sc.slot(sc.DAG["train-P0"], 1440, [[7200, 10800]], 0) == (0, 115, 7200)
    assert sc.slot(sc.DAG["train-P0"], 1440, [[7200, 10800]], 6000) == (11100, 1440, None)
    assert sc.slot(sc.DAG["train-P0"], 1440, [[7200, 10800]], 8100) == (11100, 1440, None)
    assert sc.slot(sc.DAG["prepare"], 1440, [[7200, 10800]], 0) == (11100, 240, None)
    with pytest.raises(ValueError):
        sc.maintenance(["2027-01-01T08:00/2027-01-01T12:00"])
    with pytest.raises(ValueError):
        sc.slot(sc.DAG["prepare"], 60, [], 0)


def test_release(tmp_path):
    shell = release.remote_command()
    assert "check --output /home/" in shell and "\\" not in shell and "sbatch" not in shell
    data = release.archive()
    assert len(data) < 2**20
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        names = archive.getnames()
        assert all(not x.startswith("/") and ".." not in Path(x).parts for x in names)
        archive.extractall(tmp_path, filter="data")
    release.verify_source(tmp_path, release.closure())
    assert set(names) == set(release.closure())
    assert not any(x.startswith(("lgatr/", "checkpoints/")) for x in names)
    (tmp_path / "extra.py").write_text("print(1)")
    with pytest.raises(ValueError):
        release.verify_source(tmp_path, release.closure())


def fake_cluster(monkeypatch):
    calls = []
    monkeypatch.setattr(
        q,
        "scheduler",
        lambda *x: dict(user="owner", cluster="sporc", qos="normal", limit_min=1440, max_submit=""),
    )

    def submit(argv):
        calls.append(argv)
        return str(100000 + len(calls))

    monkeypatch.setattr(q, "command", submit)
    return calls


def finish(tmp_path, config, key):
    e = q.ledger(tmp_path, config)["active"][key]
    q.finish(tmp_path, config, key, e["id"], e["token"], True, {})


def test_dispatch_is_idempotent_and_stops_for_release(tmp_path, monkeypatch):
    calls = fake_cluster(monkeypatch)
    cfg = q.start(config(tmp_path))
    for k in ("prepare", "mini"):
        assert len(q.dispatch(tmp_path, cfg)) == 1
        assert q.dispatch(tmp_path, cfg) == []
        with pytest.raises(ValueError):
            q.claim(cfg, tmp_path, k, "bad", "1")
        finish(tmp_path, cfg, k)
    assert len(q.dispatch(tmp_path, cfg)) == 2
    finish(tmp_path, cfg, "shapes")
    assert not q.dispatch(tmp_path, cfg)
    finish(tmp_path, cfg, "replay")
    assert len(q.dispatch(tmp_path, cfg)) == 1
    finish(tmp_path, cfg, "review")
    assert not q.dispatch(tmp_path, cfg)
    assert len(calls) == 10 and all("--test-only" in req for req in calls[::2])
    with pytest.raises(ValueError):
        q.start(config(tmp_path))


@pytest.mark.parametrize("keep_comment", [True, False])
def test_uncertain_acknowledgement(tmp_path, monkeypatch, keep_comment):
    calls = fake_cluster(monkeypatch)
    cfg = q.start(config(tmp_path))

    def lose(argv):
        calls.append(argv)
        if "--test-only" not in argv:
            raise TimeoutError("link closed after submission")
        return ""

    monkeypatch.setattr(q, "command", lose)
    with pytest.raises(TimeoutError):
        q.dispatch(tmp_path, cfg)
    assert not q.dispatch(tmp_path, cfg) and len(calls) == 2
    e = q.ledger(tmp_path, cfg)["active"]["prepare"]
    assert "id" not in e
    monkeypatch.setattr(q, "command", lambda *a: "23|other|jc-prepare|bad|FAILED")
    with pytest.raises(ValueError):
        q.reconcile(tmp_path, cfg, "prepare", "23")
    comment = "jc-" + e["token"] if keep_comment else ""
    line = "" if keep_comment else shlex.join(["/usr/bin/sbatch", *e["command"][1:]])
    row = f"23|owner|jc-prepare-{e['token'][:8]}|example|tier3|FAILED|1:0|{comment}|{line}"
    monkeypatch.setattr(q, "command", lambda *a: row)
    q.reconcile(tmp_path, cfg, "prepare", "23")
    active = q.ledger(tmp_path, cfg)["active"]["prepare"]
    assert active["id"] == "23"
    assert active["accounting"]["matched_by"] == ("Comment" if keep_comment else "SubmitLine")
    q.reconcile(tmp_path, cfg, "prepare", "23", failed=True)
    assert not q.ledger(tmp_path, cfg)["active"]


@pytest.mark.parametrize(("fault", "reason"), [
    ("no record", "one allocation"), ("duplicate", "one allocation"),
    ("different id", "JobIDRaw"), ("other user", "User"), ("different job", "JobName"),
    ("other account", "Account"), ("other partition", "Partition"),
    ("foreign comment", "conflicting Comment"), ("empty", "missing both"),
    ("similar token", "SubmitLine"), ("dependency", "SubmitLine"),
    ("other executable", "SubmitLine"), ("altered path", "SubmitLine"),
])
def test_accounting_rejects_unrelated_or_incomplete_records(tmp_path, monkeypatch, fault, reason):
    cfg = config(tmp_path)
    token = "03e64fc6cb6c531f62a3b726"
    job = "22274546"
    argv = sc.request(cfg, sc.DAG["replay"], token, 180, dependency=["22274365"])
    entry = dict(id=job, token=token, command=argv)
    line = shlex.join(argv)
    row = f"{job}|owner|jc-replay-{token[:8]}|example|tier3|FAILED|1:0||{line}"
    foreign = token[:8] + "0" * 16
    record = {
        "no record": "",
        "duplicate": row + "\n" + row,
        "different id": row.replace(job, "123"),
        "other user": row.replace("owner", "another"),
        "different job": row.replace("jc-replay-", "jc-prepare-"),
        "other account": row.replace("example", "other"),
        "other partition": row.replace("tier3", "tier4"),
        "foreign comment": row.replace("||", f"|jc-{foreign}|"),
        "empty": row.removesuffix(line),
        "similar token": row.replace(token, foreign),
        "dependency": row.replace("22274365", "22274360"),
        "other executable": row.replace("sbatch", "srun"),
        "altered path": row.replace("run.sh", "different.sh"),
    }[fault]
    monkeypatch.setattr(q, "command", lambda args: record)
    with pytest.raises(ValueError, match=reason):
        q.accounting_record(cfg, "replay", job, entry)


def test_partial_chain_not_repeated(tmp_path, monkeypatch):
    calls = fake_cluster(monkeypatch)
    cfg = q.start(config(tmp_path))
    state = q.ledger(tmp_path, cfg)
    state["complete"] = {"prepare": {}, "mini": {}}
    q.publish(tmp_path, state)

    def partial(argv):
        calls.append(argv)
        if len(calls) == 4:
            raise TimeoutError
        return "222"

    monkeypatch.setattr(q, "command", partial)
    with pytest.raises(TimeoutError):
        q.dispatch(tmp_path, cfg)
    current = q.ledger(tmp_path, cfg)
    assert current["active"]["shapes"]["id"] == "222" and "id" not in current["active"]["replay"]
    assert not q.dispatch(tmp_path, cfg) and len(calls) == 4


def test_all_slurm_transitions_and_one_continuation(tmp_path, monkeypatch):
    calls = fake_cluster(monkeypatch)
    cfg = q.start(config(tmp_path))
    monkeypatch.setattr(q, "planned_minutes", lambda root, task: (task.minutes, 900))
    paused = False
    while True:
        q.dispatch(tmp_path, cfg)
        assert not q.dispatch(tmp_path, cfg)
        state = q.ledger(tmp_path, cfg)
        if not state["active"]:
            if state["authorized"]:
                break
            assert set(state["complete"]) == set(sc.QUALIFICATION)
            state["authorized"] = {"review": "fake-approval"}
            q.publish(tmp_path, state)
            continue
        for key, e in state["active"].items():
            q.claim(cfg, tmp_path, key, e["token"], e["id"])
            if key == "train-P1" and not paused:
                q.finish(tmp_path, cfg, key, e["id"], e["token"], False, {})
                paused = True
            else:
                finish(tmp_path, cfg, key)
    assert set(state["complete"]) == set(sc.DAG)
    assert len(state["history"]) == 63 and len(calls) == 126
    assert len({e["token"] for e in state["history"]}) == 63


def test_no_submission_in_preflight(tmp_path, monkeypatch):
    calls = fake_cluster(monkeypatch)
    assert q.preflight(config(tmp_path)) == len(calls) > 4
    assert all(c[0] == "sbatch" and "--test-only" in c for c in calls)


def mock_raw():
    modes = {}
    for mode in ("packed", "ram"):
        modes[mode] = [
            dict(
                rank=i,
                name="L3",
                mode=mode,
                order=str(i),
                memory=dict(
                    allocated=8 * 2**30,
                    reserved=9 * 2**30,
                    capacity=40 * 2**30,
                    process_peak=2**30,
                    gpu_process_sample=9 * 2**30,
                    gpu_peak_estimate=10 * 2**30,
                    gpu="test A100",
                ),
                raw_seconds_per_100=[2.0] * 21,
                train_s=42.0,
                replay_s=19.0,
                witness=str(i),
                skipped=[1],
                start_s=15.0,
                preload_s=12.0,
                target_wait_s={"G": 0.01, "P": 0.1},
                checkpoint_s=1.0,
                checkpoint_bytes=1024,
                validation=None if i else dict(order="v", batches=128, seconds=2.0),
                workers_stopped=True,
                worker_peak=100,
                shutdown_s=0.5,
            )
            for i in (0, 1)
        ]
    return dict(name="L3", ranks=modes, memory_gib=256, limit_min=1440, trees_s=0.0)


def test_adjudication():
    raw = mock_raw()
    assert bench.adjudicate(raw)["mode"] == "packed"
    for r in raw["ranks"]["packed"]:
        r["raw_seconds_per_100"] = [3.0] * 21
        r["train_s"] = 63.0
    assert bench.adjudicate(raw)["mode"] == "ram"
    raw["ranks"]["ram"][1]["order"] = "wrong"
    with pytest.raises(ValueError):
        bench.adjudicate(raw)


@pytest.mark.parametrize(
    "change",
    [
        {"workers_stopped": False},
        {"checkpoint_bytes": 10**10},
        {"skipped": []},
        {"raw_seconds_per_100": [1.0]},
    ],
)
def test_bad_evidence(change):
    raw = mock_raw()
    raw["ranks"]["ram"][1].update(change)
    with pytest.raises(ValueError):
        bench.adjudicate(raw)


def test_multiplicity_bootstrap_matches_expansion():
    rng = np.random.default_rng(831)
    scores = rng.integers(-3, 4, size=(300, 10)).astype("f4")
    rows = np.arange(300).reshape(10, 30)
    prepared = sorted_scores(scores, rows)
    for b in range(12):
        for c in range(1, 10):
            s, q = weights(30, b, c), weights(30, b, 0)
            z = scores[:, c].astype(float) - scores[:, 0].astype(float)
            signal = np.sort(np.repeat(z[rows[c]], s))
            background = np.repeat(z[rows[0]], q)
            cuts = [0.3, 0.5, 0.99, 0.995]
            actual = list(survivors(prepared[c], s, q, cuts))
            assert actual == [int((background >= signal[-int(np.ceil(f * 30))]).sum()) for f in cuts]
    assert ratio(0, 8) is None and ratio(4, 0) is None and ratio(4, 8) == 100
    assert interval([1] * 94 + [np.nan] * 6, 1)["percentile_95"] is None
    assert interval([1] * 95 + [np.nan] * 5, 1)["percentile_95"] == [1.0, 1.0]
    assert interval([1] * 100, None)["percentile_95"] is None


def test_scheduler_resolves_tightest_limit(monkeypatch):
    def query(args):
        if args[:3] == ["scontrol", "show", "config"]:
            return "ClusterName = example"
        if args[:3] == ["scontrol", "show", "partition"]:
            return "PartitionName=tier3 State=UP MaxTime=7-00:00:00"
        if "assoc" in args:
            return "|general|general|3-00:00:00\ntier3|gpu|gpu,gpu-alt|2-00:00:00"
        if "qos" in args:
            return "gpu|1-12:00:00|gres/gpu=4|8|13"
        if args[0] == "sinfo":
            return "36|340000|gpu:a100:2\n36|380000|gpu:a100:4\n36|380000|gpu:v100:4"
        raise AssertionError(args)

    monkeypatch.setattr(q, "command", query)
    actual = q.scheduler("example")
    assert actual["qos"] == "gpu" and actual["max_submit"] == "13"
    assert actual["limit_min"] == 2160 and actual["eligible_nodes"] == 2
    with pytest.raises(ValueError):
        q.scheduler("example", "general")


def test_release_checks_review_and_scratch(tmp_path, monkeypatch):
    from jetclass_embedding_distillation import worker

    fake_cluster(monkeypatch)
    cfg = q.start(config(tmp_path))
    with pytest.raises(ValueError, match="Qualification"):
        q.authorize(tmp_path, cfg, 1000)
    for key in sc.QUALIFICATION:
        q.dispatch(tmp_path, cfg)
        finish(tmp_path, cfg, key)
    campaign = dict(scratch_estimate_bytes=12 * q.GIB)
    monkeypatch.setattr(worker, "stores", lambda *args: (None, None, campaign, None))
    monkeypatch.setattr(worker, "review_mini", lambda *args: dict(changed=True))
    with pytest.raises(ValueError, match="evidence"):
        q.authorize(tmp_path, cfg, 40)
    monkeypatch.setattr(worker, "review_mini", lambda *args: {})
    with pytest.raises(ValueError, match="temporary"):
        q.authorize(tmp_path, cfg, 11)
    checks = []
    monkeypatch.setattr(q, "require_space", lambda p, n: checks.append((p, n)))
    q.authorize(tmp_path, cfg, 12)
    assert checks == [(tmp_path / "scratch", 12 * q.GIB)]
    assert q.ledger(tmp_path, cfg)["authorized"]["scratch_gib"] == 12
    with pytest.raises(ValueError):
        q.authorize(tmp_path, cfg, 12)


@pytest.mark.parametrize("action", ["qualify", "release", "resume", "retry", "repair", "windows"])
def test_cli_writes_need_explicit_review(action, monkeypatch):
    from jetclass_embedding_distillation.__main__ import main

    calls = fake_cluster(monkeypatch)
    with pytest.raises(ValueError, match="reviewed"):
        main([action])
    assert not calls


def test_account_quota_partial_wave(tmp_path, monkeypatch):
    cfg = q.start(config(tmp_path))
    calls = fake_cluster(monkeypatch)
    for k in ("prepare", "mini"):
        q.dispatch(tmp_path, cfg)
        finish(tmp_path, cfg, k)
    monkeypatch.setattr(
        q, "scheduler", lambda *args: dict(user="owner", cluster="sporc", limit_min=1440, max_submit="2")
    )
    submit = q.command
    monkeypatch.setattr(q, "command", lambda a: "5567|normal" if a[0] == "squeue" else submit(a))
    assert [key for key, job in q.dispatch(tmp_path, cfg)] == ["shapes"]
    monkeypatch.setattr(
        q, "command", lambda a: "5567|normal\n5568|normal" if a[0] == "squeue" else submit(a)
    )
    with pytest.raises(ValueError, match="quota full"):
        q.dispatch(tmp_path, cfg)
    assert len(calls) == 6
