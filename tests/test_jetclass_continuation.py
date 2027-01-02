"""Cold-start parity and qualification inheritance with a simulated scheduler."""

import shlex
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jetclass_embedding_distillation import continuation as c
from jetclass_embedding_distillation import data, qualification, queue, release, runtime, worker
from jetclass_embedding_distillation.__main__ import main
from jetclass_embedding_distillation.artifacts import GIB, file_sha256, receipt, verified
from jetclass_embedding_distillation.spec import COUNTS, MINI, ROWS, SPEC, TARGETS, TEACHERS, digest


def test_replay_warmup_is_disposable(monkeypatch):
    real = qualification.make_fit
    warm = []
    calls = []
    old = torch.get_num_threads()
    torch.set_num_threads(2)

    def make(*args, **kwargs):
        model = real(*args, **kwargs)
        warm.append(model)
        return model

    def measured(name, device, options):
        assert len(warm) == 1 and warm[0].counter == 2
        assert all(p.grad is None for p in warm[0].parameters())
        calls.append(name)
        return qualification_real_cycle(name, device, options)

    monkeypatch.setattr(qualification, "make_fit", make)
    qualification_real_cycle = qualification.zero_cycle
    monkeypatch.setattr(qualification, "zero_cycle", measured)
    try:
        before = runtime.rng()
        results = qualification.replay_parity(torch.device("cpu"), {})
        after = runtime.rng()
        assert calls == ["P1", "L3"]
        assert before["python"] == after["python"] and torch.equal(before["cpu"], after["cpu"])
        assert np.array_equal(before["numpy"][1], after["numpy"][1])
        for name in calls:
            assert results[name]["lookahead_steps"] == 6
            assert tuple(results[name]["active"]) == TARGETS[name]
    finally:
        torch.set_num_threads(old)


def test_no_retry_of_measured_mismatch(monkeypatch):
    attempts = []

    def fail(name, *args):
        attempts.append(name)
        raise AssertionError("mismatch")

    class Warm:
        def to(self, device):
            return self

        def __call__(self, x):
            return (torch.ones(4, 10),)

    monkeypatch.setattr(qualification, "make_fit", lambda *a, **kw: Warm())
    monkeypatch.setattr(qualification, "zero_cycle", fail)
    with pytest.raises(AssertionError, match="mismatch"):
        qualification.replay_parity(torch.device("cpu"), {})
    assert attempts == ["P1"]


def shapes_fixture():
    rows = {}
    for name in ("G", "P", "S", "P0", "P1", "L0", "L1", "L3"):
        rows[name] = [
            dict(
                name=name, rank=rank, shape=[256, 128], amp=name != "G",
                forward_backward_s=1, inference_s=None if rank else 1,
                precision=dict(
                    predictions={k: "torch.float32" for k in TARGETS[name]},
                    logits="torch.float32" if name == "G" else "torch.float16",
                ),
                memory=dict(
                    allocated=1, reserved=2, gpu_peak_estimate=3, gpu_process_sample=3,
                    gpu="test A100", capacity=40 * GIB, process_peak=100,
                ),
            )
            for rank in (0, 1)
        ]
    return rows


def fake_inputs(scratch, campaign, options):
    ident = digest(["mini", campaign["identity"]])
    home = scratch / "mini"
    val = campaign["miniature"]["splits"]["val"]
    records = []
    for r in val["files"]:
        path = scratch / "mini-cache/trees/val" / (r["name"] + ".tree")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test tree")
        records.append(dict(name=r["name"], source=r["sha256"], moments=digest({}),
                            sha256=file_sha256(path)))
    trees = receipt(home / "trees/val/manifest.json", dict(
        identity=digest([ident, val["identity"], "T02_CA_fp64_v1"]), inventory=val["identity"],
        events=val["events"], split="val", files=records, stats={},
    ))
    completed = {}
    for name in ROWS:
        folder = home / "fits" / name
        folder.mkdir(parents=True)
        path = folder / "native-00000001.pt"
        path.write_bytes(name.encode())
        selection = dict(file=path.name, sha256=file_sha256(path), bytes=path.stat().st_size)
        index = receipt(folder / "committed.json", dict(
            campaign=ident, name=name, generations=[dict(selected=selection)],
        ))
        completed[name] = receipt(folder / "complete.json", dict(
            campaign=ident, name=name, selected=selection, index=index["digest"],
            initial=campaign["initial"][name]["native"], checks=[{}, {}], attempt=MINI.steps,
            successful=MINI.steps - 1,
            parents=dict(val=trees["digest"]) if name == "G" else {},
        ))["digest"]
    dist = receipt(home / "distributed.json", dict(
        campaign=ident, completed=completed, tests=[{}] * 8,
        restarts=[dict(name=n) for n in ("P1", "L3")],
        damage_rejected=list(TEACHERS), recovered=list(TEACHERS),
    ))
    shapes = receipt(home / "shapes.json", dict(identity=ident, rows=shapes_fixture(), options=options))
    return dist["digest"], shapes["digest"]


@pytest.fixture
def previous(tmp_path, monkeypatch):
    # Production validates the official file count. Use two 200-entry header stubs per class.
    monkeypatch.setattr(qualification, "check_inventory", lambda inv, full: data.check_inventory(inv))
    splits = {}
    for split in ("train", "val"):
        rows = []
        start = data.native.SPLITS[split][1].start
        for name in data.native.CLASSES:
            for i in (start, start + 1):
                path = tmp_path / f"{name}_{i:03d}.root"
                path.write_bytes(b"x")
                rows.append(dict(
                    name=path.name, path=str(path), size_bytes=1, mtime_ns=path.stat().st_mtime_ns,
                    num_entries=200, sha256=file_sha256(path),
                ))
        splits[split] = data.index_rows(rows, 200, split)
    inv = dict(splits=splits, identity=digest(splits))
    monkeypatch.setattr(release, "BASE", str(tmp_path))
    monkeypatch.setattr(c, "scratch_path", lambda cfg: cfg["output"] + "-scratch")
    files = release.closure()
    parent_files = {k: v for k, v in files.items() if not k.endswith("/continuation.py")}
    monkeypatch.setattr(c, "PARENT", digest(parent_files))
    source = tmp_path / ("jc-" + c.PARENT[:16])
    root = release.default_output()
    for path, manifest in ((source, parent_files), (root, files)):
        (path / "state").mkdir(parents=True)
        release.freeze(path, manifest)

    def cfg(folder, manifest):
        return dict(
            output=str(folder), scratch=str(folder) + "-scratch", user="test", cluster="cluster",
            environment={"torch": "pinned"}, data="jetclass", options={"backend": "sdpa"},
            compare_stage=False, account="example", qos="normal", files=manifest,
            spec=digest(SPEC), windows=[], limit_min=1440,
        )

    old = queue.start(cfg(source, parent_files))
    dest = cfg(root, files)
    campaign = receipt(source / "campaign.json", dict(
        config=old["digest"], spec=SPEC, inventory=inv, miniature=data.miniature(inv, 200),
        identity=digest([old["digest"], inv["identity"], digest(SPEC)]),
        initial={n: dict(native=n) for n in ROWS},
        graph_probe=[{}] * 10, scratch_estimate_bytes=GIB,
        data_tests=[
            dict(split=s, rank=r, workers=n, drained=dict(native=n*2, keyed=n*2, resumed=n*2))
            for s, r, n in (("train", 0, 1), ("train", 1, 1), ("val", 0, 2))
        ],
    ))
    previous_scratch = Path(old["scratch"])
    mini, shapes = fake_inputs(previous_scratch, campaign, old["options"])
    evidence = dict(prepare=dict(campaign=campaign["digest"]), mini=dict(proof=mini),
                    shapes=dict(proof=shapes))
    token = "aa1234567"
    for task, job in c.JOBS.items():
        state = queue.ledger(source, old)
        state["active"][task] = dict(id=job, token=token, task=task)
        queue.publish(source, state)
        queue.finish(source, old, task, job, token, True, evidence[task])
    state = queue.ledger(source, old)
    token = "03e64fc6cb6c531f62a3b726"
    argv = queue.request(old, queue.DAG["replay"], token, 180, dependency=[c.JOBS["mini"]])
    state["active"]["replay"] = dict(id=c.FAILED_REPLAY, token=token, command=argv)
    queue.publish(source, state)
    calls = []

    def command(cmd):
        if cmd[0] == "sacct":
            return (
                f"{c.FAILED_REPLAY}|test|jc-replay-{token[:8]}|example|tier3|FAILED|1:0||"
                + shlex.join(argv)
            )
        assert cmd[0] == "sbatch"
        calls.append(cmd)
        return str(888000 + len(calls))

    monkeypatch.setattr(queue, "command", command)
    monkeypatch.setattr(queue, "scheduler", lambda *args: dict(
        user="test", cluster="cluster", max_submit="", limit_min=1440,
    ))
    return SimpleNamespace(root=root, source=source, config=dest, old=old,
                           scratch=previous_scratch, calls=calls, revision=c.PARENT[:16])


def test_carry_forward_and_dispatch_only_replay(previous):
    p = previous
    snapshot = queue.ledger(p.source, p.old)
    c.continue_qualification(p.config, p.revision, publish=False)
    assert not (p.root / "launch.json").exists() and not Path(p.config["scratch"]).exists()
    assert not p.calls
    new = c.continue_qualification(p.config, p.revision, publish=True)
    assert new["reuse"]["launch"] == p.old["digest"]
    assert new["reuse"]["accounting"] == dict(
        matched_by="SubmitLine", state="FAILED", exit_code="1:0",
    )
    assert queue.ledger(p.source, p.old) == snapshot
    mini, prod, campaign, _ = worker.stores(p.root, new)
    assert prod.identity != verified(p.source / "campaign.json")["identity"]
    assert prod.identity == campaign["identity"] and not prod.home.exists()
    assert mini.identity == new["reuse"]["mini"]
    assert len(list(mini.home.rglob("*.pt"))) == 13
    assert not (mini.home / "replay.json").exists()
    assert not queue.ledger(p.root, new)["authorized"]
    assert queue.dispatch(p.root, new) == [["replay", "888002"]]
    assert queue.dispatch(p.root, new) == []
    assert len(p.calls) == 2 and "--test-only" in p.calls[0]
    assert "--gres=gpu:a100:1" in p.calls[1] and "replay" in p.calls[1]
    worker.check_parents(p.root, "replay", new, prod, mini)
    with pytest.raises(ValueError, match="Destination already"):
        c.continue_qualification(p.config, p.revision, publish=True)
    with pytest.raises(ValueError, match="Qualification"):
        queue.authorize(p.root, new, 1000)


def test_review_can_only_follow_new_replay_and_stops_before_production(previous):
    from jetclass_embedding_distillation.restart import finished

    p = previous
    cfg = c.continue_qualification(p.config, p.revision, publish=True)
    mini, prod, campaign, _ = worker.stores(p.root, cfg)

    def complete(task, evidence):
        entry = queue.ledger(p.root, cfg)["active"][task]
        queue.claim(cfg, p.root, task, entry["token"], entry["id"])
        queue.finish(p.root, cfg, task, entry["id"], entry["token"], True, evidence)

    assert queue.dispatch(p.root, cfg)[0][0] == "replay"
    dist = verified(mini.home / "distributed.json")
    evaluations = {}
    for name in ROWS:
        fit = finished(mini, name)
        evaluations[name] = receipt(mini.home / "evaluation" / name / "result.json", dict(
            name=name, campaign=mini.identity, selected=fit["selected"]["sha256"],
            replay=dict(parameters=COUNTS[name[0]]),
        ))["digest"]
    study = receipt(mini.home / "reports/study.json", dict(campaign=mini.identity, contrasts=[{}]*18))
    replay = receipt(mini.home / "replay.json", dict(
        identity=mini.identity, distributed=dist, report=study["digest"], evaluations=evaluations,
        parity_warmup=dict(model="P0", forwards=2, updates=0),
        zero_cycles={n: dict(active=list(TARGETS[n]), lookahead_steps=6) for n in ("P1", "L3")},
    ))
    complete("replay", {"proof": replay["digest"]})
    assert queue.dispatch(p.root, cfg)[0][0] == "review"
    worker.check_parents(p.root, "review", cfg, prod, mini)
    complete("review", worker.review_mini(mini, campaign, cfg))
    assert queue.dispatch(p.root, cfg) == []
    state = queue.ledger(p.root, cfg)
    assert set(state["complete"]) == set(queue.QUALIFICATION)
    assert not state["authorized"] and not state["active"]
    assert not prod.home.exists() and len(p.calls) == 4


@pytest.mark.parametrize("outcome", ["RUNNING|0:0", "COMPLETED|0:0", "FAILED|2:0", "FAILED|0:9"])
def test_failed_replay_requires_recorded_outcome(previous, monkeypatch, outcome):
    query = queue.command
    monkeypatch.setattr(queue, "command", lambda cmd: query(cmd).replace("FAILED|1:0", outcome))
    p = previous
    with pytest.raises(ValueError, match="expected FAILED 1:0"):
        c.continue_qualification(p.config, p.revision, publish=True)
    assert not p.calls and not Path(p.config["scratch"]).exists()
    assert not (p.root / "launch.json").exists()


@pytest.mark.parametrize("fault", ["file", "options", "source", "active", "receipt", "tree", "shapes"])
def test_refuse_partial_or_changed_qualification(previous, monkeypatch, fault):
    p = previous
    if fault == "file":
        (p.scratch / "mini/fits/P1/native-00000001.pt").write_bytes(b"wrong")
    elif fault == "options":
        p.config["options"] = {"backend": "xformers"}
    elif fault == "source":
        (p.source / "source/jetclass_embedding_distillation/worker.py").write_bytes(b"wrong")
    elif fault == "active":
        monkeypatch.setattr(queue, "command", lambda _: "other job")
    elif fault == "receipt":
        (p.source / "state/mini.json").write_text("{}")
    elif fault == "tree":
        next((p.scratch / "mini-cache/trees/val").glob("*.tree")).write_bytes(b"changed")
    else:
        (p.scratch / "mini/shapes.json").write_bytes(b"{}")
    with pytest.raises((ValueError, KeyError)):
        c.continue_qualification(p.config, p.revision, publish=True)
    assert not p.calls
    assert not Path(p.config["scratch"]).exists()
    assert not (p.root / "launch.json").exists()


def test_reuse_needs_review_and_exact_destination():
    with pytest.raises(ValueError, match="reviewed"):
        main(["qualify", "--reuse-from", c.PARENT[:16], "--expected", release.release_id()])
    with pytest.raises(ValueError, match="expected"):
        main(["qualify", "--reviewed", "--reuse-from", c.PARENT[:16]])
