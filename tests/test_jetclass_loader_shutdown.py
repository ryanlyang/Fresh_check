"""Regression tests for early exit from infinite persistent-worker streams."""

import os
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from jetclass_embedding_distillation import data, qualification
from jetclass_embedding_distillation.fixtures import synthetic_inventory


def test_shut_down_all_three_real_worker_pools(tmp_path, monkeypatch):
    """Exercise the failing preparation path from a header-only inventory."""
    inv = synthetic_inventory(tmp_path / "fixture", size=200)
    headers = {"splits": {k: {"files": deepcopy(v["files"])} for k, v in inv["splits"].items()}}
    for split in headers["splits"].values():
        for row in split["files"]:
            for k in ("sha256", "tree", "rows", "label", "index", "offset", "split"):
                del row[k]

    closed = []
    original = data.native.shutdown_loader

    def assert_idle(loader):
        it = loader._iterator
        assert it._send_idx == it._rcvd_idx
        assert it._tasks_outstanding == 0 and not it._task_info
        original(loader)
        closed.extend(it._workers)

    def checked_inventory(root, **kwargs):
        assert kwargs["headers"] is headers and len(closed) == 12
        return inv

    def check_fixture(records, full=False):
        assert full
        data.check_inventory(records, rehash=True)

    monkeypatch.setattr(data.native, "shutdown_loader", assert_idle)
    monkeypatch.setattr(qualification, "inspect_headers", lambda root: headers)
    monkeypatch.setattr(qualification, "inventory", checked_inventory)
    monkeypatch.setattr(qualification, "check_inventory", check_fixture)
    monkeypatch.setattr(qualification, "compile_kernel", lambda dst: os.getenv("JC_CLUSTER_LIBRARY"))
    config = {"data": "fixture", "digest": "test"}
    proof = qualification.prepare(tmp_path, tmp_path / "scratch", config)
    assert proof["digest"] == qualification.authenticate(tmp_path, config)["digest"]
    assert len(proof["initial"]) == 13
    assert len(proof["graph_probe"]) == 10 and all(p["jets"] == 200 for p in proof["graph_probe"])
    evidence = proof["data_tests"]
    assert [p["workers"] for p in evidence] == [1, 1, 2]
    for p in evidence:
        assert p["drained"] == {k: 2 * p["workers"] for k in ("native", "keyed", "resumed")}
    assert len(closed) == 12 and all(w.exitcode == 0 and not w.is_alive() for w in closed)


def test_graph_probe_retains_labels_and_full_header_extent():
    files = []
    for name in data.native.CLASSES:
        for idx in (0, 1):
            path = f"{name}_{idx:03d}.root"
            files.append(dict(name=path, path=path, num_entries=100_000))
    sample = data.miniature({"splits": {"train": {"files": files}}}, size=200)
    probes = qualification.probe_records(sample)
    assert {p["label"] for p in probes} == set(range(10))
    assert all(p["name"].endswith("_000.root") and p["rows"] == 100_000 for p in probes)
    assert all(r["rows"] == 200 for r in sample["splits"]["train"]["files"])


def test_drain_does_not_move_committed_cursor_or_rng(tmp_path):
    inv = synthetic_inventory(tmp_path / "fixture", size=200)
    stream = data.Stream(inv, "val", 8, 0, 1, 101, workers=2)
    try:
        for _ in range(3):
            stream.take()
        pending = stream.peek()["key"].clone()
        sent = stream.it._send_idx
        rng = stream.generator.get_state()
    finally:
        stream.close()
    assert stream.it._rcvd_idx == stream.it._send_idx == sent
    assert stream.cursor == 3 and stream.drained == 4
    assert torch.equal(stream.generator.get_state(), rng)
    stream.close()
    with pytest.raises(ValueError, match="closed stream"):
        stream.take()
    resumed = data.Stream(inv, "val", 8, 0, 1, 101, cursor=3, workers=2)
    try:
        assert torch.equal(pending, resumed.take()["key"])
    finally:
        resumed.close()


class StubIterator:
    def __init__(self, fail=False, exitcode=0):
        self._send_idx = 4
        self._rcvd_idx = 0
        self._num_workers = 2
        self._prefetch_factor = 2
        self._tasks_outstanding = 2
        # Two out-of-order results are already in the parent, outside the queue.
        self._task_info = {0: (0,), 1: (1, "cached"), 2: (0,), 3: (1, "cached")}
        self._workers = [SimpleNamespace(pid=42, exitcode=exitcode, is_alive=lambda: False,
                                         join=lambda timeout: None)]
        self.fail = fail
        self.joined = False

    def __next__(self):
        assert next(self._sampler_iter, "empty") == "empty"
        if self.fail:
            raise RuntimeError("prefetched ROOT read failed")
        if len(self._task_info.pop(self._rcvd_idx)) == 1:
            self._tasks_outstanding -= 1
        self._rcvd_idx += 1

    def _shutdown_workers(self):
        self.joined = True


def test_buffered_results_are_drained_without_new_requests():
    it = StubIterator()
    assert data.close_loader(SimpleNamespace(_iterator=it)) == 4
    assert it.joined and not it._task_info and it._tasks_outstanding == 0


def test_prefetch_failure_is_propagated_and_workers_are_joined():
    it = StubIterator(fail=True)
    with pytest.raises(RuntimeError, match="prefetched ROOT"):
        data.close_loader(SimpleNamespace(_iterator=it))
    assert it.joined


def test_nonzero_exit_fails_even_if_worker_is_already_dead():
    it = StubIterator(exitcode=-6)
    with pytest.raises(ValueError, match="42, -6"):
        data.close_loader(SimpleNamespace(_iterator=it))
    assert it.joined


def test_prepare_catches_loader_failure_before_bulk_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "inspect_headers", lambda root: {"splits": {}})

    def failed(sample):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(qualification, "verify_data", failed)
    monkeypatch.setattr(qualification, "inventory", lambda *a, **kw: pytest.fail("hashed too early"))
    with pytest.raises(RuntimeError, match="worker failed"):
        qualification.prepare(tmp_path, tmp_path, {"data": "fixture"})
    assert not (tmp_path / "campaign.json").exists()


def test_delayed_hash_retains_membership_and_detects_file_change(tmp_path):
    """Small payloads stand in for the 1,050 files after the header pass."""
    headers = {"splits": {}}
    for split in ("train", "val"):
        records = []
        for label in data.native.CLASSES:
            for idx in data.native.SPLITS[split][1]:
                path = tmp_path / f"{label}_{idx:03d}.root"
                path.write_bytes(path.name.encode())
                st = path.stat()
                records.append(
                    dict(name=path.name, path=str(path), num_entries=100_000,
                         size_bytes=st.st_size, mtime_ns=st.st_mtime_ns)
                )
        headers["splits"][split] = {"files": sorted(records, key=lambda r: r["name"])}
    sample = data.miniature(headers, 200)
    inv = data.inventory(tmp_path, headers=headers)
    data.check_inventory(inv, full=True, rehash=True)
    assert all("sha256" not in rec for s in headers["splits"].values() for rec in s["files"])
    # The new early probes must use the same 10 files as the original sorted stride.
    assert [r["name"] for r in qualification.probe_records(sample)] == [
        r["name"] for r in inv["splits"]["train"]["files"][::100]
    ]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="ROOT file changed"):
        data.check_inventory(inv, full=True)


def test_review_rejects_partial_validation_shutdown(tmp_path, monkeypatch):
    from jetclass_embedding_distillation import benchmark, worker

    mini = SimpleNamespace(home=tmp_path, identity="fixture")
    proof = dict(
        tests=[{}] * 8,
        restarts=[dict(name="P1"), dict(name="L3")],
        damage_rejected=list(worker.TEACHERS),
        recovered=list(worker.TEACHERS),
    )
    monkeypatch.setattr(worker, "verified", lambda *a, **kw: {"distributed": proof})
    monkeypatch.setattr(benchmark, "verify_shapes", lambda s: None)
    tests = [
        dict(split=split, rank=rank, workers=n, drained=dict(native=2*n, keyed=2*n, resumed=2*n))
        for split, rank, n in (("train", 0, 1), ("train", 1, 1), ("val", 0, 2))
    ]
    tests[-1]["drained"]["keyed"] -= 1
    campaign = {"data_tests": tests, "graph_probe": [{}] * 10}
    with pytest.raises(ValueError, match="Missing worker shutdown evidence"):
        worker.review_mini(mini, campaign, {"options": {}})
