"""Opt-in offline qualification. Run via JC_GLOO=1 with no cluster credentials or data."""

import os
import shutil
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from jetclass_embedding_distillation import qualification as q
from jetclass_embedding_distillation import runtime as rt
from jetclass_embedding_distillation.artifacts import Store, receipt, verified
from jetclass_embedding_distillation.continuation import replay_inputs
from jetclass_embedding_distillation.fixtures import synthetic_inventory
from jetclass_embedding_distillation.spec import ROWS, digest
from jetclass_embedding_distillation.trees import build


def exercise(rank, address, store, inv):
    rt.configure()
    dist.init_process_group(
        "gloo", init_method=address, rank=rank, world_size=2, timeout=timedelta(minutes=10)
    )
    try:
        q.mini_train(store, inv, {}, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.getenv("JC_GLOO") != "1", reason="opt-in two-process 13-fit integration")
def test_fresh_qualification(tmp_path, monkeypatch):
    rt.configure()
    source = tmp_path / "original"
    ident = digest(["mini", "isolated-synthetic-test"])
    store = Store(source / "mini", source / "mini-cache", ident)
    inv = synthetic_inventory(tmp_path / "root")
    assert len(q.verify_data(inv)) == 3
    kernel = os.getenv("JC_CLUSTER_LIBRARY")
    q.tree_fixtures(kernel)
    build(store, inv, kernel)
    address = (tmp_path / "rendezvous").resolve().as_uri()
    torch.multiprocessing.spawn(exercise, args=(address, store, inv), nprocs=2)
    if os.getenv("JC_SNAPSHOT") == "1":
        # Only the A100 shape evidence is a test double here. Everything used
        # for deployment comes from the completed two-rank miniature.
        from jetclass_embedding_distillation import benchmark
        from jetclass_embedding_distillation.restart import finished

        monkeypatch.setattr(benchmark, "verify_shapes", lambda evidence: None)
        shapes = receipt(store.home / "shapes.json", dict(identity=ident, options={}))
        distributed = verified(store.home / "distributed.json", campaign=ident)
        records = dict(mini=dict(evidence=dict(proof=distributed["digest"])),
                       shapes=dict(evidence=dict(proof=shapes["digest"])))
        campaign = dict(
            identity="isolated-synthetic-test", miniature=inv,
            initial={n: dict(native=finished(store, n)["initial"]) for n in ROWS},
        )
        paths = replay_inputs(source, campaign, records, {})
        copy = tmp_path / "snapshot"
        for path in paths:
            (copy / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / path, copy / path)
        assert replay_inputs(copy, campaign, records, {}) == paths
        assert not list(copy.rglob("restart-*.pt")) and len(list(copy.rglob("*.pt"))) == 13
        store = Store(copy / "mini", copy / "mini-cache", ident)
    proof = q.mini_eval(store, inv, {}, torch.device("cpu"))
    assert proof["parity_warmup"] == dict(model="P0", forwards=2, updates=0)
    if os.getenv("JC_SNAPSHOT") == "1":
        assert not (source / "mini/evaluation").exists()
    assert {t["name"] for t in proof["distributed"]["restarts"]} == {"P1", "L3"}
    assert set(proof["evaluations"]) == set(ROWS)
    study = verified(store.home / "reports/study.json", campaign=store.identity)
    assert proof["report"] == study["digest"]
    assert len(study["contrasts"]) == 18 and len(study["cross_contrasts_pp"]) == 3
    assert all(info["replay"]["max_logit_delta"] == 0 for info in study["fits"].values())
