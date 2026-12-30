"""Opt-in offline qualification. Run via JC_GLOO=1 with no cluster credentials or data."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from jetclass_embedding_distillation import qualification as q
from jetclass_embedding_distillation import runtime as rt
from jetclass_embedding_distillation.artifacts import Store, verified
from jetclass_embedding_distillation.fixtures import synthetic_inventory
from jetclass_embedding_distillation.spec import ROWS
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
def test_fresh_qualification(tmp_path):
    rt.configure()
    store = Store(tmp_path / "durable" / "mini", tmp_path / "scratch", "isolated-synthetic-test")
    inv = synthetic_inventory(tmp_path / "root")
    assert len(q.verify_data(inv)) == 3
    kernel = os.getenv("JC_CLUSTER_LIBRARY")
    q.tree_fixtures(kernel)
    build(store, inv, kernel)
    address = (tmp_path / "rendezvous").resolve().as_uri()
    torch.multiprocessing.spawn(exercise, args=(address, store, inv), nprocs=2)
    proof = q.mini_eval(store, inv, {}, torch.device("cpu"))
    assert {t["name"] for t in proof["distributed"]["restarts"]} == {"P1", "L3"}
    assert set(proof["evaluations"]) == set(ROWS)
    study = verified(store.home / "reports/study.json", campaign=store.identity)
    assert proof["report"] == study["digest"]
    assert len(study["contrasts"]) == 18 and len(study["cross_contrasts_pp"]) == 3
    assert all(info["replay"]["max_logit_delta"] == 0 for info in study["fits"].values())
