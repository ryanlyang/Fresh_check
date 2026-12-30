"""Local regression gates. No Slurm submission, external data or GPU required."""

from contextlib import closing
from copy import deepcopy

import numpy as np
import pytest
import torch

from jetclass_embedding_distillation import banks, data, models, quality, slim, trees
from jetclass_embedding_distillation import runtime as rt
from jetclass_embedding_distillation.artifacts import Moments, Store, standardize, verified
from jetclass_embedding_distillation.fixtures import synthetic_inventory
from jetclass_embedding_distillation.qualification import reject_damage
from jetclass_embedding_distillation.spec import (
    CLASS_NAMES,
    ROWS,
    SPEC,
    TARGETS,
    head_seed,
    learning_rate,
    row,
    validate,
)


@pytest.fixture(scope="module", autouse=True)
def cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_matrix_and_clock():
    validate(SPEC)
    assert [list(TARGETS[k]) for k in ROWS] == [
        [],
        [],
        [],
        [],
        ["G"],
        ["P"],
        ["S"],
        [],
        ["P"],
        ["G"],
        ["G", "P"],
        ["S"],
        ["G", "S"],
    ]
    assert sum(len(ts) for ts in TARGETS.values()) == 10
    assert all(sum(row(i)["targets"].values()) == 10 for i in ROWS if TARGETS[i])
    assert head_seed("L2", "G") == head_seed("L3", "G") == head_seed("L5", "G")
    assert learning_rate(699999) == 0.001
    assert learning_rate(700000) == pytest.approx(0.001 * 0.01 ** (1 / 15))
    assert learning_rate(999999) == pytest.approx(1e-5)
    for key in ("execution", "loss", "optimizer", "precision", "classes", "fits", "storage"):
        spec = deepcopy(SPEC)
        spec[key] = []
        with pytest.raises(ValueError):
            validate(spec)
    with pytest.raises(ValueError):
        row("P4")


@pytest.mark.parametrize("step", [1, 100000, 199999, 200000, 200001, 1000000])
@pytest.mark.parametrize("name", ["P1", "L3", "L5"])
def test_analytic_loss_and_gradients(step, name):
    y = torch.arange(4)
    h = torch.randn(4, 128, requires_grad=True)
    logits = torch.zeros(4, 10, requires_grad=True)
    t = {k: torch.zeros_like(h, requires_grad=True) for k in TARGETS[name]}
    pred = {k: torch.full_like(h, 0.5 if k == "G" else 2.0, requires_grad=True) for k in t}
    loss, ce, aux, stats = models.losses(name, (logits, h, pred), y, t, step)
    ramp = min(1.0, step / 200000.0)
    assert loss.item() == pytest.approx(np.log(10) + ramp * (1.25 if name == "P1" else 8.125))
    loss.backward()
    for k, v in pred.items():
        expected = (10 / len(t)) * ramp * (0.5 if k == "G" else 1.0) / (128 * 4)
        torch.testing.assert_close(v.grad, torch.full_like(v, expected), rtol=1e-6, atol=1e-12)
        assert t[k].grad is None


def test_donor():
    result = quality.tree_fixtures()
    assert result["counts"] == [2, 0, 1]
    from jetclass_embedding_distillation.graph import cluster, validate_trees

    with pytest.raises(ValueError):
        validate_trees(np.array([0, 2]), np.ones((2, 5)), np.array([[-1, -1], [0, 0]]))
    v = np.array([[4, 0, 1, 5], [4, 0, 1, 5], [-2, 0, 0, 3], [2, 1, -2, 4]])
    for a, b in zip(cluster(v), cluster(v[[3, 1, 0, 2]]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_slim_input_exact():
    points, f, v, m = quality.example(2, 6, "cpu")
    original = v.clone()
    f0 = f.clone()
    v[0, :, 0] = torch.tensor([20.0, 0.0, 0.0, 0.0])
    original.copy_(v)
    p, s, n = slim.pack(f, v, m)
    assert n.tolist() == [10, 8] and p.shape == (1, 18, 1, 4) and s.shape == (1, 18, 18)
    assert torch.equal(v, original) and torch.equal(f, f0)
    assert s[0, 0, -1] == s[0, 10, -1] == 1 and s[0, 1:4].count_nonzero() == 0
    assert torch.equal(s[0, 4, :17], f[0, list(slim.SCALARS), 0])
    assert p[0, 4, 0, 1] == 1 and p[0, 4, 0, 0] >= 1
    assert p[0, 1, 0, 3] == 1 and p[0, 2, 0, 3] == -1 and p[0, 1, 0, 0] > 1
    assert torch.equal(p[0, 0], torch.zeros(1, 4))
    order = ("QCD", "Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Tbqq", "Tbl", "Wqq", "Zqq")
    assert tuple(order[i] for i in slim.AUTHOR_TO_CAMPAIGN) == CLASS_NAMES
    assert torch.equal(
        torch.eye(10)[list(slim.AUTHOR_TO_CAMPAIGN)][:, list(slim.AUTHOR_TO_CAMPAIGN)], torch.eye(10)
    )


def test_slim_reference():
    result = quality.slim_reference(torch.device("cpu"), {})
    assert len(result["disconnected"]) == 3 and len(result["active"]) == 147


@pytest.mark.parametrize("name", ["P1", "L3"])
def test_zero_cycle(name):
    result = quality.zero_cycle(name, torch.device("cpu"), {})
    assert result["lookahead_steps"] == 6 and tuple(result["active"]) == TARGETS[name]


@pytest.mark.parametrize("name", ["P", "S"])
def test_existing_wrappers(name):
    a = models.make_fit(name)
    b = models.make_fit(name)
    x = quality.example(4, 7, "cpu")
    torch.manual_seed(101)
    expected = a.native(*x)
    expected.square().mean().backward()
    torch.manual_seed(101)
    logits, h, _ = b(x)
    logits.square().mean().backward()
    assert torch.equal(expected, logits) and a.counter == b.counter == 1
    assert torch.equal(models.classifier(b.native, name)(h), logits)
    quality.same_native(a, b)
    quality.compare_gradients(a, b, atol=0, rtol=0)


def test_streaming_moments():
    x = np.random.default_rng(94).normal(size=(235, 128)).astype("f4")
    x[:, 0] = 7
    x[:, 1] *= 0.0001
    a, b = Moments(128), Moments(128)
    a.add(x[:100])
    b.add(x[100:])
    a.merge(*b.partial())
    stats = a.freeze()
    assert stats["floored"] == 2 and stats["constant"] == 1 and stats["n"] == 235
    y = x.astype("f8")
    np.testing.assert_allclose(
        standardize(x, stats), ((y - y.mean(0)) / y.std(0).clip(0.001)).astype("f4")
    )


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    inv = synthetic_inventory(d, 200)
    data.check_inventory(inv, rehash=True)
    return inv


def test_data_and_resume(dataset):
    assert len(quality.verify_data(dataset, workers=False)) == 3
    with closing(data.Stream(dataset, "train", 17, 0, 2, 101, workers=0)) as s:
        for _ in range(4):
            s.take()
        with closing(data.Stream(dataset, "train", 17, 0, 2, 101, cursor=4, workers=0)) as t:
            assert rt.hash_tensors(t.take()) == rt.hash_tensors(s.take())
    with pytest.raises(ValueError):
        data.Stream(dataset, "test", 1, 0, 1, 101)
    with pytest.raises(ValueError):
        data.index_rows(dataset["splits"]["train"]["files"], 200, "val")


def test_tree_bank_order_and_recovery(tmp_path, dataset):
    store = Store(tmp_path / "run" / "mini", tmp_path / "scratch", "fixture")
    item = dataset["splits"]["train"]
    trees.build(store, dataset, workers=2)
    tree = trees.Trees(store, item)
    rec = item["files"][0]
    graph = tree.window([rec], 1, 5)
    raw = next(data.finite(rec, begin=1, end=5))
    np.testing.assert_array_equal(raw["pf_mask"].sum((1, 2)) - 1, graph["counts"])
    model = models.make_fit("G")
    proof = banks.export(store, dataset, "G", model, "winner", torch.device("cpu"), batch=48)
    assert proof["stats"]["n"] == 4000
    assert reject_damage(store, dataset, "G", "winner", model, torch.device("cpu"))
    path = tree.path(rec)
    path.unlink()
    assert trees.repair(store, dataset, None, lambda: False) == [rec["name"]]
    missing = proof["ranks"][1]["blocks"][50]["name"]
    (store.scratch / "banks" / "G" / missing).unlink()
    assert banks.repair(store, dataset, "G", model, "winner", torch.device("cpu"), lambda: False) == [
        missing
    ]
    for mode in ("packed", "ram", "stage"):
        with closing(banks.Reader(store, item, "G", "winner", 0, mode, tmp_path)) as reader:
            ids = np.array([3, 0, 5, 6, 3, 199], dtype="i8")
            y = np.full(len(ids), rec["label"])
            have = reader.gather(ids, y)
            expected = torch.from_numpy(
                banks.standardize(
                    np.vstack(list(banks.embeddings(model, "cpu", rec, 48, tree))), proof["stats"]
                )
            )
            torch.testing.assert_close(have, expected[ids], rtol=0, atol=0)
            with pytest.raises(ValueError):
                reader.gather(ids + 200, y)
            with pytest.raises(ValueError):
                reader.gather(ids, y + 1)
            with pytest.raises(ValueError):
                reader.gather(-ids - 1, y)
    with pytest.raises(ValueError):
        banks.Reader(store, item, "G", "other", 0)
    trees.build(store, dataset, workers=1)
    assert verified(store.home / "trees/train/manifest.json")["digest"] == tree.meta["digest"]


def test_invalid_mask_stops(tmp_path):
    from jetclass_embedding_distillation.graph import Cluster

    with pytest.raises(ValueError):
        Cluster().calculate(np.ones((0, 4)), np.array([0]))


def test_generation_rollback(tmp_path):
    from jetclass_embedding_distillation.restart import commit, restore

    store = Store(tmp_path / "production", tmp_path / "scratch", "recovery")
    model = models.make_fit("G")
    opt, _ = rt.optimizer_for(model, torch.device("cpu"))
    step1 = commit(store, "G", "binding", model, opt, dict(attempt=1), [], None, {"index": 1})
    step2 = commit(store, "G", "binding", model, opt, dict(attempt=2), [], step1)
    (store.fit("G") / step2["restart"]["file"]).write_bytes(b"corrupt")
    _, fallback = restore(store, "G", "binding")
    assert fallback == step1
    newer = commit(store, "G", "binding", model, opt, dict(attempt=3), [], fallback)
    assert newer["seq"] == 3 and newer["selected"] == step1["selected"]
    assert restore(store, "G", "binding")[0]["progress"]["attempt"] == 3
    with pytest.raises(ValueError):
        restore(store, "G", "other")


def test_independent_optimizer_admission(monkeypatch):
    from jetclass_embedding_distillation import benchmark as bench

    model = models.make_fit("G")
    opt, _ = rt.optimizer_for(model, torch.device("cpu"))
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    monkeypatch.setattr(bench, "TIMED", 1)
    monkeypatch.setattr(bench, "WARMUP", 0)
    raw = dict(name="G", job="12", identity="fixture")
    record = dict(rank=1, mode="packed", witness="next", skipped=[])
    ckpt = dict(
        raw,
        rank=1,
        mode="packed",
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        training=dict(witness="next", cursor=1),
        validation=None,
        scaler={},
    )
    assert bench.inspect_proof(ckpt, raw, record) == rt.hash_tensors(model.state_dict())
    ckpt["optimizer"]["inner"]["state"][2]["step"] = 2
    with pytest.raises(ValueError):
        bench.inspect_proof(ckpt, raw, record)
