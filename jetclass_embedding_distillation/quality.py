"""Executable acceptance fixtures. No imported production weights."""

from contextlib import closing

import numpy as np
import torch
from torch import nn

from part_ev_fullscale import data as native
from part_ev_fullscale.optimizer import Ranger

from . import runtime as rt
from .data import Stream, close_loader, finite, index_rows, make_dataset, read_range, weaver
from .graph import Cluster, GraphTeacher, ValidBN, tree_graph
from .models import classifier, losses, make_fit, trimmer
from .slim import pack
from .spec import COUNTS, INPUTS, TARGETS, require


def verify_data(sample, workers=True):
    """Bound real file counts, preserve the native fetch fraction and worker assignment."""
    inv = {
        "splits": {
            s: index_rows(x["files"], x["files"][0]["num_entries"], s)
            for s, x in sample["splits"].items()
        }
    }
    evidence = []
    for split, rank, world in (("train", 0, 2), ("train", 1, 2), ("val", 0, 1)):
        nworkers = (1 if split == "train" else 2) if workers else 0
        label = f"{split} rank {rank} ({nworkers} workers)"
        print(f"prepare: native, keyed and resumed parity for {label}", flush=True)
        item = inv["splits"][split]
        loader, _ = native.build_loader(
            split, inv, 8, rank=rank, world_size=world, seed=101, workers=nworkers
        )
        # Materialize three small native batches, not two concurrent sets of
        # prefetched ROOT tables. Keep only private copies outside the pool.
        expected = []
        try:
            reference = iter(loader)
            for _ in range(3):
                x, y, observers = next(reference)
                expected.append(({k: x[k].clone() for k in INPUTS}, y["_label_"].clone()))
                del x, y, observers
        finally:
            native_drained = close_loader(loader)
        del reference, loader
        with closing(Stream(inv, split, 8, rank, world, 101, workers=nworkers)) as stream:
            for x, y in expected:
                tagged = stream.take()
                for k in INPUTS:
                    require(torch.equal(x[k], tagged[k]), f"Input drift in {k}")
                require(torch.equal(y, tagged["y"]), "Label drift")
                key = int(tagged["key"][0])
                source, entry = divmod(key, item["size"])
                truth = next(finite(item["files"][source], begin=entry, end=entry + 1))
                mask = truth["pf_mask"][0, 0].astype(bool)
                # Wrap padding depends on the read group. Audit the real particles here.
                for k in INPUTS:
                    np.testing.assert_array_equal(tagged[k][0].numpy()[:, mask], truth[k][0][:, mask])
            witness = rt.hash_tensors(stream.take())
        with closing(Stream(inv, split, 8, rank, world, 101, cursor=3, workers=nworkers)) as resumed:
            require(rt.hash_tensors(resumed.take()) == witness, "Worker cursor drift")
        drained = dict(native=native_drained, keyed=stream.drained, resumed=resumed.drained)
        print(f"prepare: {label} parity passed, prefetch drained {drained}", flush=True)
        evidence.append(dict(split=split, rank=rank, witness=witness, workers=nworkers, drained=drained))
    config = make_dataset({"all": [item["files"][0]["path"]]})
    rec = item["files"][0]
    native._install_strict_reader({rec["path"]: rec["num_entries"]})
    with rt.isolated():
        np.random.seed(48)
        data, order = weaver._load_next(
            config.config, [rec["path"]], (0.0, 0.01), config._sampler_options
        )
        after = np.random.rand(10)
        np.random.seed(48)
        tagged, _, permutation = read_range(
            [rec], 0, item["size"] // 100, config.config, config._sampler_options
        )
        np.testing.assert_array_equal(order, permutation)
        np.testing.assert_array_equal(after, np.random.rand(10))
        for k in INPUTS:
            np.testing.assert_array_equal(data["_" + k], tagged[k])
    return evidence


def example(batch, size, device, padded=True):
    gen = torch.Generator().manual_seed(834)
    f = torch.randn(batch, 17, size, generator=gen)
    p = torch.randn(batch, 3, size, generator=gen)
    v = torch.cat((p, p.norm(dim=1, keepdim=True) + 0.2), dim=1)
    mask = torch.ones(batch, 1, size)
    if padded:
        mask[1::2, :, -min(2, size - 1) :] = 0.0
    return tuple(x.to(device) for x in (f[:, :2].clone(), f, v, mask))


def graph_example(counts, device):
    width = max(1, max(counts))
    nodes = torch.randn(len(counts), width, 5, generator=torch.Generator().manual_seed(93))
    children = torch.full((len(counts), width, 2), -1, dtype=torch.int16)
    for i, n in enumerate(counts):
        if n > 1:
            children[i, 1:n, 0] = torch.arange(n - 1)
    return dict(
        nodes=nodes.to(device), children=children.to(device), counts=torch.tensor(counts, device=device)
    )


def tree_fixtures(library=None):
    c = Cluster(library)
    special = np.array([[4.0, 0, 0, 4], [3, 1, 0, np.sqrt(10)], [0, 2, 0, 2]])
    c.check(special, [3])
    off, features, children, root = c.calculate(special, [3])
    np.testing.assert_array_equal(children, [[-1, -1], [0, -1]])
    np.testing.assert_allclose(root, [[7, 3, 0, 6 + np.sqrt(10)]])
    for j, (hard, soft, phi) in enumerate(
        ((4.0, np.sqrt(10), np.arctan2(1, 3)), (np.sqrt(50), 2.0, np.pi / 2 - np.arctan2(1, 7)))
    ):
        mass = np.sqrt((4 + np.sqrt(10)) ** 2 - 50) if j == 0 else np.sqrt((6 + np.sqrt(10)) ** 2 - 58)
        np.testing.assert_allclose(
            features[j],
            [*np.log([soft * phi, phi, soft / (soft + hard), mass]), 0.0],
            atol=2e-10,
            rtol=2e-10,
        )
    for values in (
        special[::-1],
        [[-1, 0.0001, 0, 2], [-1, -0.0001, 0, 2]],
        [[1.0, 0, 0, 1]] * 4,
        [[1, 0, 0, 1 - 1e-8]],
        [[0, 0, 0, 0]] * 3,
    ):
        c.check(values, [len(values)])
    try:
        c.calculate([[2.0, 0, 0, 0.5]], [1])
    except ValueError:
        pass
    else:
        raise ValueError("Accepted spacelike leaf outside tolerance")
    v = example(1, 128, "cpu", False)[2][0].T.numpy()
    c.check(v, [128])
    _, (a, b, _), _ = tree_graph(graph_example([2, 0, 1], "cpu"))
    require(
        list(zip(a.tolist(), b.tolist(), strict=True)) == [(0, 1), (1, 0), (2, 2)],
        "Invalid singleton edges",
    )
    return {"counts": [2, 0, 1], "features": features.tolist(), "max_leaves": 128}


def slim_reference(device, options):
    """Unmodified upstream net on each isolated prepared segment, including backward."""
    model = make_fit("L0", **options).eval().to(device)
    baseline = make_fit("L0").eval().to(device)
    inputs = example(3, 8, device)
    v, s, n = pack(*inputs[1:])
    parts = []
    hidden = []

    def record(mod, args):
        hidden.append(args[1][0, 0])

    handle = baseline.native.net.linear_out.register_forward_pre_hook(record)
    for vi, si in zip(v.split(n.tolist(), 1), s.split(n.tolist(), 1), strict=True):
        parts.append(baseline.native.net(vi, si)[1][0, 0])
    handle.remove()
    reference = torch.stack(parts)
    out, state, _ = model(inputs)
    torch.testing.assert_close(out, reference, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(state, torch.stack(hidden), atol=3e-5, rtol=3e-4)
    out.square().mean().backward()
    reference.square().mean().backward()
    compare_gradients(model, baseline, atol=5e-5, rtol=5e-4)
    return dict(
        parameters=COUNTS["L"],
        max_error=float((out - reference).detach().abs().max()),
        active=[k for k, p in model.named_parameters() if p.grad is not None],
        disconnected=[k for k, p in model.named_parameters() if not p.requires_grad],
    )


def compare_gradients(a, b, *, atol, rtol):
    for (k, p), (j, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        require(k == j and (p.grad is None) == (q.grad is None), f"Gradient inventory drift {k}")
        if p.requires_grad:
            require(p.grad is not None, f"Missing gradient {k}")
            torch.testing.assert_close(
                p.grad, q.grad, atol=atol, rtol=rtol, msg=lambda m, key=k: key + " " + m
            )


def same_native(a, b):
    for k, t in a.state_dict().items():
        torch.testing.assert_close(t, b.state_dict()[k], rtol=0, atol=0)


def zero_cycle(name, device, options):
    a = make_fit(name[0] + "0", **options).to(device)
    b = make_fit(name, **options).to(device)
    same_native(a.native, b.native)
    optimizers = [Ranger(p for p in m.parameters() if p.requires_grad) for m in (a, b)]
    x = example(4, 8, device)
    y = torch.arange(4, device=device)
    targets = {k: torch.randn(4, 128, device=device) for k in TARGETS[name]}
    for attempt in range(1, 7):
        before = rt.rng()
        for model, opt in zip((a, b), optimizers, strict=True):
            rt.restore_rng(before)
            opt.zero_grad(set_to_none=True)
            output = model(x)
            loss = losses(model.name, output, y, targets if model is b else {}, attempt, parity=True)[0]
            loss.backward()
            if model is a:
                expected = output[0].detach()
            else:
                torch.testing.assert_close(output[0], expected, rtol=0, atol=0)
            opt.step()
        compare_gradients(a.native, b.native, atol=0, rtol=0)
        same_native(a.native, b.native)
        require(a.counter == b.counter and torch.equal(a.trim_stats, b.trim_stats), "Trimmer changed")
    require(all(opt.step_counter == 0 for opt in optimizers), "Lookahead phase drift")
    output = b(x)
    _, _, terms, _ = losses(name, output, y, targets, 200000)
    for teacher, term in terms.items():
        params = list(b.heads[teacher].parameters())
        classifier_weights = list(classifier(b.native, b.family).parameters())
        encoder = [
            p
            for p in b.native.parameters()
            if p.requires_grad and all(p is not q for q in classifier_weights)
        ]
        grads = torch.autograd.grad(
            term, params + encoder + classifier_weights, retain_graph=True, allow_unused=True
        )
        for subset in (grads[: len(params)], grads[len(params) : len(params) + len(encoder)]):
            value = sum(g.detach().float().square().sum() for g in subset if g is not None)
            require(bool(torch.isfinite(value)) and value.item() > 0, "Inactive auxiliary path")
        require(all(g is None for g in grads[-len(classifier_weights) :]), "Classifier leakage")
    return dict(lookahead_steps=6, active=list(terms), native=rt.hash_tensors(a.native.state_dict()))


def serial_vs_ddp(name, device, options, counts=(0, 0, 17, 9)):
    require(rt.world() == 2, "Two ranks required")
    reference = make_fit(name, **options).to(device)
    model = rt.model_for(name, device, options)
    distributed = rt.wrap(model, device)
    for net in (reference, model):
        for m in net.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
            if isinstance(m, nn.MultiheadAttention):
                m.dropout = 0.0
            if isinstance(m, (GraphTeacher, ValidBN)):
                m.serial_reference = net is reference
        if name != "G":
            trimmer(net.native, net.family).enabled = False
    x = graph_example(counts, device) if name == "G" else example(4, 7, device)
    take = slice(rt.rank() * 2, rt.rank() * 2 + 2)
    local = {k: t[take] for k, t in x.items()} if isinstance(x, dict) else tuple(t[take] for t in x)
    y = torch.arange(4, device=device)
    targets = {t: torch.arange(512, device=device).float().view(4, 128) / 100 for t in TARGETS[name]}
    full = losses(name, reference(x), y, targets, 100000)[0]
    full.backward()
    partial = losses(
        name, distributed(local), y[take], {k: v[take] for k, v in targets.items()}, 100000
    )[0]
    partial.backward()
    torch.testing.assert_close(rt.summed(partial.detach()) / 2, full.detach(), atol=5e-5, rtol=5e-4)
    compare_gradients(model, reference, atol=3e-4, rtol=3e-3)
    for net in (reference, model):
        Ranger(p for p in net.parameters() if p.requires_grad).step()
    for k, value in model.state_dict().items():
        torch.testing.assert_close(
            value, reference.state_dict()[k], atol=3e-5, rtol=3e-4, msg=lambda m, key=k: key + " " + m
        )
    return dict(name=name, parameters=COUNTS[name[0]], checked_tensors=len(model.state_dict()))
