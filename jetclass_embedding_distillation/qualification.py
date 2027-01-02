"""Bounded real-data qualification, with independent selection and forced restarts."""

import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import runtime as rt
from .artifacts import GIB, Store, receipt, verified
from .banks import Reader, export, regenerate_block
from .data import check_inventory, inspect_headers, inventory, miniature
from .engine import train
from .evaluate import evaluate
from .graph import Cluster, compile_kernel
from .models import make_fit, trimmer
from .quality import example, serial_vs_ddp, slim_reference, tree_fixtures, verify_data, zero_cycle
from .restart import deploy, finished, journal, load_payload
from .spec import MINI, ROWS, SPEC, STUDENTS, TEACHERS, digest, require
from .trees import Trees, build, qualify


def probe_records(sample):
    """Use file 000 from each class, with the full header count for the 1,024-jet probe."""
    probes = [
        dict(r, rows=r["num_entries"])
        for r in sample["splits"]["train"]["files"]
        if r["name"].endswith("_000.root")
    ]
    require(len(probes) == 10 and {r["label"] for r in probes} == set(range(10)), "Bad C/A sample")
    return probes


def prepare(root, scratch, config):
    started = time.perf_counter()
    rt.configure()
    print("prepare: checking JetClass TRAIN and validation headers", flush=True)
    headers = inspect_headers(config["data"])
    # Fail fast on worker, transform or kernel issues before streaming the full
    # dataset through SHA-256. No cached inputs are published before hashing.
    sample = miniature(headers, size=200)
    data_tests = verify_data(sample)
    with tempfile.TemporaryDirectory() as d:
        print("prepare: C/A reference fixtures and per-class TRAIN sample", flush=True)
        lib = compile_kernel(Path(d) / "cluster.so")
        fixtures = tree_fixtures(lib)
        kernel = Cluster(lib)
        probe = [qualify(r, kernel) for r in probe_records(sample)]
        print("prepare: hashing all TRAIN and validation files", flush=True)
        inv = inventory(config["data"], headers=headers)
        check_inventory(inv, full=True)
        identity = digest([config["digest"], inv["identity"], digest(SPEC)])
        bounded = miniature(inv, size=200)
        mini = Store(scratch / "mini", scratch / "mini-cache", digest(["mini", identity]))
        print("prepare: building verified miniature trees", flush=True)
        build(mini, bounded, lib, workers=4)
    splits = sum(s["splits"] for s in probe) / sum(s["jets"] for s in probe)
    # Conservative upper bound for overlapping P/S exports and raw/normalized tree passes.
    # The raw tree pass shrinks as normalized files are committed.
    raw = int(105e6 * (8 + 44 * splits))
    normalized = int(105e6 * (8 + 24 * splits))
    phases = dict(
        raw_trees_with_two_exports=raw + 4 * 100_000_000 * 513,
        normalized_with_three_exports=normalized + 6 * 100_000_000 * 513,
        training=normalized + 3 * 100_000_000 * 513,
    )
    scratch_peak = 1.15 * (max(phases.values()) + 8 * GIB)
    cpu_hours = 105e6 * sum(s["kernel_s"] for s in probe) / sum(s["jets"] for s in probe) / 3600
    print("prepare: checking native initialization for all 13 fits", flush=True)
    initial = {}
    for name in ROWS:
        m = make_fit(name)
        initial[name] = dict(
            native=rt.hash_tensors(m.native.state_dict()),
            heads={k: rt.hash_tensors(v.state_dict()) for k, v in m.heads.items()},
        )
    for name in STUDENTS:
        require(initial[name]["native"] == initial[name[0] + "0"]["native"], "Native RNG drift")
    require(initial["P"]["native"] != initial["P0"]["native"], "Teacher reused student seed")
    return receipt(
        root / "campaign.json",
        dict(
            identity=identity,
            config=config["digest"],
            spec=SPEC,
            inventory=inv,
            miniature=bounded,
            initial=initial,
            data_tests=data_tests,
            graph_fixture=fixtures,
            graph_probe=probe,
            expected_splits=splits,
            scratch_estimate_bytes=int(scratch_peak),
            scratch_phase_bytes=phases,
            estimated_cluster_cpu_hours=cpu_hours,
            tree_files=1050,
            seconds=time.perf_counter() - started,
        ),
    )


def authenticate(root, config):
    campaign = verified(root / "campaign.json", config=config["digest"], spec=SPEC)
    inv = campaign["inventory"]
    require(
        campaign["identity"] == digest([config["digest"], inv["identity"], digest(SPEC)]),
        "Campaign identity changed",
    )
    check_inventory(inv, full=True)
    require(campaign["miniature"] == miniature(inv, 200), "Unexpected miniature population")
    return campaign


@dataclass(frozen=True)
class Control(Store):
    """Same miniature parents. New training directory for the uninterrupted control."""

    def fit(self, name):
        if name in STUDENTS:
            return self.home / "uninterrupted" / name
        return super().fit(name)


def compare_restores(store, control, name):
    a, b = finished(store, name), finished(control, name)
    for k in ("initial", "winner", "successful", "attempt", "parents"):
        require(a[k] == b[k], "Interrupted trajectory changed " + k)
    for left, right in zip(a["checks"], b["checks"], strict=True):
        for key in ("training_order", "stream", "skips", "correct", "attempt", "successful"):
            require(left[key] == right[key], "Discrete restart mismatch: " + key)
        np.testing.assert_allclose(left["ce"], right["ce"], atol=3e-5, rtol=3e-4)

    def final(where):
        proof = journal(where, name)["generations"][0]["restart"]
        return load_payload(where.fit(name), proof)

    x, y = final(store), final(control)

    def compare(a, b):
        if torch.is_tensor(a):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)
        elif isinstance(a, dict):
            require(a.keys() == b.keys(), "Optimizer state structure changed")
            for key in a:
                compare(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            for u, v in zip(a, b, strict=True):
                compare(u, v)
        else:
            require(a == b, "Optimizer scalar or cache changed")

    for k in ("model", "optimizer"):
        compare(x[k], y[k])
    for u, v in zip(x["ranks"], y["ranks"], strict=True):
        require(
            u["counter"] == v["counter"]
            and u["scaler"] == v["scaler"]
            and u["training"]["witness"] == v["training"]["witness"],
            "Post-restart drift",
        )
    return dict(name=name, steps=a["attempt"], winner=a["winner"], successful=a["successful"])


def reject_damage(store, inv, name, selected, model=None, device=None):
    """Exercise stale, wrong-teacher, truncated, missing and same-class swapped blocks."""
    item = inv["splits"]["train"]
    with closing(Reader(store, item, name, selected, 0)) as reader:
        root = reader.root
        block = reader.blocks[0]
        path = root / block["name"]
        raw = path.read_bytes()
        count = (block["bounds"][1] - block["bounds"][0]) * len(reader.records)
        require(count >= 2 and raw[0] == raw[1], "Need adjacent same-class entries")
        bad = (
            raw[:count]
            + raw[count + 512 : count + 1024]
            + raw[count : count + 512]
            + raw[count + 1024 :]
        )
        with tempfile.TemporaryDirectory(dir=store.scratch) as d:
            reader.root = Path(d)
            trial = reader.root / path.name
            for payload in (None, raw[:100], bad):
                if payload is not None:
                    trial.write_bytes(payload)
                try:
                    reader.load(0)
                except ValueError:
                    continue
                raise AssertionError("Damaged bank was accepted")
            trial.write_bytes(raw)
            reader.load(0)
            if model is not None:
                model.eval()
                trees = Trees(store, item) if name == "G" else None
                if name != "G":
                    trimmer(model.native, name).enabled = False
                recovered = reader.root / "recovered"
                recovered.mkdir()
                regenerate_block(recovered, block, reader.records, reader.meta, model, device, trees)
                require((recovered / block["name"]).read_bytes() == raw, "Restored target drift")
    try:
        Reader(store, item, name, "foreign", 0)
    except ValueError:
        return True
    raise AssertionError("Foreign bank accepted")


def mini_train(store, inv, options, device):
    checks = []
    gpu = []
    for name in ("G", "P1", "S", "L3"):
        gpu.append(serial_vs_ddp(name, device, options))
    for counts in ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 2, 1), (1, 2, 3, 4)):
        gpu.append(serial_vs_ddp("G", device, options, counts))
    # G first to unlock the primary endpoint before expanding the miniature.
    workers = None if device.type == "cuda" else 0
    for name in ("G", "P0", "P1", "P", "S", "L0", "L3", "P2", "P3", "L1", "L2", "L4", "L5"):

        def fit(where, name=name, **kwargs):
            return train(
                where, inv, name, device, schedule=MINI, options=options, workers=workers, **kwargs
            )

        if name in ("P1", "L3"):
            index = journal(store, name)
            if not index or index["generations"][0]["attempt"] < 3:
                require(not fit(store, pause_at=3), "Mid-ramp checkpoint failed")
            tag = store.fit(name) / "interrupted.json"
            if not tag.exists():
                index = journal(store, name)
                require(
                    index["generations"][0]["attempt"] in (3, MINI.interval),
                    "Missing interruption evidence",
                )
                require(not fit(store, interrupt_check=1), "Validation interruption failed")
                if rt.rank() == 0:
                    index = journal(store, name)
                    state = load_payload(store.fit(name), index["generations"][0]["restart"])
                    require(
                        state["progress"]["phase"] == "validate"
                        and not state["progress"]["checks"]
                        and index["generations"][1]["attempt"] == 3,
                        "Interruption was committed",
                    )
                    receipt(
                        tag,
                        dict(
                            identity=store.identity,
                            name=name,
                            midpoint=3,
                            unscored=MINI.interval,
                            index=index["digest"],
                        ),
                    )
                rt.barrier()
            verified(tag, identity=store.identity, name=name, midpoint=3, unscored=MINI.interval)
        require(fit(store), "Incomplete miniature fit")
        if name in ("P1", "L3"):
            control = Control(store.home, store.scratch, store.identity)
            require(fit(control), "Incomplete control")
            if rt.rank() == 0:
                checks.append(compare_restores(store, control, name))
        if rt.rank() == 0 and name in TEACHERS:
            model, _, selected = deploy(store, name, device, options)
            export(store, inv, name, model, selected, device, batch=64 if device.type == "cuda" else 16)
            reject_damage(store, inv, name, selected, model, device)
            del model
        rt.barrier()
    if rt.rank() == 0:
        receipt(
            store.home / "distributed.json",
            dict(
                campaign=store.identity,
                tests=gpu,
                restarts=checks,
                damage_rejected=list(TEACHERS),
                recovered=list(TEACHERS),
                completed={n: finished(store, n)["digest"] for n in ROWS},
            ),
        )


def replay_parity(device, options):
    """Prime the first two native calls outside both measured trajectories.

    A100 probe 22276724 reproduced the cold mismatch even for P0 against
    itself. The repeated comparisons were exact with the default optimizer.
    Leave TorchScript, attention, and the zero-cycle assertions untouched.
    """
    with rt.isolated():
        warm = make_fit("P0", **options).to(device)
        inputs = example(4, 8, device)
        for _ in range(2):
            logits = warm(inputs)[0]
            require(bool(torch.isfinite(logits).all()), "Nonfinite ParT warm-up")
            del logits
        del warm, inputs
    results = {}
    for name in ("P1", "L3"):
        print(f"replay: exact {name[0]}0/{name} zero-weight cycle, six updates", flush=True)
        with rt.isolated():
            results[name] = zero_cycle(name, device, options)
        print(f"replay: {name} parity passed, native {results[name]['native']}", flush=True)
    return results


def mini_eval(store, inv, options, device):
    checks = verified(store.home / "distributed.json", campaign=store.identity)
    require(set(checks["completed"]) == set(ROWS), "Incomplete miniature")
    reference = slim_reference(device, {})
    slim = slim_reference(device, options)
    zero = replay_parity(device, options)
    outputs = {}
    for name in ROWS:
        print(f"replay: evaluating selected miniature {name}", flush=True)
        result = evaluate(
            store,
            inv,
            name,
            device,
            options=options,
            batch=64 if device.type == "cuda" else 16,
            workers=None if device.type == "cuda" else 0,
        )
        outputs[name] = result["digest"]
    from .report import report

    result = report(store, inv, repetitions=25)
    return dict(
        distributed=checks,
        eager_reference=reference,
        chosen_reference=slim,
        parity_warmup=dict(model="P0", forwards=2, updates=0),
        zero_cycles=zero,
        evaluations=outputs,
        report=result["digest"],
    )
