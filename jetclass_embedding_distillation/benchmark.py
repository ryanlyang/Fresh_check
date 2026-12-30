"""Raw two-rank evidence and a separate deterministic resource adjudicator."""

import gc
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from . import runtime as rt
from .artifacts import GIB, atomic, file_sha256, receipt, verified, verify_file
from .data import Stream, to_device
from .engine import advance, input_trees, readers_for, stream_state, targets_for, verify_stream
from .models import make_fit, seed_all
from .quality import example, graph_example
from .spec import FULL, ROWS, TARGETS, require, row

# At least one transition between full 1% windows per rank. Validation has 2 workers.
TIMED = 2100
VALIDATION = 128
WARMUP = 8
HEADROOM = 0.10


def stamp(device):
    torch.cuda.synchronize(device)
    return time.perf_counter()


def host_peak():
    import resource

    # RUSAGE_SELF excludes children. Live worker VmHWM is captured separately.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    import subprocess

    report = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
        timeout=30,
    )
    sample = (
        sum(
            int(row.split(",")[1])
            for row in report.splitlines()
            if row.split(",")[0].strip() == str(os.getpid())
        )
        * 2**20
    )
    require(sample > 0, "Missing GPU process measurement")
    # CUDA allocator peaks include temporary tensors. Add current driver/NCCL overhead.
    overhead = max(sample - torch.cuda.memory_reserved(device), 0)
    return dict(
        allocated=torch.cuda.max_memory_allocated(device),
        reserved=torch.cuda.max_memory_reserved(device),
        gpu_process_sample=sample,
        gpu_peak_estimate=overhead + torch.cuda.max_memory_reserved(device),
        capacity=total,
        free=free,
        process_peak=host_peak(),
        gpu=torch.cuda.get_device_name(device),
    )


def worker_peak(stream):
    high = 0
    for w in stream.it._workers:
        text = Path(f"/proc/{w.pid}/status").read_text()
        field = next(line for line in text.splitlines() if line.startswith("VmHWM:"))
        high += int(field.split()[1]) * 1024
    return high


def full_shapes(name, device, options):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    start = stamp(device)
    m = rt.model_for(name, device, options)
    wrapped = rt.wrap(m, device)
    opt, scaler = rt.optimizer_for(m, device)
    x = graph_example([127] * 256, device) if name == "G" else example(256, 128, device, False)
    t = {key: torch.randn(256, 128, device=device) for key in TARGETS[name]}
    y = torch.arange(256, device=device) % 10
    before = stamp(device)
    skip, stats = rt.step(wrapped, m, opt, scaler, x, y, t, 1)
    precision = m.last_precision
    require(m.trim_stats[1].item() == 0, "Worst shape was trimmed")
    elapsed = stamp(device) - before
    opt.zero_grad(set_to_none=True)
    del x
    inference = None
    if rt.rank() == 0:
        with torch.no_grad():
            x = graph_example([127] * 512, device) if name == "G" else example(512, 128, device, False)
            m.eval()
            start_inference = stamp(device)
            z = m(x, predict=False)[0]
            require(
                z.dtype == torch.float32 and z.shape == (512, 10) and bool(torch.isfinite(z).all()),
                "Failed maximum FP32 validation",
            )
            inference = stamp(device) - start_inference
    rt.barrier()
    return dict(
        name=name,
        rank=rt.rank(),
        shape=[256, 128],
        amp=scaler.is_enabled(),
        precision=precision,
        overflow=skip,
        build_s=before - start,
        forward_backward_s=elapsed,
        inference_s=inference,
        memory=memory(device),
        ce=float(stats["ce"]),
    )


def shapes(store, options, device):
    results = {}
    for name in ("G", "P", "S", "P0", "P1", "L0", "L1", "L3"):
        results[name] = rt.collect(full_shapes(name, device, options))
        gc.collect()
        torch.cuda.empty_cache()
    if rt.rank() == 0:
        receipt(
            store.home / "shapes.json", dict(identity=store.identity, options=options, rows=results)
        )


def check_memory(m, name):
    require(
        0 < m["allocated"] <= m["reserved"] <= m["gpu_peak_estimate"] <= (1 - HEADROOM) * m["capacity"]
        and 0 < m["gpu_process_sample"] <= m["gpu_peak_estimate"]
        and m["capacity"] >= 38 * GIB
        and "A100" in m["gpu"]
        and m["process_peak"] > 0,
        f"{name} lacks GPU headroom or memory evidence",
    )


def verify_shapes(evidence):
    require(
        set(evidence["rows"]) == {"G", "P", "S", "P0", "P1", "L0", "L1", "L3"}, "Missing shape test"
    )
    for name, rows in evidence["rows"].items():
        require(len(rows) == 2, "Incomplete rank pair")
        for i, r in enumerate(rows):
            precision = r["precision"]
            require(
                precision["predictions"] == {key: "torch.float32" for key in TARGETS[name]}
                and precision["logits"] == ("torch.float32" if name == "G" else "torch.float16"),
                "Actual training precision differs from policy",
            )
            require(
                r["name"] == name
                and r["shape"] == [256, 128]
                and r["rank"] == i
                and r["amp"] == (name != "G")
                and r["forward_backward_s"] > 0
                and (r["inference_s"] > 0 if i == 0 else r["inference_s"] is None),
                "Bad maximum test",
            )
            check_memory(r["memory"], name)


def measure(store, inv, name, options, device, trees, val_trees, mode, local):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    rt.barrier()
    began = stamp(device)
    m = rt.model_for(name, device, options)
    wrapped = rt.wrap(m, device)
    opt, scaler = rt.optimizer_for(m, device)
    seed = row(name)["seed"]
    order = "00" * 32
    validation = None
    records, skipped = [], []
    with ExitStack() as stack:
        readers = readers_for(stack, store, inv, name, mode, local)
        loaded = stamp(device)
        train = Stream(inv, "train", 256, rt.rank(), 2, seed, trees=trees)
        stack.callback(train.close)
        val = None
        if rt.rank() == 0:
            val = Stream(inv, "val", 512, 0, 1, seed, trees=val_trees)
            stack.callback(val.close)
        seed_all(seed + rt.rank())
        # Start with the actual maximum trimmer bypass. Timing begins after warm-up.
        for i in range(WARMUP + TIMED):
            if i == WARMUP:
                rt.barrier()
                first = tick = stamp(device)
            batch = train.take()
            order = advance(order, batch["key"])
            x, y = to_device(batch, device)
            targets = targets_for(readers, batch, device)
            skip, _ = rt.step(wrapped, m, opt, scaler, x, y, targets, i + 1)
            if skip:
                skipped.append(i + 1)
            if i >= WARMUP and (i + 1 - WARMUP) % 100 == 0:
                now = stamp(device)
                records.append(now - tick)
                tick = now
        rt.barrier()
        train_end = stamp(device)
        if val is not None:
            m.eval()
            val_order = "00" * 32
            with torch.inference_mode():
                for _ in range(VALIDATION):
                    batch = val.take()
                    val_order = advance(val_order, batch["key"])
                    x, y = to_device(batch, device)
                    z = m(x, predict=False)[0]
                    require(
                        z.dtype == torch.float32 and torch.isfinite(z).all().item(), "Bad validation"
                    )
                validation = dict(
                    seconds=stamp(device) - train_end, order=val_order, batches=VALIDATION
                )
        rt.barrier()
        children = worker_peak(train) + (worker_peak(val) if val else 0)
        wait = {k: v.wait_s for k, v in readers.items()}
        rt.agree((opt.step_counter, skipped, scaler.get_scale()), "benchmark AMP decisions")
        rt.agree(rt.hash_tensors(m.state_dict()), "post-benchmark model")
        witness = stream_state(train, readers)
        validation_witness = stream_state(val, {}) if val else None
        # Time a real optimizer checkpoint with a readback. Never install these weights.
        proof = store.scratch / "bench" / name / f"{mode}-{rt.rank()}.pt"
        checkpoint_start = stamp(device)
        with atomic(proof) as f:
            torch.save(
                dict(
                    model=m.state_dict(),
                    optimizer=opt.state_dict(),
                    training=witness,
                    validation=validation_witness,
                    mode=mode,
                    rank=rt.rank(),
                    name=name,
                    identity=store.identity,
                    job=os.environ["SLURM_JOB_ID"],
                    rng=rt.rng(),
                    scaler=scaler.state_dict(),
                ),
                f,
            )
        checksum = file_sha256(proof)
        restored = torch.load(proof, map_location="cpu", weights_only=False)
        require(rt.hash_tensors(restored["model"]) == rt.hash_tensors(m.state_dict()), "Corrupt proof")
        checkpoint_s = stamp(device) - checkpoint_start
        closing = stamp(device)
    end = stamp(device)
    with ExitStack() as stack:
        readers = readers_for(stack, store, inv, name, mode, local)
        train = Stream(inv, "train", 256, rt.rank(), 2, seed, WARMUP + TIMED, trees=trees)
        stack.callback(train.close)
        if rt.rank() == 0:
            val = Stream(inv, "val", 512, 0, 1, seed, VALIDATION, trees=val_trees)
            stack.callback(val.close)
            verify_stream(val, {}, restored["validation"])
        verify_stream(train, readers, restored["training"])
        rt.barrier()
        replay_s = stamp(device) - end
    return dict(
        rank=rt.rank(),
        mode=mode,
        name=name,
        order=order,
        raw_seconds_per_100=records,
        replay_s=replay_s,
        witness=witness["witness"],
        start_s=first - began,
        preload_s=loaded - began,
        target_wait_s=wait,
        train_s=train_end - first,
        skipped=skipped,
        validation=validation,
        checkpoint_s=checkpoint_s,
        checkpoint_bytes=proof.stat().st_size,
        proof=checksum,
        memory=memory(device),
        worker_peak=children,
        shutdown_s=end - closing,
        workers_stopped=True,
    )


def run(store, inv, name, device, options, local=None, limit_min=1440):
    start = stamp(device)
    trees, val_trees = input_trees(store, inv, name)
    trees_s = stamp(device) - start
    modes = ["packed", "ram"] if TARGETS[name] else ["packed"]
    if TARGETS[name] and local:
        modes.append("stage")
    evidence = {
        mode: rt.collect(measure(store, inv, name, options, device, trees, val_trees, mode, local))
        for mode in modes
    }
    if rt.rank() == 0:
        receipt(
            store.home / "bench" / name / "raw.json",
            dict(
                identity=store.identity,
                name=name,
                inventory=inv["identity"],
                options=options,
                ranks=evidence,
                trees_s=trees_s,
                limit_min=limit_min,
                memory_gib=int(os.environ["SLURM_MEM_PER_NODE"]) / 1024,
                job=os.environ["SLURM_JOB_ID"],
            ),
        )


def adjudicate(raw):
    """Derive from the actual rank traces. Failure never depends on classification accuracy."""
    name, modes = raw["name"], raw["ranks"]
    require(
        name in ROWS
        and set(modes)
        in (({"packed", "ram"}, {"packed", "ram", "stage"}) if TARGETS[name] else ({"packed"},)),
        "Missing storage comparison",
    )
    costs = {}
    for mode, pair in modes.items():
        skips = pair[0]["skipped"]
        require(
            len(pair) == 2
            and skips == pair[1]["skipped"]
            and skips == sorted(set(skips))
            and all(1 <= k <= TIMED + WARMUP for k in skips)
            and len(skips) < TIMED + WARMUP,
            "Invalid AMP trace",
        )
        for i, r in enumerate(pair):
            check_memory(r["memory"], name)
            times = r["raw_seconds_per_100"]
            require(
                r["rank"] == i
                and r["name"] == name
                and r["mode"] == mode
                and len(times) == TIMED // 100
                and all(math.isfinite(v) and v > 0 for v in times)
                and abs(sum(times) - r["train_s"]) < max(10.0, 0.05 * r["train_s"])
                and r["order"] == modes["packed"][i]["order"]
                and r["workers_stopped"]
                and r["witness"] == modes["packed"][i]["witness"]
                and r["replay_s"] > 0
                and r["worker_peak"] > 0
                and 0 < r["checkpoint_bytes"] < 64 * 2**20
                and r["start_s"] >= r["preload_s"] > 0
                and r["shutdown_s"] >= 0
                and set(r["target_wait_s"]) == set(TARGETS[name])
                and r["checkpoint_s"] > 0,
                "Invalid benchmark record",
            )
        host = sum(r["memory"]["process_peak"] + r["worker_peak"] for r in pair)
        require(host < 0.90 * raw["memory_gib"] * GIB, "Insufficient host memory margin")
        val = pair[0]["validation"]
        require(
            pair[1]["validation"] is None
            and val["batches"] == VALIDATION
            and val["seconds"] > 0
            and val["order"] == modes["packed"][0]["validation"]["order"],
            "Validation mismatch",
        )
        start = max(r["start_s"] for r in pair) + raw["trees_s"]
        step = max(r["train_s"] for r in pair) / TIMED
        check = val["seconds"] * FULL.validation_batches / VALIDATION
        save = max(r["checkpoint_s"] for r in pair)
        finish = max(r["shutdown_s"] for r in pair)
        steady = step * FULL.steps + FULL.checks * check + 250 * save
        restart = max(r["replay_s"] for r in pair) + raw["trees_s"] + save
        reserve = max(900, 2 * (finish + save))
        useful = raw["limit_min"] * 60 - reserve
        require(useful > max(start, restart) + 600, "No safe room for continuation")
        segments = max(1, math.ceil((1.30 * steady + start) / (useful - max(start, restart))))
        costs[mode] = dict(
            start_s=start,
            step_s=step,
            check_s=check,
            checkpoint_s=save,
            shutdown_s=finish,
            host_bytes=host,
            restart_s=restart,
            segments=segments,
            train_s=start + steady + segments * finish + (segments - 1) * restart,
            evaluation_s=val["seconds"] * 5e6 / (512 * VALIDATION),
            export_proxy_s=val["seconds"] * 1e8 / (512 * VALIDATION),
        )
    choice = "packed"
    if "ram" in modes and costs["packed"]["train_s"] > 1.02 * costs["ram"]["train_s"]:
        choice = min(costs, key=lambda k: costs[k]["train_s"])
    c = costs[choice]
    reserve = math.ceil(max(900, 2 * (c["shutdown_s"] + c["checkpoint_s"])))
    return dict(
        mode=choice,
        measured=costs,
        training_gpu_hours=c["train_s"] * 2 / 3600,
        budget_seconds=math.ceil(c["train_s"] * 1.30 + reserve),
        reserve_seconds=reserve,
    )


def inspect_proof(payload, raw, r):
    name = raw["name"]
    for key in ("job", "name", "identity"):
        require(payload[key] == raw[key], "Checkpoint identity drift " + key)
    require(
        payload["rank"] == r["rank"]
        and payload["mode"] == r["mode"]
        and payload["training"]["witness"] == r["witness"]
        and payload["training"]["cursor"] == TIMED + WARMUP
        and (
            payload["validation"]["cursor"] == VALIDATION
            if r["rank"] == 0
            else payload["validation"] is None
        ),
        "Benchmark restart mismatch",
    )
    model = make_fit(name)
    model.load_state_dict(payload["model"], strict=True)
    opt = payload["optimizer"]
    count = TIMED + WARMUP - len(r["skipped"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    require(
        len(opt["slow"]) == len(trainable)
        and opt["schema"] == "full_ranger_v1"
        and opt["step_counter"] == count % 6
        and bool(payload["scaler"]) == (name != "G"),
        "Invalid scaler or Lookahead state",
    )
    inner = opt["inner"]
    (group,) = inner["param_groups"]
    require(
        group["params"] == list(range(len(trainable)))
        and set(group["params"]) == set(inner["state"])
        and group["buffer"][count % 10][0] == count
        and group["lr"] == 0.001
        and group["eps"] == 1e-5
        and tuple(group["betas"]) == (0.95, 0.999)
        and group["weight_decay"] == 0,
        "RAdam settings or cache drift",
    )
    require(all(torch.isfinite(x).all() for x in payload["model"].values()), "Nonfinite model")
    for i, (p, slow) in enumerate(zip(trainable, opt["slow"], strict=True)):
        state = inner["state"][i]
        require(
            state["step"] == count
            and all(
                t.shape == p.shape and torch.isfinite(t).all()
                for t in (slow, state["exp_avg"], state["exp_avg_sq"])
            ),
            "Invalid optimizer moments",
        )
    return rt.hash_tensors(payload["model"])


def review(store, inv, name, options):
    base = store.home / "bench" / name
    raw = verified(
        base / "raw.json",
        identity=store.identity,
        name=name,
        inventory=inv["identity"],
        options=options,
    )
    result = adjudicate(raw)
    for mode, pair in raw["ranks"].items():
        require(mode in ("ram", "stage", "packed"), "Unknown strategy")
        models = []
        for i, r in enumerate(pair):
            path = store.scratch / "bench" / name / f"{mode}-{i}.pt"
            verify_file(path, r["proof"])
            require(path.stat().st_size == r["checkpoint_bytes"], "Benchmark proof size drift")
            models.append(
                inspect_proof(torch.load(path, map_location="cpu", weights_only=False), raw, r)
            )
        require(models[0] == models[1], "Checkpoint disagreement")
    return receipt(
        base / "decision.json", dict(identity=store.identity, name=name, raw=raw["digest"], **result)
    )


def decision(store, name):
    base = store.home / "bench" / name
    raw = verified(base / "raw.json", identity=store.identity, name=name)
    return verified(
        base / "decision.json", identity=store.identity, name=name, raw=raw["digest"], **adjudicate(raw)
    )
