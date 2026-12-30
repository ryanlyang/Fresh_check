"""Continuous two-rank optimizer clock, transactional validation and segmented resume."""

import hashlib
import time
from contextlib import ExitStack
from dataclasses import asdict

import torch

from . import runtime as rt
from .artifacts import file_lock, receipt, verified
from .banks import Reader
from .data import Stream, to_device
from .models import seed_all
from .restart import commit, finished, restore
from .spec import FULL, MINI, TARGETS, TRACES, digest, require, row
from .trees import Trees


def advance(previous, keys):
    return hashlib.sha256(bytes.fromhex(previous) + keys.numpy().tobytes()).hexdigest()


def stream_state(stream, readers):
    b = stream.peek()
    values = {k: r.gather(b["key"], b["y"]) for k, r in readers.items()}
    return dict(
        cursor=stream.cursor,
        generator=stream.generator.get_state(),
        witness=rt.hash_tensors({**b, **values}),
    )


def verify_stream(stream, readers, state):
    current = stream_state(stream, readers)
    require(
        current["witness"] == state["witness"]
        and current["cursor"] == state["cursor"]
        and torch.equal(current["generator"], state["generator"]),
        "Restart next-row mismatch",
    )


def targets_for(readers, batch, device):
    return {
        k: r.gather(batch["key"], batch["y"]).to(device, non_blocking=True) for k, r in readers.items()
    }


def readers_for(stack, store, inv, name, mode, local):
    result = {}
    for teacher in TARGETS[name]:
        proof = finished(store, teacher)["selected"]["sha256"]
        reader = Reader(store, inv["splits"]["train"], teacher, proof, rt.rank(), mode, local)
        stack.callback(reader.close)
        result[teacher] = reader
    return result


def input_trees(store, inv, name):
    if name != "G":
        return None, None
    train = Trees(store, inv["splits"]["train"], verify=rt.rank() == 0)
    val = Trees(store, inv["splits"]["val"], verify=rt.rank() == 0)
    require(train.meta["stats"] == val.meta["stats"], "Refit validation tree moments")
    rt.barrier()
    return train, val


@torch.no_grad()
def validate(model, stream, device, schedule, index, stop):
    """Only the rank-zero unwrapped model enters this function."""
    model.eval()
    expected = schedule.batch * schedule.validation_batches
    right = torch.zeros((), dtype=torch.long, device=device)
    ce = torch.zeros((), dtype=torch.float64, device=device)
    witness = "00" * 32
    check = None
    start = time.perf_counter()
    cursor = stream.cursor
    for j in range(schedule.validation_batches):
        if stop():
            return None, None
        batch = stream.take()
        witness = advance(witness, batch["key"])
        inputs, y = to_device(batch, device)
        logits, _, _ = model(inputs, predict=False)
        require(
            logits.dtype == torch.float32 and logits.shape == (schedule.batch, 10),
            "Validation batch or precision mismatch",
        )
        if j == 0:
            check = dict(
                index=index,
                cursor=cursor,
                batch_size=len(y),
                keys=rt.hash_tensors(batch),
                logits=logits.cpu(),
            )
        right += (logits.argmax(1) == y).sum()
        ce += torch.nn.functional.cross_entropy(logits, y, reduction="sum").double()
    require(bool(torch.isfinite(ce)), "Invalid validation")
    n = int(right)
    return dict(
        index=index,
        correct=n,
        events=expected,
        accuracy=n / expected,
        ce=ce.item() / expected,
        stream=witness,
        seconds=time.perf_counter() - start,
    ), check


def _train(
    stack,
    store,
    inv,
    name,
    device,
    schedule,
    options,
    mode,
    local,
    workers,
    stop,
    pause_at,
    interrupt_check,
    trace,
    checkpoint_every,
):
    spec = row(name)
    if schedule == FULL:
        require(
            rt.world() == 2
            and device.type == "cuda"
            and workers is None
            and inv["splits"]["train"]["events"] == 100_000_000
            and inv["splits"]["val"]["events"] == 5_000_000
            and not pause_at
            and not interrupt_check
            and trace,
            "Production cannot use miniature controls",
        )
    else:
        require(schedule == MINI and store.home.name != "production", "Fixture isolation")
    require(rt.world() == 2, "Training requires exactly two ranks")
    began = time.perf_counter()
    model = rt.model_for(name, device, options)
    wrapped = rt.wrap(model, device)
    opt, scaler = rt.optimizer_for(model, device)
    initial = rt.hash_tensors(model.native.state_dict())
    rt.agree(initial, "initial native state")
    trees, val_trees = input_trees(store, inv, name)
    readers = readers_for(stack, store, inv, name, mode, local)
    parents = {k: r.meta["digest"] for k, r in readers.items()}
    if trees:
        parents.update(trees=trees.meta["digest"], val=val_trees.meta["digest"])
    binding = digest(
        dict(
            identity=store.identity,
            fit=spec,
            data=inv["identity"],
            parents=parents,
            options=options,
            initial=initial,
            schedule=asdict(schedule),
            world=rt.world(),
            mode=mode,
            workers=workers,
            precision="cuda" if device.type == "cuda" else "cpu",
        )
    )
    rt.agree(binding, "inputs")
    saved = restore(store, name, binding)
    previous = None
    progress = dict(
        attempt=0,
        successful=0,
        winner=0,
        best=-1,
        checks=[],
        traces={},
        phase="train",
        train_s=0.0,
        restore_s=0.0,
        skips=0,
    )
    train_hash, sums = "00" * 32, {}
    if saved:
        payload, previous = saved
        progress = payload["progress"]
        state = payload["ranks"][rt.rank()]
        model.load_state_dict(payload["model"], strict=True)
        model.counter = state["counter"]
        opt.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(state["scaler"])
        train_hash = state["train_hash"]
        sums = {k: v.to(device) for k, v in state["sums"].items()}
        require(
            opt.step_counter == progress["successful"] % 6
            and rt.hash_tensors(model.state_dict()) == state["model_sha256"],
            "Immediate restore drift",
        )
        del payload, saved
    rt.agree(
        (
            progress["attempt"],
            progress["phase"],
            progress["winner"],
            opt.step_counter,
            progress["successful"],
        ),
        "clock",
    )
    training = Stream(
        inv,
        "train",
        schedule.batch // 2,
        rt.rank(),
        2,
        spec["seed"],
        progress["attempt"],
        workers,
        trees,
    )
    stack.callback(training.close)
    validation = None
    if rt.rank() == 0:
        validation = Stream(
            inv,
            "val",
            schedule.batch,
            0,
            1,
            spec["seed"],
            len(progress["checks"]) * schedule.validation_batches,
            workers,
            val_trees,
        )
        stack.callback(validation.close)
    if previous:
        verify_stream(training, readers, state["training"])
        if validation:
            verify_stream(validation, {}, state["validation"])
        rt.restore_rng(state["rng"])
    else:
        seed_all(spec["seed"] + rt.rank())
    progress["restore_s"] += time.perf_counter() - began
    start = time.perf_counter()

    def save(winner=None):
        nonlocal previous
        rt.agree(
            (progress["attempt"], progress["successful"], opt.step_counter, scaler.get_scale()),
            "optimizer and scaler",
        )
        require(opt.step_counter == progress["successful"] % 6, "Lookahead counter mismatch")
        train_proof = stream_state(training, readers)
        val_proof = stream_state(validation, {}) if validation else None
        model_sha = rt.hash_tensors(model.state_dict())
        rt.agree(model_sha, "model and buffers")
        ranks = rt.collect(
            dict(
                rng=rt.rng(),
                training=train_proof,
                validation=val_proof,
                train_hash=train_hash,
                sums={k: v.cpu() for k, v in sums.items()},
                counter=model.counter,
                scaler=scaler.state_dict(),
                model_sha256=model_sha,
            )
        )
        if rt.rank() == 0:
            previous = commit(store, name, binding, model, opt, progress, ranks, previous, winner)
        rt.barrier()

    if rt.rank() == 0:
        receipt(
            store.fit(name) / "fit.json",
            dict(
                campaign=store.identity,
                binding=binding,
                spec=spec,
                parents=parents,
                native=initial,
                schedule=asdict(schedule),
                options=options,
                optimizer="Ranger",
                mode=mode,
                data=inv["identity"],
            ),
        )
    while progress["phase"] != "complete":
        if progress["phase"] == "validate":
            check_index = len(progress["checks"]) + 1
            scored, witness = None, None
            if validation:
                scored, witness = validate(model, validation, device, schedule, check_index, stop)
            scored = rt.collect(scored)[0]
            if scored is None or interrupt_check == check_index:
                # Discard the uncommitted cursor and winner. The journal still points to pre-score state.
                return False
            ids = rt.collect(train_hash)
            stats = rt.summed(torch.stack([sums[k] for k in sorted(sums)]).double())
            means = dict(
                zip(sorted(sums), (stats / (rt.world() * schedule.interval)).tolist(), strict=True)
            )
            means["trimmed_fraction"] = means["trimmed_jets"] / (schedule.batch // rt.world())
            last = progress["attempt"]
            scored.update(
                attempt=last,
                successful=progress["successful"],
                training=means,
                ramp=[min(1.0, (last - schedule.interval + 1) / 200000), min(1.0, last / 200000)],
                training_order=ids,
                skips=progress["skips"],
            )
            require(last == check_index * schedule.interval, "Validation clock changed")
            progress["checks"].append(scored)
            improved = scored["correct"] > progress["best"]
            if improved:
                progress.update(best=scored["correct"], winner=check_index)
            progress["phase"] = "complete" if last == schedule.steps else "train"
            progress["skips"] = 0
            train_hash, sums = "00" * 32, {}
            save(witness if improved else None)
            if rt.rank() == 0:
                print(name, "committed validation", check_index, scored["accuracy"], flush=True)
            start = time.perf_counter()
            continue

        model.train()
        batch = training.take()
        train_hash = advance(train_hash, batch["key"])
        inputs, truth = to_device(batch, device)
        targets = targets_for(readers, batch, device)
        attempt = progress["attempt"] + 1
        if trace and targets and attempt in TRACES:
            progress["traces"][str(attempt)] = rt.gradient_report(
                model, options, inputs, truth, targets, attempt, scaler.is_enabled()
            )
        skip, stats = rt.step(
            wrapped,
            model,
            opt,
            scaler,
            inputs,
            truth,
            targets,
            attempt,
            inject=schedule == MINI and name != "G" and attempt == 2,
        )
        if schedule == MINI and name != "G" and attempt == 2:
            require(skip, "Failed one-rank overflow fixture")
        progress["attempt"] = attempt
        progress["skips"] += int(skip)
        progress["successful"] += int(not skip)
        for k, v in stats.items():
            if k not in sums:
                sums[k] = torch.zeros((), dtype=torch.float64, device=device)
            sums[k].add_(v.double())
        if attempt % schedule.interval == 0:
            progress["phase"] = "validate"
        pause = attempt == pause_at or rt.stopping(stop, device)
        if pause or progress["phase"] == "validate" or attempt % checkpoint_every == 0:
            progress["train_s"] += time.perf_counter() - start
            save()
            if pause:
                return False
            start = time.perf_counter()
    require(
        progress["attempt"] == schedule.steps
        and len(progress["checks"]) == schedule.checks
        and progress["winner"] == max(progress["checks"], key=lambda c: c["correct"])["index"],
        "Incomplete fit or changed winner",
    )
    if rt.rank() == 0:
        index = verified(store.fit(name) / "committed.json", binding=binding)
        receipt(
            store.fit(name) / "complete.json",
            dict(
                campaign=store.identity,
                name=name,
                binding=binding,
                index=index["digest"],
                selected=index["generations"][0]["selected"],
                initial=initial,
                parents=parents,
                **progress,
            ),
        )
    rt.barrier()
    return True


def train(
    store,
    inv,
    name,
    device,
    *,
    schedule=FULL,
    options=None,
    mode="packed",
    local=None,
    workers=None,
    stop=lambda: False,
    pause_at=None,
    interrupt_check=None,
    trace=True,
    checkpoint_every=5000,
):
    """Returns False only for a resumable stop. Completion is journal-backed."""
    with ExitStack() as stack:
        if rt.rank() == 0:
            stack.enter_context(file_lock(store.fit(name) / "lease", blocking=False))
        rt.barrier()
        if (store.fit(name) / "complete.json").exists():
            existing = finished(store, name)
            require(existing["attempt"] == schedule.steps, "Foreign completed budget")
            return True
        return _train(
            stack,
            store,
            inv,
            name,
            device,
            schedule,
            options or {},
            mode,
            local,
            workers,
            stop,
            pause_at,
            interrupt_check,
            trace,
            checkpoint_every,
        )
