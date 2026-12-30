"""One model process per GPU. Independent worker, model and head randomness."""

import hashlib
import os
import random
from contextlib import contextmanager
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from part_ev_fullscale.optimizer import Ranger
from part_ev_fullscale.protocol import learning_rate

from .models import classifier, losses, make_fit
from .spec import require


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def barrier():
    if world() > 1:
        dist.barrier()


def collect(obj):
    if world() == 1:
        return [obj]
    results = [None] * world()
    dist.all_gather_object(results, obj)
    return results


def agree(value, label):
    require(all(x == value for x in collect(value)), "Ranks disagree on " + label)


def summed(tensor):
    if world() > 1:
        dist.all_reduce(tensor)
    return tensor


def stopping(stop, device):
    return bool(summed(torch.tensor(int(stop()), device=device)))


def configure():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


@contextmanager
def distributed():
    configure()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    props = torch.cuda.get_device_properties(device)
    require("A100" in props.name and props.total_memory >= 38 * 2**30, "Expected A100 >= 40 GB")
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    try:
        require(
            world() == 2 and rank() == local and os.environ["LOCAL_WORLD_SIZE"] == "2",
            "Expected two local ranks",
        )
        yield device
    finally:
        dist.destroy_process_group()


def rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())


@contextmanager
def isolated():
    state = rng()
    try:
        yield
    finally:
        restore_rng(state)


def hash_tensors(items):
    h = hashlib.sha256()
    for name, x in sorted(items.items()):
        x = x.detach().contiguous().cpu()
        h.update(repr((name, tuple(x.shape), str(x.dtype))).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def model_for(name, device, options):
    fit = make_fit(name, **options)
    if world() > 1 and name != "G":
        from part_ev_transformer_sporc.normalization import convert

        fit = convert(fit, cpu_equations=device.type == "cpu")
    return fit.to(device)


def wrap(fit, device):
    if world() == 1:
        return fit
    return DDP(
        fit,
        device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=True,
        gradient_as_bucket_view=True,
    )


def optimizer_for(model, device):
    opt = Ranger(p for p in model.parameters() if p.requires_grad)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and model.family != "G")
    return opt, scaler


def step(wrapped, model, opt, scaler, inputs, truth, targets, attempt, *, inject=False, parity=False):
    """Update clock is one-based. A nonfinite gradient on either rank skips both."""
    for group in opt.param_groups:
        group["lr"] = learning_rate(attempt - 1)
    opt.zero_grad(set_to_none=True)
    out = wrapped(inputs, amp=scaler.is_enabled())
    loss, _, _, stats = losses(model.name, out, truth, targets, attempt, parity=parity)
    scaler.scale(loss).backward()
    if inject and rank() == world() - 1:
        grad = next(p.grad for p in model.parameters() if p.grad is not None and p.grad.numel())
        grad.view(-1)[0] = float("inf")
    scaler.unscale_(opt)
    if scaler.is_enabled():
        infs = scaler._found_inf_per_device(opt)
        require(len(infs) == 1, "Expected one local GradScaler device")
        flag = next(iter(infs.values()))
    else:
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        require(grads and all(g is not None for g in grads), "Disconnected trainable tensor")
        flag = (~torch.isfinite(torch.stack(torch._foreach_norm(grads)))).any().float()
    status = torch.stack((flag, (~torch.isfinite(loss.detach())).float()))
    if world() > 1:
        dist.all_reduce(status, op=dist.ReduceOp.MAX)
    skip, bad_loss = status.tolist()
    require(not bad_loss, "Nonfinite training loss")
    if scaler.is_enabled():
        flag.copy_(status[0])
        scaler.step(opt)
        scaler.update()
    else:
        require(not skip or inject, "Nonfinite FP32 gradients")
        if not skip:
            opt.step()
    stats.update(
        dict(
            zip(
                ("trimmed_jets", "particles_removed", "particles_input"),
                model.trim_stats.unbind(),
                strict=True,
            )
        )
    )
    return bool(skip), stats


def gradient_report(model, options, inputs, truth, targets, attempt, amp):
    """Isolated replica, same RNG and BN state. Reduce before measuring global gradients."""
    with isolated():
        orig = rng()
        clone = model_for(model.name, truth.device, options)
        clone.load_state_dict(model.state_dict(), strict=True)
        clone.counter = model.counter
        clone.train()
        if model.family == "L":
            clone.native.inspect_readout = True
        restore_rng(orig)
        out = clone(inputs, amp=amp)
        # Slim projects every token before selecting the globals. Differentiate
        # the common projection input, then select the same global rows.
        readout, indices = clone.native.readout_input if model.family == "L" else (out[1], None)
        total, ce, aux, _ = losses(model.name, out, truth, targets, attempt)
        excluded = {id(p) for p in classifier(clone.native, model.family).parameters()}
        shared = [p for p in clone.native.parameters() if p.requires_grad and id(p) not in excluded]
        vectors = {}
        for key, term in {"ce": ce, **aux, "total": total}.items():
            grads = torch.autograd.grad(
                term, [readout] + shared, retain_graph=key != "total", allow_unused=True
            )
            encoder = torch.cat(
                [
                    (g if g is not None else torch.zeros_like(p)).float().flatten()
                    for g, p in zip(grads[1:], shared, strict=True)
                ]
            )
            h = (grads[0] if indices is None else grads[0][0, indices]).float().flatten()
            if world() > 1:
                encoder = summed(encoder) / world()
                pieces = [torch.empty_like(h) for _ in range(world())]
                dist.all_gather(pieces, h)
                h = torch.cat(pieces) / world()
            vectors[key] = (encoder, h)
        result = {}
        for i, group in enumerate(("encoder", "readout")):
            base = vectors["ce"][i].double()
            n0 = base.norm().item()
            result[group] = {}
            for key, pair in vectors.items():
                x = pair[i].double()
                n = x.norm().item()
                result[group][key] = dict(
                    norm=n,
                    ratio=n / n0 if n0 else None,
                    cosine=x.dot(base).item() / (n * n0) if n * n0 else None,
                )
        return result
