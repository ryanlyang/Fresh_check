"""Native classifier taps and training-only regression heads."""

import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graph import GraphTeacher
from .slim import Slim
from .spec import COUNTS, TARGETS, head_seed, require, row


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def backbone(family, seed, backend="sdpa", compiled=False):
    from part_ev_fullscale.model import reference_metadata

    reference_metadata()
    if family == "G":
        model = GraphTeacher()
    elif family == "L":
        model = Slim(backend, compiled)
    elif family == "S":
        from part_ev_state_compare.model import build_model

        model = build_model("state_layerwise", seed=seed)
    elif family == "P":
        from part_ev_fullscale.model import build_model

        model = build_model("part")
    else:
        raise ValueError("Unknown architecture")
    require(sum(p.numel() for p in model.parameters()) == COUNTS[family], "Parameter count drift")
    return model


def classifier(native, family):
    if family == "G":
        return native.classifier
    if family == "L":
        return native.net.linear_out.linear_s
    return native.mod.fc


def trimmer(native, family):
    if family == "G":
        return None
    return native.trimmer if family == "L" else native.mod.trimmer


class Fit(nn.Module):
    def __init__(self, name, *, backend="sdpa", compiled=False, deployment=False):
        super().__init__()
        spec = row(name)
        self.name = name
        self.family = spec["family"]
        self.native = backbone(self.family, spec["seed"], backend, compiled)
        self.heads = nn.ModuleDict()
        for teacher in () if deployment else TARGETS[name]:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(head_seed(name, teacher))
                self.heads[teacher] = nn.Sequential(
                    nn.Linear(96 if self.family == "L" else 128, 128), nn.GELU(), nn.Linear(128, 128)
                )
        self.trim_stats = None

    @property
    def counter(self):
        return getattr(trimmer(self.native, self.family), "_counter", 0)

    @counter.setter
    def counter(self, value):
        if self.family != "G":
            trimmer(self.native, self.family)._counter = value

    def forward(self, inputs, *, amp=False, predict=True):
        use_amp = amp and self.training and self.family != "G"
        if self.family == "G":
            logits, h = self.native(inputs)
            self.trim_stats = logits.new_zeros(3)
        else:
            captured = {}

            def mask_hook(module, args, result):
                captured["kept"] = result[2].sum(-1)

            def tap(module, args):
                captured["h"] = args[0]

            handles = [trimmer(self.native, self.family).register_forward_hook(mask_hook)]
            if self.family in ("P", "S"):
                self.native.mod.use_amp = use_amp  # Weaver sets its own inner context.
                handles.append(self.native.mod.fc.register_forward_pre_hook(tap))
            try:
                with torch.autocast(inputs[1].device.type, dtype=torch.float16, enabled=use_amp):
                    if self.family == "L":
                        logits, h = self.native(*inputs)
                    else:
                        logits = self.native(*inputs)
                        h = captured["h"]
            finally:
                for handle in handles:
                    handle.remove()
            before = inputs[3].bool().sum(-1)
            removed = before - captured["kept"]
            self.trim_stats = torch.stack(((removed > 0).sum(), removed.sum(), before.sum())).detach()
        with torch.autocast(h.device.type, enabled=False):
            predictions = {key: head(h.float()) for key, head in self.heads.items()} if predict else {}
        self.last_precision = dict(
            logits=str(logits.dtype),
            readout=str(h.dtype),
            predictions={k: str(v.dtype) for k, v in predictions.items()},
        )
        return logits, h, predictions


def make_fit(name, **kwargs):
    seed_all(row(name)["seed"])
    return Fit(name, **kwargs)


def losses(name, outputs, truth, targets, attempt, *, parity=False):
    require(1 <= attempt <= 1_000_000, "Invalid attempted step")
    logits, _, predictions = outputs
    require(tuple(predictions) == tuple(targets) == TARGETS[name], "Target list or order changed")
    ce = F.cross_entropy(logits.float(), truth)
    ramp = min(1.0, attempt / 200_000)
    total = ce
    terms, stats = {}, {"ce": ce.detach()}
    for k, peak in row(name)["targets"].items():
        pred = predictions[k].float()
        target = targets[k].detach()
        require(
            target.dtype == torch.float32 and pred.shape == target.shape == (len(truth), 128),
            "Bad target tensor",
        )
        l1 = F.smooth_l1_loss(pred, target, beta=1.0)
        terms[k] = l1 * (0.0 if parity else peak * ramp)
        total = total + terms[k]
        with torch.no_grad():
            stats.update(
                {
                    k + "_raw": l1.detach(),
                    k + "_weighted": terms[k].detach(),
                    k + "_pred_sd": pred.std(unbiased=False),
                    k + "_target_sd": target.std(unbiased=False),
                    k + "_cosine": F.cosine_similarity(pred, target).mean(),
                }
            )
    stats["total"] = total.detach()
    return total, ce, terms, stats
