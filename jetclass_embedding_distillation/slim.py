"""L-GATr 1.4.4, pinned tag_slim with native JetClass scalar observations."""

import hashlib
import sys
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .spec import HERE, require

SCALARS = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3, 16, 15, 4)
AUTHOR_TO_CAMPAIGN = (0, 1, 2, 3, 4, 5, 9, 8, 6, 7)
DISCONNECTED = (
    "blocks.11.mlp.layers.0.linear.weight_v",
    "blocks.11.mlp.layers.1.weight_v",
    "linear_out.weight_v",
)
WHEELS = {
    "lgatr-1.4.4-py3-none-any.whl": "ebac4529970509a57d8bede824b498765dd933e02ee9c13fd2e8db58330c2e89",
    "einops-0.8.1-py3-none-any.whl": "919387eb55330f5757c6bea9165c5ff5cfe63a642682ea788a6d472576d81737",
    "opt_einsum-3.4.0-py3-none-any.whl": "69bb92469f86a1565195ece4ac0323943e83477171b91d24c35afe028a90d7cd",
}


@lru_cache(None)
def pinned_core():
    for name, expected in WHEELS.items():
        wheel = HERE / "vendor" / name
        require(hashlib.sha256(wheel.read_bytes()).hexdigest() == expected, "Dependency drift " + name)
        sys.path.insert(0, str(wheel))
    from lgatr.nets.lgatr_slim import LGATrSlim
    from lgatr.primitives.attention_backends import _REGISTRY

    import lgatr

    require(
        lgatr.__version__ == "1.4.4" and next(iter(WHEELS)) in lgatr.__file__,
        "An incompatible L-GATr was imported before the pinned overlay",
    )
    _REGISTRY["jc_sdpa"] = SimpleNamespace(attention=segment_attention)
    return LGATrSlim


def segment_attention(q, k, v, *, backend, slots, valid):
    """Packed core with independent, key-masked SDPA per jet. No inter-jet scores."""
    require(q.dtype == k.dtype == v.dtype == torch.float32, "Slim attention precision drift")
    b, width = valid.shape
    h, d = q.shape[1], q.shape[-1]

    def unpack(x):
        dense = x.new_zeros((b * width, h, d))
        dense.index_copy_(0, slots, x[0].transpose(0, 1))
        return dense.view(b, width, h, d).transpose(1, 2)

    out = F.scaled_dot_product_attention(
        unpack(q), unpack(k), unpack(v), attn_mask=valid[:, None, None, :]
    )
    return out.transpose(1, 2).reshape(-1, h, d)[slots].transpose(0, 1)[None]


def pack(features, vectors, mask):
    """Order is global, +z, -z, time, strict valid constituents in trimmer order."""
    valid = mask[:, 0].bool()
    batch = len(valid)
    lengths = valid.sum(1) + 4
    p = vectors.transpose(1, 2)[..., [3, 0, 1, 2]].double()
    refs = p.new_tensor([[1, 0, 0, 1], [1, 0, 0, -1], [1, 0, 0, 0]])
    p = torch.cat((refs.expand(batch, -1, -1), p), dim=1)
    momentum2 = p[..., 1:].square().sum(-1)
    p[..., 0] = torch.where(
        p[..., 0].square() - momentum2 < 0.005**2, (momentum2 + 0.005**2).sqrt(), p[..., 0]
    )
    p[:, 3:] /= 20.0
    v = F.pad(p, (0, 0, 1, 0)).float()
    s = F.pad(features[:, SCALARS, :].transpose(1, 2), (0, 1, 4, 0))
    s[:, 0, -1] = 1.0
    keep = F.pad(valid, (4, 0), value=True)
    return v[keep][None, :, None], s[keep][None], lengths


def attention_args(lengths, backend):
    if backend == "xformers":
        from xformers.ops.fmha.attn_bias import BlockDiagonalMask

        return dict(attn_bias=BlockDiagonalMask.from_seqlens(lengths.tolist(), device=lengths.device))
    require(backend == "sdpa", "Unsupported slim attention")
    valid = torch.arange(int(lengths.max()), device=lengths.device)[None] < lengths[:, None]
    return dict(backend="jc_sdpa", valid=valid, slots=valid.flatten().nonzero().flatten())


class Slim(nn.Module):
    def __init__(self, backend="sdpa", compiled=False):
        super().__init__()
        from weaver.nn.model.ParticleTransformer import SequenceTrimmer

        self.trimmer = SequenceTrimmer(enabled=True)
        self.backend = backend
        self.net = pinned_core()(
            in_v_channels=1,
            out_v_channels=0,
            hidden_v_channels=32,
            in_s_channels=18,
            out_s_channels=10,
            hidden_s_channels=96,
            num_blocks=12,
            num_heads=8,
            nonlinearity="gelu",
            mlp_ratio=4,
            attn_ratio=1,
        )
        # No scalar output depends on the final MLP's vector branch or empty projection.
        for name in DISCONNECTED:
            self.net.get_parameter(name).requires_grad_(False)
        if compiled:
            for block in self.net.blocks:
                block.compile(dynamic=True)

    def forward_prepared(self, v, s, lengths):
        kw = attention_args(lengths, self.backend)
        global_idx = lengths.cumsum(0) - lengths
        v, s = self.net.linear_in(v, s)
        for block in self.net.blocks:
            v, s = block(v, s, **kw)
        if getattr(self, "inspect_readout", False):
            self.readout_input = (s, global_idx)
        _, logits = self.net.linear_out(v, s)
        return logits[0, global_idx], s[0, global_idx]

    def forward(self, points, features, vectors, mask):
        with torch.no_grad(), torch.autocast(features.device.type, enabled=False):
            f, v, m, _ = self.trimmer(features, vectors, mask)
            prepared = pack(f, v, m)
        return self.forward_prepared(*prepared)
