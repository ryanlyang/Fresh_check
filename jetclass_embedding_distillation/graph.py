"""C/A, tree_graph, EdgeBlock and pool adapted from HLT_Classification
7712c601ae424c11f8009f82ff481529ca6c8e61 src/hlt_classification/run3_hydra/graphs.py.
The reference implementation stays here as the numerical oracle for cluster.c.
"""

import ctypes
import heapq
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as fn

from .spec import HERE, require


def cluster(p4):
    """Exclusive Cambridge/Aachen with deterministic physical multiset tie breaking."""
    v = np.array(p4, dtype=np.float64, copy=True)
    n = len(v)
    require(
        n and v.shape == (n, 4) and np.isfinite(v).all() and (v[:, 3] >= 0).all(), "Invalid tree input"
    )
    v[v == 0] = 0.0
    v = v[np.lexsort(v.T[::-1])]
    vectors = np.empty((2 * n - 1, 4), np.float64)
    vectors[:n] = v
    features = np.empty((n - 1, 5), np.float64)
    children = np.empty((n - 1, 2), np.int16)
    keys = [(tuple(x),) for x in v]
    y, phi = np.empty((2, 2 * n - 1))
    queue, live = [], set()

    def validate(x):
        e2, p2 = x[..., 3] ** 2, (x[..., :3] ** 2).sum(-1)
        require((e2 - p2 >= -1.0e-6 * np.maximum(1.0, np.maximum(e2, p2))).all(), "Bad invariant mass")
        return np.sqrt(np.maximum(e2 - p2, 0.0))

    def add(i):
        px, py, pz, e = vectors[i]
        y[i] = 0.5 * np.log(max(e + pz, 1.0e-12) / max(e - pz, 1.0e-12))
        phi[i] = np.arctan2(py, px)
        if live:
            ids = np.fromiter(live, np.int64)
            dp = phi[i] - phi[ids]
            d2 = (y[i] - y[ids]) ** 2 + np.arctan2(np.sin(dp), np.cos(dp)) ** 2
            for j, dist in zip(ids.tolist(), d2.tolist(), strict=True):
                a, b = (j, i) if keys[j] <= keys[i] else (i, j)
                heapq.heappush(queue, (dist, keys[a], keys[b], a, b))
        live.add(i)

    validate(v)
    for i in range(n):
        add(i)
    for j in range(n - 1):
        while True:
            *_, a, b = heapq.heappop(queue)
            if a in live and b in live:
                break
        pa, pb = (float(np.hypot(*vectors[t, :2])) for t in (a, b))
        if (-pa, keys[a]) > (-pb, keys[b]):
            a, b, pa, pb = b, a, pb, pa
        dy = y[b] - y[a]
        dp = phi[b] - phi[a]
        dp = np.arctan2(np.sin(dp), np.cos(dp))
        dr = math.hypot(dy, dp)
        vectors[n + j] = vectors[a] + vectors[b]
        mass = validate(vectors[n + j])
        features[j, :4] = np.log(
            np.maximum(1.0e-8, [pb * dr, dr, pb / (pa + pb) if pa + pb else 0.0, mass])
        )
        features[j, 4] = math.atan2(dy, dp) / math.pi if dy or dp else 0.0
        children[j] = a, b
        live.difference_update([a, b])
        keys.append(tuple(sorted(keys[a] + keys[b])))
        add(n + j)
    return features, children, vectors[-1]


def compile_kernel(destination):
    path = Path(destination)
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            str(HERE / "cluster.c"),
            "-lm",
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


class Cluster:
    """Compact arrays, exact counts. Children index the previous splits in their jet."""

    def __init__(self, library=None):
        self.kernel = None
        if library:
            self.kernel = ctypes.CDLL(str(Path(library).resolve(strict=True))).jc_cluster
            self.kernel.restype = ctypes.c_int
            self.kernel.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5

    def calculate(self, vectors, sizes):
        sizes = np.asarray(sizes)
        require(
            sizes.ndim == 1
            and sizes.dtype.kind in "iu"
            and len(sizes)
            and (sizes >= 1).all()
            and (sizes <= 128).all(),
            "Invalid leaf count",
        )
        sizes = np.ascontiguousarray(sizes, dtype=np.int32)
        v = np.ascontiguousarray(vectors, dtype=np.float64)
        require(v.shape == (int(sizes.sum()), 4) and np.isfinite(v).all(), "Bad vectors")
        offsets = np.concatenate(([0], np.cumsum(sizes - 1, dtype=np.int64)))
        nodes = np.empty((offsets[-1], 5), dtype=np.float64)
        children = np.empty((offsets[-1], 2), dtype=np.int16)
        roots = np.empty((len(sizes), 4), dtype=np.float64)
        if self.kernel:
            index = self.kernel(
                len(sizes), *(a.ctypes.data for a in (sizes, v, nodes, children, roots))
            )
            require(index == 0, f"Bad invariant mass or invalid jet at index {index - 1}")
        else:
            for i, n in enumerate(sizes):
                start, stop = offsets[i : i + 2]
                lo = start + i
                nodes[start:stop], children[start:stop], roots[i] = cluster(v[lo : lo + n])
        children = np.maximum(children - np.repeat(sizes, sizes - 1)[:, None], -1).astype(np.int16)
        validate_trees(offsets, nodes, children)
        return offsets, nodes, children, roots

    def check(self, vectors, sizes):
        ref = Cluster().calculate(vectors, sizes)
        got = self.calculate(vectors, sizes)
        for k in (0, 2):
            np.testing.assert_array_equal(got[k], ref[k])
        for k in (1, 3):
            np.testing.assert_allclose(got[k], ref[k], atol=2e-10, rtol=2e-10)


def validate_trees(offsets, nodes, children):
    n = np.diff(offsets)
    require(
        offsets[0] == 0
        and offsets[-1] == len(nodes)
        and nodes.shape == (len(nodes), 5)
        and children.shape == (len(nodes), 2)
        and np.isfinite(nodes).all()
        and ((n >= 0) & (n < 128)).all(),
        "Bad tree dimensions",
    )
    base = np.repeat(offsets[:-1], n)
    i, j = np.nonzero(children >= 0)
    targets = base[i] + children[i, j]
    require((children >= -1).all() and (targets < i).all(), "Invalid split order")
    parents = np.bincount(targets, minlength=len(nodes))
    parents[offsets[1:][n > 0] - 1] += 1
    require((parents == 1).all(), "Broken tree or duplicate child")


class ValidBN(nn.BatchNorm1d):
    """Global population over compact valid rows. Empty ranks enter every collective."""

    def forward(self, x):
        sync = (
            self.training
            and not getattr(self, "serial_reference", False)
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )
        if not sync:
            if self.training and len(x) < 2:
                return fn.batch_norm(
                    x,
                    self.running_mean,
                    self.running_var,
                    self.weight,
                    self.bias,
                    training=False,
                    eps=self.eps,
                )
            return super().forward(x)
        from torch.distributed.nn.functional import all_reduce

        # Count once per graph population in GraphTeacher.forward.
        count = self.global_count
        if count < 2:
            return fn.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                eps=self.eps,
            )
        if count <= 16 and dist.get_world_size() == 2:
            # Exact native reduction for very small, ill-conditioned populations.
            # Padding contributions have disjoint support, including an empty rank.
            lo = count - len(x) if dist.get_rank() else 0
            full = all_reduce(fn.pad(x, (0, 0, lo, count - len(x) - lo)))
            return super().forward(full)[lo : lo + len(x)]
        mean = all_reduce(x.sum(0)) / count
        centered = x - mean
        var = all_reduce(centered.square().sum(0)) / count
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            self.running_mean.lerp_(mean, self.momentum)
            self.running_var.lerp_(var * count / (count - 1), self.momentum)
        return centered * (self.weight * torch.rsqrt(var + self.eps)) + self.bias


def pool(x, n):
    if not len(x):
        return x.new_zeros((len(n), x.shape[1])) + x.sum()
    return torch.segment_reduce(x, "sum", lengths=n) / n.clamp_min(1)[:, None]


def tree_graph(side):
    n = side["counts"]
    valid = torch.arange(side["nodes"].size(1), device=n.device)[None, :] < n[:, None]
    nodes = side["nodes"][valid]
    offsets = n.cumsum(0) - n
    children = side["children"].long()
    b, i, j = (children >= 0).nonzero(as_tuple=True)
    a, c = offsets[b] + i, offsets[b] + children[b, i, j]
    singleton = offsets[n == 1]
    row = torch.cat((a, c, singleton))
    col = torch.cat((c, a, singleton))
    by_edge = (row * max(1, len(nodes)) + col).argsort()
    degree = torch.zeros(len(nodes), dtype=torch.long, device=n.device)
    degree.scatter_add_(0, row, torch.ones_like(row))
    return nodes, (row[by_edge], col[by_edge], degree), n


class EdgeBlock(nn.Module):
    def __init__(self, dim, width, repeats):
        super().__init__()
        layers = []
        for j in range(repeats):
            layers.extend([nn.Linear(width if j else 2 * dim, width), ValidBN(width), nn.ReLU()])
        self.mlp = nn.Sequential(*layers)
        self.skip = nn.Linear(dim, width) if dim != width else nn.Identity()

    def forward(self, x, edges):
        i, j, degree = edges
        center = x[i]
        message = self.mlp(torch.cat((center, x[j] - center), 1))
        return (self.skip(x) + pool(message, degree)).relu()


class GraphTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.empty = nn.Parameter(torch.zeros(384))
        widths = [32, 32, 64, 64, 128, 128]
        self.blocks = nn.ModuleList(
            EdgeBlock(d, w, 2) for d, w in zip([5] + widths[:-1], widths, strict=True)
        )
        self.merge = nn.Sequential(nn.Linear(448, 384), ValidBN(384), nn.ReLU())
        self.readout = nn.Sequential(
            nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.LayerNorm(128)
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, side):
        x, edges, n = tree_graph(side)
        if (
            self.training
            and not getattr(self, "serial_reference", False)
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            counts = torch.tensor([len(edges[0]), len(x)], device=x.device)
            dist.all_reduce(counts)
            edge_count, node_count = counts.tolist()
            for layer in self.blocks.modules():
                if isinstance(layer, ValidBN):
                    layer.global_count = edge_count
            self.merge[1].global_count = node_count
        states = []
        for block in self.blocks:
            x = block(x, edges)
            states.append(x)
        pooled = pool(self.merge(torch.cat(states, 1)), n)
        h = self.readout(torch.where(n[:, None] > 0, pooled, self.empty))
        return self.classifier(h), h
