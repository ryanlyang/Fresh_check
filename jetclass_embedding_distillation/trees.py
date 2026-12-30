"""Resumable per-file TRAIN trees, followed by a fixed-moment validation pass."""

import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import awkward as ak
import numpy as np
import uproot

from .artifacts import (
    GIB,
    Moments,
    atomic,
    file_sha256,
    receipt,
    require_space,
    standardize,
    verified,
    verify_file,
)
from .graph import Cluster, validate_trees
from .spec import CLASS_NAMES, digest, require

RAW = np.dtype([("nodes", "<f8", (5,)), ("children", "<i2", (2,))])
NORMAL = np.dtype([("nodes", "<f4", (5,)), ("children", "<i2", (2,))])
LABELS = tuple("label_" + name for name in CLASS_NAMES)
COORDS = ("part_px", "part_py", "part_pz", "part_energy")


def vectors(rec, limit=None, chunk=4096):
    with uproot.open(rec["path"]) as root:
        tree = root["tree"]
        require(tree.num_entries == rec["num_entries"], "ROOT count changed")
        size = min(rec["rows"], limit or rec["rows"])
        for start in range(0, size, chunk):
            data = tree.arrays(
                list(COORDS + LABELS), entry_start=start, entry_stop=min(size, start + chunk)
            )
            for i, key in enumerate(LABELS):
                require(
                    bool(ak.all(data[key] == int(i == rec["label"]))),
                    "Tree truth changed: " + rec["name"],
                )
            columns = [data[k][:, :128] for k in COORDS]
            sizes = ak.to_numpy(ak.num(columns[0]))
            require(
                all(np.array_equal(sizes, ak.to_numpy(ak.num(x))) for x in columns),
                "Unaligned particle components",
            )
            yield np.column_stack([ak.to_numpy(ak.flatten(x)) for x in columns]).astype("f4"), sizes


def qualify(rec, cluster, limit=1024):
    start = perf_counter()
    v, sizes = next(vectors(rec, limit, limit))
    offsets = np.cumsum(sizes) - sizes
    selected = np.unique(np.r_[np.arange(min(8, len(sizes))), sizes.argsort()[-8:]])
    sample = np.concatenate([v[offsets[i] : offsets[i] + sizes[i]] for i in selected])
    cluster.check(sample, sizes[selected])
    begin = perf_counter()
    off, _, _, _ = cluster.calculate(v, sizes)
    return dict(
        file=rec["name"],
        jets=len(sizes),
        splits=int(off[-1]),
        max_particles=int(sizes.max()),
        parity_jets=len(selected),
        kernel_s=perf_counter() - begin,
        total_s=perf_counter() - start,
    )


def mapped(path, size, dtype):
    offsets = np.memmap(path, dtype="<i8", mode="r", shape=(size + 1,))
    require(
        offsets[0] == 0 and offsets.nbytes + int(offsets[-1]) * dtype.itemsize == path.stat().st_size,
        "Bad tree payload size",
    )
    rows = (
        np.memmap(path, dtype=dtype, offset=offsets.nbytes, mode="r", shape=(int(offsets[-1]),))
        if offsets[-1]
        else np.empty(0, dtype=dtype)
    )
    return offsets, rows


def raw_file(rec, base, cluster, identity):
    tag = base / (rec["name"] + ".raw.json")
    path = base / (rec["name"] + ".raw")
    done = base / (rec["name"] + ".json")
    if tag.exists():
        result = verified(tag, identity=identity, source=rec["sha256"], name=rec["name"])
        if not done.exists():
            verify_file(path, result["sha256"])
        return result
    require(not done.exists(), "Normalized tree has lost its raw provenance")
    stats = Moments(5)
    offsets = np.zeros(rec["rows"] + 1, dtype="<i8")
    clock = perf_counter()
    with atomic(path) as f:
        f.write(offsets)
        pos = 0
        for v, sizes in vectors(rec):
            off, x, links, _ = cluster.calculate(v, sizes)
            offsets[pos + 1 : pos + 1 + len(sizes)] = off[1:] + offsets[pos]
            pos += len(sizes)
            stats.add(x)
            arr = np.empty(len(x), dtype=RAW)
            arr["nodes"], arr["children"] = x, links
            f.write(arr)
        require(pos == rec["rows"], "Short tree generation")
        f.seek(0)
        f.write(offsets)
    return receipt(
        tag,
        dict(
            identity=identity,
            source=rec["sha256"],
            name=rec["name"],
            sha256=file_sha256(path),
            partial=stats.partial(),
            seconds=perf_counter() - clock,
        ),
    )


def normalize_file(rec, base, stats, identity):
    tag = base / (rec["name"] + ".json")
    raw = base / (rec["name"] + ".raw")
    dst = base / (rec["name"] + ".tree")
    parent = verified(base / (rec["name"] + ".raw.json"), identity=identity, source=rec["sha256"])
    fields = dict(
        identity=identity,
        source=rec["sha256"],
        name=rec["name"],
        raw=parent["sha256"],
        moments=digest(stats),
        rows=rec["rows"],
    )
    if tag.exists():
        info = verified(tag, **fields)
        verify_file(dst, info["sha256"])
    else:
        verify_file(raw, parent["sha256"])
        offsets, records = mapped(raw, rec["rows"], RAW)
        with atomic(dst) as f:
            f.write(offsets)
            for a in range(0, rec["rows"], 4096):
                bounds = offsets[a : a + 4097]
                src = records[bounds[0] : bounds[-1]]
                block = np.empty(len(src), dtype=NORMAL)
                block["nodes"] = standardize(src["nodes"], stats)
                block["children"] = src["children"]
                validate_trees(bounds - bounds[0], block["nodes"], block["children"])
                f.write(block)
        fields.update(splits=len(records), sha256=file_sha256(dst))
        del offsets, records, src, bounds
        info = receipt(tag, fields)
    # Only this stage's verified temporary raw file is superseded.
    if raw.exists():
        require(not raw.is_symlink() and raw.stat().st_nlink == 1, "Foreign raw payload")
        raw.unlink()
    return info


def build(store, inv, library=None, workers=2, stop=lambda: False):
    cluster = Cluster(library)
    for split in ("train", "val"):
        item = inv["splits"][split]
        root = store.scratch / "trees" / split
        root.mkdir(parents=True, exist_ok=True)
        identity = digest([store.identity, item["identity"], "T02_CA_fp64_v1"])
        records = item["files"]

        def raw(rec, root=root, identity=identity):
            if stop():
                raise InterruptedError("Tree preparation paused")
            require_space(root, GIB)
            return raw_file(rec, root, cluster, identity)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            if split == "train":
                moments = Moments(5)
                for item_info in pool.map(raw, records):
                    moments.merge(*item_info["partial"])
                stats = moments.freeze()
                # Production must use the same frozen TRAIN moments after a rebuild.
                prev = store.home / "trees/train/manifest.json"
                if prev.exists():
                    require(
                        verified(prev, identity=identity)["stats"] == stats, "Tree statistics changed"
                    )
            else:
                list(pool.map(raw, records))

            def norm(rec, root=root, stats=stats, identity=identity):
                if stop():
                    raise InterruptedError("Tree normalization paused")
                return normalize_file(rec, root, stats, identity)

            infos = list(pool.map(norm, records))
        manifest = store.home / "trees" / split / "manifest.json"
        body = dict(
            identity=identity,
            stats=stats,
            files=infos,
            split=split,
            events=item["events"],
            inventory=item["identity"],
        )
        if manifest.exists():
            require(verified(manifest)["digest"] == digest(body), "Rebuilt trees changed")
        else:
            receipt(manifest, body)


class Trees:
    def __init__(self, store, item, verify=True):
        split = item["files"][0]["split"]
        self.root = store.scratch / "trees" / split
        self.meta = verified(
            store.home / "trees" / split / "manifest.json",
            identity=digest([store.identity, item["identity"], "T02_CA_fp64_v1"]),
            inventory=item["identity"],
            events=item["events"],
            split=split,
        )
        for rec, proof in zip(item["files"], self.meta["files"], strict=True):
            require(
                proof["name"] == rec["name"]
                and proof["source"] == rec["sha256"]
                and proof["moments"] == digest(self.meta["stats"]),
                "Tree identity mismatch",
            )
            if verify:
                verify_file(self.path(rec), proof["sha256"])

    def path(self, rec):
        return self.root / (rec["name"] + ".tree")

    def window(self, records, a, b):
        # Copy only the requested rows. Every worker has its own short-lived mappings.
        size = len(records) * (b - a)
        nodes = np.zeros((size, 127, 5), dtype="f4")
        children = np.full((size, 127, 2), -1, dtype="i2")
        counts = np.empty(size, dtype=np.int64)
        for i, rec in enumerate(records):
            offsets, data = mapped(self.path(rec), rec["rows"], NORMAL)
            local = offsets[a : b + 1]
            chunk = data[local[0] : local[-1]]
            local = local - local[0]
            validate_trees(local, chunk["nodes"], chunk["children"])
            n = np.diff(local)
            idx = i * (b - a)
            counts[idx : idx + len(n)] = n
            rows = np.repeat(np.arange(idx, idx + len(n)), n)
            cols = np.arange(len(chunk)) - np.repeat(local[:-1], n)
            nodes[rows, cols] = chunk["nodes"]
            children[rows, cols] = chunk["children"]
        return dict(nodes=nodes, children=children, counts=counts)


def repair(store, inv, library, stop):
    restored = []
    cluster = Cluster(library)
    for split in ("train", "val"):
        item = inv["splits"][split]
        trees = Trees(store, item, verify=False)
        trees.root.mkdir(parents=True, exist_ok=True)
        for rec, proof in zip(item["files"], trees.meta["files"], strict=True):
            if stop():
                raise InterruptedError("Paused tree recovery")
            dest = trees.path(rec)
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=trees.root) as d:
                    tmp = Path(d)
                    require_space(tmp, GIB)
                    raw_file(rec, tmp, cluster, trees.meta["identity"])
                    info = normalize_file(rec, tmp, trees.meta["stats"], trees.meta["identity"])
                    require(info == proof and not dest.is_symlink(), "Rebuilt tree identity changed")
                    (tmp / dest.name).replace(dest)
                restored.append(rec["name"])
            verify_file(dest, proof["sha256"])
    return restored
