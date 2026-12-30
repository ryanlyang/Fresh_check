"""Export each selected teacher once, transpose into integrity-checked rank windows."""

import hashlib
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .artifacts import (
    GIB,
    Moments,
    array_hash,
    atomic,
    file_sha256,
    receipt,
    require_space,
    standardize,
    verified,
    verify_file,
)
from .data import batches, finite, keys, rank_files, to_device, windows
from .models import classifier, trimmer
from .spec import TEACHERS, digest, require
from .trees import Trees

TAPS = {"P": "mod.fc.input", "S": "mod.fc.input", "G": "readout.LayerNorm.output"}


def finite_arrays(rec, trees=None, end=None, chunk=10_000, begin=0):
    if trees is None:
        yield from finite(rec, chunk=chunk, begin=begin, end=end)
    else:
        size = end or rec["rows"]
        for lo in range(begin, size, chunk):
            hi = min(size, lo + chunk)
            yield dict(
                trees.window([rec], lo, hi),
                key=keys([rec], lo, hi),
                y=np.full(hi - lo, rec["label"], dtype=np.int64),
            )


@torch.inference_mode()
def embeddings(model, device, rec, batch, trees, first_only=False, span=None):
    # Restoration must preserve both the original preprocessing chunk and
    # batch boundaries, including a partial final batch.
    lo, hi = span or (0, rec["rows"])
    start = lo // 10000 * 10000
    end = min(rec["rows"], (hi + 9999) // 10000 * 10000)
    cursor = start
    for arrays in finite_arrays(rec, trees, begin=start, end=end):
        for block in batches(arrays, batch):
            first = cursor
            cursor += len(block["key"])
            if cursor <= lo or first >= hi:
                continue
            inputs, y = to_device(block, device)
            raw, h, _ = model(inputs, predict=False)
            require(
                h.dtype == raw.dtype == torch.float32 and h.shape == (len(y), 128),
                "Expected FP32 raw teacher tap",
            )
            torch.testing.assert_close(classifier(model.native, model.family)(h), raw, rtol=0, atol=0)
            ids = block["key"].numpy()
            require(
                np.array_equal(ids, rec["offset"] + np.arange(first, cursor))
                and np.all(block["y"].numpy() == rec["label"]),
                "Wrong original row in export",
            )
            yield h[max(0, lo - first) : min(len(y), hi - first)].contiguous().cpu().numpy()
            if first_only:
                return
    require(cursor == end, "Short export")


def regenerate_block(root, block, records, meta, model, device, trees, stop=lambda: False):
    """Rebuild a missing block only if its bytes still match the published identity."""
    a, b = block["bounds"]
    dst = root / block["name"]
    require(
        not dst.exists() and model.name == meta["teacher"], "Unexpected repair destination or teacher"
    )
    require_space(root, len(records) * (b - a) * 513 + GIB)
    checksum = hashlib.sha256()
    with atomic(dst) as writer:
        labels = np.repeat(np.asarray([r["label"] for r in records], dtype="u1"), b - a)
        writer.write(labels)
        checksum.update(labels)
        for rec in records:
            if stop():
                raise InterruptedError("Paused bank recovery")
            values = np.concatenate(
                list(embeddings(model, device, rec, meta["batch"], trees, span=(a, b)))
            )
            require(values.shape == (b - a, 128), "Missing recovered embeddings")
            payload = standardize(values, meta["stats"])
            writer.write(payload)
            checksum.update(payload)
        require(
            checksum.hexdigest() == block["sha256"], "Recovery changed the bank. Publication refused."
        )
    read_block(root, block, records)


def repair(store, inv, teacher, model, selected, device, stop):
    item = inv["splits"]["train"]
    trees = Trees(store, item) if teacher == "G" else None
    model.eval()
    if teacher != "G":
        trimmer(model.native, teacher).enabled = False
    restored = []
    root = store.scratch / "banks" / teacher
    root.mkdir(parents=True, exist_ok=True)
    for rank in (0, 1):
        reader = Reader(store, item, teacher, selected, rank)
        try:
            require(
                reader.meta["trees"] == (trees.meta["digest"] if trees else None), "Wrong tree parent"
            )
            for block in reader.blocks:
                path = root / block["name"]
                if path.exists():
                    verify_file(path, block["sha256"])
                else:
                    regenerate_block(
                        root, block, reader.records, reader.meta, model, device, trees, stop
                    )
                    restored.append(block["name"])
        finally:
            reader.close()
    return restored


def raw_export(root, model, device, batch, trees, item, identity, stop):
    stats, rows, replay = Moments(128), [], []
    by_class = {}
    for rec in item["files"]:
        if stop():
            raise InterruptedError("Bank export paused")
        path = root / (rec["name"] + ".f32")
        tag = path.with_suffix(".json")
        binding = dict(
            identity=identity,
            source=rec["sha256"],
            offset=rec["offset"],
            size=rec["rows"],
            label=rec["label"],
            name=rec["name"],
            keys=array_hash(keys([rec], 0, rec["rows"])),
        )
        if tag.exists():
            proof = verified(tag, **binding)
            verify_file(path, proof["raw"])
        else:
            m = Moments(128)
            with atomic(path) as f:
                for h in embeddings(model, device, rec, batch, trees):
                    m.add(h)
                    f.write(h)
            require(m.n == rec["rows"], "Bad teacher coverage")
            proof = receipt(tag, dict(binding, raw=file_sha256(path), partial=m.partial()))
        require(path.stat().st_size == rec["rows"] * 512, "Bad bank bytes")
        if rec["label"] not in by_class:
            fresh = next(embeddings(model, device, rec, batch, trees, first_only=True))
            saved = np.fromfile(path, dtype="<f4", count=fresh.size).reshape(fresh.shape)
            np.testing.assert_allclose(fresh, saved, atol=2e-6, rtol=2e-5)
            replay.append(dict(file=rec["name"], n=len(fresh), raw=array_hash(saved)))
        by_class.setdefault(rec["label"], Moments(128)).merge(*proof["partial"])
        stats.merge(*proof["partial"])
        rows.append({**binding, "raw": proof["raw"]})
    require(stats.n == item["events"], "Inconsistent unique TRAIN coverage")
    within = sum(x.m2 for x in by_class.values()) / stats.n
    variance = stats.m2 / stats.n
    return (
        rows,
        stats.freeze(),
        replay,
        dict(within=within.tolist(), between=(variance - within).tolist()),
    )


def read_block(root, block, records):
    path = root / block["name"]
    a, b = block["bounds"]
    require(0 <= a < b <= records[0]["rows"], "Invalid packed bounds")
    n = (b - a) * len(records)
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size == n * 513,
        f"Missing or truncated packed block {path}",
    )
    raw = np.fromfile(path, dtype=np.uint8)
    require(array_hash(raw) == block["sha256"], f"Corrupt target block: {path}")
    labels = raw[:n]
    require(
        np.array_equal(labels, np.repeat([r["label"] for r in records], b - a)),
        "Packed labels disagree with source map",
    )
    return labels, raw[n:].view("<f4").reshape(n, 128)


def transpose(root, raw, item, files, stats, stop):
    """One sequential read per raw source. Verify the reverse mapping before publication."""
    splits = list(windows(item["size"]))
    require(
        splits[0][0] == 0
        and splits[-1][-1] == item["size"]
        and all(l[1] == r[0] for l, r in zip(splits[:-1], splits[1:], strict=True)),
        "Window gaps/duplicates",
    )
    out, normalized = [], Moments(128)
    seen = set()
    for rank in (0, 1):
        group = rank_files(item, rank)
        blocks = []
        with ExitStack() as stack:
            writers = []
            for i, (a, b) in enumerate(splits):
                name = f"r{rank}-{i:03d}.bin"
                f = stack.enter_context(atomic(root / name))
                f.write(np.repeat(np.array([r["label"] for r in group], dtype="u1"), b - a))
                blocks.append(dict(name=name, bounds=[a, b]))
                writers.append(f)
            for r in group:
                if stop():
                    raise InterruptedError("Bank transpose paused")
                idx = r["index"]
                require(idx not in seen and files[idx]["offset"] == r["offset"], "Repeated source")
                seen.add(idx)
                arr = np.fromfile(raw / (r["name"] + ".f32"), dtype="<f4").reshape(item["size"], 128)
                require(array_hash(arr) == files[idx]["raw"], "Raw embedding drift")
                z = standardize(arr, stats)
                normalized.add(z)
                files[idx]["targets"] = array_hash(z)
                for f, (a, b) in zip(writers, splits, strict=True):
                    f.write(z[a:b])
        # Independently reconstruct each logical file by streaming the new blocks.
        hashes = [hashlib.sha256() for _ in group]
        for block in blocks:
            block["sha256"] = file_sha256(root / block["name"])
            _, target = read_block(root, block, group)
            for h, portion in zip(hashes, target.reshape(len(group), -1, 128), strict=True):
                h.update(portion)
        for h, r in zip(hashes, group, strict=True):
            require(h.hexdigest() == files[r["index"]]["targets"], "Same-label or offset swap")
        out.append(dict(files=[r["index"] for r in group], blocks=blocks))
    require(len(seen) == len(files) and normalized.n == item["events"], "Incomplete transpose")
    observed = normalized.freeze()
    np.testing.assert_allclose(observed["mean"], 0.0, atol=3e-6)
    np.testing.assert_allclose(observed["sd"], np.divide(stats["sd"], stats["scale"]), atol=3e-6)
    return out, observed


def export(store, inv, teacher, model, selected, device, *, batch=512, stop=lambda: False):
    require(teacher in TEACHERS and model.name == teacher and not model.heads, "Wrong teacher")
    item = inv["splits"]["train"]
    root = store.scratch / "banks" / teacher
    root.mkdir(parents=True, exist_ok=True)
    dest = store.home / "banks" / teacher / "manifest.json"
    trees = Trees(store, item) if teacher == "G" else None
    binding = dict(
        campaign=store.identity,
        teacher=teacher,
        selected=selected,
        train=item["identity"],
        events=item["events"],
        tap=TAPS[teacher],
        width=128,
        dtype="float32",
        batch=batch,
        trees=trees.meta["digest"] if trees else None,
    )
    if dest.exists():
        previous = verified(dest, **binding)
        for rank in (0, 1):
            for block in previous["ranks"][rank]["blocks"]:
                verify_file(root / block["name"], block["sha256"])
        return previous
    require_space(root, 2 * item["events"] * 513 + GIB)
    model.eval()
    if teacher != "G":
        trimmer(model.native, teacher).enabled = False
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    files, stats, replay, variance = raw_export(
        raw, model, device, batch, trees, item, digest(binding), stop
    )
    ranks, checks = transpose(root, raw, item, files, stats, stop)
    manifest = receipt(
        dest,
        dict(
            binding,
            files=files,
            stats=stats,
            replay=replay,
            variance=variance,
            ranks=ranks,
            standardization=checks,
        ),
    )
    for rec in item["files"]:
        for suffix in (".f32", ".json"):
            path = raw / (rec["name"] + suffix)
            require(not path.is_symlink() and path.stat().st_nlink == 1, "Unexpected raw file")
            path.unlink()
    return manifest


class Reader:
    """One rank of one bank. At most an active block and one verified future."""

    def __init__(self, store, item, teacher, selected, rank, mode="packed", local=None):
        require(mode in ("packed", "ram", "stage"), "Unknown storage mode")
        self.root = store.scratch / "banks" / teacher
        self.meta = verified(
            store.home / "banks" / teacher / "manifest.json",
            teacher=teacher,
            campaign=store.identity,
            train=item["identity"],
            selected=selected,
            tap=TAPS[teacher],
            width=128,
            dtype="float32",
            events=item["events"],
        )
        self.size = item["size"]
        self.records = rank_files(item, rank)
        self.positions = np.full(len(item["files"]), -1, dtype=np.int64)
        spec = self.meta["ranks"][rank]
        require(spec["files"] == [r["index"] for r in self.records], "Wrong rank partition")
        for j, rec in enumerate(self.records):
            self.positions[rec["index"]] = j
        self.blocks = spec["blocks"]
        require(
            [tuple(d["bounds"]) for d in self.blocks] == list(windows(self.size))
            and all(b["name"] == f"r{rank}-{i:03d}.bin" for i, b in enumerate(self.blocks)),
            "Wrong block order",
        )
        self.ends = np.array([b["bounds"][1] for b in self.blocks])
        self.wait_s = 0.0
        self.active, self.slot, self.pending = None, None, None
        self.temporary = None
        if mode == "stage":
            require(local is not None, "Staging requires a verified allocation directory")
            if store.home.name == "production":
                types = subprocess.check_output(
                    ["findmnt", "-n", "-o", "FSTYPE", "-T", str(local)], timeout=10, text=True
                ).split()
                require(
                    Path(local).resolve().is_relative_to(Path("/tmp"))
                    and set(types) == {"xfs"}
                    and local.stat().st_dev
                    not in (store.scratch.stat().st_dev, store.home.stat().st_dev),
                    "Staging requires distinct node-local XFS",
                )
            require_space(local, len(self.records) * self.size * 513 + GIB)
            self.temporary = tempfile.TemporaryDirectory(dir=local, prefix="jc-stage-")
            for b in self.blocks:
                shutil.copyfile(self.root / b["name"], Path(self.temporary.name) / b["name"])
            self.root = Path(self.temporary.name)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.cache = [self.load(i) for i in range(len(self.blocks))] if mode == "ram" else None

    def load(self, i):
        return read_block(self.root, self.blocks[i], self.records)

    def get(self, i):
        if self.cache is not None:
            return self.cache[i]
        if i != self.slot:
            self.active = None
            start = time.perf_counter()
            if self.pending is not None:
                nxt, future = self.pending
                self.pending = None
                data = future.result()
                if nxt != i:
                    del data
                    data = self.load(i)
            else:
                data = self.load(i)
            self.wait_s += time.perf_counter() - start
            self.active, self.slot = data, i
            nxt = (i + 1) % len(self.blocks)
            self.pending = (nxt, self.pool.submit(self.load, nxt))
        return self.active

    def gather(self, keys, labels):
        ids, y = np.asarray(keys), np.asarray(labels)
        require(
            ids.dtype == np.int64
            and ids.ndim == 1
            and ids.shape == y.shape
            and (ids >= 0).all()
            and (ids < len(self.positions) * self.size).all(),
            "Invalid bank keys",
        )
        file_id, entries = np.divmod(ids, self.size)
        positions = self.positions[file_id]
        require((positions >= 0).all(), "Foreign rank in key vector")
        idx = np.searchsorted(self.ends, entries, side="right")
        result = np.empty((len(ids), 128), dtype="<f4")
        for i in dict.fromkeys(idx.tolist()):
            a, b = self.blocks[i]["bounds"]
            take = idx == i
            rows = positions[take] * (b - a) + entries[take] - a
            truth, data = self.get(i)
            require(np.array_equal(truth[rows], y[take]), "Teacher truth mismatch")
            result[take] = data[rows]
            del data, truth
        return torch.from_numpy(result)

    def close(self):
        self.pool.shutdown(wait=True)
        self.pending = self.active = self.cache = None
        if self.temporary:
            self.temporary.cleanup()
