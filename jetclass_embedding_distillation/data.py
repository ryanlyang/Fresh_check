"""The pinned Weaver permutation travels with the exact original ROOT keys."""

from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset
from weaver.utils import dataset as weaver
from weaver.utils.data import fileio

from part_ev_fullscale import data as native
from part_ev_fullscale.protocol import file_sha256

from .spec import CLASS_BY_FILE, INPUTS, digest, require

PINS = {
    native.DATA_CONFIG: "185454c9614a72b244b716f4f8281f14ec83226833ecea102484036805dcf7a0",
    Path(weaver.__file__): "137bfb093b89041ee79a24dd3e9ba6c09568d5283532758b3cff8bff44413dd3",
    Path(fileio.__file__): "8cd5b6a4a07620a1e46da584c923fd5572686c0153c5de696ddc3be59cc123b5",
}


def check_source():
    require(version("weaver-core") == "0.4.17", "Wrong Weaver")
    for path, expected in PINS.items():
        require(
            sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected,
            "Unexpected file " + str(path),
        )
    native._validated_config(None)


def inspect_headers(root):
    check_source()
    return native.inspect_dataset(root, splits=("train", "val"), check_entries=True)


def inventory(root, *, headers=None):
    raw = inspect_headers(root) if headers is None else headers
    out = {}
    for split in ("train", "val"):
        rows = [dict(r) for r in raw["splits"][split]["files"]]
        for index, rec in enumerate(rows, 1):
            rec.update(sha256=file_sha256(rec["path"]), tree="tree")
            if index % 100 == 0 or index == len(rows):
                print(f"prepare: verified {index}/{len(rows)} {split} files", flush=True)
        out[split] = index_rows(rows, 100_000, split)
    return {"splits": out, "identity": digest(out)}


def index_rows(rows, size, split):
    require(split in ("train", "val") and size >= 100, "Forbidden population")
    indexed = []
    for i, src in enumerate(sorted(rows, key=lambda r: r["name"])):
        name = src["name"]
        label, number = Path(name).stem.rsplit("_", 1)
        require(
            name == Path(src["path"]).name
            and int(number) in native.SPLITS[split][1]
            and name == f"{label}_{int(number):03d}.root"
            and src["num_entries"] >= size,
            "Unexpected ROOT membership",
        )
        indexed.append(
            dict(src, index=i, offset=i * size, rows=size, label=CLASS_BY_FILE[label], split=split)
        )
    require(len({r["name"] for r in indexed}) == len(indexed) > 0, "Duplicate or empty split")
    require(len({r["num_entries"] for r in indexed}) == 1, "Nonuniform file counts")
    return {"files": indexed, "size": size, "events": size * len(rows), "identity": digest(indexed)}


def miniature(inv, size=500):
    out = {}
    for split, item in inv["splits"].items():
        start = native.SPLITS[split][1].start
        rows = [r for r in item["files"] if int(r["name"][-8:-5]) < start + 2]
        require(len(rows) == 20, "Need two files per class")
        out[split] = index_rows(rows, size, split)
    return {"splits": out, "identity": digest(out)}


def check_inventory(inv, full=False, rehash=False):
    require(
        set(inv["splits"]) == {"train", "val"} and digest(inv["splits"]) == inv["identity"],
        "Bad populations or identity",
    )
    for split, item in inv["splits"].items():
        require(index_rows(item["files"], item["size"], split) == item, "Inconsistent row map")
        if full:
            require(
                item["size"] == 100_000 and len(item["files"]) == (1000 if split == "train" else 50),
                "Incomplete full population",
            )
        native.rank_file_dict(split, inv)
        for r in item["files"]:
            if rehash:
                require(file_sha256(r["path"]) == r["sha256"], "ROOT digest mismatch")


def rank_files(item, rank, world=2):
    return [
        r
        for label in native.CLASSES
        for r in [v for v in item["files"] if v["label"] == CLASS_BY_FILE[label]][rank::world]
    ]


def windows(size):
    pos = 0.0
    while pos < 1.0:
        a = int(pos * size)
        pos += 0.01
        yield a, min(size, max(a + 1, int(min(pos, 1.0) * size)))


def load_fraction(a, b, total):
    # Pass exact integer bounds through Weaver's truncating fractional interface.
    require(0 <= a < b <= total, "Bad ROOT range")
    return ((a + 0.25) / total, (b + 0.25) / total if b < total else 1.0)


def make_dataset(groups, split="train", rank=0):
    check_source()
    ds = weaver.SimpleIterDataset(
        file_dict=groups,
        data_config_file=str(native.DATA_CONFIG),
        for_training=True,
        load_range_and_fraction=((0, 1), 1),
        fetch_by_files=False,
        fetch_step=0.01,
        file_fraction=1,
        remake_weights=False,
        async_load=False,
        infinity_mode=True,
        in_memory=False,
        name=f"fullscale_{split}_rank{rank}",
    )
    c = ds.config
    require(
        not c.selection
        and not c.weight_name
        and not c._missing_standardization_info
        and c.input_names == INPUTS
        and c.label_names == ("_label_",),
        "Unsupported data config",
    )
    return ds


def read_range(records, a, b, config, options):
    paths = [r["path"] for r in records]
    native._install_strict_reader({r["path"]: r["num_entries"] for r in records})
    bounds = load_fraction(a, b, records[0]["num_entries"])
    data = native._strict_read_files(
        paths,
        config.train_load_branches,
        bounds,
        treename="tree",
        branch_magic=config.branch_magic,
        file_magic=config.file_magic,
    )
    # Reject invalid source momentum before Weaver can replace a NaN with zero.
    import awkward as ak

    for col in ("part_px", "part_py", "part_pz", "part_energy"):
        require(bool(ak.all(np.isfinite(data[col][:, :128]))), "Nonfinite source vector")
    table, indices = weaver._preprocess(data, config, options)
    expected = len(paths) * (b - a)
    require(len(indices) == len(table["_label_"]) == expected, "Selection changed membership")
    mask = table["_pf_mask"][:, 0]
    require(
        np.all((mask == 0) | (mask == 1))
        and np.all(mask[:, 0] == 1)
        and not np.any(mask[:, 1:] > mask[:, :-1]),
        "Empty or invalid mask",
    )
    truth = np.repeat([r["label"] for r in records], b - a)
    require(np.array_equal(table["_label_"], truth), "Filename and truth label disagree")
    return {k: table["_" + k] for k in INPUTS}, truth, indices


def keys(records, a, b):
    return (
        np.array([r["offset"] for r in records], dtype=np.int64)[:, None]
        + np.arange(a, b, dtype=np.int64)
    ).ravel()


def finite(rec, chunk=10_000, begin=0, end=None):
    """Sequential official transforms, no observers, no test access or dropped tail."""
    require(rec["split"] in ("train", "val"), "Forbidden split")
    ds = make_dataset({"all": [rec["path"]]})
    opts = dict(ds._sampler_options, shuffle=False)
    end = rec["rows"] if end is None else end
    require(0 <= begin < end <= rec["rows"], "Bad finite-pass range")
    for a in range(begin, end, chunk):
        b = min(a + chunk, end)
        arrays, truth, indices = read_range([rec], a, b, ds.config, opts)
        require(np.array_equal(indices, np.arange(b - a)), "Non-canonical finite pass")
        yield dict(arrays, y=truth, key=keys([rec], a, b))


def batches(arrays, batch):
    for i in range(0, len(arrays["y"]), batch):
        yield {k: torch.as_tensor(v[i : i + batch]) for k, v in arrays.items()}


class Keyed(weaver._SimpleIter):
    """Keep native worker seeding and restart. Vectorize get_data over batch slices."""

    def __init__(self, dataset, records, batch, skip, trees):
        self.records, self.batch, self.skip, self.trees = records, batch, skip, trees
        super().__init__(**{k: deepcopy(dataset.__dict__[k]) for k in dataset._init_args})

    def _try_get_next(self, init=False):
        # Load in __next__ to avoid holding two entire ROOT windows. The target
        # reader alone prefetches asynchronously and never advances NumPy RNG.
        pass

    def _window(self):
        while True:
            if self.ipos >= self.load_range[1]:
                self.restart()
            records = [self.records[path] for path in self.filelist]
            n = records[0]["rows"]
            a = int(self.ipos * n)
            self.ipos += self._fetch_step
            b = min(n, max(a + 1, int(min(self.ipos, 1.0) * n)))
            size = len(records) * (b - a)
            if self.skip >= size:
                # No selection, stochastic padding or reweighting in the pinned config.
                # Reproduce only the discarded permutation and file-order RNG calls.
                np.random.shuffle(np.arange(size))
                self.skip -= size
                continue
            self.table = None
            if self.trees is None:
                arrays, truth, self.indices = read_range(
                    records, a, b, self._data_config, self._sampler_options
                )
            else:
                arrays = self.trees.window(records, a, b)
                truth = np.repeat([r["label"] for r in records], b - a)
                self.indices = np.arange(size)
                np.random.shuffle(self.indices)
            self.table = dict(arrays, y=truth, key=keys(records, a, b))
            self.cursor, self.skip = self.skip, 0
            return

    def get_data(self, i):
        return {k: v[i] for k, v in self.table.items()}

    def __next__(self):
        pieces, want = [], self.batch
        while want:
            if self.cursor == len(self.indices):
                self._window()
            take = min(want, len(self.indices) - self.cursor)
            pieces.append(self.get_data(self.indices[self.cursor : self.cursor + take]))
            self.cursor += take
            want -= take
        if len(pieces) == 1:
            return pieces[0]
        return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


class Worker(IterableDataset):
    def __init__(self, inv, split, batch, rank, world, skip, trees, seed):
        self.groups = native.rank_file_dict(split, inv, rank, world)
        self.records = {r["path"]: r for r in inv["splits"][split]["files"]}
        self.split, self.batch, self.rank, self.skip, self.trees = split, batch, rank, skip, trees
        self.seed = seed

    def __iter__(self):
        ds = make_dataset(self.groups, self.split, self.rank)
        if torch.utils.data.get_worker_info() is None:
            # Local serial fixtures use the same worker-specific independent RNG.
            return LocalIterator(ds, self)
        return Keyed(ds, self.records, self.batch, self.skip, self.trees)


class LocalIterator(native._IsolatedNumpyIterator):
    def __init__(self, ds, worker):
        state = np.random.get_state()
        try:
            np.random.seed(worker.seed & 0xFFFFFFFF)
            self.iterator = Keyed(ds, worker.records, worker.batch, worker.skip, worker.trees)
            self.state = np.random.get_state()
        finally:
            np.random.set_state(state)


def _drain_prefetch(iterator):
    """Receive already requested batches without scheduling any new worker work.

    PyTorch's infinite iterable sampler refills one task per returned batch.
    Exhaust just this iterator's sampler before draining it, including any
    out-of-order results already buffered in the parent. No Stream.take() here:
    discarded prefetch must never advance the committed cursor or its witness.
    """
    sent = iterator._send_idx
    count = sent - iterator._rcvd_idx
    require(
        0 <= count <= iterator._num_workers * iterator._prefetch_factor
        and getattr(iterator, "_in_order", True),
        "Unexpected DataLoader prefetch state",
    )
    iterator._sampler_iter = iter(())
    deadline = monotonic() + 300
    for _ in range(count):
        remaining = deadline - monotonic()
        require(remaining > 0, "Timed out draining loader prefetch")
        iterator._timeout = remaining
        try:
            next(iterator)
        except StopIteration as exc:
            raise RuntimeError("Infinite stream ended while draining prefetch") from exc
        require(iterator._send_idx == sent, "Loader submitted work during shutdown")
    require(
        iterator._rcvd_idx == sent and iterator._tasks_outstanding == 0 and not iterator._task_info,
        "Unfinished DataLoader transfers at shutdown",
    )
    return count


def close_loader(loader):
    """Shut down campaign-owned persistent workers only after tensor IPC is idle."""
    iterator = getattr(loader, "_iterator", None)
    if iterator is None:
        return 0
    children = tuple(iterator._workers)
    try:
        drained = _drain_prefetch(iterator)
    finally:
        try:
            native.shutdown_loader(loader)
        finally:
            for child in children:
                child.join(timeout=15)
    failed = [(w.pid, w.exitcode) for w in children if w.is_alive() or w.exitcode != 0]
    require(not failed, f"DataLoader workers did not exit cleanly (PID, exit code): {failed}")
    return drained


class Stream:
    def __init__(self, inv, split, batch, rank, world, seed, cursor=0, workers=None, trees=None):
        require(split in ("train", "val") and cursor >= 0, "Invalid stream")
        if split == "val":
            require((rank, world) == (0, 1), "Validation must use one rank")
        if workers is None:
            workers = 1 if split == "train" else 2
        stream_seed = native._stream_seed(seed, split, 0, rank)
        self.generator = torch.Generator().manual_seed(stream_seed)
        self.cursor = cursor
        cycles, extra = divmod(cursor, max(1, workers))
        dataset = Worker(inv, split, batch, rank, world, cycles * batch, trees, stream_seed)
        self.loader = DataLoader(
            dataset,
            batch_size=None,
            pin_memory=torch.cuda.is_available(),
            num_workers=workers,
            persistent_workers=bool(workers),
            generator=self.generator,
            multiprocessing_context="spawn" if workers else None,
            worker_init_fn=native._seed_worker,
        )
        self.it = iter(self.loader)
        self.pending = None
        self.drained = None
        try:
            for _ in range(extra):
                next(self.it)
        except BaseException:
            self.close()
            raise

    def peek(self):
        require(self.drained is None, "Cannot read a closed stream")
        if self.pending is None:
            self.pending = next(self.it)
        return self.pending

    def take(self):
        batch, self.pending = self.peek(), None
        self.cursor += 1
        return batch

    def close(self):
        if self.drained is None:
            self.pending = None
            self.drained = close_loader(self.loader)


def to_device(batch, device):
    if "nodes" in batch:
        inputs = {k: batch[k].to(device, non_blocking=True) for k in ("nodes", "children", "counts")}
    else:
        inputs = tuple(batch[k].to(device, non_blocking=True) for k in INPUTS)
    return inputs, batch["y"].long().to(device, non_blocking=True)
