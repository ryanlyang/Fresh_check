"""Publication rules shared by tree preparation, banks, checkpoints and scoring."""

import contextlib
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from part_ev_fullscale.protocol import file_lock, file_sha256, read_json, write_json

from .spec import digest, require

GIB = 1 << 30


def private_dir(path):
    path = Path(path)
    require(not path.is_symlink(), f"Unexpected link {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        s = path.stat()
        require(
            s.st_uid == os.getuid() and not (s.st_mode & 0o077), f"Need a private directory: {path}"
        )
    return path


def total_bytes(root):
    size = 0
    for d, dirs, files in os.walk(root):
        for name in files + dirs:
            path = Path(d) / name
            try:
                stat = path.lstat()
            except FileNotFoundError:
                continue
            require(not path.is_symlink(), f"Unexpected link in output: {path}")
            size += max(stat.st_size, getattr(stat, "st_blocks", 0) * 512)
    return size


def require_space(path, count):
    require(shutil.disk_usage(path).free >= count, f"Need {count / GIB:.2f} GiB free on {path}")


def sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextlib.contextmanager
def atomic(path):
    """Only owned, uniquely named temporary files can be retired by this writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"Unexpected linked destination {path}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def receipt(path, payload):
    obj = {**payload, "digest": digest(payload)}
    write_json(path, obj)
    sync_directory(Path(path).parent)
    return obj


def verified(path, **expected):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing or linked receipt: {path}")
    obj = read_json(path)
    check = obj.pop("digest")
    require(
        check == digest(obj) and all(obj.get(k) == v for k, v in expected.items()),
        f"Stale or invalid receipt: {path}",
    )
    return dict(obj, digest=check)


def verify_file(path, expected):
    path = Path(path)
    require(
        path.is_file() and not path.is_symlink() and file_sha256(path) == expected,
        f"Missing or corrupt payload: {path}",
    )


@dataclass(frozen=True)
class Store:
    home: Path
    scratch: Path
    identity: str

    def fit(self, name):
        return self.home / "fits" / name

    @contextlib.contextmanager
    def budget(self, amount):
        """Serialize durable bulk writes across fits. Reserve space for small records/logs."""
        root = self.home.parent
        with file_lock(root / "storage.lock"):
            require(
                total_bytes(root) + amount <= 8 * GIB - 256 * 2**20,
                "Campaign durable storage budget is exhausted",
            )
            require_space(root, amount + GIB)
            yield


class Moments:
    """Deterministic FP64 Chan updates. Merge partials in canonical file order."""

    def __init__(self, width):
        self.n = 0
        self.mean = np.zeros(width, dtype=np.float64)
        self.m2 = np.zeros_like(self.mean)

    def merge(self, n, mean, m2):
        if not n:
            return
        delta = np.asarray(mean) - self.mean
        total = self.n + n
        self.m2 += np.asarray(m2) + delta**2 * (self.n * n / total)
        self.mean += delta * (n / total)
        self.n = total

    def add(self, data):
        if len(data):
            x = np.asarray(data, dtype=np.float64)
            require(
                x.shape == (len(x), len(self.mean)) and np.isfinite(x).all(),
                "Invalid population values",
            )
            mean = x.mean(axis=0)
            self.merge(len(x), mean, np.square(x - mean).sum(axis=0))

    def partial(self):
        return self.n, self.mean.tolist(), self.m2.tolist()

    def freeze(self):
        require(self.n > 0, "Empty TRAIN statistics")
        sd = np.sqrt(self.m2 / self.n)
        return dict(
            n=self.n,
            mean=self.mean.tolist(),
            sd=sd.tolist(),
            scale=sd.clip(0.001).tolist(),
            constant=int((sd == 0).sum()),
            floored=int((sd < 0.001).sum()),
        )


def standardize(data, stats):
    return ((np.asarray(data, dtype=np.float64) - stats["mean"]) / stats["scale"]).astype("<f4")
