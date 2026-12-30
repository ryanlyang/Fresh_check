"""Synthetic ROOT data for local tests. Fixture paths never enter a release."""

from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from part_ev_fullscale.protocol import file_sha256

from .data import index_rows, make_dataset
from .spec import CLASS_BY_FILE, CLASS_NAMES, digest


def synthetic_inventory(root, size=200, classes=10, files=2):
    root = Path(root)
    rng = np.random.default_rng(772)
    branches = make_dataset({"all": ["unused"]}).config.train_load_branches
    out = {}
    for split in ("train", "val"):
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        for label, cls in list(CLASS_BY_FILE.items())[:classes]:
            for j in range(files):
                idx = j if split == "train" else j + 120
                path = directory / f"{label}_{idx:03d}.root"
                n = rng.integers(1, 10, size=size)
                n[0] = 6
                p = rng.normal(size=(3, n.sum())).astype("f4")
                payload = {}
                for name in sorted(branches):
                    if name.startswith("label_"):
                        payload[name] = np.full(
                            size, name == "label_" + CLASS_NAMES[cls], dtype=np.int32
                        )
                    elif name.startswith("jet_"):
                        payload[name] = np.full(size, 500.0, dtype="f4")
                    else:
                        if name == "part_energy":
                            values = np.sqrt(0.25 + np.square(p).sum(0))
                        elif name in ("part_px", "part_py", "part_pz"):
                            values = p["xyz".index(name[-1])]
                        else:
                            values = rng.normal(size=n.sum()).astype("f4")
                        payload[name] = ak.unflatten(values, n)
                with uproot.recreate(path) as f:
                    f.mktree("tree", payload)
                attr = path.stat()
                records.append(
                    dict(
                        name=path.name,
                        path=str(path.resolve()),
                        size_bytes=attr.st_size,
                        mtime_ns=attr.st_mtime_ns,
                        num_entries=size,
                        tree="tree",
                        sha256=file_sha256(path),
                    )
                )
        out[split] = index_rows(records, size, split)
    return {"splits": out, "identity": digest(out)}
