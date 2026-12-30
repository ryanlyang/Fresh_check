"""Standalone native replay, finite validation and compact unrounded FP32 predictions."""

import time
from contextlib import closing

import numpy as np
import torch
from scipy.special import logsumexp

from part_ev_fullscale.metrics import calculate_metrics

from .artifacts import array_hash, atomic, file_lock, file_sha256, receipt, verified, verify_file
from .banks import finite_arrays
from .data import Stream, batches, keys, to_device
from .restart import deploy
from .runtime import hash_tensors, world
from .spec import COUNTS, require, row
from .trees import Trees


def metrics(logits, y):
    out = calculate_metrics(logits, y)
    z = logits.astype(np.float64)
    out["ce"] = float((logsumexp(z, axis=1) - z[np.arange(len(y)), y]).mean())
    out["confusion_truth_by_prediction"] = (
        np.bincount(10 * y + logits.argmax(1), minlength=100).reshape(10, 10).tolist()
    )
    return out


@torch.inference_mode()
def replay(store, inv, name, device, options, workers=None):
    model, check, selected = deploy(store, name, device, options)
    trees = Trees(store, inv["splits"]["val"]) if name == "G" else None
    with closing(
        Stream(
            inv, "val", check["batch_size"], 0, 1, row(name)["seed"], check["cursor"], workers, trees
        )
    ) as stream:
        b = stream.take()
        require(hash_tensors(b) == check["keys"], "Deployment replay input changed")
        inputs, y = to_device(b, device)
        logits, _, pred = model(inputs, predict=False)
        require(
            not pred and logits.dtype == torch.float32 and len(y) == check["batch_size"],
            "Unexpected deployment path",
        )
        torch.testing.assert_close(logits.cpu(), check["logits"], rtol=2e-5, atol=2e-5)
        require(
            torch.equal(logits.argmax(1).cpu(), check["logits"].argmax(1)),
            "Deployment decisions changed",
        )
    delta = (logits.cpu() - check["logits"]).abs().max().item()
    return (
        model,
        trees,
        selected,
        dict(
            batch=len(y),
            check=check["index"],
            max_logit_delta=delta,
            correct=int((logits.argmax(1) == y).sum()),
            parameters=COUNTS[name[0]],
            heads=0,
        ),
    )


def read_scores(store, item, name, selected, files):
    truth = np.empty(item["events"], dtype=np.int64)
    scores = np.empty((len(truth), 10), dtype="<f4")
    dest = store.home / "evaluation" / name
    offset = 0
    for proof, rec in zip(files, item["files"], strict=True):
        n = rec["rows"]
        require(
            proof["offset"] == rec["offset"] == offset
            and proof["rows"] == n
            and proof["label"] == rec["label"]
            and proof["file"] == rec["name"]
            and proof["key_digest"] == array_hash(keys([rec], 0, n))
            and proof["selected"] == selected
            and proof["source"] == rec["sha256"],
            "Full-validation pairing failed",
        )
        path = dest / (rec["name"] + ".npy")
        verify_file(path, proof["sha256"])
        x = np.load(path, allow_pickle=False)
        require(
            x.shape == (n, 10) and x.dtype == np.float32 and np.isfinite(x).all(),
            "Incomplete validation scores",
        )
        truth[offset : offset + n] = rec["label"]
        scores[offset : offset + n] = x
        offset += n
    require(offset == len(truth), "Short validation coverage")
    return truth, scores


@torch.inference_mode()
def evaluate(store, inv, name, device, *, options=None, batch=512, workers=None, stop=lambda: False):
    require(world() == 1, "Standalone evaluation uses one process")
    item = inv["splits"]["val"]
    dest = store.home / "evaluation" / name
    with file_lock(dest / "evaluate.lock", blocking=False):
        start = time.perf_counter()
        model, trees, selected, proof = replay(store, inv, name, device, options or {}, workers)
        files = []
        for rec in item["files"]:
            if stop():
                raise InterruptedError("Evaluation paused at committed file")
            path = dest / (rec["name"] + ".npy")
            tag = path.with_suffix(".json")
            n = rec["rows"]
            binding = dict(
                campaign=store.identity,
                selected=selected,
                name=name,
                file=rec["name"],
                source=rec["sha256"],
                offset=rec["offset"],
                rows=n,
                label=rec["label"],
                key_digest=array_hash(keys([rec], 0, n)),
            )
            if not tag.exists():
                begin = time.perf_counter()
                out = np.empty((n, 10), dtype="<f4")
                i = 0
                for arrays in finite_arrays(rec, trees):
                    for b in batches(arrays, batch):
                        inputs, y = to_device(b, device)
                        logits, _, _ = model(inputs, predict=False)
                        require(
                            logits.dtype == torch.float32
                            and np.all(b["y"].numpy() == rec["label"])
                            and np.array_equal(b["key"].numpy(), keys([rec], i, i + len(y))),
                            "Wrong evaluation keys or dtype",
                        )
                        out[i : i + len(y)] = logits.cpu().numpy()
                        i += len(y)
                require(i == n and np.isfinite(out).all(), "Incomplete file inference")
                with store.budget(out.nbytes + 4096), atomic(path) as f:
                    np.save(f, out, allow_pickle=False)
                receipt(
                    tag, dict(binding, sha256=file_sha256(path), seconds=time.perf_counter() - begin)
                )
            files.append(verified(tag, **binding))
        y, logits = read_scores(store, item, name, selected, files)
        result = metrics(logits, y)
        return receipt(
            dest / "result.json",
            dict(
                campaign=store.identity,
                name=name,
                selected=selected,
                val=item["identity"],
                files=files,
                replay=proof,
                metrics=result,
                events=len(y),
                inference_s=sum(x["seconds"] for x in files),
                elapsed_s=time.perf_counter() - start,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            ),
        )
