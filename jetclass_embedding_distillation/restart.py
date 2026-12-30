"""Two recoverable generations and an atomic model-selection transaction."""

import re

import torch

from .artifacts import atomic, file_sha256, receipt, verified, verify_file
from .models import make_fit
from .spec import require


def save_payload(path, payload):
    with atomic(path) as f:
        torch.save(payload, f)
    return {"file": path.name, "sha256": file_sha256(path), "bytes": path.stat().st_size}


def load_payload(directory, proof):
    require(re.fullmatch(r"(restart|native)-[0-9]{8}\.pt", proof["file"]), "Invalid checkpoint path")
    path = directory / proof["file"]
    verify_file(path, proof["sha256"])
    require(path.stat().st_size == proof["bytes"], "Checkpoint size changed")
    # Only locally produced, digest-bound campaign artifacts (includes Python and NumPy RNG).
    return torch.load(path, map_location="cpu", weights_only=False)


def journal(store, name):
    dest = store.fit(name) / "committed.json"
    if not dest.exists():
        return None
    return verified(dest, campaign=store.identity, name=name)


def restore(store, name, binding):
    index = journal(store, name)
    if not index:
        return None
    require(index["binding"] == binding, "Training prerequisites changed")
    for entry in index["generations"]:
        try:
            if entry["selected"]:
                verify_file(store.fit(name) / entry["selected"]["file"], entry["selected"]["sha256"])
            payload = load_payload(store.fit(name), entry["restart"])
        except (OSError, ValueError, EOFError):
            continue
        require(
            payload["binding"] == binding and payload["progress"]["attempt"] == entry["attempt"],
            "Foreign restart generation",
        )
        return payload, entry
    raise ValueError("No valid restart generation")


def commit(store, name, binding, model, opt, progress, ranks, previous, winner=None):
    """One writer under the fit lease. A pre-commit crash leaves the prior index intact."""
    home = store.fit(name)
    index = journal(store, name)
    require(index is None or index["binding"] == binding, "Changed restart parents")
    old = index["generations"] if index else []
    require(not old or previous in old, "Restart index moved during fit")
    seq = old[0]["seq"] + 1 if old else 1
    selected = previous["selected"] if previous else None
    state = dict(
        binding=binding,
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        progress=progress,
        ranks=ranks,
    )
    with store.budget(80 * 2**20):
        if winner is not None:
            selected = save_payload(
                home / f"native-{seq:08}.pt",
                dict(
                    campaign=store.identity,
                    name=name,
                    native=model.native.state_dict(),
                    counter=model.counter,
                    check=winner,
                ),
            )
        restart = save_payload(home / f"restart-{seq:08}.pt", state)
        current = dict(seq=seq, attempt=progress["attempt"], restart=restart, selected=selected)
        generations = [current] + ([previous] if previous else [])
        receipt(
            home / "committed.json",
            dict(campaign=store.identity, name=name, binding=binding, generations=generations),
        )
        keep = {x[k]["file"] for x in generations for k in ("restart", "selected") if x[k]}
        for entry in old:
            for k in ("restart", "selected"):
                proof = entry[k]
                if proof and proof["file"] not in keep:
                    path = home / proof["file"]
                    require(
                        path.parent == home
                        and not path.is_symlink()
                        and re.fullmatch(r"(restart|native)-[0-9]{8}\.pt", path.name),
                        "Unsafe rotation",
                    )
                    path.unlink(missing_ok=True)
    return current


def finished(store, name):
    done = verified(store.fit(name) / "complete.json", campaign=store.identity, name=name)
    index = journal(store, name)
    require(
        index is not None
        and done["index"] == index["digest"]
        and done["selected"] == index["generations"][0]["selected"],
        "Changed winner",
    )
    return done


def deploy(store, name, device, options):
    done = finished(store, name)
    payload = load_payload(store.fit(name), done["selected"])
    require(
        set(payload) == {"campaign", "name", "native", "counter", "check"}
        and payload["campaign"] == store.identity
        and payload["name"] == name,
        "Unexpected deployment fields",
    )
    model = make_fit(name, deployment=True, **options).to(device).eval()
    model.native.load_state_dict(payload["native"], strict=True)
    model.counter = payload["counter"]
    require(
        len(model.heads) == 0 and payload["check"]["index"] == done["winner"],
        "Deployment selection mismatch",
    )
    return model, payload["check"], done["selected"]["sha256"]
