"""One audited transition from the cold-start replay failure on SPORC.

The previous release and its receipts stay immutable. Copy only replay inputs
into a private scratch snapshot with the original miniature identity. Production
gets an independent campaign, namespace, initialization and authorization.
"""

import re
import shutil
import tempfile
from pathlib import Path

from . import queue, release
from .artifacts import GIB, Store, file_lock, receipt, require_space, verified, verify_file
from .schedule import DAG
from .spec import MINI, ROWS, SPEC, digest, require

# Include every frozen file except this module in the destination pin. Any
# further implementation change needs a new compatibility audit or a fresh run.
PARENT = "005c3d11c368f93449599eab294cfa5cec74114ae9e03106a3acd5fc29854c2c"
DESTINATION = "a1ed5a0e66f4bda01e8a2262be5e98b0b210b26c81160b349b649df00a550663"
JOBS = {"prepare": "22274319", "mini": "22274365", "shapes": "22274544"}
FAILED_REPLAY = "22274546"


def scratch_path(cfg):
    return "/scratch/jc-" + digest([cfg["output"], cfg["files"]])[:20]


def compatible(old, new):
    files = dict(new["files"])
    del files[release.PACKAGE + "/continuation.py"]
    require(
        digest(old["files"]) == PARENT and digest(files) == DESTINATION,
        "Unaudited qualification revisions",
    )
    for key in ("user", "cluster", "account", "qos", "data", "spec", "environment", "options",
                "compare_stage"):
        require(new[key] == old[key], "Incompatible launch setting: " + key)
    for cfg in (old, new):
        require(cfg["scratch"] == scratch_path(cfg), "Unexpected scratch namespace")


def parent_receipts(root, old, state):
    require(
        state["authorized"] is False and set(state["complete"]) == set(JOBS)
        and set(state["active"]) == {"replay"} and not (root / "production").exists(),
        "Expected exactly three completed qualification jobs and the failed replay",
    )
    replay = state["active"]["replay"]
    require(replay["id"] == FAILED_REPLAY, "Different replay attempt")
    accounting = queue.accounting_record(old, "replay", FAILED_REPLAY, replay)
    require(
        accounting["state"] == "FAILED" and accounting["exit_code"] == "1:0",
        f"Slurm {FAILED_REPLAY}: expected FAILED 1:0, "
        f"received {accounting['state']} {accounting['exit_code']}",
    )
    print(f"Confirmed failed replay {FAILED_REPLAY} via Slurm {accounting['matched_by']}.")
    records = {}
    for key, job in JOBS.items():
        info = verified(
            root / "state" / (key + ".json"), task=key, job=job, launch=old["digest"],
            parents={k: records[k]["digest"] for k in DAG[key].parents},
        )
        require(
            state["complete"][key] == dict(receipt=info["digest"], job=job),
            "Changed source receipt " + key,
        )
        records[key] = info
    return records, accounting


def replay_inputs(scratch, campaign, records, options):
    """Validate both sides of the copy. Never deserialize checkpoints on the login node."""
    from .benchmark import verify_shapes
    from .restart import finished
    from .trees import Trees

    ident = digest(["mini", campaign["identity"]])
    mini = Store(scratch / "mini", scratch / "mini-cache", ident)
    distributed = verified(mini.home / "distributed.json", campaign=ident)
    shapes = verified(mini.home / "shapes.json", identity=ident, options=options)
    require(
        distributed["digest"] == records["mini"]["evidence"]["proof"]
        and shapes["digest"] == records["shapes"]["evidence"]["proof"]
        and set(distributed["completed"]) == set(ROWS),
        "Missing or changed miniature or shapes results",
    )
    verify_shapes(shapes)
    paths = [mini.home / "distributed.json", mini.home / "shapes.json"]
    val = campaign["miniature"]["splits"]["val"]
    trees = Trees(mini, val)
    paths.append(mini.home / "trees/val/manifest.json")
    paths.extend(trees.path(rec) for rec in val["files"])
    for name in ROWS:
        fit = finished(mini, name)
        selected = fit["selected"]
        require(
            fit["digest"] == distributed["completed"][name]
            and fit["initial"] == campaign["initial"][name]["native"]
            and fit["attempt"] == MINI.steps and len(fit["checks"]) == MINI.checks
            and (name != "G" or fit["parents"]["val"] == trees.meta["digest"])
            and re.fullmatch(r"native-[0-9]{8}\.pt", selected["file"]),
            "Incomplete or foreign selection " + name,
        )
        home = mini.fit(name)
        checkpoint = home / selected["file"]
        verify_file(checkpoint, selected["sha256"])
        require(checkpoint.stat().st_size == selected["bytes"], "Checkpoint size changed")
        paths.extend([home / "committed.json", home / "complete.json", checkpoint])
    base = scratch.resolve(strict=True)
    for p in paths:
        require(p.resolve(strict=True) == base / p.relative_to(scratch), "Linked snapshot source")
    return [p.relative_to(scratch) for p in paths]


def commit(root, config, campaign, records, windows):
    """Bind explicit imported receipts to the new launch. Publish the ledger last."""
    launch = receipt(root / "launch.json", config)
    payload = {k: v for k, v in campaign.items() if k != "digest"}
    payload.update(
        config=launch["digest"], origin=campaign["digest"],
        identity=digest([launch["digest"], campaign["inventory"]["identity"], digest(SPEC)]),
    )
    current = receipt(root / "campaign.json", payload)
    complete = {}
    for key, job in JOBS.items():
        original = records[key]
        evidence = dict(original["evidence"])
        if key == "prepare":
            evidence["campaign"] = current["digest"]
        proof = receipt(root / "state" / (key + ".json"), dict(
            task=key, job=job, launch=launch["digest"], evidence=evidence,
            parents={k: complete[k]["receipt"] for k in DAG[key].parents},
            inherited_from=original["digest"],
        ))
        complete[key] = dict(receipt=proof["digest"], job=job, inherited=True)
    queue.publish(root, dict(
        launch=launch["digest"], authorized=False, complete=complete, active={},
        history=[], windows=windows,
    ))
    return launch


def continue_qualification(config, revision, *, publish):
    from .qualification import authenticate

    root = Path(config["output"])
    require(revision == PARENT[:16] and root == release.default_output(), "Invalid release pair")
    source = Path(release.BASE) / ("jc-" + revision)
    scratch = Path(config["scratch"])
    old_lock = source / "state/queue.lock"
    require(old_lock.is_file() and not old_lock.is_symlink(), "Source launch missing")
    with file_lock(old_lock), file_lock(root / "state/queue.lock"):
        require(
            all(not p.exists() and not p.is_symlink() for p in (
                root / "launch.json", root / "campaign.json", root / "production",
                queue.state_file(root), scratch,
            )) and set((root / "state").iterdir()) == {root / "state/queue.lock"},
            "Destination already in use. Inspect status before recovery.",
        )
        old = verified(source / "launch.json", output=str(source), spec=digest(SPEC))
        compatible(old, config)
        release.verify_source(source / "source", old["files"])
        release.verify_source(root / "source", config["files"])
        state = queue.ledger(source, old)
        records, accounting = parent_receipts(source, old, state)
        campaign = authenticate(source, old)
        require(campaign["digest"] == records["prepare"]["evidence"]["campaign"],
                "Changed source campaign")
        previous = Path(old["scratch"])
        require(previous.is_dir() and not previous.is_symlink(), "Source scratch unavailable")
        paths = replay_inputs(previous, campaign, records, config["options"])
        size = sum((previous / path).stat().st_size for path in paths)
        require_space(scratch.parent, size + GIB)
        print(f"Verified jobs {JOBS}, {len(paths)} replay inputs, {size / 2**20:.1f} MiB on scratch.")
        if not publish:
            return config
        windows = config["windows"] or state["windows"]
        reuse = dict(
            revision=revision, launch=old["digest"], ledger=state["digest"], tasks=records,
            failed_replay=FAILED_REPLAY, accounting=accounting, campaign=campaign["digest"],
            mini=digest(["mini", campaign["identity"]]), snapshot_bytes=size,
        )
        with tempfile.TemporaryDirectory(dir=scratch.parent, prefix="jc-snapshot-") as d:
            stage = Path(d) / "snapshot"
            stage.mkdir(mode=0o700)
            for path in paths:
                (stage / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(previous / path, stage / path)
            require(replay_inputs(stage, campaign, records, config["options"]) == paths,
                    "Incomplete scratch snapshot")
            stage.rename(scratch)
        return commit(root, dict(config, reuse=reuse, windows=windows), campaign, records, windows)
