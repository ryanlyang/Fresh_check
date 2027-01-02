"""SPORC preflight and single-writer, receipt-driven dispatch. No shell eval."""

import getpass
import os
import re
import secrets
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from .artifacts import (
    GIB,
    file_lock,
    private_dir,
    receipt,
    require_space,
    total_bytes,
    verified,
)
from .release import (
    PYTHON,
    check_environment,
    closure,
    default_output,
    freeze,
    release_id,
)
from .schedule import DAG, QUALIFICATION, maintenance, plan, ready, request, slot, wall_seconds
from .spec import SPEC, digest, require


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
    require(result.returncode == 0, " ".join(args[:3]) + " failed: " + result.stderr.strip())
    return result.stdout.strip()


def scheduler(account, qos=None):
    require(re.fullmatch(r"[\w.-]+", account), "Invalid Slurm account")
    user = getpass.getuser()
    cluster = re.search(r"(?m)^\s*ClusterName\s*=\s*(\S+)", command(["scontrol", "show", "config"]))
    require(cluster, "Cannot identify Slurm cluster")
    cluster = cluster[1]
    fields = dict(
        v.split("=", 1)
        for v in command(["scontrol", "show", "partition", "tier3", "-o"]).split()
        if "=" in v
    )
    require(fields.get("State") == "UP", "tier3 unavailable")
    query = ["sacctmgr", "--noheader", "--parsable2", "show"]
    lines = command(
        query
        + [
            "assoc",
            "Cluster=" + cluster,
            "User=" + user,
            "Account=" + account,
            "format=Partition,DefaultQOS,QOS,MaxWall",
        ]
    )
    rows = [s.split("|") for s in lines.splitlines()]
    assoc = [r for r in rows if r[0] == "tier3"] or [r for r in rows if not r[0]]
    require(assoc and all(len(r) >= 4 for r in assoc), "No eligible tier3 association")
    defaults = {r[1] for r in assoc if r[1]}
    if not qos and len(defaults) == 1:
        qos = defaults.pop()
    require(
        qos
        and re.fullmatch(r"[\w.-]+", qos)
        and all(not r[2] or qos in r[2].replace("+", "").split(",") for r in assoc),
        "Specify an eligible --qos",
    )
    rules = command(
        query + ["qos", "Name=" + qos, "format=Name,MaxWall,MaxTRESPJ,MaxJobsPU,MaxSubmitPU"]
    )
    policy = [s.split("|") for s in rules.splitlines() if s.split("|")[0] == qos]
    require(len(policy) == 1 and len(policy[0]) >= 5, "Ambiguous QoS")
    limits = [
        wall_seconds(value) for value in [fields["MaxTime"], policy[0][1], *[r[3] for r in assoc]]
    ]
    limit = min([s // 60 for s in limits if s is not None] or [7 * 24 * 60])
    nodes = command(["sinfo", "-N", "-h", "-p", "tier3", "-o", "%c|%m|%G"])
    suitable = [
        line
        for line in nodes.splitlines()
        if re.search(r"gpu:a100:[2-9]", line, re.I)
        and int(line.split("|")[1]) >= 256 * 1024
        and int(line.split("|")[0]) >= 8
    ]
    require(suitable, "No tier3 two-A100 node with the requested host capacity")
    return dict(
        user=user,
        cluster=cluster,
        qos=qos,
        limit_min=limit,
        max_submit=policy[0][4],
        eligible_nodes=len(suitable),
    )


def platform_checks(output, data, files, expected):
    require(
        os.name == "posix" and Path(PYTHON).samefile(os.sys.executable),
        "Use the existing part_ev_screen_sporc Python",
    )
    require(getpass.getuser() == "ryreu", "Wrong SPORC owner")
    require(expected is None or expected == release_id(), "Transfer changed the pinned release")
    require(
        output.is_absolute() and output.resolve() == output and re.fullmatch(r"[/\w.\-]+", str(output)),
        "Expected a canonical absolute output path",
    )
    from part_ev_fullscale.data import inspect_dataset

    require(Path(data).is_absolute(), "Use an absolute data root")
    inspect_dataset(data, splits=("train", "val"), check_entries=False)
    scratch = Path("/scratch").resolve(strict=True)
    require(
        scratch in (Path("/scratch"), Path("/.autofs/scratch"))
        and scratch.stat().st_dev != Path.home().stat().st_dev,
        "Unqualified scratch mount",
    )
    require_space(scratch, 12 * GIB)
    require(os.access(scratch, os.W_OK | os.X_OK), "Cannot create private scratch")
    require_space(Path.home(), 9 * GIB)
    for p in (output, output / "logs", output / "state"):
        private_dir(p)
    require(output.stat().st_dev == Path.home().stat().st_dev, "Use a durable home output directory")
    freeze(output, files)
    require(
        (output / "source" / "jetclass_embedding_distillation" / "run.sh")
        .read_bytes()
        .startswith(b"#!/bin/bash\n"),
        "Invalid batch script line endings",
    )
    return check_environment()


def settings(args, live):
    files = closure()
    root = Path(args.output or default_output())
    result = dict(
        output=root.as_posix(),
        data=args.data.as_posix(),
        account=args.account,
        qos=args.qos,
        windows=maintenance(args.maintenance),
        files=files,
        spec=digest(SPEC),
        limit_min=7 * 24 * 60,
        options=dict(backend=args.backend, compiled=args.compile),
        compare_stage=args.compare_stage,
        scratch="/scratch/jc-" + digest([root.as_posix(), files])[:20],
    )
    if live:
        result["environment"] = platform_checks(root, args.data, files, args.expected)
        result.update(scheduler(args.account, args.qos))
        require(result["limit_min"] >= 60, "Insufficient tier3 allocation time")
        if args.backend == "xformers":
            require(result["environment"]["packages"]["xformers"], "Missing pinned attention backend")
    return result


def preflight(config):
    tests = set()
    for entry in plan(config):
        key = tuple(entry[k] for k in ("gpus", "cpus", "ram", "minutes", "segmented"))
        if key in tests:
            continue
        command(entry["request"])
        tests.add(key)
    return len(tests)


def state_file(root):
    return root / "state" / "ledger.json"


def ledger(root, config):
    return verified(state_file(root), launch=config["digest"])


def publish(root, state):
    payload = {k: v for k, v in state.items() if k != "digest"}
    return receipt(state_file(root), payload)


def start(config):
    root = Path(config["output"])
    with file_lock(root / "state" / "queue.lock"):
        require(
            not state_file(root).exists() and not (root / "launch.json").exists(),
            "Existing launch. Inspect status before recovery.",
        )
        require(
            not (root / "production").exists() and not Path(config["scratch"]).exists(),
            "Refuse preexisting fit or scratch namespace",
        )
        launch = receipt(root / "launch.json", config)
        publish(
            root,
            dict(
                launch=launch["digest"],
                authorized=False,
                complete={},
                active={},
                history=[],
                windows=config["windows"],
            ),
        )
        return launch


def claim(config, root, task, token, job):
    with file_lock(root / "state" / "queue.lock"):
        state = ledger(root, config)
        entry = state["active"][task]
        require(
            entry.get("id") == job and entry["token"] == token, "Worker without matching Slurm receipt"
        )
        require(task in QUALIFICATION or state["authorized"], "No production release")
        for dep in DAG[task].parents:
            proof = state["complete"][dep]
            info = verified(root / "state" / (dep + ".json"), task=dep, launch=config["digest"])
            require(info["digest"] == proof["receipt"], "Parent completion changed")
        return entry, state["windows"]


def planned_minutes(root, task):
    if not task.key.startswith("train-"):
        return task.minutes, 900
    from .benchmark import decision
    from .worker import stores

    _, store, _, _ = stores(root)
    name = task.key.split("-")[1]
    evidence = decision(store, name)
    return max(60, (evidence["budget_seconds"] + 59) // 60), evidence["reserve_seconds"]


def authorize(root, config, scratch_gib):
    with file_lock(root / "state" / "queue.lock"):
        state = ledger(root, config)
        require(
            not state["authorized"]
            and not state["active"]
            and set(state["complete"]) == set(QUALIFICATION),
            "Qualification is incomplete",
        )
        review = verified(root / "state/review.json", task="review", launch=config["digest"])
        require(review["digest"] == state["complete"]["review"]["receipt"], "Review changed")
        from .worker import review_mini, stores

        mini, _, campaign, _ = stores(root)
        require(
            review["evidence"] == review_mini(mini, campaign, config), "Qualification evidence changed"
        )
        require(
            scratch_gib and scratch_gib * GIB >= campaign["scratch_estimate_bytes"],
            "Confirm sufficient temporary allocation for the measured graph and bank peak",
        )
        require_space(Path(config["scratch"]), campaign["scratch_estimate_bytes"])
        state["authorized"] = dict(
            review=review["digest"], scratch_gib=scratch_gib, at=int(time.time())
        )
        publish(root, state)


def dispatch(root, config, *, parent_job=None):
    """Only ready work enters Slurm. Save intent before submission, then bind returned job ID."""
    with file_lock(root / "state" / "queue.lock"):
        state = ledger(root, config)
        todo = ready(state["complete"], state["active"], state["authorized"])
        if not todo:
            return []
        require(
            not any("id" not in v for v in state["active"].values()), "Reconcile unknown submission"
        )
        live = scheduler(config["account"], config["qos"])
        require(
            live["cluster"] == config["cluster"] and live["user"] == config["user"],
            "Slurm target changed",
        )
        limit = live["max_submit"]
        if limit.isdigit() and int(limit) > 0:
            queued = command(["squeue", "--array", "--me", "--noheader", "--format=%i|%q"])
            submitted = sum(x.endswith("|" + config["qos"]) for x in queued.splitlines())
            todo = todo[: max(0, int(limit) - submitted)]
            require(todo, "QoS submission quota full. Resume dispatch after a slot opens.")
        require(
            total_bytes(root) < 8 * GIB and shutil.disk_usage(root).free >= GIB,
            "Durable budget exhausted",
        )
        submitted = []
        for name in todo:
            task = DAG[name]
            token = secrets.token_hex(12)
            now = int(time.time())
            planned, reserve = planned_minutes(root, task)
            begin, minutes, cutoff = slot(
                task, live["limit_min"], state["windows"], now, planned=planned, reserve=reserve
            )
            require(
                minutes * 60 > reserve + 600 or not task.segmented, "Segment too short for shutdown"
            )
            args = request(
                config,
                task,
                token,
                minutes,
                dependency=[parent_job] if parent_job else None,
                begin=begin if begin > now else None,
            )
            command([args[0], "--test-only", *args[1:]])
            entry = dict(
                task=name,
                token=token,
                requested=now,
                command=args,
                minutes=minutes,
                reserve=reserve,
                cutoff=cutoff,
                begin=begin,
            )
            state["active"][name] = entry
            publish(root, state)
            response = command(args).split(";")[0]
            require(response.isdigit(), "Ambiguous sbatch acknowledgement. Reconcile before retry.")
            entry["id"] = response
            publish(root, state)
            submitted.append([name, response])
            print(f"Submitted {name} {response}", flush=True)
        return submitted


def finish(root, config, task, job, token, complete, proof, started=None):
    with file_lock(root / "state" / "queue.lock"):
        state = ledger(root, config)
        entry = state["active"].pop(task)
        require(entry.get("id") == job and entry["token"] == token, "Unrecognized job")
        entry.update(
            ended=int(time.time()),
            complete=complete,
            started=started,
            deferred=bool(proof.get("deferred")),
        )
        if complete:
            result = receipt(
                root / "state" / (task + ".json"),
                dict(
                    task=task,
                    launch=config["digest"],
                    job=job,
                    evidence=proof,
                    parents={p: state["complete"][p]["receipt"] for p in DAG[task].parents},
                ),
            )
            state["complete"][task] = dict(receipt=result["digest"], job=job)
        state["history"].append(entry)
        publish(root, state)


def accounting_record(config, name, job, entry):
    """Match one allocation to the original journal, even without job_comment."""
    require(job.isdigit() and entry.get("id", job) == job, "Different journaled Slurm ID")
    result = command([
        "sacct", "-X", "--starttime=1970-01-01", "-n", "-P", "-j", job,
        "--format=JobIDRaw%32,User%64,JobName%128,Account%128,Partition%64,"
        "State%64,ExitCode%32,Comment%128,SubmitLine%8192",
    ])
    rows = [line.strip().split("|") for line in result.splitlines() if line.strip()]
    require(len(rows) == 1, f"Slurm {job}: expected one allocation, received {len(rows)}")
    fields = [field.strip() for field in rows[0]]
    require(len(fields) == 9, f"Slurm {job}: expected 9 accounting fields, received {len(fields)}")
    token = entry["token"]
    expected = (job, config["user"], f"jc-{name}-{token[:8]}", config["account"], "tier3")
    for field, wanted, actual in zip(
        ("JobIDRaw", "User", "JobName", "Account", "Partition"), expected, fields[:5], strict=True
    ):
        require(actual == wanted, f"Slurm {job}: {field} {actual!r} differs from {wanted!r}")
    state, exit_code, comment, submitted = fields[5:]
    require(state, f"Slurm {job}: missing State")
    require(not comment or comment == "jc-" + token, f"Slurm {job}: conflicting Comment")
    if not comment:
        # A short job-name prefix is insufficient. Compare every submitted
        # argument, including the full token, script, paths and dependencies.
        require(submitted, f"Slurm {job}: missing both Comment and SubmitLine")
        actual = shlex.split(submitted)
        original = entry["command"]
        require(
            actual and Path(actual[0]).name == "sbatch" and original[0] == "sbatch"
            and actual[1:] == original[1:]
            and original[-4:] == ["--task", name, "--token", token]
            and "--comment=jc-" + token in original,
            f"Slurm {job}: missing Comment and SubmitLine differs from the journal",
        )
    return dict(state=state, exit_code=exit_code, matched_by="Comment" if comment else "SubmitLine")


def reconcile(root, config, name, job, failed=False):
    """Bind a lost acknowledgement, or retire a confirmed terminal failure for explicit retry."""
    require(job and job.isdigit() and name in DAG, "Need a task and numeric job ID")
    with file_lock(root / "state" / "queue.lock"):
        state = ledger(root, config)
        active = state["active"][name]
        record = accounting_record(config, name, job, active)
        active["id"] = job
        active["accounting"] = record
        if failed:
            require(
                record["state"].split()[0]
                in {
                    "CANCELLED",
                    "FAILED",
                    "NODE_FAIL",
                    "TIMEOUT",
                    "OUT_OF_MEMORY",
                    "PREEMPTED",
                    "BOOT_FAIL",
                    "DEADLINE",
                },
                "Not a terminal failed job",
            )
            active["terminal_failure"] = record["state"]
            state["history"].append(state["active"].pop(name))
        publish(root, state)
