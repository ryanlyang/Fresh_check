"""Queue planning, read-only checks and explicit SPORC actions."""

import argparse
import json
import os
import shutil
from pathlib import Path

from .artifacts import GIB, file_lock, total_bytes
from .queue import (
    authorize,
    dispatch,
    ledger,
    preflight,
    publish,
    reconcile,
    settings,
    start,
)
from .release import (
    ACCOUNT,
    DATA,
    archive,
    default_output,
    release_id,
    ship,
    verify_launch,
)
from .schedule import DAG, QUALIFICATION, maintenance, plan, ready
from .spec import require


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "action",
        choices=(
            "plan",
            "bundle",
            "ship",
            "check",
            "qualify",
            "release",
            "status",
            "resume",
            "windows",
            "reconcile",
            "retry",
            "repair",
            "driver",
            "child",
        ),
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--account", default=ACCOUNT)
    p.add_argument("--data", type=Path, default=Path(DATA))
    p.add_argument("--qos")
    p.add_argument("--maintenance", action="append", default=[], metavar="START/END")
    p.add_argument("--backend", choices=("sdpa", "xformers"), default="sdpa")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compare-stage", action="store_true")
    p.add_argument("--expected")
    p.add_argument("--reuse-from", metavar="PREVIOUS_RELEASE")
    p.add_argument("--scratch-gib", type=int)
    p.add_argument("--task", choices=tuple(DAG))
    p.add_argument("--job")
    p.add_argument("--token")
    p.add_argument("--reviewed", action="store_true")
    p.add_argument("--json", action="store_true", dest="as_json")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    action = args.action
    root = args.output or default_output()
    if args.reuse_from is not None:
        require(
            action in ("check", "qualify") and args.expected == release_id(),
            "Qualification reuse needs check or qualify and the exact new --expected release ID",
        )
    if action == "bundle":
        path = args.output or Path("jetclass-" + release_id() + ".tar.gz")
        with path.open("xb") as f:
            f.write(archive())
        print(path)
        return
    if action == "ship":
        ship()
        return
    if action in ("driver", "child"):
        from . import worker

        require(args.task and args.token and "SLURM_JOB_ID" in os.environ, "Journaled jobs only")
        getattr(worker, action)(root, args.task, args.token)
        return
    if action in ("qualify", "release", "resume", "reconcile", "retry", "windows", "repair"):
        require(args.reviewed, "Submission or state changes require --reviewed")
    if action in ("plan", "check", "qualify"):
        config = settings(args, action != "plan")
        graph = plan(config)
        summary = dict(
            release=release_id(),
            files=len(config["files"]),
            output=config["output"],
            tasks=len(graph),
            qualification=len(QUALIFICATION),
            production=len(graph) - len(QUALIFICATION),
            submitted=False,
        )
        if action == "plan":
            if args.as_json:
                print(json.dumps(dict(summary=summary, graph=graph), indent=2))
            else:
                print(json.dumps(summary, indent=2))
                for task in graph:
                    print(
                        f"{task['key']:16}  {task['gpus']} GPU  {task['ram']:3} GiB  "
                        f"after {', '.join(task['parents']) or 'start'}"
                    )
            return
        summary.update(
            slurm_test_only=preflight(config),
            nodes=config["eligible_nodes"],
            scratch=config["scratch"],
            account=config["account"],
            cluster=config["cluster"],
            limit_min=config["limit_min"],
            qos=config["qos"],
            options=config["options"],
            home_available_gib=round(shutil.disk_usage(root).free / GIB, 2),
            environment=config["environment"],
        )
        print(json.dumps(summary, indent=2))
        if args.reuse_from is not None:
            from .continuation import continue_qualification

            config = continue_qualification(config, args.reuse_from, publish=action == "qualify")
        if action == "check":
            print("SPORC preflight passed. No jobs submitted.")
            return
        if args.reuse_from is None:
            config = start(config)
        dispatch(root, config)
        return
    config = verify_launch(root)
    if action == "repair":
        from .worker import repair

        repair(root, config, args.task)
        return
    if action == "status":
        state = ledger(root, config)
        print(
            json.dumps(
                dict(
                    completed=list(state["complete"]),
                    active=state["active"],
                    authorized=state["authorized"],
                    windows=state["windows"],
                    ready=ready(state["complete"], state["active"], state["authorized"]),
                    durable_gib=total_bytes(root) / GIB,
                ),
                indent=2,
            )
        )
        return
    if action == "release":
        authorize(root, config, args.scratch_gib)
    if action == "windows":
        with file_lock(root / "state/queue.lock"):
            state = ledger(root, config)
            state["windows"] = maintenance(args.maintenance)
            publish(root, state)
        print("Updated windows for future job starts. Running allocations retain their deadlines.")
        return
    if action in ("retry", "reconcile"):
        reconcile(root, config, args.task, args.job, failed=action == "retry")
        if action == "reconcile":
            return
    dispatch(root, config)


if __name__ == "__main__":
    main()
