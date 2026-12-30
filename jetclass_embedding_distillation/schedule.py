"""Pure task DAG, window arithmetic and resource requests for a single release."""

import math
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import PurePosixPath

from .release import PACKAGE
from .spec import ROWS, TARGETS, TEACHERS, digest, require


@dataclass(frozen=True)
class Task:
    key: str
    parents: tuple
    gpus: int
    cpus: int
    ram: int
    minutes: int
    segmented: bool = False


def tasks():
    ordered = [
        Task("prepare", (), 0, 8, 96, 240),
        Task("mini", ("prepare",), 2, 8, 128, 240),
        Task("shapes", ("mini",), 2, 8, 128, 180),
        Task("replay", ("mini",), 1, 8, 96, 180),
        Task("review", ("shapes", "replay"), 0, 4, 16, 30),
        Task("trees", ("review",), 0, 16, 96, 720, True),
    ]
    for name in ("P0", "G", "P", "S", "L0", "P1", "P2", "P3", "L1", "L2", "L3", "L4", "L5"):
        parents = (("trees",) if name == "G" else ("review",)) + tuple(
            "bank-" + t for t in TARGETS[name]
        )
        ram = (128, 192, 256)[len(TARGETS[name])]
        ordered.extend(
            (
                Task("bench-" + name, parents, 2, 8, ram, 360),
                Task("dispatch-" + name, ("bench-" + name,), 0, 2, 8, 30),
                Task("train-" + name, ("dispatch-" + name,), 2, 8, ram, 24 * 60, True),
                Task("evaluate-" + name, ("train-" + name,), 1, 6, 96, 360, True),
            )
        )
        if name in TEACHERS:
            ordered.append(Task("bank-" + name, ("train-" + name,), 1, 6, 96, 720, True))
    ordered.append(Task("report", tuple("evaluate-" + n for n in ROWS), 0, 8, 80, 720, True))
    seen = {}
    for task in ordered:
        require(task.key not in seen and set(task.parents) <= seen.keys(), "Invalid DAG")
        seen[task.key] = task
    require(len(seen) == 62, "Unexpected pipeline size")
    return seen


DAG = tasks()
QUALIFICATION = ("prepare", "mini", "shapes", "replay", "review")


def ready(completed, active, released):
    permitted = DAG if released else QUALIFICATION
    return [
        k
        for k in permitted
        if k not in completed and k not in active and all(p in completed for p in DAG[k].parents)
    ]


def wall_seconds(value):
    if value.upper() in ("", "NONE", "UNLIMITED", "INFINITE", "-1"):
        return None
    found = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+):(\d+)", value)
    require(found, "Unknown Slurm walltime " + value)
    d, h, m, s = (int(x or 0) for x in found.groups())
    return ((d * 24 + h) * 60 + m) * 60 + s


def maintenance(values):
    windows = []
    for interval in values:
        parts = interval.split("/")
        require(len(parts) == 2, "Expected start/end ISO timestamps with zones")
        a, b = [datetime.fromisoformat(v.replace("Z", "+00:00")) for v in parts]
        require(a.tzinfo and b.tzinfo and a < b, "Maintenance intervals require explicit time zones")
        windows.append([int(a.timestamp()), int(b.timestamp())])
    windows.sort()
    require(
        all(a[1] < b[0] for a, b in zip(windows[:-1], windows[1:], strict=True)), "Overlapping windows"
    )
    return windows


def slot(task, limit_min, windows, now, *, planned=None, reserve=900):
    """Return earliest start, request in minutes and cut-off. Re-evaluate on actual start."""
    request = min(limit_min, planned or task.minutes) if task.segmented else task.minutes
    require(request <= limit_min and request >= 1, f"{task.key} exceeds the live wall limit")
    minimum = min(request, math.ceil((reserve + 1800) / 60)) if task.segmented else request
    start = now
    for begin, end in windows:
        if start >= end:
            continue
        room = int((begin - start - 300) // 60)
        if room >= minimum:
            return start, min(request, room), begin
        start = end + 300
    return start, request, None


def request(config, task, token, minutes, *, dependency=None, begin=None, test=False):
    root = PurePosixPath(config["output"])
    job_name = f"jc-{task.key}-{token[:8]}"
    args = [
        "sbatch",
        "--parsable",
        "--partition=tier3",
        "--nodes=1",
        "--ntasks=1",
        "--account=" + config["account"],
        "--job-name=" + job_name,
        "--comment=jc-" + token,
        "--cpus-per-task=" + str(task.cpus),
        "--mem=" + str(task.ram) + "G",
        "--time=" + str(minutes),
        "--chdir=" + str(root / "source"),
        "--output=" + str(root / "logs" / "%x-%j.log"),
        "--open-mode=append",
        "--export=ALL",
        "--no-requeue",
        "--kill-on-invalid-dep=yes",
    ]
    if config.get("qos"):
        args.append("--qos=" + config["qos"])
    if task.gpus:
        args.append("--gres=gpu:a100:" + str(task.gpus))
    if task.segmented:
        args.append("--signal=B:USR1@900")
    if dependency:
        require(all(str(k).isdigit() for k in dependency), "Invalid dependency")
        args.append("--dependency=afterok:" + ":".join(map(str, dependency)))
    if begin:
        args.append("--begin=" + datetime.fromtimestamp(begin).strftime("%Y-%m-%dT%H:%M:%S"))
    if test:
        args.append("--test-only")
    return args + [
        str(root / "source" / PACKAGE / "run.sh"),
        str(root),
        "--task",
        task.key,
        "--token",
        token,
    ]


def plan(config):
    now = int(time.time())
    rows = []
    for k, task in DAG.items():
        begin, minutes, _ = slot(task, config["limit_min"], config["windows"], now)
        token = digest([config["output"], "dry", k])[:24]
        rows.append(
            dict(
                **asdict(task),
                phase="qualification" if k in QUALIFICATION else "production",
                request=request(
                    config, task, token, minutes, begin=begin if begin > now else None, test=True
                ),
            )
        )
    return rows
