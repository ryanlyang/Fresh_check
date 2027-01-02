"""Compute entry point. All results are bound to the submitting journal and source."""

import os
import signal
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

from .artifacts import GIB, Store, file_lock, private_dir, receipt, verified
from .queue import claim, dispatch, finish
from .release import PACKAGE, PYTHON, verify_launch
from .schedule import DAG
from .spec import COUNTS, FULL, MINI, ROWS, STUDENTS, TARGETS, TEACHERS, digest, require


def stores(root, config=None):
    from .qualification import authenticate

    config = config or verify_launch(root)
    campaign = authenticate(root, config)
    prepare = verified(root / "state/prepare.json", task="prepare", launch=config["digest"])
    require(campaign["digest"] == prepare["evidence"]["campaign"], "Preparation changed")
    scratch = Path(config["scratch"])
    require(
        scratch.is_dir() and not scratch.is_symlink(), "Scratch unavailable. Restore before continuing."
    )
    private_dir(scratch)
    # Only an explicitly verified continuation can read previously selected
    # miniature weights. Production always uses the new launch identity.
    mini_id = digest(["mini", campaign["identity"]])
    if "reuse" in config:
        mini_id = config["reuse"]["mini"]
        require(campaign["origin"] == config["reuse"]["campaign"], "Changed miniature parent")
    mini = Store(scratch / "mini", scratch / "mini-cache", mini_id)
    prod = Store(root / "production", scratch / "production", campaign["identity"])
    return mini, prod, campaign, campaign["inventory"]


def review_mini(mini, campaign, config):
    from .benchmark import verify_shapes
    from .restart import finished

    shapes = verified(mini.home / "shapes.json", identity=mini.identity, options=config["options"])
    verify_shapes(shapes)
    evidence = verified(mini.home / "replay.json", identity=mini.identity)
    tests = evidence["distributed"]
    require(
        len(tests["tests"]) == 8
        and [t["name"] for t in tests["restarts"]] == ["P1", "L3"]
        and tests["damage_rejected"] == tests["recovered"] == list(TEACHERS)
        and len(campaign["data_tests"]) == 3
        and len(campaign["graph_probe"]) == 10,
        "Incomplete acceptance evidence",
    )
    expected_loaders = [("train", 0, 1), ("train", 1, 1), ("val", 0, 2)]
    for test, expected in zip(campaign["data_tests"], expected_loaders, strict=True):
        require(
            (test["split"], test["rank"], test["workers"]) == expected
            and test["drained"] == {k: 2 * expected[2] for k in ("native", "keyed", "resumed")},
            "Missing worker shutdown evidence",
        )
    for name in ROWS:
        fit = finished(mini, name)
        proof = verified(
            mini.home / "evaluation" / name / "result.json",
            name=name,
            campaign=mini.identity,
            selected=fit["selected"]["sha256"],
        )
        require(
            fit["initial"] == campaign["initial"][name]["native"]
            and fit["digest"] == tests["completed"][name]
            and proof["digest"] == evidence["evaluations"][name]
            and len(fit["checks"]) == 2
            and fit["attempt"] == MINI.steps
            and fit["successful"] <= MINI.steps - int(name != "G")
            and proof["replay"]["parameters"] == COUNTS[name[0]],
            "Miniature result drift " + name,
        )
    require(
        evidence["parity_warmup"] == dict(model="P0", forwards=2, updates=0),
        "Missing isolated ParT warm-up",
    )
    for name in ("P1", "L3"):
        cycle = evidence["zero_cycles"][name]
        require(
            cycle["lookahead_steps"] == 6 and tuple(cycle["active"]) == TARGETS[name],
            "Incomplete zero cycle " + name,
        )
    result = verified(mini.home / "reports/study.json", campaign=mini.identity)
    require(
        result["digest"] == evidence["report"] and len(result["contrasts"]) == 18,
        "Reporting coverage incomplete",
    )
    return dict(
        shapes=shapes["digest"],
        miniature=evidence["digest"],
        campaign=campaign["digest"],
        scratch_estimate_gib=campaign["scratch_estimate_bytes"] / GIB,
    )


def proposed_resources(store, history):
    """Measured benchmark estimates and realized wall times, with shared teachers counted once."""
    from .benchmark import decision
    from .restart import finished

    rows, path, measured, gpu_hours = {}, {}, {}, 0.0
    elapsed = {}
    for entry in history:
        if entry.get("started") and not entry.get("deferred"):
            key = entry["task"]
            elapsed[key] = elapsed.get(key, 0) + entry["ended"] - entry["started"]
    trees = elapsed["trees"]
    for name in ROWS:
        evidence = decision(store, name)
        fit = finished(store, name)
        result = verified(store.home / "evaluation" / name / "result.json", campaign=store.identity)
        training = elapsed["train-" + name]
        evaluation = elapsed["evaluate-" + name]
        export = elapsed["bank-" + name] if name in TEACHERS else 0
        rows[name] = dict(
            benchmark=evidence,
            fit_seconds=training,
            evaluation_s=evaluation,
            inference_s=result["inference_s"],
            export_s=export,
            selection_seconds=sum(c["seconds"] for c in fit["checks"]),
        )
        gpu_hours += (2 * training + evaluation + export) / 3600
        measured[name] = training + export + evaluation
        parent = max((path[k] for k in TARGETS[name]), default=0)
        path[name] = parent + training + export + (trees if name == "G" else 0)
    for name in STUDENTS:
        rows[name]["cold_with_teachers_s"] = measured[name] + sum(
            measured[t] + (trees if t == "G" else 0.0) for t in TARGETS[name]
        )
        rows[name]["amortized_s"] = measured[name] + sum(
            (measured[t] + (trees if t == "G" else 0.0)) / sum(t in TARGETS[j] for j in STUDENTS)
            for t in TARGETS[name]
        )
    return receipt(
        store.home / "reports/resources.json",
        dict(
            campaign=store.identity,
            rows=rows,
            graph_s=trees,
            fit_eval_export_gpu_hours=gpu_hours,
            recorded_segments_s=elapsed,
            all_pre_report_gpu_hours=sum(DAG[k].gpus * v for k, v in elapsed.items()) / 3600,
            dependency_path_estimate_s=max(
                path[n] - rows[n]["export_s"] + rows[n]["evaluation_s"] for n in ROWS
            ),
            excludes_from_fit_totals=[
                "queue waits",
                "qualification",
                "benchmark jobs",
                "analysis",
                "failed retries",
            ],
        ),
    )


def check_parents(root, task, config, store, mini=None):
    """Link runtime artifacts to the actual ledger receipts, including indirect cache parents."""
    from .queue import ledger

    state = ledger(root, config)

    def evidence(key):
        proof = verified(root / "state" / (key + ".json"), task=key, launch=config["digest"])
        require(proof["digest"] == state["complete"][key]["receipt"], "Parent receipt drift " + key)
        return proof["evidence"]

    if task == "report":
        for name in ROWS:
            result = verified(
                store.home / "evaluation" / name / "result.json", campaign=store.identity, name=name
            )
            require(result["digest"] == evidence("evaluate-" + name)["result"], "Changed evaluation")
    if task in ("replay", "review"):
        distributed = verified(mini.home / "distributed.json", campaign=mini.identity)
        require(evidence("mini")["proof"] == distributed["digest"], "Changed miniature evidence")
        if task == "review":
            for key in ("shapes", "replay"):
                data = verified(mini.home / (key + ".json"), identity=mini.identity)
                require(evidence(key)["proof"] == data["digest"], "Changed " + key + " evidence")
    if "-" not in task:
        return
    phase, name = task.split("-")
    if name == "G":
        tree_proof = evidence("trees")
        for split in ("train", "val"):
            info = verified(store.home / "trees" / split / "manifest.json", split=split)
            require(tree_proof["manifests"][split] == info["digest"], "Changed tree manifest")
    if phase in ("bench", "dispatch", "train"):
        for teacher in TARGETS[name]:
            manifest = verified(
                store.home / "banks" / teacher / "manifest.json",
                campaign=store.identity,
                teacher=teacher,
            )
            require(evidence("bank-" + teacher)["bank"] == manifest["digest"], "Changed bank manifest")
    if phase == "dispatch":
        raw = verified(store.home / "bench" / name / "raw.json", identity=store.identity, name=name)
        require(
            raw["digest"] == evidence("bench-" + name)["raw"]
            and raw["job"] == state["complete"]["bench-" + name]["job"],
            "Foreign benchmark",
        )


def repair(root, config, task):
    """Explicit operator recovery inside a fresh, interactive Slurm allocation."""
    import torch

    from . import banks, runtime, trees
    from .queue import ledger
    from .restart import deploy

    job = os.environ.get("SLURM_JOB_ID")
    require(
        job and job.isdigit() and os.environ.get("SLURM_JOB_PARTITION") == "tier3",
        "Run repair inside a tier3 allocation",
    )
    require(task in ("trees", "bank-G", "bank-P", "bank-S"), "Only completed caches are recoverable")
    state = ledger(root, config)
    require(state["authorized"] and task in state["complete"], "Missing cache publication")
    _, store, _, inv = stores(root, config)
    runtime.configure()
    expected = verified(root / "state" / (task + ".json"), task=task, launch=config["digest"])
    require(expected["digest"] == state["complete"][task]["receipt"], "Changed cache publication")
    with (
        file_lock(root / "state" / (task + ".repair.lock"), blocking=False),
        tempfile.TemporaryDirectory(dir="/tmp") as d,
    ):
        end = int(os.environ["SLURM_JOB_END_TIME"])
        stop = Stop(Path(d), end - 600)
        if task == "trees":
            check_parents(root, "bench-G", config, store)
            lib = trees.compile_kernel(Path(d) / "cluster.so")
            paths = trees.repair(store, inv, lib, stop)
        else:
            teacher = task.split("-")[1]
            check_parents(root, task, config, store)
            manifest = verified(
                store.home / "banks" / teacher / "manifest.json", campaign=store.identity
            )
            require(expected["evidence"]["bank"] == manifest["digest"], "Bank publication drift")
            require(torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0), "Need A100")
            device = torch.device("cuda", 0)
            model, _, selected = deploy(store, teacher, device, config["options"])
            paths = banks.repair(store, inv, teacher, model, selected, device, stop)
        receipt(
            root / "state" / f"recovery-{task}-{job}.json",
            dict(launch=config["digest"], parent=expected["digest"], restored=paths),
        )
        print("Verified", task, "and restored", len(paths), "files")


def work(root, task, config, device, stop, tmp):
    """Returns a completion receipt, or None at an orderly continuation boundary."""
    from . import banks, trees
    from . import benchmark as bench
    from . import qualification as q
    from . import runtime as rt
    from .engine import train
    from .evaluate import evaluate
    from .report import report
    from .restart import deploy, finished

    rt.configure()
    started = time.perf_counter()
    options = config["options"]
    if task == "prepare":
        scratch = private_dir(config["scratch"])
        result = q.prepare(root, scratch, config)
        return dict(
            campaign=result["digest"], expected_scratch_gib=result["scratch_estimate_bytes"] / GIB
        )
    mini, store, campaign, inv = stores(root, config)
    check_parents(root, task, config, store, mini)
    fixture = campaign["miniature"]
    if task == "mini":
        q.mini_train(mini, fixture, options, device)
        rt.barrier()
        return dict(proof=verified(mini.home / "distributed.json")["digest"])
    if task == "shapes":
        bench.shapes(mini, options, device)
        rt.barrier()
        return dict(proof=verified(mini.home / "shapes.json")["digest"])
    if task == "replay":
        results = q.mini_eval(mini, fixture, options, device)
        tag = receipt(mini.home / "replay.json", dict(identity=mini.identity, **results))
        return dict(proof=tag["digest"])
    if task == "review":
        return review_mini(mini, campaign, config)
    if task == "trees":
        lib = trees.compile_kernel(tmp / "cluster.so")
        q.tree_fixtures(lib)
        trees.build(store, inv, lib, workers=12, stop=stop)
        manifests = {
            split: verified(store.home / "trees" / split / "manifest.json")
            for split in ("train", "val")
        }
        total = sum(m["events"] for m in manifests.values())
        return receipt(
            store.home / "trees/cost.json",
            dict(
                identity=store.identity,
                events=total,
                manifests={s: m["digest"] for s, m in manifests.items()},
                seconds=time.perf_counter() - started,
            ),
        )
    if task == "report":
        from .queue import ledger

        result = report(store, inv, stop=stop)
        return dict(
            study=result["digest"],
            cost=proposed_resources(store, ledger(root, config)["history"])["digest"],
        )
    phase, name = task.split("-")
    if phase == "bench":
        local = tmp if config["compare_stage"] else None
        bench.run(store, inv, name, device, options, local, config["limit_min"])
        rt.barrier()
        return dict(raw=verified(store.home / "bench" / name / "raw.json")["digest"])
    if phase == "dispatch":
        result = bench.review(store, inv, name, options)
        return dict(decision=result["digest"], mode=result["mode"], seconds=result["budget_seconds"])
    if phase == "train":
        admission = bench.decision(store, name)
        parent = verified(root / "state" / f"dispatch-{name}.json", launch=config["digest"])
        require(parent["evidence"]["decision"] == admission["digest"], "Admission changed")
        if not train(
            store, inv, name, device, options=options, mode=admission["mode"], local=tmp, stop=stop
        ):
            return None
        done = finished(store, name)
        require(
            done["initial"] == campaign["initial"][name]["native"]
            and done["attempt"] == FULL.steps
            and len(done["checks"]) == FULL.checks,
            "Fit does not match the release",
        )
        return dict(fit=done["digest"])
    train_result = verified(root / "state" / f"train-{name}.json", launch=config["digest"])
    require(train_result["evidence"]["fit"] == finished(store, name)["digest"], "Parent fit changed")
    if phase == "bank":
        model, _, selected = deploy(store, name, device, options)
        result = banks.export(store, inv, name, model, selected, device, stop=stop)
        receipt(
            store.home / "banks" / name / "cost.json",
            dict(identity=store.identity, seconds=time.perf_counter() - started, bank=result["digest"]),
        )
        return dict(bank=result["digest"])
    if phase == "evaluate":
        result = evaluate(store, inv, name, device, options=options, stop=stop)
        return dict(result=result["digest"])
    raise ValueError("Unknown task")


class Stop:
    def __init__(self, tmp, deadline):
        self.marker = tmp / "stop"
        self.deadline = deadline

    def __call__(self):
        return time.time() >= self.deadline or self.marker.exists()


def child(root, key, token):
    from contextlib import nullcontext

    import torch

    from . import runtime as rt

    task = DAG[key]
    config = verify_launch(root)
    tmp = Path(os.environ["JC_JOB_TMP"])
    deadline = int(os.environ["JC_DEADLINE"])
    claim(config, root, key, token, os.environ["SLURM_JOB_ID"])
    stop = Stop(tmp, deadline)
    if task.gpus:
        require(torch.cuda.device_count() == task.gpus, "Unmatched allocation")
        require(all("A100" in torch.cuda.get_device_name(i) for i in range(task.gpus)), "Wrong GPU")
    single = torch.device("cuda", 0) if task.gpus else torch.device("cpu")
    context = rt.distributed() if task.gpus == 2 else nullcontext(single)
    with context as device:
        try:
            result = work(root, key, config, device, stop, tmp)
        except InterruptedError:
            if not task.segmented or task.gpus == 2:
                raise
            result = None
        rt.agree(result is None, "segment exit")
        if rt.rank() == 0:
            receipt(
                tmp / "outcome.json",
                dict(task=key, token=token, complete=result is not None, evidence=result or {}),
            )


def driver(root, key, token):
    """The batch shell execs this supervisor. USR1 requests a synchronized checkpoint."""
    job = os.environ["SLURM_JOB_ID"]
    config = verify_launch(root)
    task = DAG[key]
    entry, windows = claim(config, root, key, token, job)
    require(
        os.environ.get("SLURM_JOB_PARTITION") == "tier3"
        and int(os.environ.get("SLURM_MEM_PER_NODE", "0")) >= task.ram * 1024,
        "Incorrect Slurm partition or memory",
    )
    now = int(time.time())
    end = min(now + entry["minutes"] * 60, int(os.environ.get("SLURM_JOB_END_TIME", 2**62)))
    if not task.segmented:
        deadline = end - 60
    else:
        deadline = end - entry["reserve"]
    defer = False
    for a, b in windows:
        if b <= now:
            continue
        if a <= now or (not task.segmented and a < end + 300):
            defer = True
        deadline = min(deadline, a - entry["reserve"] - 300)
    if deadline <= now + 300:
        defer = True
    if defer:
        finish(root, config, key, job, token, False, dict(deferred=True), started=now)
    else:
        with tempfile.TemporaryDirectory(prefix="jc-" + job + "-", dir="/tmp") as d:
            tmp = Path(d)

            def warn(*_):
                (tmp / "stop").touch()

            signal.signal(signal.SIGUSR1, warn)
            env = os.environ.copy()
            env.update(
                JC_JOB_TMP=d,
                JC_DEADLINE=str(deadline),
                TMPDIR=d,
                XDG_CACHE_HOME=d + "/cache",
                TORCH_HOME=d + "/torch",
                TRITON_CACHE_DIR=d + "/triton",
                TORCHINDUCTOR_CACHE_DIR=d + "/inductor",
                CUDA_CACHE_PATH=d + "/cuda",
                MPLCONFIGDIR=d + "/mpl",
            )
            cmd = [PYTHON, "-B", "-m"]
            if task.gpus == 2:
                cmd += ["torch.distributed.run", "--standalone", "--nproc-per-node=2", "--module"]
            cmd += [PACKAGE, "child", "--task", key, "--token", token, "--output", str(root)]
            subprocess.run(cmd, env=env, check=True)
            result = verified(tmp / "outcome.json", task=key, token=token)
            require(result["complete"] or task.segmented, "Unexpected continuation")
            verify_launch(root)
            finish(root, config, key, job, token, result["complete"], result["evidence"], started=now)
    # The completed work remains valid if a downstream submission fails. The
    # ledger records an ambiguous acknowledgement and explicit recovery is required.
    try:
        dispatch(root, config, parent_job=job)
    except Exception:
        traceback.print_exc()
        print("Dispatch stopped. Inspect status and reconcile before resuming.", flush=True)
