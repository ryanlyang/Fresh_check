"""Emit one read-only SPORC diagnostic for replay 22274546.

No credentials, checkpoint loads, campaign writes, dispatch or acceptance logic.
The cluster runs the exact installed zero_cycle assertions, in fresh processes.
"""

import ast
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

RELEASE = "005c3d11c368f934"
ROOT = "/home/ryreu/atlas/Fresh_check/checkpoints/jetclass_embedding_distillation/jc-" + RELEASE
MODES = ("original", "native", "jit_off", "controlled")
STUDENTS = ("P1", "L3")


def emit(**fields):
    print("JC_PROBE " + json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)


def native_control(name, device, options):
    """Reproduce the six-step sequence with a second independently built baseline.

    Draw the same synthetic targets before dropout, even though neither copy
    uses them. No parameter sharing or zeroed-out head on the second baseline.
    """
    import torch
    from jetclass_embedding_distillation import quality as q
    from jetclass_embedding_distillation import runtime as rt

    base = name[0] + "0"
    a, b = (q.make_fit(base, **options).to(device) for _ in range(2))
    q.same_native(a.native, b.native)
    optimizers = [q.Ranger(p for p in m.parameters() if p.requires_grad) for m in (a, b)]
    x = q.example(4, 8, device)
    y = torch.arange(4, device=device)
    targets = {k: torch.randn(4, 128, device=device) for k in q.TARGETS[name]}
    for attempt in range(1, 7):
        before = rt.rng()
        for model, opt in zip((a, b), optimizers, strict=True):
            rt.restore_rng(before)
            opt.zero_grad(set_to_none=True)
            output = model(x)
            loss = q.losses(base, output, y, {}, attempt, parity=True)[0]
            loss.backward()
            if model is a:
                expected = output[0].detach()
            else:
                torch.testing.assert_close(output[0], expected, rtol=0, atol=0)
            opt.step()
        q.compare_gradients(a.native, b.native, atol=0, rtol=0)
        q.same_native(a.native, b.native)
        q.require(a.counter == b.counter and torch.equal(a.trim_stats, b.trim_stats), "Trimmer drift")
    q.require(all(opt.step_counter == 0 for opt in optimizers), "Lookahead drift")
    return dict(lookahead_steps=6, native=rt.hash_tensors(a.native.state_dict()), draws=list(targets))


def describe_failure(exc):
    """Read the failed frozen test's attempt without intercepting PyTorch calls."""
    import torch

    detail = dict(error=type(exc).__name__, message=str(exc)[:900])
    for frame, line in traceback.walk_tb(exc.__traceback__):
        where = frame.f_code.co_name
        if where not in ("zero_cycle", "native_control", "compare_gradients", "same_native"):
            continue
        info = frame.f_locals
        detail.update(check=where, line=line)
        if where in ("compare_gradients", "same_native"):
            detail["tensor"] = info.get("k")
            continue
        detail["attempt"] = info.get("attempt")
        if "expected" in info and info.get("model") is info.get("b") and "output" in info:
            a, b = info["expected"], info["output"][0].detach()
            if a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all():
                detail["logit_max_abs"] = (a - b).abs().max().item()
                detail["changed_predictions"] = (a.argmax(1) != b.argmax(1)).sum().item()
    return detail


def exercise(device, mode, options):
    from jetclass_embedding_distillation import quality as q

    # The original replay completed both of these calls before the first zero test.
    for settings in ({}, options):
        q.slim_reference(device, settings)
    cycle = native_control if mode == "native" else q.zero_cycle
    passed = True
    for run in ("first", "repeat"):
        for student in STUDENTS:
            left = student[0] + "0"
            label = dict(
                mode=mode, run=run, student=student, left=left,
                right=left if mode == "native" else student,
            )
            try:
                result = cycle(student, device, options)
                q.require(result["lookahead_steps"] == 6, "Incomplete Lookahead cycle")
                if mode != "native":
                    q.require(tuple(result["active"]) == q.TARGETS[student], "Missing active gradient")
                emit(**label, status="PASS", **result)
            except (AssertionError, ValueError, RuntimeError) as exc:
                passed = False
                emit(**label, status="FAIL", **describe_failure(exc))
    return passed


def probe(mode):
    from contextlib import ExitStack

    import torch
    from jetclass_embedding_distillation import release, runtime as rt
    from jetclass_embedding_distillation.spec import require

    require(mode in MODES and os.environ.get("SLURM_JOB_ID"), "Expected a probe allocation")
    require(torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0), "Need one A100")
    require(release.release_id() == RELEASE, "Unexpected source revision")
    launch = release.verify_launch(Path(ROOT))
    options = launch["options"]
    rt.configure()
    device = torch.device("cuda", 0)
    emit(
        mode=mode, revision=RELEASE, gpu=torch.cuda.get_device_name(0), options=options,
        version=str(torch.__version__), job=os.environ["SLURM_JOB_ID"],
    )
    with ExitStack() as contexts:
        if mode in ("jit_off", "controlled"):
            contexts.enter_context(torch.jit.optimized_execution(False))
        if mode == "controlled":
            from torch.nn.attention import SDPBackend, sdpa_kernel

            require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "cuBLAS setup missing")
            contexts.enter_context(sdpa_kernel(SDPBackend.MATH))
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
        return exercise(device, mode, options)


def print_job():
    # The login host receives one quoted here-document. Verify its Python body
    # on the compute node before running it in each fresh interpreter.
    body = Path(__file__).read_text(encoding="utf8").replace("\r\n", "\n").rstrip() + "\n"
    ast.parse(body, feature_version=(3, 10))
    sha = hashlib.sha256(body.encode("ascii")).hexdigest()
    job = """( set -eu
umask 077
test "$(id -un)" = ryreu && test "$(hostname -s)" = sporcsubmit || exit 1
sbatch --parsable --output="$HOME/jc-parity-%j.out" <<'JC_PARITY_JOB'
#!/bin/bash
#SBATCH --job-name=jc-parity
#SBATCH --partition=tier3
#SBATCH --account=reu-aisocial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -eu
umask 077
cd @ROOT@/source
envdir=/home/ryreu/miniconda3/envs/part_ev_screen_sporc
export PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}"
unset PYTHONHOME PYTHONPATH RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
unset NVIDIA_TF32_OVERRIDE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
unset CUDA_LAUNCH_BLOCKING CUBLAS_WORKSPACE_CONFIG
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
tmp=$(mktemp -d /tmp/jc-parity-XXXXXXXX)
trap 'rm -f -- "$tmp/probe.py"' EXIT
export TMPDIR="$tmp" XDG_CACHE_HOME="$tmp/cache" TORCH_HOME="$tmp/torch" CUDA_CACHE_PATH="$tmp/cuda"
export TORCHINDUCTOR_CACHE_DIR="$tmp/inductor" TRITON_CACHE_DIR="$tmp/triton" MPLCONFIGDIR="$tmp/mpl"
cat > "$tmp/probe.py" <<'JC_PARITY_PY'
@BODY@JC_PARITY_PY
echo "@SHA@  $tmp/probe.py" | sha256sum -c -
rc=0
for mode in @MODES@; do
  if [[ $mode = controlled ]]; then export CUBLAS_WORKSPACE_CONFIG=:4096:8; fi
  "$envdir/bin/python" -B - --probe "$mode" < "$tmp/probe.py" || rc=1
done
printf 'JC_PROBE finished (exit=%s)\\n' "$rc"
exit "$rc"
JC_PARITY_JOB
)"""
    for tag in ("JC_PARITY_JOB", "JC_PARITY_PY"):
        job = job.replace(tag, tag + "_" + sha[:16])
    job = job.replace("@ROOT@", ROOT).replace("@MODES@", " ".join(MODES))
    print(job.replace("@SHA@", sha).replace("@BODY@", body))


if __name__ == "__main__":
    if sys.argv[1:] == ["--print-job"]:
        print_job()
    elif len(sys.argv) == 3 and sys.argv[1] == "--probe":
        sys.exit(0 if probe(sys.argv[2]) else 1)
    else:
        sys.exit("Run locally with --print-job to generate the single diagnostic job.")
