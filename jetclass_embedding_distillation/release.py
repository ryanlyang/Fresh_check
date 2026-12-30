"""Small, complete, source-addressed archive. Authentication stays in the SSH terminal."""

import io
import platform
import shutil
import subprocess
import sys
import tarfile
from importlib import import_module, metadata
from pathlib import Path

from .artifacts import file_sha256, private_dir, verified
from .spec import HERE, ROOT, SPEC, digest, require

ACCOUNT = "reu-aisocial"
PYTHON = "/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python"
DATA = "/home/ryreu/atlas/datasets/JetClass"
BASE = "/home/ryreu/atlas/Fresh_check/checkpoints/jetclass_embedding_distillation"
REMOTE = "ryreu@sporcsubmit.rc.rit.edu"
PACKAGE = HERE.name
NATIVE = {
    "part_ev_fullscale": ("data", "protocol", "model", "optimizer", "metrics"),
    "part_ev_state_compare": ("model",),
    "part_ev_state_speed": ("model",),
    "part_ev_message_study": ("model",),
    "part_layerwise_screen": ("model",),
    "part_ev_transformer_sporc": ("normalization",),
}


def closure():
    paths = [ROOT / "particle_transformer/data/JetClass/JetClass_full.yaml"]
    for folder, modules in NATIVE.items():
        paths.extend(ROOT / folder / (name + ".py") for name in ("__init__", *modules))
    paths.extend(HERE.glob("*.py"))
    paths.extend([HERE / name for name in ("cluster.c", "campaign_spec.json", "run.sh")])
    paths.extend((HERE / "vendor").glob("*.whl"))
    files = {}
    for path in sorted(paths):
        require(path.is_file() and not path.is_symlink(), f"Unresolved release file {path}")
        files[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    return files


def release_id():
    return digest(closure())[:16]


def default_output():
    return Path(BASE) / ("jc-" + release_id())


def freeze(root, files):
    target = root / "source"
    if not target.exists():
        private_dir(target)
        for name in files:
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)
    verify_source(target, files)


def verify_source(folder, files):
    actual = {}
    for p in folder.rglob("*"):
        require(not p.is_symlink(), "Links in release")
        if p.is_file():
            actual[p.relative_to(folder).as_posix()] = file_sha256(p)
    require(actual == files, "Source closure changed or contains extra files")


def archive():
    output = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=output) as tar:
        for name in closure():
            tar.add(ROOT / name, arcname=name, recursive=False)
    return output.getvalue()


def remote_command():
    dst = default_output().as_posix()
    src = dst + "/source"
    # Stage privately and rename only after tar succeeds. A repeat transfer
    # verifies the existing release without changing any of its files.
    return (
        f"set -eu; umask 077; mkdir -p {dst}; cd {dst}; "
        f"if test -d {src}; then cat >/dev/null; "
        'else stage=$(mktemp -d incoming.XXXXXXXX); tar -xzf - -C "$stage"; '
        'mv -Tn "$stage" source; fi; cd source; '
        "unset PYTHONPATH PYTHONHOME; "
        f"export PATH={Path(PYTHON).parent.as_posix()}:$PATH; "
        f"export LD_LIBRARY_PATH={Path(PYTHON).parent.parent.as_posix()}/lib:${{LD_LIBRARY_PATH:-}}; "
        "PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "
        f"{PYTHON} -B -m {PACKAGE} check --output {dst} --expected {release_id()}"
    )


def ship():
    """Opt-in user command. Stage only the source and run the no-submission preflight."""
    src = default_output().as_posix() + "/source"
    command = remote_command()
    payload = archive()
    print(
        f"Staging {len(payload)} bytes at {REMOTE}:{src}. Complete RIT login in this terminal.",
        flush=True,
    )
    subprocess.run(
        ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", REMOTE, command], input=payload, check=True
    )


def environment():
    packages = {}
    for name in (
        "torch",
        "numpy",
        "weaver-core",
        "uproot",
        "awkward",
        "scipy",
        "scikit-learn",
        "xformers",
        "PyYAML",
        "triton",
        "torchvision",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), executable=sys.executable, packages=packages)


def check_environment():
    import torch

    from .data import check_source
    from .models import make_fit
    from .slim import pinned_core

    for stage in ("worker", "benchmark", "qualification", "report"):
        import_module("." + stage, __package__)
    check_source()
    pinned_core()
    require(torch.version.cuda and torch.distributed.is_nccl_available(), "Need CUDA/NCCL PyTorch")
    require(hasattr(torch.amp, "GradScaler"), "PyTorch lacks the required scaler")
    require(hasattr(torch.amp.GradScaler, "_found_inf_per_device"), "Unexpected GradScaler interface")
    require(shutil.which("cc"), "Missing C compiler")
    for name in ("G", "S", "P1", "L3"):
        make_fit(name)
    return environment()


def verify_launch(root):
    config = verified(root / "launch.json", output=str(root), spec=digest(SPEC))
    require(ROOT == root / "source" and closure() == config["files"], "Run from the frozen source")
    verify_source(ROOT, config["files"])
    require(environment() == config["environment"], "SPORC environment drift")
    return config
