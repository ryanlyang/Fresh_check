import ast
from pathlib import Path
import subprocess
import pytest
from tests.test_part_fullscale_launcher import BASH,shell_path
from scripts import submit_part_ev_ideas_tigris as CLI
from part_ev_ideas_tigris.context import Context

ROOT=Path(__file__).resolve().parents[1]


def test_worker_and_shell_are_explicit_frozen_sources_not_tigris_wrappers():
    shell=(ROOT/'sbatch/run_part_ev_ideas_tigris.sh').read_text(encoding='utf-8')
    worker=(ROOT/'scripts/run_part_ev_ideas_tigris.py').read_text(encoding='utf-8')
    assert 'sha256sum --quiet -c snapshot.sha256' in shell
    assert 'PYTHONDONTWRITEBYTECODE=1' in shell and 'EVIDEAS_GH_STOP_FILE' in shell
    assert 'torch.distributed.run' not in shell
    assert 'TORCH_NCCL_ASYNC_ERROR_HANDLING=1' not in shell
    assert 'evideasgh_fields[2]' in shell
    assert '--phase' in shell and 'source/scripts/run_part_ev_ideas_tigris.py' in shell
    assert "P.load_launch(a.output,worker=True)" in worker and 'ctx.benchmark.run' in worker
    assert 'scancel' not in shell+worker and 'submit_part_ev_class_hypothesis' not in shell+worker


def test_python310_and_shell_syntax():
    files=list((ROOT/'part_ev_ideas_tigris').glob('*.py'))
    files+=list((ROOT/'scripts').glob('*part_ev_ideas_tigris.py'))
    for path in files:ast.parse(path.read_text(encoding='utf-8'),filename=str(path),feature_version=(3,10))
    if BASH:
        for path in (ROOT/'sbatch').glob('*part_ev_ideas_tigris.sh'):
            subprocess.run([BASH,'-n',shell_path(path)],capture_output=True,check=True)


def test_environment_distributions_ignore_runtime_vendor_path():
    import sys
    ctx=Context('routing')
    before=ctx.protocol.runtime_environment()
    sys.path.append('/tmp/artificial_setuptools_vendor')
    try:assert ctx.protocol.runtime_environment()==before
    finally:sys.path.pop()


def test_state_ownership_contexts_do_not_rebind_original_tigris_globals():
    from importlib import import_module
    for method in ('routing','modes'):
        ctx=Context(method);cfg=ctx.config
        old_config=import_module(cfg.source_package+'.config')
        old_runtime=import_module(cfg.source_package+'.runtime')
        old_engine=import_module(cfg.source_package+'.engine')
        build=old_runtime.build_model;train=old_engine.train
        expected=old_config.science_hash()
        _=ctx.engine,ctx.benchmark,ctx.submission
        assert old_config.science_hash()==expected and set(old_config.PLATFORMS)=={'sporc'}
        assert old_runtime.build_model is build and old_engine.train is train
        assert ctx.runtime.fresh is not old_runtime.fresh

def test_actual_gpu_runtime_rejects_world_size_two_before_any_cuda_work(monkeypatch):
    import torch
    ctx=Context('modes')
    monkeypatch.setenv('WORLD_SIZE','2')
    with pytest.raises(RuntimeError):ctx.runtime.setup(dict(platform='tigris',resources=ctx.config.PLATFORMS['tigris']))


def test_single_gh200_recommendation_cannot_reuse_sporc_evidence():
    from tests.test_part_ev_depth_routing_protocol import evidence
    ctx=Context('routing');spec,row,launch=evidence()
    with pytest.raises(ValueError):ctx.evidence.validate(spec,row,launch)

