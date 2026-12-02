import ast
from pathlib import Path
import subprocess
import pytest
from tests.test_part_fullscale_launcher import BASH,shell_path
from scripts import submit_part_ev_ideas_sporc as CLI
from part_ev_ideas_sporc.context import Context

ROOT=Path(__file__).resolve().parents[1]


def test_worker_and_shell_are_explicit_frozen_sources_not_tigris_wrappers():
    shell=(ROOT/'sbatch/run_part_ev_ideas_sporc.sh').read_text(encoding='utf-8')
    worker=(ROOT/'scripts/run_part_ev_ideas_sporc.py').read_text(encoding='utf-8')
    assert 'sha256sum --quiet -c snapshot.sha256' in shell
    assert 'PYTHONDONTWRITEBYTECODE=1' in shell and 'EVIDEAS_STOP_FILE' in shell
    assert '--nproc_per_node=2 --max_restarts=0' in shell
    assert '--phase' in shell and 'source/scripts/run_part_ev_ideas_sporc.py' in shell
    assert "P.load_launch(a.output,worker=True)" in worker and 'ctx.benchmark.run' in worker
    assert 'scancel' not in shell+worker and 'submit_part_ev_class_hypothesis' not in shell+worker


def test_python310_and_shell_syntax():
    files=list((ROOT/'part_ev_ideas_sporc').glob('*.py'))
    files+=list((ROOT/'scripts').glob('*part_ev_ideas_sporc.py'))
    for path in files:ast.parse(path.read_text(encoding='utf-8'),filename=str(path),feature_version=(3,10))
    if BASH:
        for path in (ROOT/'sbatch').glob('*part_ev_ideas_sporc.sh'):
            subprocess.run([BASH,'-n',shell_path(path)],capture_output=True,check=True)


def test_environment_distributions_ignore_runtime_vendor_path():
    import sys
    ctx=Context('hypothesis')
    before=ctx.protocol.runtime_environment()
    sys.path.append('/tmp/artificial_setuptools_vendor')
    try:assert ctx.protocol.runtime_environment()==before
    finally:sys.path.pop()


def test_state_ownership_contexts_do_not_rebind_original_tigris_globals():
    from importlib import import_module
    for method in ('hypothesis','transport','decay'):
        ctx=Context(method);cfg=ctx.config
        old_config=import_module(cfg.source_package+'.config')
        old_runtime=import_module(cfg.source_package+'.runtime')
        old_engine=import_module(cfg.source_package+'.engine')
        build=old_runtime.build_model;train=old_engine.train
        expected=old_config.science_hash()
        _=ctx.engine,ctx.benchmark,ctx.submission
        assert old_config.science_hash()==expected and set(old_config.PLATFORMS)=={'tigris'}
        assert old_runtime.build_model is build and old_engine.train is train
        assert ctx.runtime.fresh is not old_runtime.fresh

