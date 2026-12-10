"""Executed CPU full-candidate tests, not CUDA determinism/performance evidence."""
from pathlib import Path
import pytest
import torch
from part_ev_covariance_determinism import protocol as P
from part_ev_covariance_determinism.engine import Experiment, apply_settings, check_settings, unsupported
from scripts.diagnose_part_ev_covariance_determinism import worker_environment
from tests.test_part_ev_covariance_continuation_engine import make

torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def restore_flags():
    saved = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    yield
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[:2]
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[2:4]
    torch.use_deterministic_algorithms(saved[4], warn_only=saved[5])


@pytest.mark.parametrize('mode', P.MODES)
def test_settings_and_cublas_are_effective_not_just_reported(mode, tmp_path, monkeypatch):
    env = worker_environment(mode, tmp_path, dict(CUBLAS_WORKSPACE_CONFIG='bad', CUDA_VISIBLE_DEVICES='0,1',
        RANK='9', CUDA_LAUNCH_BLOCKING='1', PYTORCH_CUDA_ALLOC_CONF='bad', NCCL_DEBUG='bad',
        SLURM_JOB_END_TIME='9000', LD_LIBRARY_PATH='unchanged'))
    assert env['CUDA_VISIBLE_DEVICES'] == '0,1' and env['SLURM_JOB_END_TIME'] == '9000'
    assert env['LD_LIBRARY_PATH'] == 'unchanged' and env['PYTHONHASHSEED'] == '101'
    assert not any(k in env for k in ('RANK', 'CUDA_LAUNCH_BLOCKING', 'NCCL_DEBUG', 'PYTORCH_CUDA_ALLOC_CONF'))
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    if mode == 'strict':
        monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', env['CUBLAS_WORKSPACE_CONFIG'])
    assert apply_settings(mode) == P.MODES[mode]
    assert check_settings(mode) == P.MODES[mode]
    torch.backends.cudnn.benchmark = True
    with pytest.raises(ValueError, match='Effective'):check_settings(mode)


def test_late_cuda_and_inherited_cublas_cannot_contaminate_a_mode(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    with pytest.raises(RuntimeError, match='before CUDA'):apply_settings('baseline')
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    with pytest.raises(ValueError, match='cuBLAS'):apply_settings('baseline')


@pytest.mark.parametrize('mode', P.MODES)
def test_complete_nontraced_cpu_continuations_use_original_full_model_and_bounds(mode, tmp_path, monkeypatch):
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    if mode == 'strict':monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    apply_settings(mode)
    root = tmp_path/'diagnostic';root.mkdir();output = root/(mode+'_0');output.mkdir()
    old, calls = make(output)
    e = Experiment(old.ctx, old.spec, output, old.device, old.rank, old.world,
                   loader_factory=old.loader_factory, stop=old.stop, diagnostic_root=root)
    # No observation hook or per-step snapshot may be silently reintroduced.
    import part_ev_covariance_continuation.engine as base
    original = base.observe
    def observe(model, enabled):
        assert enabled is False
        return original(model, enabled)
    monkeypatch.setattr(base, 'observe', observe)
    with pytest.raises(ValueError, match='Tracing'):e.advance(1, traced=True)
    phase = e.phase(False)
    assert e.attempts == 21 and e.live is None and len(calls) == 5
    assert len(e.input_sequence) == 21
    assert [r['attempt'] for r in e.input_sequence] == [1,2,3,4,5,6,4,5,6,4,5,6,4,5,6,1,2,3,4,5,6]
    assert set(e.fingerprints) == {'actual', 'reference'} and e.fingerprints['actual'] == e.fingerprints['reference']
    for ref in phase['trials']:
        row = P.evidence(root, ref)
        assert row['comparison']['existing_local_continuation_rules_passed']
        assert row['comparison']['full_state']['exact'] and row['comparison']['traced'] == []
        if row.get('restoration'):assert row['restoration']['exact_restore']
    with pytest.raises(ValueError, match='attempt cap'):e.advance(1)


def test_corrupt_restore_still_stops_before_resumed_work(tmp_path, monkeypatch):
    root = tmp_path/'diag';root.mkdir();out = root/'baseline_0';out.mkdir()
    old, _ = make(out)
    e = Experiment(old.ctx, old.spec, out, old.device, old.rank, old.world,
                   loader_factory=old.loader_factory, stop=old.stop, diagnostic_root=root)
    restore = e.S.restore
    def corrupt(*args, **kw):
        result = restore(*args, **kw)
        with torch.no_grad():next(args[1].parameters()).view(-1)[0] += 1e-6
        return result
    monkeypatch.setattr(e.S, 'restore', corrupt)
    with pytest.raises(ValueError, match='Exact tensor'):e.phase(False)
    assert e.attempts == 6 and e.live is None
    assert not (root/'report.json').exists()


@pytest.mark.parametrize('error, expected', [
    (RuntimeError('index_add_cuda_ does not have a deterministic implementation'), True),
    (RuntimeError('Deterministic behavior was enabled, set CUBLAS_WORKSPACE_CONFIG'), True),
    (RuntimeError('out of memory'), False), (RuntimeError('Exact tensor changed'), False),
    (ValueError('does not have a deterministic implementation'), False)])
def test_only_specific_runtime_errors_are_unsupported_not_numerical_failures(error, expected):
    assert unsupported(error) is expected
