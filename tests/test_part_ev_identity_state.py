"""The BN exception must never become a general state/restoration tolerance."""
import copy
import importlib
import json

import pytest
import torch
from torch import nn

from part_ev_state_compare.identity import (
    identity_policy, state_inventory, exact_state, post_forward_state,
    validate_post_forward_state,
)
from part_ev_depth_routing.config import PARITY, IDENTITY_POLICY


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(2)
        self.weight = nn.Parameter(torch.ones(2))
        # A matching suffix is NOT sufficient to qualify for the exception.
        self.impostor = nn.Module()
        self.impostor.register_buffer('running_mean', torch.zeros(2))
        self.register_buffer('other_float', torch.ones(2))


def pair():
    model = Fixture()
    expected = copy.deepcopy(model.state_dict())
    return model, expected, copy.deepcopy(expected), state_inventory(model)


@pytest.mark.parametrize('key', ['bn.running_mean', 'bn.running_var'])
def test_only_post_forward_registered_fp32_bn_stats_allow_small_finite_drift(key):
    model, expected, actual, inventory = pair()
    if key.endswith('running_mean'):
        actual[key][0] += 1.862645149230957e-9  # observed native/native diagnostic drift
    else:
        actual[key][0] = torch.nextafter(actual[key][0], torch.tensor(2.))
    before = copy.deepcopy(actual)
    row = post_forward_state(actual, expected, inventory, IDENTITY_POLICY)
    validate_post_forward_state(json.loads(json.dumps(row)), inventory, IDENTITY_POLICY)
    assert row['batchnorm_errors'][key]['max_abs_error'] > 0
    assert row['batchnorm_errors'][key]['max_tolerance_ratio'] <= 1
    assert 'bn.num_batches_tracked' in row['exact_keys']
    assert 'impostor.running_mean' in row['exact_keys']
    for name in actual:
        assert torch.equal(actual[name], before[name])  # verification cannot "fix" state
    with pytest.raises(ValueError, match='Exact identity state'):
        exact_state(actual, expected, inventory)  # init/copy/reload stay exact, including stats


@pytest.mark.parametrize('key', ['weight', 'bn.weight', 'bn.bias', 'other_float',
                                'impostor.running_mean', 'bn.num_batches_tracked'])
def test_all_parameters_other_float_buffers_and_integer_counters_remain_exact(key):
    _, expected, actual, inventory = pair()
    actual[key].reshape(-1)[0] += 1 if not actual[key].is_floating_point() else 1e-7
    with pytest.raises(ValueError, match='Exact post-forward identity state'):
        post_forward_state(actual, expected, inventory, IDENTITY_POLICY)


@pytest.mark.parametrize('key', ['bn.running_mean', 'bn.running_var'])
def test_large_stat_drift_fails_and_amp_never_uses_looser_activation_bounds(key):
    _, expected, actual, inventory = pair()
    actual[key][0] += 1e-4  # accepted by AMP activation tolerance, not FP32 stats tolerance
    with pytest.raises(ValueError, match='bound exceeded'):
        post_forward_state(actual, expected, inventory, IDENTITY_POLICY)
    assert IDENTITY_POLICY['rtol'] == PARITY['forward_rtol'] == 1e-5
    assert IDENTITY_POLICY['atol'] == PARITY['forward_atol'] == 1e-6


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
@pytest.mark.parametrize('key', ['bn.running_mean', 'bn.running_var', 'weight', 'other_float'])
def test_even_identical_nonfinite_state_is_rejected(key, value):
    _, expected, actual, inventory = pair()
    actual[key][0] = expected[key][0] = value
    for check in (lambda: exact_state(actual, expected, inventory),
                  lambda: post_forward_state(actual, expected, inventory, IDENTITY_POLICY)):
        with pytest.raises(ValueError, match='Nonfinite'):
            check()


@pytest.mark.parametrize('mutate', [
    lambda a: a.update({'bn.running_mean': a['bn.running_mean'].half()}),
    lambda a: a.update({'bn.running_mean': a['bn.running_mean'][:1]}),
    lambda a: a.pop('bn.running_mean'),
    lambda a: a.update(unexpected=torch.ones(1)),
])
def test_shape_dtype_and_key_mismatches_are_never_tolerated(mutate):
    _, expected, actual, inventory = pair()
    mutate(actual)
    with pytest.raises(ValueError):
        post_forward_state(actual, expected, inventory, IDENTITY_POLICY)


def test_inventory_is_module_typed_and_cpu_syncbn_canonical():
    model = Fixture()
    inventory = state_inventory(model)
    assert set(inventory['batchnorm_running_stats']) == {'bn.running_mean', 'bn.running_var'}
    assert state_inventory(nn.SyncBatchNorm.convert_sync_batchnorm(model)) == inventory
    with pytest.raises(ValueError, match='unsupported BatchNorm buffer'):
        state_inventory(Fixture().half())
    assert state_inventory(nn.BatchNorm1d(2, track_running_stats=False))['batchnorm_running_stats'] == {}


@pytest.mark.parametrize('mutate', [
    lambda r: r['batchnorm_errors'].pop('bn.running_mean'),
    lambda r: r['batchnorm_errors'].update({'impostor.running_mean': {}}),
    lambda r: r['exact_keys'].remove('weight'),
    lambda r: r['exact_keys'].remove('bn.num_batches_tracked'),
    lambda r: r['inventory']['tensors']['weight'].update(dtype='torch.float16'),
    lambda r: r['inventory']['batchnorm_running_stats'].update({'weight': dict(module='', buffer='running_mean')}),
    lambda r: r['policy'].update(atol=2e-3),
    lambda r: r['batchnorm_errors']['bn.running_mean'].update(max_tolerance_ratio=1.001),
    lambda r: r['batchnorm_errors']['bn.running_mean'].update(max_tolerance_ratio=float('nan')),
    lambda r: r['batchnorm_errors']['bn.running_mean'].update(max_abs_error=float('inf')),
    lambda r: r['batchnorm_errors']['bn.running_mean'].update(max_abs_error=1e-9, exact=True),
])
def test_independent_admission_rejects_incomplete_or_forged_typed_evidence(mutate):
    _, expected, actual, inventory = pair()
    row = copy.deepcopy(post_forward_state(actual, expected, inventory, IDENTITY_POLICY))
    mutate(row)
    with pytest.raises(ValueError):
        validate_post_forward_state(row, inventory, IDENTITY_POLICY)


@pytest.mark.parametrize('package', ['part_ev_depth_routing', 'part_ev_modes'])
def test_both_configs_version_admission_without_changing_restart_or_science(package):
    config = importlib.import_module(package + '.config')
    assert config.IDENTITY_POLICY == identity_policy(config.PARITY) == IDENTITY_POLICY
    from part_ev_fullscale.protocol import digest
    old = digest(dict(science=config.SCIENCE, counts=config.COUNTS, recipe=config.recipe(), parity=config.PARITY))
    assert config.science_hash() != old
    assert 'part_ev_state_compare/identity.py' not in config.SCOPED_NATIVE


@pytest.fixture
def two_cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize('package', ['part_ev_depth_routing', 'part_ev_modes'])
@pytest.mark.parametrize('change', ['tiny_stat', 'large_stat', 'counter', 'parameter', 'rng'])
def test_real_initial_identity_uses_scoped_post_forward_policy(package, change, monkeypatch, two_cpu_threads):
    verification = importlib.import_module(package + '.verification')
    fresh = verification.R.fresh
    capture = verification.capture_rank_state
    candidate = None

    def remember(arm, *args, **kwargs):
        nonlocal candidate
        result = fresh(arm, *args, **kwargs)
        if arm != 'control':
            candidate = result[0]
        return result

    def inject(base):
        # Exactly the post-backward/pre-snapshot point. Do not perturb the
        # forward, gradients, initial state or immediate copied-state check.
        if base is candidate and any(p.grad is not None for p in base.parameters()):
            with torch.no_grad():
                bn = next(m for m in base.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
                if change == 'tiny_stat':
                    bn.running_mean[0] += 1.862645149230957e-9
                elif change == 'large_stat':
                    bn.running_mean[0] += 1e-4
                elif change == 'counter':
                    bn.num_batches_tracked += 1
                elif change == 'parameter':
                    next(base.parameters()).view(-1)[0] += 1e-7
                else:
                    torch.rand(1)
        return capture(base)

    monkeypatch.setattr(verification.R, 'fresh', remember)
    monkeypatch.setattr(verification, 'capture_rank_state', inject)
    if change != 'tiny_stat':
        with pytest.raises((ValueError, AssertionError)):
            verification.initial_identity(torch.device('cpu'), 0, 1)
        return
    row = verification.initial_identity(torch.device('cpu'), 0, 1)
    assert row['initial_state_exact'] and row['copied_state_exact'] and row['rng_exact']
    assert 'base_state_exact' not in row  # no misleading blanket post-state equality claim
    stats = row['post_forward_state']['batchnorm_errors']
    assert any(r['max_abs_error'] > 0 for r in stats.values())
    validate_post_forward_state(row['post_forward_state'], row['post_forward_state']['inventory'], IDENTITY_POLICY)


@pytest.mark.parametrize('package', ['part_ev_depth_routing', 'part_ev_modes'])
def test_real_initialization_bn_stat_stays_exact(package, monkeypatch, two_cpu_threads):
    verification = importlib.import_module(package + '.verification')
    fresh = verification.R.fresh

    def changed_initialization(arm, *args, **kwargs):
        result = fresh(arm, *args, **kwargs)
        if arm != 'control':
            with torch.no_grad():
                bn = next(m for m in result[0].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
                bn.running_mean[0] += 1.862645149230957e-9
        return result

    monkeypatch.setattr(verification.R, 'fresh', changed_initialization)
    with pytest.raises(ValueError, match='Exact identity state'):
        verification.initial_identity(torch.device('cpu'), 0, 1)


@pytest.mark.parametrize('package', ['part_ev_depth_routing', 'part_ev_modes'])
def test_prepare_load_pins_typed_inventory_and_new_identity_policy(package, tmp_path, monkeypatch, two_cpu_threads):
    protocol = importlib.import_module(package + '.protocol')
    config = importlib.import_module(package + '.config')
    model = importlib.import_module(package + '.model')
    source = tmp_path / 'source'
    for name in config.SCOPED_NATIVE:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('frozen fixture')
    environment = {'torch_cuda': 'fixture'}
    launch = protocol.hashed(dict(environment=environment, source_sha256='frozen',
                                  control_mode='fresh', data='fixture_no_files_opened'))
    monkeypatch.setattr(protocol, 'load_launch', lambda *a, **k: launch)
    monkeypatch.setattr(protocol, 'runtime_environment', lambda: environment)
    monkeypatch.setattr(protocol, 'check_storage', lambda *a, **k: None)
    monkeypatch.setattr(protocol, 'verify_data', lambda *a: None)
    monkeypatch.setattr('part_ev_fullscale.data.inspect_dataset',
                        lambda *a, **k: {'splits': {'train': {}, 'val': {}}})
    monkeypatch.setattr('part_ev_message_study.controls.verify_data_contents', lambda *a, **k: {'bytes': 'fixture'})
    prepared = protocol.prepare(tmp_path)
    native = model.build_model('control')
    keys = [n for n in native.state_dict() if package != 'part_ev_modes' or not model.head_key(n)]
    assert prepared['identity_inventory'] == state_inventory(native, keys)
    assert prepared['identity_policy'] == IDENTITY_POLICY
    assert protocol.load(tmp_path) == prepared
    # A checksum-valid old/altered contract must still not be admitted.
    changed = {k: v for k, v in prepared.items() if k not in ('content_hash', 'identity_policy')}
    protocol.write(tmp_path / 'campaign.json', protocol.hashed(changed))
    with pytest.raises(ValueError, match='contract changed'):
        protocol.load(tmp_path)
