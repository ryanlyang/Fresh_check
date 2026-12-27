"""FP32-core experiment only: actual CPU math and mocked external authority."""
from contextlib import contextmanager
from copy import deepcopy
import ast
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch
from part_ev_reciprocal_fp32_core import policy as K, protocol as P, compute as C, intervention as M, cli
from part_ev_reciprocal_fp32_core.precision import audit_precision, validate
from part_ev_reciprocal_fp32_core import readiness
from part_ev_reciprocal_refinement_v2 import core_probe as core

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_fresh_wrapper_preserves_exact_initial_parameters_rng_and_original_factory():
    rng = torch.get_rng_state().clone()
    original = M.original.build_model(trim=False)
    other = M.build_model(trim=False)
    assert torch.equal(rng, torch.get_rng_state())
    assert len(list(other.parameters())) == 147 and sum(p.numel() for p in other.parameters()) == 1238324
    assert C.V.inventory(original) == C.V.inventory(other)
    assert all(torch.equal(v, other.state_dict()[n]) for n, v in original.state_dict().items())
    assert all(type(m) is M.RefinementMacro for m in original.mod.macros)
    assert all(type(m) is M.FP32CoreMacro for m in other.mod.macros)
    assert all(type(m) is M.RefinementMacro for m in M.original.build_model(trim=False).mod.macros)
    with pytest.raises(ValueError, match='Only fresh'):
        M.build_model('control')


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_wrapper_does_not_change_original_no_autocast_math_or_graph_connections(dtype):
    baseline = M.original.build_model(trim=False, checkpointed=False).to(dtype).eval()
    candidate = M.build_model(trim=False, checkpointed=False).to(dtype).eval()
    raw = C.fixtures.batch(2, 7, seed=618)
    xs = C.V.values(raw, torch.device('cpu'), dtype)
    results = []
    for model in (baseline, candidate):
        y = model(*xs)
        g = torch.autograd.grad(y.square().sum(), tuple(model.parameters()))
        results.append((y, g))
    assert torch.equal(results[0][0], results[1][0])
    assert all(torch.equal(a, b) for a, b in zip(results[0][1], results[1][1]))


def test_all_80_cases_both_fixed_scales_and_independent_cpu_fp64_references():
    before = deepcopy(core.QUALIFICATION)
    rows = C.collect_bank(torch.device('cpu'), lambda name, packet: {'file': name})
    summary = C.bank_inventory(rows)
    assert summary == dict(passed=True, case_count=80, packets=160, failed=[])
    assert core.QUALIFICATION == before and core.LOSS_SCALE == 2.**-20
    assert K.POWERS == (0, -20) and not K.SCOPE['authorizes_training']


@pytest.mark.parametrize('change', ['missing', 'reorder', 'duplicate', 'wrong_power'])
def test_bank_inventory_cannot_omit_or_replace_cases(change):
    rows = [dict(case=list(case), power=power, checks={'passed': True}) for case in K.CASES for power in K.POWERS]
    if change == 'missing': rows.pop()
    elif change == 'reorder': rows.reverse()
    elif change == 'duplicate': rows[-1] = rows[0]
    else: rows[-1]['power'] = -19
    with pytest.raises(ValueError, match='Every ordered'):
        C.bank_inventory(rows)


@pytest.mark.parametrize('change', ['dtype', 'missing_phase', 'unknown_operator', 'zero_count'])
def test_core_precision_requires_real_fp32_forward_and_outer_operations(change):
    row = {'forward:aten.mm.default:torch.float32': 4, 'outer_backward:aten.mm.default:torch.float32': 2}
    if change == 'dtype': row['forward:aten.mm.default:torch.float16'] = 1
    elif change == 'missing_phase': row.pop('outer_backward:aten.mm.default:torch.float32')
    elif change == 'unknown_operator': row['forward:pretend:torch.float32'] = 1
    else: row['outer_backward:aten.mm.default:torch.float32'] = 0
    with pytest.raises(ValueError):
        C.validate_core_precision(row)


def test_agreeing_forged_roles_fail_independent_core_reconstruction_and_missing_gradients_fail_closed():
    case = (7, 4291, 0.)
    a, audit = C.evaluate(case, torch.device('cpu'), scalar=False, audit=True)
    expected = C.unscaled(C.evaluate(case, torch.device('cpu'), scalar=True)[0], 0)
    wide = C.unscaled(C.evaluate(case, torch.device('cpu'), scalar=True, dtype=torch.float64)[0], 0)
    a['scaled_gradients'][5].add_(10.)
    packet = dict(case=list(case), power=0, roles={n: deepcopy(a) for n in ('analytic_fp32', 'scalar_fp32')},
                  precision={n: dict(audit) for n in ('analytic_fp32', 'scalar_fp32')})
    checks = C.bank_checks(packet, expected, wide)
    assert C.all_passed(checks['same_device'])
    assert not checks['cpu_fp64']['analytic_fp32']['t_raw']['passed']
    packet['roles']['analytic_fp32']['scaled_gradients'].pop()
    with pytest.raises(ValueError, match='seven-leaf'):
        C.bank_checks(packet, expected, wide)


def test_shared_runtime_body_changes_only_its_private_audit_dependency():
    from part_ev_reciprocal_refinement_v2.probe_runtime import step
    from part_ev_reciprocal_refinement_v2.precision import audit_precision as old_audit
    before = step.__globals__['audit_precision']
    new = M.runtime_step()
    assert new.__code__ is step.__code__ and new.__globals__ is not step.__globals__
    assert new.__kwdefaults__ == step.__kwdefaults__
    assert step.__globals__['audit_precision'] is before is old_audit
    assert new.__globals__['audit_precision'] is audit_precision


def test_checkpointed_precision_audit_and_exact_state_parity():
    row = C.checkpoint_case(torch.device('cpu'))
    assert C.all_passed(C.checkpoint_checks(row, expected_dtype='torch.float32'))
    raw = deepcopy(row)
    key = next(k for k in raw['precision'][0]['functional'] if k.startswith('backward:refinement.projection:') and '.mm.' in k)
    count = raw['precision'][0]['functional'].pop(key)
    raw['precision'][0]['functional'][key.rsplit(':', 1)[0] + ':torch.float16'] = count
    with pytest.raises(ValueError, match='six FP32'):
        C.checkpoint_checks(raw, expected_dtype='torch.float32')
    with pytest.raises(ValueError, match='precision'):
        C.checkpoint_checks(row, expected_dtype='torch.float16')


@pytest.mark.parametrize('n,seed', K.GRADIENT_CASES)
def test_full_model_gradients_keep_original_limits_and_all_147_names(n, seed):
    raw = C.gradient_case(n, seed, torch.device('cpu'), binding={'cpu_test': True})
    assert C.all_passed(C.gradient_checks(raw))
    C.geometry_check(C.V.values(raw['inputs'], torch.device('cpu'))[2], raw['geometry'], raw['geometry_witness'], {'cpu_test': True}, 'cpu')
    with pytest.raises(ValueError, match='binding'):
        C.geometry_check(C.V.values(raw['inputs'], torch.device('cpu'))[2], raw['geometry'], raw['geometry_witness'], {'foreign': True}, 'cpu')
    raw['roles']['fp32']['gradients'].pop(next(iter(raw['roles']['fp32']['gradients'])))
    with pytest.raises(ValueError, match='names/shapes'):
        C.gradient_checks(raw)


def test_disposable_ce_learning_uses_original_ranger_recipe_and_147_active_tensors():
    raw = C.learning(torch.device('cpu'), binding={'cpu_test': True})
    result = C.learning_checks(raw, expected_dtype='torch.float32')
    assert result['passed'] and result['successful_updates'] == 16 and result['active_tensors'] == 147
    assert result['final_loss'] <= result['initial_loss'] * .99
    assert raw['history'][5]['lookahead'] == 0 and raw['history'][11]['lookahead'] == 0
    raw['history'][1]['learning_rate'] *= .5
    with pytest.raises(ValueError, match='attempt clock'):
        C.learning_checks(raw, expected_dtype='torch.float32')


def readiness_rows():
    from scripts import investigate_part_ev_reciprocal_core_derivatives as I
    cases = []
    for case in I.CASES:
        _, row = I.case_references(core, case)
        cases.append(row)
    rebuilt = dict(schema=I.SCHEMA, cases=cases, analysis_complete=True,
        authorizes_training=False, changes_admission=False, adopts_alternative=False,
        full_80_case_admission=False, reference_is_mixed_precision_program=False)
    for key in ('allocation', 'diagnostic', 'diagnostic_source_sha256', 'request_sha256', 'diagnostic_report_sha256',
                'investigation_source_sha256', 'archive_helper_source_sha256', 'fixed_settings'):
        rebuilt[key] = {'test': key}
    return deepcopy(rebuilt), rebuilt


@pytest.fixture(scope='module')
def ready_rows():
    torch.set_num_threads(2)
    return readiness_rows()


def test_readiness_rebuilds_every_gradient_and_uses_fixed_directional_steps(ready_rows):
    stored, rebuilt = deepcopy(ready_rows)
    result = readiness.assess(stored, rebuilt, K)
    assert result['passed'] and len(result['cases']) == 2
    assert all(v['directional_fp64']['state']['power'] == -34 for v in result['cases'])
    assert all(v['directional_fp64']['t_raw']['power'] == -12 for v in result['cases'])
    # Producer-side green metrics are not authority: use the regenerated math.
    rebuilt['cases'][0]['scalar_fp32_vs_scalar_fp64']['P']['l2_error'] = 1e40
    result = readiness.assess(stored, rebuilt, K)
    assert not result['passed'] and not result['cases'][0]['fp32_fp64']['P']['passed']


@pytest.mark.parametrize('change', ['authority', 'identity', 'operands', 'reference', 'missing_gradient'])
def test_readiness_rejects_changed_authority_or_incomplete_reference(ready_rows, change):
    stored, rebuilt = deepcopy(ready_rows)
    if change == 'authority': stored['adopts_alternative'] = True
    elif change == 'identity': stored['diagnostic_report_sha256'] = 'foreign'
    elif change == 'operands': stored['cases'][0]['operands']['P'] = {'foreign': True}
    elif change == 'reference': stored['cases'][0]['references']['scalar_fp64']['tensors']['t_raw']['scalar'] += 1.
    else: rebuilt['cases'][0]['scalar_fp32_vs_scalar_fp64'].pop('P')
    with pytest.raises(ValueError):
        readiness.assess(stored, rebuilt, K)


def test_bad_fixed_finite_difference_blocks_readiness_instead_of_selecting_a_better_step(ready_rows):
    stored, rebuilt = deepcopy(ready_rows)
    row = next(v for v in rebuilt['cases'][0]['finite_differences'] if v['leaf'] == 't_raw')
    next(v for v in row['sweep'] if v['power'] == -12)['absolute_error'] = 1e20
    assert not readiness.assess(stored, rebuilt, K)['passed']


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    old = tmp_path / 'old'
    source = old / 'source'
    source.mkdir(parents=True)
    for name in ('__init__.py', 'policy.py', 'protocol.py'):
        p = source / 'part_ev_reciprocal_core_precision' / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes((ROOT / 'part_ev_reciprocal_core_precision' / name).read_bytes())
    base = tmp_path / 'original_campaign'
    base.mkdir()
    launch = P.sealed(dict(output=str(base), python=sys.executable, account='account', qos='qos'))
    campaign = P.sealed(dict(launch_sha256=launch['content_hash'], authorizes_training=False, environment={'test': True}))
    (old / 'base').mkdir()
    P.write(old / 'base/launch.json', launch)
    P.write(old / 'base/campaign.json', campaign)
    manifest = P.inventory(source)
    P.write(old / 'source_manifest.json', manifest)
    req = P.sealed(dict(schema='reciprocal_v2_a100_core_precision_investigation_v1', output=str(old),
        original=str(base), python=sys.executable, source_sha256=K.digest(manifest),
        base_metadata={'launch.json': P.sha(old / 'base/launch.json'), 'campaign.json': P.sha(old / 'base/campaign.json')}))
    P.write(old / 'request.json', req)
    ready = P.sealed(dict(schema=K.SCHEMA, passed=True, original_diagnostic=str(old),
        original_request_sha256=req['content_hash'], original_diagnostic_source_sha256=req['source_sha256'],
        authorizes_training=False, changes_admission=False, adopts_alternative=False, cases=[]))
    extra = {name: (ROOT / name).read_bytes() for name in P.FILES}
    monkeypatch.setattr(P, 'overlay', lambda repo: ('test-commit', extra))
    monkeypatch.setattr(P, 'prerequisite', lambda *args: deepcopy(ready))
    out = tmp_path / 'new'
    P.prepare(old, tmp_path / 'derivative.json', out, ROOT)
    return SimpleNamespace(old=old, out=out, ready=ready, req=P.load(out)[0])


def test_additive_snapshot_copies_no_old_tensor_banks_and_cold_status_works(frozen):
    f = frozen
    old_manifest = P.inventory(f.old / 'source')
    assert set(P.inventory(f.out / 'source')) == set(old_manifest) | P.FILES
    assert not (f.out / 'inputs').exists() and not (f.out / 'results').exists()
    r = subprocess.run([sys.executable, '-B', str(f.out / 'source/scripts/manage_part_ev_reciprocal_fp32_core.py'),
        '--mode', 'status', '--output', str(f.out)], cwd=f.out, text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)['submission'] is None
    assert P.inventory(f.old / 'source') == old_manifest
    with pytest.raises(FileExistsError):
        P.prepare(f.old, f.out.parent / 'derivative.json', f.out, ROOT)


@pytest.mark.parametrize('change', ['source', 'source_extra', 'prerequisite', 'base_metadata', 'configuration', 'old_binding'])
def test_snapshot_tampering_cannot_change_the_source_or_prerequisite(frozen, change):
    f = frozen
    if change == 'source': (f.out / 'source/part_ev_reciprocal_fp32_core/compute.py').write_text('changed')
    elif change == 'source_extra': (f.out / 'source/extra.py').write_text('extra')
    elif change == 'prerequisite': (f.out / 'prerequisite.json').write_text('{}')
    elif change == 'base_metadata': (f.out / 'base_campaign.json').write_text('{}')
    elif change == 'configuration':
        req = P.checked(f.out / 'request.json'); req.pop('content_hash'); req['configuration']['powers'] = [0]
        (f.out / 'request.json').write_text(json.dumps(P.sealed(req)))
    else:
        value = P.checked(f.out / 'base_campaign.json'); value.pop('content_hash'); value['environment'] = {'foreign': True}
        (f.out / 'base_campaign.json').write_text(json.dumps(P.sealed(value)))
        req = P.checked(f.out / 'request.json'); req.pop('content_hash'); req['metadata']['base_campaign.json'] = P.sha(f.out / 'base_campaign.json')
        (f.out / 'request.json').write_text(json.dumps(P.sealed(req)))
    with pytest.raises(ValueError):
        P.load(f.out)


@contextmanager
def lock(*args, **kwargs):
    yield


def scheduler(frozen, monkeypatch, answer='123456'):
    f = frozen
    _, launch, campaign, _ = P.load(f.out)
    calls = []
    def command(argv, **kwargs):
        calls.append(argv)
        return answer
    service = SimpleNamespace(command=command, preflight=lambda *args: None, environment=lambda *args: {})
    protocol = SimpleNamespace(file_lock=lock, runtime_environment=lambda: campaign['environment'],
                               write=lambda path, row: Path(path).write_text(json.dumps(row)))
    monkeypatch.setattr(cli, 'context', lambda path: SimpleNamespace(protocol=protocol, port=lambda name: service))
    return f.out, launch, service, calls


def test_submission_is_one_owned_90_minute_diagnostic_and_idempotent(frozen, monkeypatch):
    out, _, _, calls = scheduler(frozen, monkeypatch)
    assert cli.submit(out)['job'] == cli.submit(out)['job'] == '123456'
    assert len(calls) == 1
    assert all(x in calls[0] for x in ('--gres=gpu:a100:1', '--time=90', '--cpus-per-task=4', '--mem=16G'))
    assert not any('dependency' in x or 'dispatch' in x or 'train' in x for x in calls[0])


def test_failed_readiness_blocks_submission_before_slurm(frozen, monkeypatch):
    out, _, _, calls = scheduler(frozen, monkeypatch)
    original = P.load
    def load(path):
        req, launch, campaign, ready = original(path)
        return req, launch, campaign, dict(ready, passed=False)
    monkeypatch.setattr(P, 'load', load)
    with pytest.raises(ValueError, match='prerequisite failed'):
        cli.submit(out)
    assert not calls and not (out / 'submission.json').exists()


def test_unknown_acknowledgement_stays_durable_and_blocks_duplicate_submission(frozen, monkeypatch):
    out, _, _, calls = scheduler(frozen, monkeypatch, 'ambiguous')
    with pytest.raises(ValueError, match='Unknown scheduler'):
        cli.submit(out)
    assert P.checked(out / 'submission.json')['status'] == 'unknown'
    with pytest.raises(ValueError, match='never resubmit'):
        cli.submit(out)
    assert len(calls) == 1


@pytest.mark.parametrize('change', ['none', 'owner', 'gpu', 'time', 'state', 'exit', 'memory'])
def test_actual_allocation_verifier_is_reused_with_exact_new_request(frozen, monkeypatch, change):
    out, launch, S, _ = scheduler(frozen, monkeypatch)
    cli.submit(out)
    argv = cli.request(out, launch)
    fields = ['123456', 'owner', 'account', 'tier3', 'qos', K.JOB_NAME, 'COMPLETED', '0:0',
              'cpu=4,mem=16G,node=1,gres/gpu=1,gres/gpu:a100=1', '', shlex.join(argv),
              str(out / 'logs/%x_%j.out'), str(out / 'logs/%x_%j.err')]
    if change == 'owner': fields[1] = 'foreign'
    elif change == 'gpu': fields[8] = 'cpu=4,mem=16G,node=1,gres/gpu:a100=2'
    elif change == 'time': fields[10] = shlex.join([x.replace('--time=90', '--time=91') for x in argv])
    elif change == 'state': fields[6] = 'FAILED'
    elif change == 'exit': fields[7] = '1:0'
    elif change == 'memory': fields[8] = 'cpu=4,mem=8G,node=1,gres/gpu:a100=1'
    S.command = lambda *args, **kwargs: '|'.join(fields)
    S.scheduler_user = lambda: 'owner'
    S.verify_log_paths = lambda *args: None
    if change == 'none': assert cli.authenticate(out)['job'] == '123456'
    else:
        with pytest.raises(ValueError): cli.authenticate(out)


@pytest.mark.parametrize('change', ['none', 'job', 'state', 'source', 'prerequisite', 'authority', 'gpu'])
def test_review_binds_the_running_worker_to_the_same_completed_allocation(change):
    req = dict(content_hash='request', source_sha256='source')
    ready = dict(content_hash='prerequisite')
    completed = dict(job='123456', state='COMPLETED', exit_code='0:0', user='owner', request_sha256='submit-line')
    report = dict(schema=K.SCHEMA, complete=True, scope=deepcopy(K.SCOPE),
        request_sha256='request', source_sha256='source', prerequisite_sha256='prerequisite',
        allocation=dict(completed, state='RUNNING'), device='actual_single_A100_40GB',
        hardware=dict(name='NVIDIA A100-PCIE-40GB', capability=[8, 0], total_memory=40 * 2**30, driver='fixture'),
        authorizes_training=False, changes_admission=False, adopts_alternative=False)
    if change == 'job': report['allocation']['job'] = 'foreign'
    elif change == 'state': report['allocation']['state'] = 'FAILED'
    elif change == 'source': report['source_sha256'] = 'foreign'
    elif change == 'prerequisite': report['prerequisite_sha256'] = 'foreign'
    elif change == 'authority': report['authorizes_training'] = True
    elif change == 'gpu': report['hardware']['total_memory'] = 80 * 2**30
    if change == 'none':
        cli.validate_report_identity(report, req, ready, completed)
    else:
        with pytest.raises(ValueError):
            cli.validate_report_identity(report, req, ready, completed)


def test_bounded_exclusive_packets_reserve_and_path_rules(tmp_path, monkeypatch):
    ref = P.save(tmp_path, 'tiny.pt', {'value': torch.ones(2)})
    assert torch.equal(P.tensor_load(tmp_path / 'results', ref)['value'], torch.ones(2))
    with pytest.raises(FileExistsError): P.save(tmp_path, 'tiny.pt', {})
    with pytest.raises(ValueError): P.save(tmp_path, '../escape.pt', {})
    monkeypatch.setattr(K, 'PACKET_LIMIT', 1)
    with pytest.raises(ValueError, match='budget'): P.save(tmp_path, 'large.pt', {})
    monkeypatch.setattr(P.shutil, 'disk_usage', lambda p: SimpleNamespace(free=0))
    with pytest.raises(OSError, match='nothing deleted'): P.reserve(tmp_path, 1)
    assert (tmp_path / 'results/tiny.pt').exists()


def test_a_prior_mode_oom_does_not_contaminate_the_next_modes_memory_counters():
    before = {'num_ooms': 1, 'num_alloc_retries': 7}
    assert C.allocator_delta(before, dict(before)) == dict(ooms=0, allocation_retries=0)
    after = dict(num_ooms=2, num_alloc_retries=9)
    assert C.allocator_delta(before, after) == dict(ooms=1, allocation_retries=2)


@pytest.mark.parametrize('before,after', [({'num_ooms': 2}, {'num_ooms': 1}),
                                        ({'num_alloc_retries': -1}, {}),
                                        ({'num_ooms': True}, {'num_ooms': 1})])
def test_invalid_allocator_counters_fail_closed(before, after):
    with pytest.raises(ValueError, match='Monotone'):
        C.allocator_delta(before, after)


def test_timing_review_uses_each_modes_allocator_delta_and_rejects_hidden_oom(monkeypatch):
    # Precision/scheduler authority is mocked here; this isolates numerical
    # accounting of successive modes after an earlier failed allocation.
    from part_ev_reciprocal_fp32_core import precision
    from part_ev_reciprocal_refinement_v2 import precision as original_precision
    monkeypatch.setattr(precision, 'validate', lambda *a, **k: None)
    monkeypatch.setattr(original_precision, 'validate', lambda *a, **k: None)
    records = []
    for mode in K.TIMING['modes']:
        for n in K.TIMING['lengths']:
            history = [dict(attempt=i + 1, skipped=0, lookahead=(i + 1) % 6) for i in range(40)]
            records.append(dict(mode=mode, n=n, batch=256, warmup=20, measured=20,
                seconds=10., seconds_per_attempt=.5, history=history, first_precision={},
                allocated=10 * 2**30, reserved=11 * 2**30, allocation_retries=0, ooms=0,
                allocator_counters_before=dict(num_ooms=1, num_alloc_retries=7),
                allocator_counters_after=dict(num_ooms=1, num_alloc_retries=7)))
    assert cli.timing_checks(records, 40 * 2**30)['passed']
    records[-1]['allocator_counters_after']['num_ooms'] += 1
    with pytest.raises(ValueError, match='Per-mode'):
        cli.timing_checks(records, 40 * 2**30)


def test_result_metadata_cannot_overwrite_or_exceed_raw_budget(tmp_path, monkeypatch):
    (tmp_path / 'results').mkdir()
    P.result_metadata(tmp_path, 'report.json', {'complete': True, 'authorizes_training': False})
    assert P.checked(tmp_path / 'results/report.json')['authorizes_training'] is False
    with pytest.raises(FileExistsError):
        P.result_metadata(tmp_path, 'report.json', {})
    monkeypatch.setattr(K, 'RAW_LIMIT', 1)
    with pytest.raises(ValueError, match='budget'):
        P.result_metadata(tmp_path, 'new.json', {})
    assert not (tmp_path / 'results/new.json').exists()


def test_committed_overlay_is_complete_and_dirty_dependencies_are_rejected(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    for name in P.FILES:
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((ROOT / name).read_bytes())
    subprocess.run(['git', '-C', str(repo), 'add', '--all'], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                    'commit', '-qm', 'fixture'], check=True, capture_output=True)
    _, files = P.overlay(repo)
    assert set(files) == P.FILES
    (repo / 'part_ev_reciprocal_fp32_core/policy.py').write_text('# changed')
    with pytest.raises(ValueError, match='Commit/synchronize'):
        P.overlay(repo)


def test_cold_prerequisite_executes_the_original_frozen_reviewer_before_any_readiness_claim(tmp_path):
    from scripts import investigate_part_ev_reciprocal_core_derivatives as I
    d = tmp_path / 'old'
    source = d / 'source/part_ev_reciprocal_core_precision'
    source.mkdir(parents=True)
    for name in ('__init__.py', 'compute.py'):
        (source / name).write_text('')
    (source / 'protocol.py').write_text('from pathlib import Path\nimport hashlib\ndef sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()\n')
    (source / 'cli.py').write_text("def review(path):raise RuntimeError('ORIGINAL_REVIEW_CANNOT_BE_SKIPPED')\n")
    manifest = P.inventory(d / 'source')
    P.write(d / 'source_manifest.json', manifest)
    P.write(d / 'request.json', P.sealed(dict(schema=I.A.DIAGNOSTIC_SCHEMA, output=str(d),
        python=sys.executable, original=str(tmp_path / 'campaign'), source_sha256=K.digest(manifest))))
    (d / 'results').mkdir()
    (d / 'results/report.json').write_text('{}')
    derivative = tmp_path / 'derivative.json'
    P.write(derivative, P.sealed(dict(investigation_source_sha256=P.sha(ROOT / 'scripts/investigate_part_ev_reciprocal_core_derivatives.py'),
        archive_helper_source_sha256=P.sha(ROOT / 'scripts/analyze_part_ev_reciprocal_core_traces.py'))))
    before = {p: P.sha(p) for p in d.rglob('*') if p.is_file()}
    r = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/review_part_ev_reciprocal_fp32_readiness.py'),
        '--diagnostic', str(d), '--derivative-report', str(derivative)], cwd=tmp_path,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), text=True, capture_output=True)
    assert r.returncode != 0 and 'ORIGINAL_REVIEW_CANNOT_BE_SKIPPED' in r.stderr
    assert before == {p: P.sha(p) for p in d.rglob('*') if p.is_file()}


def test_source_files_have_python310_grammar_and_manager_has_no_production_mode():
    for name in P.FILES:
        if name.endswith('.py'):
            ast.parse((ROOT / name).read_text(), feature_version=(3, 10))
    r = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/manage_part_ev_reciprocal_fp32_core.py'), '--help'], text=True, capture_output=True)
    assert r.returncode == 0 and '--base-diagnostic' in r.stdout
    assert '{plan,prepare,submit,run,review,status,reconcile}' in r.stdout
