"""Standard-library controller and authenticated evidence; donor stays read-only."""
import json
import os
from pathlib import Path
import re
import time
from part_ev_covariance_continuation import protocol as old

canonical, checked, digest, read, sha = old.canonical, old.checked, old.digest, old.read, old.sha
verify_inventory, write_new, donor = old.verify_inventory, old.write_new, old.donor
SCHEMA = 'covariance_sporc_determinism_diagnostic_v1'
AUTHORITY = dict(authorizes_training=False, authorizes_benchmark_retry=False,
                 changes_tolerances=False, changes_comparison_rules=False)
MODES = dict(baseline=dict(cudnn_deterministic=False, deterministic_algorithms=False, cublas_workspace=None),
             cudnn=dict(cudnn_deterministic=True, deterministic_algorithms=False, cublas_workspace=None),
             strict=dict(cudnn_deterministic=True, deterministic_algorithms=True, cublas_workspace=':4096:8'))
ORDER = ['baseline_0', 'cudnn_0', 'cudnn_1', 'baseline_1']
POLICY = dict(partition='tier3', walltime_seconds=14400, shutdown_margin_seconds=300,
              gpus=2, gpu_type='a100', cpus=8, host_memory_gib=128, threads=2,
              local_batch=256, global_batch=512, workers=1, seed=101,
              prefix_updates=3, continuation_updates=3, trials=list(old.POLICY['trials']),
              instrumentation='low_only_no_projection_hooks_or_per_update_state_copies',
              process_isolation='fresh_torchrun_process_group_per_mode_repeat',
              mandatory_order=ORDER, conditional_order=['strict_0', 'strict_1'],
              strict_trigger='any_cudnn_original_rule_failure_or_unequal_within_mode_fingerprints',
              attempts_per_worker_per_rank=21, maximum_attempts_per_rank=126,
              checkpoint_budget_bytes=128*2**20, json_file_budget_bytes=32*2**20,
              output_budget_bytes=2**30, maximum_files=160,
              root_split='train_only', data_payloads_saved=False, independent_test_opened=False,
              exact_restore_required=True, **AUTHORITY)
FILES = (*old.FILES, 'part_ev_covariance_determinism/__init__.py',
         'part_ev_covariance_determinism/protocol.py', 'part_ev_covariance_determinism/engine.py',
         'scripts/diagnose_part_ev_covariance_determinism.py', 'scripts/submit_part_ev_covariance_determinism.py',
         'sbatch/run_part_ev_covariance_determinism.sh', 'sbatch/submit_part_ev_covariance_determinism.sh')


def identity(name):
    match = re.fullmatch(r'(baseline|cudnn|strict)_([01])', name)
    if not match:
        raise ValueError('Unknown mode/repeat; no arbitrary worker paths')
    return match.group(1), int(match.group(2))


def no_authority(row):
    if any(row.get(k) is not False for k in AUTHORITY):
        raise ValueError('Diagnostic evidence must not grant authority or change comparisons')


def unsupported_message(message):
    return ('does not have a deterministic implementation' in message or
            ('Deterministic behavior was enabled' in message and 'CUBLAS_WORKSPACE_CONFIG' in message))


def load_plan(output):
    output = canonical(output)
    row = checked(output/'plan.json')
    no_authority(row)
    if (row.get('schema') != SCHEMA or row.get('policy') != POLICY or row.get('modes') != MODES
            or row.get('output') != str(output) or set(row.get('diagnostic_source', {})) != set(FILES)):
        raise ValueError('Diagnostic policy, source or location changed')
    verify_inventory(output/'source', row['diagnostic_source'])
    spec, settings, artifacts = donor(Path(row['campaign']))
    if (artifacts != row['artifacts'] or spec['content_hash'] != row['campaign_sha256']
            or settings['python'] != row['python']):
        raise ValueError('Donor changed since diagnostic submission')
    return row


def budget(output, extra=0):
    files = []
    for path in canonical(output).rglob('*'):
        if path.is_symlink():
            raise ValueError('Diagnostic output symlinks forbidden')
        if path.is_file():
            files.append(path)
    if len(files) >= POLICY['maximum_files'] or sum(p.stat().st_size for p in files)+extra > POLICY['output_budget_bytes']:
        raise OSError('Bounded diagnostic storage exhausted; nothing deleted')


def write_result(output, name, row):
    output = canonical(output)
    relative = Path(name)
    if (relative.is_absolute() or relative.as_posix() != name or '..' in relative.parts
            or len(relative.parts) not in (1, 2) or relative.suffix != '.json'):
        raise ValueError('Owned JSON result path required')
    if len(relative.parts) == 2:
        identity(relative.parts[0])
    target = output/relative
    if target.absolute() != target.resolve():
        raise ValueError('Result escaped its owned output')
    data = json.dumps(dict(row, content_hash=digest(row)), indent=2, allow_nan=False).encode()+b'\n'
    if len(data) > POLICY['json_file_budget_bytes']:
        raise OSError('JSON budget exceeded; no silent truncation')
    lock = output/'.writer.lock'
    deadline = time.monotonic()+15
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError('Diagnostic writer lock busy/stale; never force-unlocked')
            time.sleep(.03)
    try:
        budget(output, len(data))
        with target.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)
        lock.unlink()


def reference(output, name):
    return dict(file=name, sha256=sha(Path(output)/name))


def evidence(output, ref):
    name = ref['file']
    parts = Path(name).parts
    if len(parts) not in (1, 2) or Path(name).is_absolute() or '..' in parts or Path(name).as_posix() != name:
        raise ValueError('Invalid evidence reference')
    if len(parts) == 2:
        identity(parts[0])
    path = canonical(output)/name
    if path.is_symlink() or path.resolve() != path.absolute() or sha(path) != ref['sha256']:
        raise ValueError('Diagnostic evidence file/hash changed')
    row = checked(path)
    no_authority(row)
    return row


def inspect_worker(output, name):
    """Authenticate all trial details; failed numerical rules are findings."""
    mode, repeat = identity(name)
    worker = checked(Path(output)/name/'worker.json')
    no_authority(worker)
    if (worker.get('name') != name or worker.get('mode') != mode or worker.get('repeat') != repeat
            or worker.get('complete') is not True or worker.get('schema') != SCHEMA
            or [r.get('rank') for r in worker.get('ranks', [])] != [0, 1]):
        raise ValueError('Incomplete worker identity/ranks')
    results = []
    for ref in worker['ranks']:
        rank = evidence(output, ref)
        runtime = rank.get('runtime', {})
        if (rank.get('name') != name or rank.get('rank') != ref['rank'] or rank.get('world_size') != 2
                or rank.get('attempts') != POLICY['attempts_per_worker_per_rank'] or rank.get('complete') is not True
                or rank.get('traced') is not False or rank.get('settings') != MODES[mode]
                or runtime.get('settings') != MODES[mode] or runtime.get('deterministic_warn_only') is not False
                or runtime.get('cudnn_benchmark') is not False or runtime.get('tf32') is not False
                or runtime.get('cudnn_tf32') is not False or runtime.get('hash_seed') != '101'
                or rank.get('runtime', {}).get('gpu', {}).get('capability') != [8, 0]
                or 'A100' not in rank.get('runtime', {}).get('gpu', {}).get('name', '')
                or [t.get('trial') for t in rank.get('trials', [])] != POLICY['trials']):
            raise ValueError('Worker execution coverage/settings changed')
        inputs = rank.get('input_sequence', [])
        if ([r.get('attempt') for r in inputs] != [1,2,3,4,5,6,4,5,6,4,5,6,4,5,6,1,2,3,4,5,6]
                or any(not re.fullmatch('[0-9a-f]{64}', r.get('input_sha256', '')) for r in inputs)):
            raise ValueError('Complete prefix/continuation input identity missing')
        fingerprints = rank.get('fingerprints', {})
        if set(fingerprints) != {'actual', 'reference'} or any(not re.fullmatch('[0-9a-f]{64}', v) for v in fingerprints.values()):
            raise ValueError('Complete final snapshot fingerprints required')
        trials = []
        for trial_ref in rank['trials']:
            trial = evidence(output, trial_ref)
            if (trial.get('rank') != ref['rank'] or trial.get('world_size') != 2
                    or trial.get('phase') != 'low' or trial.get('trial') != trial_ref['trial']):
                raise ValueError('Trial identity changed')
            c = trial['comparison']
            if c.get('traced') != [] or c.get('full_inspection_completed') is not True:
                raise ValueError('Unexpected tracing/incomplete comparison')
            restored = trial['trial'] in ('same_model_memory', 'rebuilt_memory', 'rebuilt_disk')
            if restored and trial.get('restoration', {}).get('exact_restore') is not True:
                raise ValueError('Exact restoration did not pass')
            prefix = trial.get('fresh_prefix_comparison')
            if (trial['trial'] == 'fresh_uninterrupted') != (prefix is not None):
                raise ValueError('Missing/unexpected fresh-prefix comparison')
            trials.append(dict(trial=trial['trial'], original_rules_passed=c['existing_local_continuation_rules_passed'],
                input_hashes_equal=c['input_hashes_all_equal'], full_state=c['full_state']['groups'],
                first_failure=c['full_state']['first_existing_rule_failure'],
                prefix_rules_passed=prefix['existing_rules_passed'] if prefix else None))
        results.append(dict(rank=ref['rank'], trials=trials, fingerprints=rank['fingerprints'],
                            input_sequence=inputs, runtime=rank['runtime']))
    passed = all(t['original_rules_passed'] and t['input_hashes_equal'] and t['prefix_rules_passed'] is not False
                 for rank in results for t in rank['trials'])
    return dict(name=name, original_rules_passed=passed, ranks=results, **AUTHORITY)


def compare_repeats(output, mode):
    left, right = (inspect_worker(output, f'{mode}_{i}') for i in (0, 1))
    if any(a['runtime'] != b['runtime'] for a, b in zip(left['ranks'], right['ranks'])):
        raise ValueError('Within-mode runtime/GPU identity changed')
    if any(a['input_sequence'] != b['input_sequence'] for a, b in zip(left['ranks'], right['ranks'])):
        raise ValueError('Independent process input sequence differs')
    fingerprints_equal = all(a['fingerprints'] == b['fingerprints'] for a, b in zip(left['ranks'], right['ranks']))
    return dict(mode=mode, original_rules_passed=left['original_rules_passed'] and right['original_rules_passed'],
                cross_process_fingerprints_equal=fingerprints_equal,
                fingerprints_note='Exact model/optimizer/scaler/health hashes are descriptive, not new trajectory tolerances.')


def strict_required(output):
    row = compare_repeats(output, 'cudnn')
    return not row['original_rules_passed'] or not row['cross_process_fingerprints_equal']


def check_process_inputs(output, names):
    reference = inspect_worker(output, names[0])
    for name in names[1:]:
        current = inspect_worker(output, name)
        for a, b in zip(reference['ranks'], current['ranks']):
            if a['input_sequence'] != b['input_sequence']:
                raise ValueError('Independent process input sequence differs across settings')
            if any(a['runtime'].get(k) != b['runtime'].get(k) for k in ('gpu', 'torch', 'cuda', 'cudnn_version')):
                raise ValueError('Hardware/installed runtime identity differs across settings')


def review(output):
    plan = load_plan(output)
    report = checked(Path(output)/'report.json')
    no_authority(report)
    if (report.get('schema') != SCHEMA or report.get('campaign_sha256') != plan['campaign_sha256']
            or report.get('complete') is not True or report.get('policy') != POLICY):
        raise ValueError('Report policy/identity changed')
    expected = ORDER+(['strict_0', 'strict_1'] if strict_required(output) else [])
    if [r.get('name') for r in report.get('runs', [])] != expected:
        raise ValueError('Conditional process inventory changed')
    for ref in report['runs']:
        result = evidence(output, ref)
        if result != checked(Path(output)/ref['name']/'result.json') or result.get('name') != ref['name']:
            raise ValueError('Run result location changed')
        validate_result(output, result)
    check_process_inputs(output, [r['name'] for r in report['runs'] if checked(Path(output)/r['name']/'result.json')['status'] == 'collected'])
    for mode in ('baseline', 'cudnn'):
        if report['comparisons'][mode] != compare_repeats(output, mode):
            raise ValueError('Saved comparison differs from raw evidence')
    strict_collected = bool(expected[4:]) and all(checked(Path(output)/name/'result.json')['status'] == 'collected' for name in expected[4:])
    if strict_collected:
        if report['comparisons'].get('strict') != compare_repeats(output, 'strict'):
            raise ValueError('Strict comparison differs from raw evidence')
    elif 'strict' in report['comparisons']:
        raise ValueError('Unsupported/incomplete strict run must not claim a comparison')
    if report.get('strict_required') != bool(expected[4:]):
        raise ValueError('Strict decision changed')
    return report


def review_core(output):
    plan = load_plan(output)
    core = checked(Path(output)/'core_report.json')
    no_authority(core)
    if (core.get('schema') != SCHEMA or core.get('complete') is not False or core.get('core_complete') is not True
            or core.get('campaign_sha256') != plan['campaign_sha256']
            or [r.get('name') for r in core.get('runs', [])] != ORDER):
        raise ValueError('Mandatory core identity/coverage changed')
    for ref in core['runs']:
        result = evidence(output, ref)
        if result.get('name') != ref['name']:
            raise ValueError('Mandatory run identity changed')
        validate_result(output, result)
    check_process_inputs(output, ORDER)
    if (core.get('comparisons') != {mode:compare_repeats(output, mode) for mode in ('baseline', 'cudnn')}
            or core.get('strict_required') != strict_required(output)):
        raise ValueError('Core summaries differ from raw evidence')
    return core


def validate_result(output, result):
    """An unsupported strict operation is recorded, never turned into a pass."""
    mode, _ = identity(result['name'])
    if result['status'] == 'collected':
        evidence(output, result['worker'])
        actual = inspect_worker(output, result['name'])
        if result.get('inspection') != actual or result.get('returncode') != 0:
            raise ValueError('Worker inspection/exit changed')
    elif result['status'] == 'unsupported_operation' and mode == 'strict':
        errors = [evidence(output, r) for r in result['errors']]
        if (not result['returncode'] or not errors or not any(e.get('unsupported_deterministic_operation') is True for e in errors)
                or any(e.get('name') != result['name'] or e.get('mode') != 'strict' or e.get('rank') not in (0, 1)
                       or e.get('complete') is not False or e.get('settings') != MODES['strict'] for e in errors)
                or len({e['rank'] for e in errors}) != len(errors)
                or result.get('missing_rank_errors') != [r for r in (0, 1) if r not in [e['rank'] for e in errors]]
                or result.get('comparisons_complete') is not False
                or any(e.get('unsupported_deterministic_operation') is True and not unsupported_message(e.get('error', '')) for e in errors)):
            raise ValueError('Unsupported-operation evidence missing')
    else:
        raise ValueError('Unexpected/incomplete worker status')
