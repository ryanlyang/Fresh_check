"""One owned A100 diagnostic, independent CPU review, no production dispatch."""
import argparse
import importlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import FunctionType
from . import protocol as P, policy as K


def context(output):
    root = Path(output) / 'source'
    c = importlib.import_module('part_ev_reciprocal_refinement_v2_sporc.context').context()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_', 'part_layerwise_')) and getattr(module, '__file__', None):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise ValueError('Scientific dependency escaped new frozen diagnostic: ' + name)
    return c


def request(output, launch):
    if any(not re.fullmatch('[A-Za-z0-9_.-]+', launch.get(n, '')) for n in ('account', 'qos')):
        raise ValueError('Recorded original account/QoS required')
    return ['sbatch', '--parsable', '--job-name=' + K.JOB_NAME, '--partition=tier3',
        '--account=' + launch['account'], '--qos=' + launch['qos'], '--nodes=1', '--ntasks=1',
        '--cpus-per-task=4', '--mem=16G', '--gres=gpu:a100:1', '--time=' + str(K.RESOURCES['minutes']),
        '--signal=B:TERM@120', '--no-requeue', '--export=ALL', '--chdir=' + str(output),
        '--output=' + str(output / 'logs/%x_%j.out'), '--error=' + str(output / 'logs/%x_%j.err'),
        str(output / 'source/sbatch/run_part_ev_reciprocal_fp32_core.sh'), str(output)]


def intent(output, req, launch):
    row = P.checked(output / 'submission.json')
    if (row.get('diagnostic_sha256') != req['content_hash'] or row.get('request') != request(output, launch)
        or row.get('status') not in ('unknown', 'recorded')):
        raise ValueError('Exact diagnostic submission intent changed')
    return row


def authenticate(output, **kwargs):
    # The existing allocation verifier already enforces exactly one A100,
    # four CPUs, 16 GiB, owner/account/QoS, full submit line, logs and job state.
    # Reuse its body with private globals, never alter the original verifier.
    from part_ev_reciprocal_core_precision.cli import authenticate as original
    clone = FunctionType(original.__code__, dict(original.__globals__, P=P, K=K,
                         context=context, intent=intent, request=request), argdefs=original.__defaults__)
    clone.__kwdefaults__ = dict(original.__kwdefaults__ or {})
    return clone(output, **kwargs)


def submit(output):
    req, launch, campaign, ready = P.load(output)
    if ready.get('passed') is not True:
        raise ValueError('CPU FP32/FP64 prerequisite failed; review prerequisite.json before GPU work')
    c = context(output)
    S = c.port('submission')
    with c.protocol.file_lock(output / '.submission.lock', blocking=False):
        path = output / 'submission.json'
        if path.exists():
            row = intent(output, req, launch)
            if row['status'] == 'unknown':
                raise ValueError('Unknown acknowledgement: reconcile the owned job; never resubmit blindly')
            return dict(status='already_submitted', job=row['job'], authorizes_training=False)
        if c.protocol.runtime_environment() != campaign['environment']:
            raise ValueError('Original installed environment changed')
        P.reserve(output, K.RAW_LIMIT)
        argv = request(output, launch)
        S.preflight(output, launch, [argv])
        row = dict(status='unknown', diagnostic_sha256=req['content_hash'], request=argv)
        P.write(path, P.sealed(row))
        answer = S.command(argv, env=S.environment(req['python'], output / 'source'))
        match = re.fullmatch(r'([1-9][0-9]*)(?:;sporc)?', answer)
        if not match:
            raise ValueError('Unknown scheduler acknowledgement; durable intent retained')
        row.update(status='recorded', job=match[1])
        # This is the sole replaceable journal: use the existing transactional
        # writer and the held lock, as in the original diagnostic submitter.
        c.protocol.write(path, P.sealed(row))
        return dict(status='submitted', job=row['job'], resources=K.RESOURCES, authorizes_training=False)


def timing_checks(rows, total_memory):
    import math
    if [(r['mode'], r['n']) for r in rows] != [(m, n) for m in K.TIMING['modes'] for n in K.TIMING['lengths']]:
        raise ValueError('Complete ordered timing and memory controls required')
    from . import intervention as M
    from .precision import validate
    from part_ev_reciprocal_refinement.precision import linear_inventory
    from part_ev_reciprocal_refinement_v2.precision import validate as original_validate
    inventory = linear_inventory(M.build_model(trim=False))
    checks = []
    for row in rows:
        if row.get('status') == 'cuda_oom':
            checks.append(dict(mode=row['mode'], n=row['n'], passed=False, reason='cuda_oom'))
            continue
        if (row['batch'] != K.TIMING['batch'] or row['warmup'] != K.TIMING['warmup'] or row['measured'] != K.TIMING['measured']
            or len(row['history']) != row['warmup'] + row['measured'] or not math.isfinite(row['seconds']) or row['seconds'] <= 0
            or row['seconds_per_attempt'] != row['seconds'] / row['measured']):
            raise ValueError('Complete bounded timed-attempt evidence required')
        if row['mode'] == 'fp32_core':
            validate(row['first_precision'], 'torch.float16', inventory, recomputed=True)
        else:
            original_validate(row['first_precision'], 'torch.float16', inventory=inventory, backward=True)
        counter = 0
        for i, value in enumerate(row['history']):
            counter += 1 - value['skipped']
            if value['attempt'] != i + 1 or value['skipped'] not in (0, 1) or value['lookahead'] != counter % 6:
                raise ValueError('Timing history does not preserve attempted updates/Ranger calls')
        skips = sum(v['skipped'] for v in row['history'][row['warmup']:])
        from .compute import allocator_delta
        counters = allocator_delta(row['allocator_counters_before'], row['allocator_counters_after'])
        if any(row[k] != v for k, v in counters.items()):
            raise ValueError('Per-mode allocator counters changed')
        if (type(row['allocated']) is not int or type(row['reserved']) is not int
            or row['allocated'] <= 0 or row['reserved'] < row['allocated']
            or row['allocation_retries'] < 0 or row['ooms'] < 0):
            raise ValueError('Actual nonnegative GPU memory statistics required')
        passed = (skips / row['measured'] <= K.TIMING['maximum_skip_fraction'] and row['ooms'] == 0
                  and max(row['allocated'], row['reserved']) <= K.TIMING['memory_fraction'] * total_memory)
        checks.append(dict(mode=row['mode'], n=row['n'], passed=passed, measured_skips=skips,
                           seconds_per_attempt=row['seconds_per_attempt'], allocated=row['allocated'], reserved=row['reserved']))
    return dict(passed=all(v['passed'] for v in checks), cases=checks,
                interpretation='Synthetic one-rank timing only; no stream/DDP/full-run walltime estimate or production admission.')


def run(output):
    req, _, campaign, ready = P.load(output)
    c = context(output)
    if ready.get('passed') is not True:
        raise ValueError('Independent CPU prerequisite required')
    identity = authenticate(output, state='RUNNING', unknown=True)
    if os.environ.get('SLURM_JOB_ID') != identity['job'] or os.environ.get('SLURM_JOB_PARTITION') != 'tier3':
        raise ValueError('Run only inside the actual owned tier3 allocation')
    if c.protocol.runtime_environment() != campaign['environment']:
        raise ValueError('Original installed environment changed')
    import torch
    from . import compute as C
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one visible actual A100 required')
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    properties = torch.cuda.get_device_properties(0)
    if 'A100' not in properties.name or torch.cuda.get_device_capability(0) != (8, 0) or not 38 * 2**30 < properties.total_memory < 43 * 2**30:
        raise ValueError('Actual A100 40-GB numerical/memory diagnostic required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not True:
        raise ValueError('Original outside-core FP16 reduction policy required')
    gpu = dict(name=properties.name, capability=[8, 0], total_memory=properties.total_memory,
               driver=c.port('submission').command(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader']))
    (output / 'results').mkdir(exist_ok=False)
    start = time.monotonic()
    deadline = start + 60 * K.RESOURCES['minutes'] - 120
    if os.environ.get('SLURM_JOB_END_TIME', '').isdigit():
        deadline = min(deadline, start + int(os.environ['SLURM_JOB_END_TIME']) - time.time() - 120)
    stopped = [False]
    for name in ('SIGTERM', 'SIGUSR1'):
        signal.signal(getattr(signal, name), lambda *_: stopped.__setitem__(0, True))

    def alive():
        if stopped[0] or (output / '.stop').exists() or time.monotonic() >= deadline:
            raise TimeoutError('Incomplete diagnostic after stop/deadline')

    def log(**row):
        print(json.dumps(dict(row, seconds=time.monotonic() - start, authorizes_training=False)), flush=True)

    stage = 'core_bank'
    try:
        device = torch.device('cuda', 0)
        log(stage=stage)
        bank = C.collect_bank(device, lambda name, value: P.save(output, name, value), alive=alive, progress=log)
        stages = dict(core_bank=dict(records=bank, summary=C.bank_inventory(bank)))
        stage = 'full_model_gradients'
        log(stage=stage)
        gradients = []
        for n, seed in K.GRADIENT_CASES:
            alive()
            binding = dict(source_sha256=req['source_sha256'], job=identity['job'], stage=stage, n=n, seed=seed)
            raw = C.gradient_case(n, seed, device, binding=binding)
            ref = P.save(output, f'full_gradients/n{n}_s{seed}.pt', raw)
            gradients.append(dict(n=n, seed=seed, raw=ref, checks=C.gradient_checks(P.tensor_load(output / 'results', ref))))
        stages[stage] = gradients
        stage = 'checkpoint_recomputation'
        alive()
        log(stage=stage)
        raw = C.checkpoint_case(device)
        ref = P.save(output, 'checkpoint.pt', raw)
        stages[stage] = dict(raw=ref, checks=C.checkpoint_checks(P.tensor_load(output / 'results', ref), expected_dtype='torch.float16'))
        stage = 'short_learning'
        alive()
        log(stage=stage)
        raw = C.learning(device, binding=dict(source_sha256=req['source_sha256'], job=identity['job'], stage=stage), alive=alive)
        ref = P.save(output, 'learning.pt', raw)
        stages[stage] = dict(raw=ref, summary=C.learning_checks(P.tensor_load(output / 'results', ref), expected_dtype='torch.float16'))
        del raw
        stage = 'timing_memory'
        log(stage=stage)
        rows = []
        for mode in K.TIMING['modes']:
            for n in K.TIMING['lengths']:
                alive()
                try:
                    value = C.timing_case(mode, n, device, alive=alive)
                except torch.OutOfMemoryError as error:
                    value = dict(mode=mode, n=n, status='cuda_oom', error=str(error))
                ref = P.save(output, f'timing/{mode}_n{n}.pt', value)
                rows.append(dict(value, raw=ref))
                log(stage=stage, mode=mode, n=n, status=value.get('status', 'complete'))
        stages[stage] = dict(records=[dict(mode=r['mode'], n=r['n'], raw=r['raw']) for r in rows],
                             summary=timing_checks(rows, gpu['total_memory']))
        alive()
        P.load(output)
        passed = (stages['core_bank']['summary']['passed'] and all(C.all_passed(v['checks']) for v in gradients)
                  and C.all_passed(stages['checkpoint_recomputation']['checks'])
                  and stages['short_learning']['summary']['passed'] and stages['timing_memory']['summary']['passed'])
        report = dict(schema=K.SCHEMA, complete=True, diagnostic_passed=passed, scope=K.SCOPE,
            authorizes_training=False, changes_admission=False, adopts_alternative=False,
            request_sha256=req['content_hash'], source_sha256=req['source_sha256'],
            prerequisite_sha256=ready['content_hash'], allocation=identity, hardware=gpu,
            torch=torch.__version__, device='actual_single_A100_40GB', stages=stages, seconds=time.monotonic() - start)
        P.result_metadata(output, 'report.json', report)
        log(stage='complete', complete=True, diagnostic_passed=passed)
        return report
    except BaseException as error:
        if hasattr(error, 'precision_evidence'):
            P.save(output, 'failed_precision.pt', error.precision_evidence)
        P.result_metadata(output, 'error.json', dict(schema=K.SCHEMA, complete=False,
            diagnostic_passed=False, authorizes_training=False, request_sha256=req['content_hash'],
            stage=stage, error=type(error).__name__ + ': ' + str(error), seconds=time.monotonic() - start))
        raise


def validate_report_identity(report, req, ready, identity):
    running = report.get('allocation', {})
    if (report.get('schema') != K.SCHEMA or report.get('complete') is not True or report.get('scope') != K.SCOPE
        or report.get('request_sha256') != req['content_hash'] or report.get('source_sha256') != req['source_sha256']
        or report.get('prerequisite_sha256') != ready['content_hash']
        or running.get('state') != 'RUNNING' or identity.get('state') != 'COMPLETED'
        or dict(running, state='COMPLETED') != identity
        or report.get('device') != 'actual_single_A100_40GB'
        or any(report.get(k) is not False for k in ('authorizes_training', 'changes_admission', 'adopts_alternative'))):
        raise ValueError('Complete allocation/source-bound diagnostic required')
    hardware = report.get('hardware', {})
    if ('A100' not in hardware.get('name', '') or hardware.get('capability') != [8, 0]
        or type(hardware.get('total_memory')) is not int or not 38 * 2**30 < hardware['total_memory'] < 43 * 2**30
        or not isinstance(hardware.get('driver'), str) or not hardware['driver']):
        raise ValueError('Complete actual A100 40-GB hardware witness required')


def review(output):
    req, _, campaign, ready = P.load(output)
    c = context(output)
    identity = authenticate(output)
    if c.protocol.runtime_environment() != campaign['environment'] or ready.get('passed') is not True:
        raise ValueError('Original environment and independently reviewed prerequisite required')
    import torch
    from . import compute as C, intervention as M
    torch.set_num_threads(2)
    report_sha = P.sha(output / 'results/report.json')
    report = P.checked(output / 'results/report.json')
    validate_report_identity(report, req, ready, identity)
    stages = report['stages']
    used = []
    required = {'core_bank', 'full_model_gradients', 'checkpoint_recomputation', 'short_learning', 'timing_memory'}
    if set(stages) != required:
        raise ValueError('Every declared diagnostic stage required')
    C.bank_inventory(stages['core_bank']['records'])
    bank, previous, references = [], {}, {}
    for row in stages['core_bank']['records']:
        case = tuple(row['case'])
        if case not in references:
            references[case] = [C.unscaled(C.evaluate(case, torch.device('cpu'), scalar=True, dtype=dtype)[0], 0)
                                for dtype in (torch.float32, torch.float64)]
        packet = P.tensor_load(output / 'results', row['raw'])
        used.append(row['raw'])
        if tuple(packet['case']) != case or packet['power'] != row['power']:
            raise ValueError('Core packet identity changed')
        checks = C.bank_checks(packet, *references[case])
        if case in previous:
            checks['scale_invariance'] = {name: C.comparisons(C.unscaled(v, row['power']), C.unscaled(previous[case][name], 0))
                                          for name, v in packet['roles'].items()}
            if any(not torch.equal(v[k], previous[case][name][k]) for name, v in packet['roles'].items() for k in ('force', 'output')):
                raise ValueError('Scaled objective changed a forward value')
        else:
            previous[case] = packet['roles']
        bank.append(dict(row, checks=checks))
    gradient_rows = stages['full_model_gradients']
    if [(v['n'], v['seed']) for v in gradient_rows] != list(K.GRADIENT_CASES):
        raise ValueError('All original full-model gradient fixtures required')
    gradients = []
    run_role = M.qualification_role()
    for row in gradient_rows:
        raw = P.tensor_load(output / 'results', row['raw'])
        used.append(row['raw'])
        if (raw['n'], raw['seed']) != (row['n'], row['seed']):
            raise ValueError('Full-model gradient packet identity changed')
        C.geometry_check(C.V.values(raw['inputs'], torch.device('cpu'))[2], raw['geometry'], raw['geometry_witness'],
            dict(source_sha256=req['source_sha256'], job=identity['job'], stage='full_model_gradients', n=row['n'], seed=row['seed']), 'cuda')
        checks = C.gradient_checks(raw)
        reference = run_role(raw['inputs'], raw['geometry'], torch.device('cpu'), 'fp64', clone_seed=row['seed'], backward=True)
        checks['independent_cpu_fp64'] = dict(logits=C.V.compare(raw['roles']['fp64']['logits'], reference['logits'], rtol=1e-7, atol=1e-9),
            gradients={n: C.V.compare(v, reference['gradients'][n], rtol=1e-7, atol=1e-9)
                       for n, v in raw['roles']['fp64']['gradients'].items()})
        gradients.append(dict(n=row['n'], seed=row['seed'], passed=C.all_passed(checks)))
    checkpoint = C.checkpoint_checks(P.tensor_load(output / 'results', stages['checkpoint_recomputation']['raw']), expected_dtype='torch.float16')
    used.append(stages['checkpoint_recomputation']['raw'])
    learning = P.tensor_load(output / 'results', stages['short_learning']['raw'])
    used.append(stages['short_learning']['raw'])
    learning_summary = C.learning_checks(learning, expected_dtype='torch.float16')
    C.geometry_check(C.V.values(learning['inputs'], torch.device('cpu'))[2], learning['geometry'], learning['geometry_witness'],
        dict(source_sha256=req['source_sha256'], job=identity['job'], stage='short_learning'), 'cuda')
    # Rebuild initial/final losses using CPU FP32 and the same saved rounded
    # native geometry, so geometry backend rounding cannot confound this check.
    model = M.build_model(trim=False).eval()
    expected_initial = C.V.weights(model)
    if any(not torch.equal(v, learning['initial'][n]) for n, v in expected_initial.items()):
        raise ValueError('Disposable learning did not start from the original seed-101 initializer')
    before = dict(learning['initial'])
    for name, _ in model.named_buffers():
        before[name] = learning['final'][name]
    xs, _ = C.R.tensors(learning['inputs'], torch.device('cpu'))
    loss_checks = {}
    with torch.no_grad(), C.V.fixed_geometry(model, learning['geometry']):
        for name, state in (('before', before), ('after', learning['final'])):
            model.load_state_dict(state)
            loss_checks[name] = C.V.compare(model(*xs), learning[name + '_logits'], rtol=2e-5, atol=2e-6)
    timing = [P.tensor_load(output / 'results', r['raw']) for r in stages['timing_memory']['records']]
    used.extend(r['raw'] for r in stages['timing_memory']['records'])
    measured = timing_checks(timing, report['hardware']['total_memory'])
    summary = C.bank_inventory(bank)
    P.load(output)
    if P.sha(output / 'results/report.json') != report_sha:
        raise ValueError('Diagnostic report changed during independent review')
    for ref in used:
        P.verify_ref(output / 'results', ref)
    passed = (summary['passed'] and all(r['passed'] for r in gradients) and C.all_passed(checkpoint)
              and learning_summary['passed'] and C.all_passed(loss_checks) and measured['passed'])
    return dict(schema=K.SCHEMA, complete=True, diagnostic_passed=passed, authorizes_training=False,
        changes_admission=False, adopts_alternative=False, allocation=identity, core_bank=summary,
        full_model_gradients=gradients, checkpoint_passed=C.all_passed(checkpoint), short_learning=learning_summary,
        cpu_learning_replay=loss_checks, timing_memory=measured,
        note='Independent reconstruction of an experimental precision exception; fresh complete benchmark required after separate adoption.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--mode', choices=('plan', 'prepare', 'submit', 'run', 'review', 'status', 'reconcile'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--base-diagnostic', type=Path)
    p.add_argument('--derivative-report', type=Path)
    p.add_argument('--job')
    a = p.parse_args(argv)
    a.output = P.plain(a.output)
    if a.mode in ('plan', 'prepare') and (a.base_diagnostic is None or a.derivative_report is None):
        p.error('--base-diagnostic and --derivative-report required for preparation/planning')
    if (a.mode == 'reconcile') != (a.job is not None):
        p.error('--job is only for reconciliation')
    if a.mode == 'plan':
        old, _ = P.origin(a.base_diagnostic)
        launch = P.checked(a.base_diagnostic / 'base/launch.json')
        row = dict(schema=K.SCHEMA, configuration=K.configuration(), request=request(a.output, launch),
                   existing_python=old['python'], submits_jobs=False, copies_original_tensors=False)
    elif a.mode == 'prepare':
        req, ready = P.prepare(a.base_diagnostic, a.derivative_report, a.output, Path(__file__).resolve().parents[1])
        row = dict(status='prepared', output=str(a.output), prerequisite_passed=ready['passed'],
                   prerequisite=ready['cases'], source_sha256=req['source_sha256'], submits_jobs=False)
    else:
        req, launch, _, _ = P.load(a.output)
        frozen = a.output / 'source'
        if Path(__file__).resolve().parents[1] != frozen:
            if a.mode == 'run':
                raise ValueError('Use only the committed frozen worker inside the actual allocation')
            env = dict(os.environ, PYTHONPATH=str(frozen), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
            for name in tuple(env):
                if name.startswith(('SLURM_', 'SBATCH_', 'NCCL_', 'TORCH_NCCL_')) or name in ('PYTHONHOME', 'RANK', 'LOCAL_RANK', 'WORLD_SIZE'):
                    env.pop(name, None)
            return subprocess.run([req['python'], '-B', str(frozen / 'scripts/manage_part_ev_reciprocal_fp32_core.py'),
                *(sys.argv[1:] if argv is None else argv)], env=env, cwd=a.output, check=False).returncode
        if not P.Q.same_interpreter(sys.executable, req['python']):
            raise ValueError('Recorded existing interpreter required')
        if a.mode == 'submit':
            row = submit(a.output)
        elif a.mode == 'run':
            run(a.output)
            return 0
        elif a.mode == 'review':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            row = review(a.output)
        elif a.mode == 'status':
            row = dict(authorizes_training=False,
                submission=P.checked(a.output / 'submission.json') if (a.output / 'submission.json').exists() else None,
                report_present=(a.output / 'results/report.json').exists(), error_present=(a.output / 'results/error.json').exists())
        else:
            c = context(a.output)
            with c.protocol.file_lock(a.output / '.submission.lock', blocking=False):
                saved = intent(a.output, req, launch)
                if saved['status'] != 'unknown':
                    raise ValueError('Only an unknown acknowledgement may be reconciled')
                identity = authenticate(a.output, state=None, job=a.job, unknown=True)
                saved.pop('content_hash')
                saved.update(status='recorded', job=identity['job'])
                c.protocol.write(a.output / 'submission.json', P.sealed(saved))
                row = dict(status='reconciled', allocation=identity, authorizes_training=False)
    print(json.dumps(row, indent=2, allow_nan=False))
    return 0
