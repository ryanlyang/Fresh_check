#!/usr/bin/env python3
"""Sequential isolated two-A100 A/B processes. Evidence only, never production."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part_ev_covariance_determinism import protocol as P


def worker_environment(mode, output, environ=None):
    P.MODES[mode]
    env = dict(os.environ if environ is None else environ)
    for key in list(env):
        if key.startswith(('NCCL_', 'TORCH_NCCL_')) or key in (
            'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK', 'ROLE_RANK', 'ROLE_WORLD_SIZE',
            'MASTER_ADDR', 'MASTER_PORT', 'PYTHONHOME', 'CUDA_LAUNCH_BLOCKING', 'NVIDIA_TF32_OVERRIDE',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF', 'CUBLAS_WORKSPACE_CONFIG'):
            env.pop(key)
    env.update(PYTHONPATH=str(output/'source'), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', PYTHONHASHSEED='101', TORCH_NCCL_ASYNC_ERROR_HANDLING='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    if P.MODES[mode]['cublas_workspace'] is not None:
        env['CUBLAS_WORKSPACE_CONFIG'] = P.MODES[mode]['cublas_workspace']
    return env


def worker(output, name):
    output = P.canonical(output)
    plan = P.load_plan(output)
    mode, repeat = P.identity(name)
    campaign = Path(plan['campaign'])
    # Diagnostic modules stay frozen separately from unchanged scientific code.
    sys.path.insert(0, str(campaign/'source'))
    from part_ev_covariance_determinism.engine import Experiment, apply_settings, check_settings, unsupported
    import torch
    import torch.distributed as dist
    settings = apply_settings(mode)
    from part_ev_readouts_sporc.context import Context
    from part_ev_fullscale.data import build_loader
    ctx = Context('covariance')
    R = ctx.runtime
    for key, module in tuple(sys.modules.items()):
        if getattr(module, '__file__', None):
            path = Path(module.__file__).resolve()
            if key.split('.')[0] in ctx.protocol.SOURCE_PACKAGES and not path.is_relative_to(campaign/'source'):
                raise ValueError('Scientific dependency escaped frozen donor: '+key)
            if key.split('.')[0] in ('part_ev_covariance_determinism', 'part_ev_covariance_continuation', 'part_ev_depth_identity') and not path.is_relative_to(output/'source'):
                raise ValueError('Observer dependency escaped frozen diagnostic: '+key)
    launch = ctx.protocol.load_launch(campaign, worker=True)
    rank, world, device, gpu = R.setup(launch, training=True)
    if world != 2:
        raise ValueError('Actual two-rank A100 execution required')
    R.DEADLINE = time.monotonic()+float(os.environ['EVCOV_DETERMINISM_DEADLINE'])-time.time()
    experiment = None
    runtime = dict(gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(), settings=check_settings(mode),
        cudnn_benchmark=torch.backends.cudnn.benchmark, tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        hash_seed=os.environ.get('PYTHONHASHSEED'),
        nccl_environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_', 'TORCH_NCCL_'))})
    def stop():
        check_settings(mode)
        if not R.agree(not R.stopped(), device, world):
            raise TimeoutError('Diagnostic deadline/stop; incomplete, no permission to retry or train')
    started = time.monotonic()
    try:
        spec = R.all_call(lambda: ctx.protocol.load(campaign, worker=True), world)
        def factory():
            return build_loader('train', spec['inventory'], 256, rank=rank, world_size=world, workers=1, seed=101)[0]
        experiment = Experiment(ctx, spec, output/name, device, rank, world, loader_factory=factory,
                                stop=stop, diagnostic_root=output)
        phase = experiment.phase(False)
        check_settings(mode)
        R.all_call(lambda: P.load_plan(output), world)
        row = dict(schema=P.SCHEMA, name=name, mode=mode, repeat=repeat, rank=rank, world_size=world,
            complete=True, traced=False, attempts=experiment.attempts, settings=settings, runtime=runtime,
            original_parity=ctx.config.PARITY, trials=phase['trials'], fingerprints=experiment.fingerprints,
            input_sequence=experiment.input_sequence,
            seconds=time.monotonic()-started, process_id=os.getpid(), **P.AUTHORITY)
        filename = f'{name}/rank_{rank}.json'
        R.all_call(lambda: P.write_result(output, filename, row), world)
        ranks = R.gather(dict(rank=rank, **P.reference(output, filename)), world)
        R.root_call(lambda: P.write_result(output, f'{name}/worker.json', dict(schema=P.SCHEMA, name=name,
            mode=mode, repeat=repeat, complete=True, ranks=ranks, **P.AUTHORITY)), rank, world)
    except BaseException as exc:
        error = dict(name=name, rank=rank, complete=False, mode=mode, settings=settings, runtime=runtime,
            attempts=experiment.attempts if experiment else 0, error=f'{type(exc).__name__}: {exc}',
            traceback=traceback.format_exc(), unsupported_deterministic_operation=mode == 'strict' and unsupported(exc), **P.AUTHORITY)
        P.write_result(output, f'{name}/error_rank_{rank}.json', error)
        raise
    finally:
        if experiment is not None:
            experiment.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def run_process(output, plan, name, deadline):
    mode, _ = P.identity(name)
    if time.time() >= deadline or Path(os.environ['EVREADOUTS_STOP_FILE']).exists():
        raise TimeoutError('No new worker after diagnostic stop/deadline')
    (output/name).mkdir()
    argv = [plan['python'], '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
            '--nproc-per-node=2', '--max-restarts=0', str(output/'source/scripts/diagnose_part_ev_covariance_determinism.py'),
            '--output', str(output), '--worker', name]
    env = worker_environment(mode, output)
    env['EVCOV_DETERMINISM_DEADLINE'] = str(deadline)
    P.write_result(output, f'{name}/execution_intent.json', dict(name=name, argv=argv,
        settings=P.MODES[mode], hash_seed=env['PYTHONHASHSEED'], **P.AUTHORITY))
    print(json.dumps(dict(stage='isolated_covariance_determinism', name=name, settings=P.MODES[mode])), flush=True)
    process = subprocess.Popen(argv, env=env, start_new_session=True)
    while process.poll() is None:
        if time.time() >= deadline or Path(env['EVREADOUTS_STOP_FILE']).exists():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise TimeoutError('Worker stopped at safe allocation deadline; partial evidence retained')
        time.sleep(1)
    code = process.returncode
    if code == 0:
        result = dict(name=name, status='collected', returncode=code,
            worker=P.reference(output, f'{name}/worker.json'), inspection=P.inspect_worker(output, name), **P.AUTHORITY)
    else:
        refs = [P.reference(output, f'{name}/{path.name}') for path in sorted((output/name).glob('error_rank_*.json'))]
        errors = [P.evidence(output, ref) for ref in refs]
        if mode != 'strict' or not any(e.get('unsupported_deterministic_operation') is True for e in errors):
            raise RuntimeError(f'{name} worker failed (exit {code}); inspect errors/logs. No successful overall report.')
        result = dict(name=name, status='unsupported_operation', returncode=code, errors=refs,
            missing_rank_errors=[r for r in (0, 1) if r not in [e['rank'] for e in errors]], comparisons_complete=False, **P.AUTHORITY)
    P.validate_result(output, result)
    P.write_result(output, f'{name}/result.json', result)
    return dict(name=name, **P.reference(output, f'{name}/result.json'))


def driver(output):
    output = P.canonical(output)
    plan = P.load_plan(output)
    if 'torch' in sys.modules:
        raise RuntimeError('Controller must not initialize/import torch between isolated workers')
    if Path(__file__).resolve() != output/'source/scripts/diagnose_part_ev_covariance_determinism.py':
        raise ValueError('Use the independently frozen diagnostic controller')
    deadline = min(time.time()+P.POLICY['walltime_seconds'], float(os.environ['SLURM_JOB_END_TIME']))-P.POLICY['shutdown_margin_seconds']
    runs = []
    try:
        for name in P.ORDER:
            runs.append(run_process(output, plan, name, deadline))
            P.write_result(output, f'progress_{name}.json', dict(complete=False, runs=list(runs), **P.AUTHORITY))
        P.check_process_inputs(output, P.ORDER)
        needed = P.strict_required(output)
        comparisons = {mode:P.compare_repeats(output, mode) for mode in ('baseline', 'cudnn')}
        # Durable mandatory evidence, even if a subsequent optional strict process fails.
        P.write_result(output, 'core_report.json', dict(schema=P.SCHEMA, complete=False, core_complete=True,
            campaign_sha256=plan['campaign_sha256'], comparisons=comparisons, strict_required=needed,
            runs=list(runs), **P.AUTHORITY))
        if needed:
            for name in P.POLICY['conditional_order']:
                runs.append(run_process(output, plan, name, deadline))
            if all(P.checked(output/name/'result.json')['status'] == 'collected' for name in P.POLICY['conditional_order']):
                comparisons['strict'] = P.compare_repeats(output, 'strict')
        P.check_process_inputs(output, [r['name'] for r in runs if P.checked(output/r['name']/'result.json')['status'] == 'collected'])
        P.load_plan(output)
        report = dict(schema=P.SCHEMA, complete=True, policy=P.POLICY, campaign=plan['campaign'],
            campaign_sha256=plan['campaign_sha256'], runs=runs, comparisons=comparisons, strict_required=needed,
            note='Evidence collection, not production or benchmark approval. No per-update tracing. '
                 'Different settings are not compared as if they must produce identical arithmetic. '
                 'Strict unsupported-operation results are not successful comparisons; timings include probes/I/O, not a throughput benchmark.',
            **P.AUTHORITY)
        P.write_result(output, 'report.json', report)
        print(json.dumps(P.review(output), indent=2), flush=True)
    except BaseException as exc:
        P.write_result(output, 'driver_error.json', dict(complete=False, runs=runs,
            error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc(), **P.AUTHORITY))
        raise


def review(output):
    P.load_plan(output)
    if (output/'report.json').exists():
        print(json.dumps(P.review(output), indent=2))
    else:
        print('No completed diagnostic. Partial evidence is not permission to retry benchmarks or train.')
        if (output/'core_report.json').exists():
            print(json.dumps(P.review_core(output), indent=2))
        if (output/'driver_error.json').exists():
            print(json.dumps(P.checked(output/'driver_error.json'), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', choices=P.ORDER+P.POLICY['conditional_order'])
    parser.add_argument('--review-only', action='store_true')
    args = parser.parse_args()
    if args.review_only:
        review(args.output)
    elif args.worker:
        worker(args.output, args.worker)
    else:
        driver(args.output)
