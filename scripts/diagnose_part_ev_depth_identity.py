#!/usr/bin/env python3
"""One diagnostic job; only the pinned donor supplies the actual model/runtime."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_depth_identity import protocol as P

def diagnostic(output):
    started=time.monotonic();plan=P.load_plan(output);campaign=Path(plan['campaign'])
    if Path(P.__file__).resolve()!=output/'source/part_ev_depth_identity/protocol.py':
        raise ValueError('Use the frozen diagnostic worker, not the live checkout')
    # No old scientific package is imported before this point. This is source-
    # authenticated diagnostic execution, never compatibility bypass/admission.
    sys.path.insert(0,str(campaign/'source'))
    from part_ev_depth_routing import runtime as R,verification as V,protocol as donor
    from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
    from part_ev_screen.precision import model_precision
    import torch
    import torch.distributed as dist
    from part_ev_depth_identity.engine import experiment
    for module in (R,V,donor):
        if not Path(module.__file__).resolve().is_relative_to(campaign/'source'):
            raise ValueError('Diagnostic accidentally imported live/foreign science source')
    launch=donor.load_launch(campaign,worker=True)
    if donor.runtime_environment()!=launch['environment']:raise ValueError('Frozen donor environment changed')
    rank,world,device,gpu=R.setup(launch,training=True)
    deadline=started+P.POLICY['walltime_seconds']-P.POLICY['shutdown_margin_seconds']
    R.DEADLINE=min(R.DEADLINE,deadline)
    if 'SLURM_JOB_END_TIME' in os.environ:
        R.DEADLINE=min(R.DEADLINE,time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-300))
    def stop():
        if R.stopping(device,world):raise TimeoutError('Diagnostic deadline/stop; no admission')
    try:
        phases=[]
        for traced in (False,True):
            for amp in (False,True):
                stop()
                print(json.dumps(dict(stage='identity_diagnostic',rank=rank,amp=amp,traced=traced)),flush=True)
                row=experiment(R,V,device,rank,world,capture=capture_rank_state,restore=restore_rank_state,
                    precision=model_precision,amp=amp,traced=traced,stop=stop)
                P.write_new(output/f'phase_{len(phases)}_rank_{rank}.json',row)
                phases.append(row);gc.collect();torch.cuda.empty_cache()
        P.load_plan(output)  # Recheck all original metadata/source; no donor writes.
        rank_result=dict(complete=True,rank=rank,world=world,gpu=gpu,phases=phases,elapsed_seconds=time.monotonic()-started,
            torch=torch.__version__,cuda=torch.version.cuda,original_parity=V.PARITY,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_deterministic=torch.backends.cudnn.deterministic,tf32=torch.backends.cuda.matmul.allow_tf32,
            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            optimizer_steps=0,authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
        P.write_new(output/f'rank_{rank}.json',rank_result)
        def concise(phase):
            return dict(amp=phase['amp'],instrumentation=phase['instrumentation'],
                exact_initial_restores=all(r['initial_restore']['exact'] and r['rng_restore']['exact']
                    for r in phase['restorations'].values()),
                parameters_and_optimizer_unchanged=all(r['parameters_unchanged']['exact'] and r['optimizer_unchanged']['exact']
                    for r in phase['restorations'].values()),
                inputs_and_labels_unchanged=all(r['inputs_unchanged']['exact'] and r['labels_unchanged']['exact']
                    for r in phase['restorations'].values()),missing_gradients=phase['missing_gradients'],
                comparisons={name:dict(original_exact_state_gate=value['original_final_exact_state_gate'],
                    maximum_bn_error=value['buffers']['max_abs'],bn_within_existing_forward_bound=value['buffers']['within_forward_bounds'],
                    logits_within_existing_bound=value['prediction']['within_forward_bounds'],
                    gradients_within_existing_bound=value['gradients']['within_forward_bounds'],
                    rng_exact=value['rng']['exact'],
                    worst_bn=value['buffers']['largest_errors'][:3],
                    first_bn_input_difference=value.get('batchnorm_trace',{}).get('first_input_difference'),
                    first_bn_output_difference=value.get('batchnorm_trace',{}).get('first_output_difference'))
                    for name,value in phase['contrasts'].items()},
                replica_buffers_exact=all(r['exact'] for r in phase['replica_buffers'].values()))
        rows=R.gather(dict(rank=rank,phases=[concise(p) for p in phases]),world)
        report=dict(complete=True,campaign=str(campaign),campaign_sha256=plan['campaign_sha256'],ranks=rows,
            policy=P.POLICY,authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,
            note='Completion means evidence collected, not parity approval. Synthetic same-fixture forwards/backwards only; '
            'no optimizer steps or ROOT payloads. Original allocator/kernel/ROOT warm-up history is not reconstructed. '
            'BatchNorm hooks clone tensors and can change scheduling; compare low-instrumentation results first.')
        R.root_call(lambda:P.write_new(output/'report.json',report),rank,world)
        if rank==0:print(json.dumps(report,indent=2),flush=True)
    except Exception as exc:
        error=dict(rank=rank,error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),authorizes_training=False)
        if not (output/f'error_rank_{rank}.json').exists():P.write_new(output/f'error_rank_{rank}.json',error)
        raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    diagnostic(parser.parse_args().output)
