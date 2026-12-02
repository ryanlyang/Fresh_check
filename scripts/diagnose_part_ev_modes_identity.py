#!/usr/bin/env python3
"""Read-only donor science plus separately frozen numerical evidence collection."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_modes_identity import protocol as P


def diagnostic(output):
    output=P.canonical(output);started=time.monotonic();plan=P.load_plan(output)
    campaign=Path(plan['campaign'])
    if Path(P.__file__).resolve()!=output/'source/part_ev_modes_identity/protocol.py':
        raise ValueError('Use the frozen diagnostic worker, not the live checkout')
    # Only authenticated frozen donor modules supply the actual model, runtime,
    # initialization and precision. Do not import live scientific packages first.
    sys.path.insert(0,str(campaign/'source'))
    from part_ev_modes import runtime as R,verification as V,protocol as donor,model as M,head as H
    from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
    from part_ev_screen.precision import model_precision
    import torch
    import torch.distributed as dist
    from part_ev_modes_identity import engine as E
    from part_ev_depth_identity import engine as helpers
    for module in (R,V,donor,M,H):
        if not Path(module.__file__).resolve().is_relative_to(campaign/'source'):
            raise ValueError('Diagnostic accidentally imported live/foreign science source')
    for module in (E,helpers):
        if not Path(module.__file__).resolve().is_relative_to(output/'source'):
            raise ValueError('Diagnostic helpers were not loaded from their own snapshot')
    launch=donor.load_launch(campaign,worker=True)
    if donor.runtime_environment()!=launch['environment']:raise ValueError('Frozen donor environment changed')
    rank,world,device,gpu=R.setup(launch,training=True)
    if world!=2:raise ValueError('Diagnostic requires both actual A100 ranks')
    R.DEADLINE=min(R.DEADLINE,started+P.POLICY['walltime_seconds']-P.POLICY['shutdown_margin_seconds'])
    if 'SLURM_JOB_END_TIME' in os.environ:
        R.DEADLINE=min(R.DEADLINE,time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-300))
    def stop():
        if R.stopping(device,world):raise TimeoutError('Diagnostic deadline/stop; no admission')
    try:
        phases=[]
        for traced in (False,True):
            for amp in (False,True):
                stop()
                print(json.dumps(dict(stage='modes_feature_identity_diagnostic',rank=rank,amp=amp,traced=traced)),flush=True)
                row=E.experiment(R,V,device,rank,world,capture=capture_rank_state,restore=restore_rank_state,
                    precision=model_precision,amp=amp,traced=traced,stop=stop)
                P.write_new(output/f'phase_{len(phases)}_rank_{rank}.json',row)
                phases.append(row);gc.collect();torch.cuda.empty_cache()
        P.load_plan(output)  # No donor writes; verify sources/artifacts again.
        rank_result=dict(complete=True,rank=rank,world=world,gpu=gpu,phases=phases,elapsed_seconds=time.monotonic()-started,
            torch=torch.__version__,cuda=torch.version.cuda,original_parity=V.PARITY,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,tf32=torch.backends.cuda.matmul.allow_tf32,
            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            optimizer_steps=0,authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
        P.write_new(output/f'rank_{rank}.json',rank_result)
        ranks=R.gather(dict(rank=rank,phases=[E.concise(p) for p in phases]),world)
        report=dict(complete=True,campaign=str(campaign),campaign_sha256=plan['campaign_sha256'],
            ranks=ranks,policy=P.POLICY,authorizes_training=False,authorizes_benchmark_retry=False,
            changes_tolerances=False,compares_classifier_logits=False,
            note='Completion means evidence collected, not parity approval. Identical synthetic inputs and common-z '
            'probe loss; no optimizer updates or ROOT payloads. Numerical mismatches are reported, not excused. '
            'Original allocator/kernel/ROOT warm-up history is not reconstructed. Stage/BN hooks add clones and '
            'can change scheduling; prioritize low-instrumentation comparisons.')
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
