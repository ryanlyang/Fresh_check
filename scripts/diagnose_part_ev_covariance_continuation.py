#!/usr/bin/env python3
"""Frozen donor science; independently frozen, evidence-only continuation observer."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_covariance_continuation import protocol as P


def publish_core(output,plan,R,rank,world,phases,runtime,attempts,elapsed):
    """Durable evidence before optional old-anchor repeats; never admission."""
    authority=dict(authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,changes_comparison_rules=False)
    name=f'core_rank_{rank}.json'
    R.all_call(lambda:P.write_result(output,name,dict(complete=False,core_complete=True,rank=rank,world_size=world,
        phases=phases,runtime=runtime,optimizer_attempts=attempts,elapsed_seconds=elapsed,**authority)),world)
    rows=R.gather(dict(rank=rank,file=name,sha256=P.sha(output/name)),world)
    report=dict(schema=P.SCHEMA,complete=False,core_complete=True,campaign=plan['campaign'],
        campaign_sha256=plan['campaign_sha256'],policy=P.POLICY,ranks=rows,**authority,
        note='Mandatory low/traced trials collected; optional retained work and overall diagnostic are not yet complete. '
             'Numerical mismatches are findings, not permission to change restart rules or submit production.')
    R.root_call(lambda:P.write_result(output,'core_report.json',report),rank,world)
    if rank==0:print(json.dumps(dict(stage='covariance_core_published',complete=False,core_complete=True)),flush=True)


def diagnostic(output):
    output=P.canonical(output);started=time.monotonic();plan=P.load_plan(output);campaign=Path(plan['campaign'])
    if Path(P.__file__).resolve()!=output/'source/part_ev_covariance_continuation/protocol.py':
        raise ValueError('Use the frozen diagnostic worker, not the live checkout')
    sys.path.insert(0,str(campaign/'source'))
    from part_ev_readouts_sporc.context import Context
    from part_ev_fullscale.data import build_loader
    from part_ev_covariance_continuation.engine import Experiment
    import torch
    import torch.distributed as dist
    ctx=Context('covariance');R=ctx.runtime
    for name,module in tuple(sys.modules.items()):
        if getattr(module,'__file__',None):
            path=Path(module.__file__).resolve()
            if name.split('.')[0] in ctx.protocol.SOURCE_PACKAGES and not path.is_relative_to(campaign/'source'):
                raise ValueError('Scientific dependency escaped frozen donor: '+name)
            if name.split('.')[0] in ('part_ev_covariance_continuation','part_ev_depth_identity') and not path.is_relative_to(output/'source'):
                raise ValueError('Diagnostic helper escaped its independent snapshot: '+name)
    launch=ctx.protocol.load_launch(campaign,worker=True)
    rank,world,device,gpu=R.setup(launch,training=True)
    if world!=2:raise ValueError('Actual two-A100 execution required')
    if 'SLURM_JOB_END_TIME' not in os.environ:raise ValueError('Slurm end time required for bounded diagnostic')
    R.DEADLINE=min(started+P.POLICY['walltime_seconds']-P.POLICY['shutdown_margin_seconds'],
        time.monotonic()+float(os.environ['SLURM_JOB_END_TIME'])-time.time()-P.POLICY['shutdown_margin_seconds'])
    def stop():
        marker=os.environ.get('EVCOV_CONTINUE_STOP_FILE')
        ready=not R.stopped() and not bool(marker and Path(marker).exists())
        if not R.agree(ready,device,world):raise TimeoutError('Diagnostic deadline/stop; incomplete, no admission')
    experiment=None
    try:
        stop()
        R.root_call(lambda:P.write_result(output,'execution_intent.json',dict(job=os.environ.get('SLURM_JOB_ID'),
            authorizes_training=False,started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())),rank,world)
        spec=R.all_call(lambda:ctx.protocol.load(campaign,worker=True),world)
        def loader_factory():
            return build_loader('train',spec['inventory'],256,rank=rank,world_size=world,workers=1,seed=101)[0]
        experiment=Experiment(ctx,spec,output,device,rank,world,loader_factory=loader_factory,stop=stop)
        phases=[]
        for traced in (False,True):
            stop();print(json.dumps(dict(stage='covariance_continuation',rank=rank,traced=traced)),flush=True)
            phases.append(experiment.phase(traced))
        runtime=dict(gpu=gpu,torch=torch.__version__,cuda=torch.version.cuda,tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            nccl_environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
        publish_core(output,plan,R,rank,world,phases,runtime,experiment.attempts,time.monotonic()-started)
        retained=None;key='probes/actual_root_resume.pt'
        if key in plan['artifacts']:
            retained=experiment.retained(campaign/key,plan['artifacts'][key])
            needs_trace=not R.agree(all(t['existing_rules_passed'] for t in retained['trials']),device,world)
            retained['traced_followup_required']=needs_trace
            retained['traced_followup']=experiment.retained(campaign/key,plan['artifacts'][key],traced=True) if needs_trace else None
        R.all_call(lambda:P.load_plan(output),world)  # Recheck immutable donor + diagnostic source.
        old=P.checked(campaign/'benchmark.json').get('runtime',{}) if (campaign/'benchmark.json').exists() else {}
        rank_result=dict(complete=True,rank=rank,world_size=world,phases=phases,retained=retained,runtime=runtime,
            optimizer_attempts=experiment.attempts,
            recorded_benchmark_gpu=old.get('gpu'),gpu_matches_recorded_benchmark=gpu==old.get('gpu') if 'gpu' in old else None,
            original_parity=ctx.config.PARITY,elapsed_seconds=time.monotonic()-started,
            authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,changes_comparison_rules=False)
        R.all_call(lambda:P.write_result(output,f'rank_{rank}.json',rank_result),world)
        rows=R.gather(dict(rank=rank,file=f'rank_{rank}.json',sha256=P.sha(output/f'rank_{rank}.json'),
            phases=phases,retained=retained,gpu_matches_recorded_benchmark=rank_result['gpu_matches_recorded_benchmark']),world)
        report=dict(schema=P.SCHEMA,complete=True,campaign=str(campaign),campaign_sha256=plan['campaign_sha256'],ranks=rows,
            policy=P.POLICY,authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,changes_comparison_rules=False,
            note='Completion means evidence collected, not continuation approval. All changed state leaves are reported. '
            'Exact disk and immediate restore checks remain strict. Low mode avoids per-step snapshots/hooks; traced mode changes scheduling. '
            'Original allocator/kernel/prefetch history cannot be reconstructed. Retained repeats are not the lost original uninterrupted run. '
            'GPU/driver differences are reported explicitly. No test data or production submission.')
        R.root_call(lambda:P.write_result(output,'report.json',report),rank,world)
        if rank==0:print(json.dumps(report,indent=2),flush=True)
    except BaseException as exc:
        error=dict(rank=rank,error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),
            complete=False,authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,changes_comparison_rules=False)
        path=output/f'error_rank_{rank}.json'
        if not path.exists():P.write_result(output,path.name,error)
        raise
    finally:
        if experiment is not None:experiment.close()
        if dist.is_initialized():dist.destroy_process_group()


def review(output):
    output=P.canonical(output);P.load_plan(output)
    if (output/'report.json').exists():print(json.dumps(P.review(output),indent=2))
    else:
        print('No complete report. Inspect partial trial JSONs and logs; no admission.')
        if (output/'core_report.json').exists():
            print(json.dumps(P.review_core(output),indent=2))
        for error in sorted(output.glob('error_rank_*.json')):print(json.dumps(P.checked(error),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--review-only',action='store_true')
    args=parser.parse_args()
    if args.review_only:review(args.output)
    else:diagnostic(args.output)
