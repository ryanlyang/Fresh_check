#!/usr/bin/env python3
"""Frozen worker for independent SPORC frontier candidates."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_frontier_sporc.context import Context
from part_ev_frontier_sporc.config import REGISTRY
from part_ev_frontier_sporc.memory_policy import POLICY as MEMORY_POLICY


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=('inspect','prepare','benchmark','summary','review','dispatch','resume','train','evaluate','report','status','reconcile'))
    p.add_argument('--model',choices=tuple(REGISTRY));p.add_argument('--output',type=Path)
    p.add_argument('--reviewed',action='store_true');p.add_argument('--use-previous',action='store_true')
    p.add_argument('--journal');p.add_argument('--intent-phase');p.add_argument('--job')
    a=p.parse_args(argv)
    if a.phase=='inspect' and a.model is None:p.error('--model required for inspect')
    if a.phase!='inspect' and a.output is None:p.error('--output required')
    if a.use_previous and a.phase!='resume':p.error('--use-previous only for resume')
    return a


def main(a):
    if a.phase=='inspect':
        if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Inspect on SPORC x86_64 Linux')
        print(json.dumps(Context(a.model).protocol.runtime_environment()));return 0
    from part_ev_frontier_sporc.artifacts import checked
    method=checked(a.output/'launch.json')['method']
    if a.model is not None and a.model!=method:raise ValueError('Frozen method changed')
    ctx=Context(method);P=ctx.protocol;launch=P.load_launch(a.output,worker=True)
    if a.phase=='prepare':P.prepare(a.output);return 0
    if a.phase in ('review','summary'):
        row=P.review(a.output)
        if a.phase=='summary':P.write(a.output/'summary.json',P.hashed(row))
        print(json.dumps(row,indent=2));return 0 if row['passed'] else 1
    if a.phase=='dispatch':print(json.dumps(ctx.submission.dispatch(a.output,reviewed=a.reviewed),indent=2));return 0
    if a.phase=='resume':
        if not a.reviewed:raise ValueError('Reviewed explicit continuation required')
        print(json.dumps(ctx.submission.resume(a.output,use_previous=a.use_previous),indent=2));return 0
    if a.phase=='reconcile':
        if not a.reviewed:raise ValueError('Reviewed explicit reconciliation required')
        print(json.dumps(ctx.submission.reconcile(a.output,a.journal,a.intent_phase,a.job),indent=2));return 0
    if a.phase=='status':print(json.dumps(ctx.status.display(a.output),indent=2));return 0
    if a.phase=='report':print(json.dumps(ctx.engine.report(a.output,P.load_production(a.output,worker=True)),indent=2));return 0
    spec=P.load(a.output,worker=True) if a.phase=='benchmark' else P.load_production(a.output,worker=True)
    R=ctx.runtime;rank,world,device,gpu=R.setup(launch,training=a.phase!='evaluate')
    margin=3600 if a.phase=='train' else 900
    if 'SLURM_JOB_END_TIME' not in os.environ:raise ValueError('Slurm allocation end time required for safe deadline')
    remaining=float(os.environ['SLURM_JOB_END_TIME'])-time.time()-margin
    if remaining<=0:raise TimeoutError('Allocation has no remaining safe compute window')
    R.DEADLINE=time.monotonic()+remaining
    try:
        if a.phase=='benchmark':ctx.benchmark.run(a.output,spec,launch,device,rank,world,gpu)
        else:
            expected=spec['runtime']
            observed=dict(platform='sporc',resources=ctx.config.RESOURCES,world_size=2,gpu=gpu,global_batch=512,
                tf32=False,cudnn_benchmark=False,memory_lifecycle=MEMORY_POLICY,
                nccl_environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
            if observed!=expected:raise ValueError('GPU/driver/precision/DDP environment differs from admission')
            P.check_storage(launch,production=True)
            if a.phase=='train':return ctx.engine.train(a.output,spec,device,rank,world)
            ctx.engine.evaluate(a.output,spec,device)
        return 0
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':
    args=parse()
    if args.phase not in ('benchmark','train','evaluate'):os.environ['CUDA_VISIBLE_DEVICES']=''
    raise SystemExit(main(args))
