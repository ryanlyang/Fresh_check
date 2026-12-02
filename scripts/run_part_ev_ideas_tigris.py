#!/usr/bin/env python3
"""Frozen Tigris worker; production is candidate-only and evidence-gated."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_ideas_tigris.config import REGISTRY,RESOURCES
from part_ev_ideas_tigris.context import Context


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=('inspect','prepare','benchmark','summary','review','dispatch','resume','train','evaluate','report','status'))
    p.add_argument('--output',type=Path);p.add_argument('--model',choices=tuple(REGISTRY))
    p.add_argument('--arm',choices=('candidate',));p.add_argument('--reviewed',action='store_true')
    a=p.parse_args(argv)
    if a.phase=='inspect':
        if a.model is None:p.error('Inspect requires --model')
    elif a.output is None:p.error('Frozen --output required')
    if a.phase in ('train','evaluate','resume') and a.arm!='candidate':p.error('Explicit --arm candidate required')
    return a


def main(a):
    if a.phase=='inspect':
        if platform.system()!='Linux' or platform.machine()!=RESOURCES['machine']:
            raise ValueError('Use the existing Tigris aarch64 Linux interpreter')
        ctx=Context(a.model);P=ctx.protocol
        # CPU-only structural inspection under the chosen existing environment.
        model=ctx.model.build_model('candidate')
        if sum(p.numel() for p in model.parameters())!=ctx.config.COUNTS['candidate']:raise ValueError('Model inventory changed')
        P.attention_identity()
        print(json.dumps(P.runtime_environment()));return 0
    from part_ev_fullscale.protocol import read_json
    method=read_json(a.output/'launch.json')['method']
    if a.model is not None and a.model!=method:raise ValueError('Use the frozen model selection')
    ctx=Context(method);P=ctx.protocol;launch=P.load_launch(a.output,worker=True)
    if a.phase=='prepare':P.prepare(a.output);return 0
    if a.phase in ('summary','review'):
        result=P.review(a.output)
        if a.phase=='summary':P.write(a.output/'summary.json',P.hashed(result))
        print(json.dumps(result,indent=2));return 0 if result['passed'] else 1
    if a.phase=='dispatch':
        print(json.dumps(ctx.submission.dispatch(a.output,reviewed=a.reviewed),indent=2));return 0
    if a.phase=='resume':
        if not a.reviewed:raise ValueError('Explicit reviewed recovery authority required')
        print(json.dumps(ctx.submission.resume(a.output,a.arm),indent=2));return 0
    if a.phase=='status':print(json.dumps(ctx.status.display(a.output),indent=2));return 0
    if a.phase=='report':
        print(json.dumps(ctx.engine.report(a.output,P.load_production(a.output,worker=True)),indent=2));return 0
    R=ctx.runtime
    spec=P.load(a.output,worker=True) if a.phase=='benchmark' else P.load_production(a.output,worker=True)
    rank,world,device,gpu=R.setup(launch,training=a.phase!='evaluate')
    try:
        if 'SLURM_JOB_END_TIME' in os.environ:
            R.DEADLINE=time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-ctx.config.POLICY['shutdown_margin'])
        if a.phase=='benchmark':ctx.benchmark.run(a.output,spec,launch,device,rank,world,gpu)
        else:
            ctx.engine.verify_runtime(spec,gpu);P.check_storage(launch,production=True)
            if a.phase=='train':ctx.engine.train(a.output,spec,a.arm,device,rank,world)
            else:ctx.engine.evaluate(a.output,spec,a.arm,device)
    finally:
        import torch.distributed as dist
        if world>1 and dist.is_initialized():dist.destroy_process_group()
    return 0


if __name__=='__main__':raise SystemExit(main(parse()))
