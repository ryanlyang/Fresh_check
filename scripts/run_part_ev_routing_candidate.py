#!/usr/bin/env python3
"""Bootstrap the passed backend before importing any scientific packages."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

CONTROLLER=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CONTROLLER))
from part_ev_routing_candidate import protocol as P


def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',required=True,choices=('inspect','dispatch','review','status','resume','train','evaluate','report'))
    parser.add_argument('--benchmark',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--reviewed',action='store_true')
    args=parser.parse_args(argv)
    if args.phase=='inspect' and args.benchmark is None:parser.error('Inspect requires --benchmark')
    if args.phase!='inspect' and args.output is None:parser.error('Frozen --output required')
    if args.phase!='inspect' and args.benchmark is not None:parser.error('Use the frozen benchmark path')
    return args


def main(args):
    from part_ev_routing_candidate import backend as B
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Use SPORC x86_64 Linux')
    if args.phase=='status':
        P.load_launch(args.output)
        from part_ev_routing_candidate.reporting import status
        print(json.dumps(status(args.output),indent=2));return 0
    launch=None if args.phase=='inspect' else P.load_launch(args.output)
    benchmark=args.benchmark if launch is None else Path(launch['benchmark'])
    backend=B.bootstrap(benchmark,CONTROLLER)
    evidence,prepared=B.inspect_benchmark(benchmark,backend)
    if args.phase=='inspect':print(json.dumps(evidence));return 0
    if (CONTROLLER!=args.output/'source' or Path(sys.executable).resolve()!=Path(launch['python']).resolve()):
        raise ValueError('Use the frozen routing-only controller and admitted interpreter')
    spec=B.production_spec(launch,evidence,prepared)
    from part_ev_routing_candidate import submission as S
    if args.phase=='review':
        print(json.dumps(dict(passed=True,production_arms=['routing'],authorizes_control_training=False,
            recommendation=evidence['candidate_recommendation'],benchmark=str(benchmark)),indent=2));return 0
    if args.phase=='dispatch':
        print(json.dumps(S.dispatch(args.output,launch,spec,backend),indent=2));return 0
    if P.checked(args.output/'production.json')!=spec:raise ValueError('Production admission/evidence changed')
    if P.read(S.owner_path(launch))!=S.owner(launch,spec):raise ValueError('Production owner changed')
    engine=B.bind_engine(backend.E,B.artifact_protocol(args.output,spec,backend))
    if args.phase=='resume':
        if not args.reviewed:raise ValueError('Explicit reviewed recovery required')
        print(json.dumps(S.resume(args.output,launch,spec,backend,engine),indent=2));return 0
    if args.phase=='report':
        from part_ev_routing_candidate.reporting import report
        print(json.dumps(report(args.output,spec,engine,backend),indent=2));return 0
    R=backend.R;rank,world,device,gpu=R.setup(launch,training=args.phase=='train')
    try:
        engine.verify_runtime(spec,gpu);P.storage(args.output)
        if 'SLURM_JOB_END_TIME' in os.environ:
            R.DEADLINE=time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-backend.C.POLICY['shutdown_margin'])
        if args.phase=='train':engine.train(args.output,spec,'routing',device,rank,world)
        else:engine.evaluate(args.output,spec,'routing',device)
    finally:
        import torch.distributed as dist
        if world>1 and dist.is_initialized():dist.destroy_process_group()
    return 0


if __name__=='__main__':raise SystemExit(main(parse()))
