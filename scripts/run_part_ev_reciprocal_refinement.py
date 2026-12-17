#!/usr/bin/env python3
"""Frozen independent reciprocal energy refinement worker. CPU phases do not request a GPU."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_tigris_direct import pipeline as direct
from part_ev_reciprocal_refinement import protocol as P
from part_ev_reciprocal_refinement.config import POLICY

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=('inspect','prepare','benchmark','summary','review',
        'dispatch','resume','train','evaluate','report','status','reconcile','repair','complete'))
    p.add_argument('--output',type=Path);p.add_argument('--reviewed',action='store_true')
    p.add_argument('--use-previous',action='store_true')
    p.add_argument('--journal');p.add_argument('--intent-phase');p.add_argument('--job')
    a=p.parse_args(argv)
    if a.phase!='inspect' and a.output is None:p.error('--output required')
    if a.use_previous and a.phase!='resume':p.error('--use-previous only for resume')
    return a

def main(args):
    if args.phase=='inspect':
        if platform.system()!='Linux' or platform.machine()!='aarch64':raise ValueError('Inspect on Tigris')
        print(json.dumps(P.runtime_environment()));return 0
    launch=P.load_launch(args.output,worker=True)
    unmeasured=direct.enabled(launch)
    if unmeasured and (args.phase in ('benchmark','summary') or args.phase.startswith('train_')):
        raise ValueError('Phase unavailable for direct 20-day training')
    if args.phase=='prepare':P.prepare(args.output);return 0
    if args.phase in ('review','summary'):
        result=P.review(args.output)
        if args.phase=='summary':P.write(args.output/'summary.json',P.hashed(result))
        print(json.dumps(result,indent=2));return 0 if result['passed'] or (unmeasured and result['preparation_verified']) else 1
    if args.phase=='dispatch':
        from part_ev_reciprocal_refinement.submission import dispatch
        print(json.dumps(dispatch(args.output,reviewed=args.reviewed),indent=2));return 0
    if args.phase=='reconcile':
        if not args.reviewed:raise ValueError('Reviewed reconciliation required')
        from part_ev_reciprocal_refinement.submission import reconcile
        print(json.dumps(reconcile(args.output,args.journal,args.intent_phase,args.job),indent=2));return 0
    if args.phase=='repair':
        if not args.reviewed:raise ValueError('Reviewed initial-pipeline repair required')
        from part_ev_reciprocal_refinement.submission import finish_pipeline
        print(json.dumps(finish_pipeline(args.output,launch,reviewed=True),indent=2));return 0
    if args.phase=='resume':
        if not args.reviewed:raise ValueError('Reviewed explicit resume required')
        from part_ev_reciprocal_refinement.submission import resume
        print(json.dumps(resume(args.output,use_previous=args.use_previous),indent=2));return 0
    if args.phase=='status':
        from part_ev_reciprocal_refinement.status import display
        result=display(args.output)
        if unmeasured:
            result.update(direct_training=direct.policy(),current_admission=dict(
                reconstructed=False,benchmark_admitted=False,note=direct.NOTICE))
        print(json.dumps(result,indent=2));return 0
    if args.phase=='complete':
        from part_ev_reciprocal_refinement.engine import audit_training
        from part_ev_reciprocal_refinement.submission import authenticate_worker
        plan=P.load_production(args.output,worker=True);authenticate_worker(args.output,launch,plan,args.phase)
        done,_=audit_training(args.output,plan)
        print(json.dumps(dict(complete=True,step=done['state']['step'])));return 0
    if args.phase=='report':
        from part_ev_reciprocal_refinement.engine import report
        from part_ev_reciprocal_refinement.submission import authenticate_worker
        plan=P.load_production(args.output,worker=True);authenticate_worker(args.output,launch,plan,args.phase)
        print(json.dumps(report(args.output,plan),indent=2));return 0
    from part_ev_reciprocal_refinement import runtime as R
    if unmeasured and args.phase=='train':
        from part_ev_reciprocal_refinement import submission
        spec=direct.worker_request(P,args.output)
    else:
        spec=P.load(args.output,worker=True) if args.phase=='benchmark' else P.load_production(args.output,worker=True)
    from part_ev_reciprocal_refinement.submission import authenticate_worker
    authenticate_worker(args.output,launch,None if args.phase=='benchmark' else spec,args.phase)
    device,runtime=R.setup(launch)
    if unmeasured and args.phase=='train':
        spec=direct.bind_runtime(submission,args.output,spec,runtime)
    if 'SLURM_JOB_END_TIME' not in os.environ:raise ValueError('Cannot establish actual allocation end time for measured safe shutdown')
    if 'SLURM_JOB_END_TIME' in os.environ:
        margin=max(POLICY['shutdown_margin'],spec.get('recommendation',{}).get('shutdown_margin_seconds',0))
        R.DEADLINE=time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-margin)
    if args.phase=='benchmark':
        from part_ev_reciprocal_refinement.benchmark import run
        run(args.output,spec,launch,device,runtime)
    else:
        if runtime!=spec['runtime']:raise ValueError('Observed GPU/driver/precision runtime differs from admission')
        P.check_storage(launch,production=True)
        from part_ev_reciprocal_refinement import engine
        if args.phase=='train' or args.phase.startswith('train_'):
            from part_ev_reciprocal_refinement.submission import enter_segment,record_stop
            R.ATTEMPT_LIMIT=enter_segment(args.output,spec,args.phase)
            try:engine.train(args.output,spec,device)
            except SystemExit as error:
                if error.code==75:record_stop(args.output,spec,args.phase)
                raise
        else:engine.evaluate(args.output,spec,device)
    return 0

if __name__=='__main__':
    args=parse()
    if args.phase not in ('benchmark','train','evaluate') and not args.phase.startswith('train_'):
        os.environ['CUDA_VISIBLE_DEVICES']=''  # CPU controllers never touch an unallocated GPU.
    raise SystemExit(main(args))
