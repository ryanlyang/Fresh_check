#!/usr/bin/env python3
"""Dispatch only routing from a passed frozen SPORC benchmark; no GPU rerun."""
import argparse
import json
from pathlib import Path
import platform
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_routing_candidate import protocol as P,submission as S

ROOT=Path(__file__).resolve().parents[1]


def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('plan','submit','dispatch','review','status','resume'))
    parser.add_argument('--benchmark',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reviewed',action='store_true');args=parser.parse_args(argv)
    if args.mode in ('submit','dispatch','resume') and not args.reviewed:parser.error('Explicit --reviewed required')
    if (args.mode in ('plan','submit'))!=(args.benchmark is not None):parser.error('Use --benchmark only for a fresh plan/submission')
    try:
        P.canonical(args.output)
        if args.output.parent!=ROOT/'checkpoints/part_ev_routing_candidate':raise ValueError('Wrong output registry')
        if args.benchmark:P.locations(ROOT,args.benchmark,args.output)
    except ValueError as exc:parser.error(str(exc))
    return args


def launch(args):
    if args.mode in ('dispatch','review','status','resume'):
        saved=P.load_launch(args.output)
        argv=[saved['python'],'-B',args.output/'source/scripts/run_part_ev_routing_candidate.py',
            '--phase',args.mode,'--output',args.output]
        if args.reviewed:argv.append('--reviewed')
        print(S.command(argv,env=S.environment(saved['python'])));return
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Run on SPORC x86_64 Linux')
    legacy=P.checked(args.benchmark/'launch.json')
    if legacy.get('platform')!='sporc' or legacy.get('resources')!=P.RESOURCES:raise ValueError('Passed two-A100 SPORC routing benchmark required')
    python=legacy['python']
    if not Path(python).is_file() or not Path(python).is_absolute():raise ValueError('Missing admitted SPORC interpreter')
    evidence=json.loads(S.command([python,'-B',ROOT/'scripts/run_part_ev_routing_candidate.py',
        '--phase','inspect','--benchmark',args.benchmark],env=S.environment(python)))
    if evidence['repo']!=str(ROOT) or evidence['benchmark']!=str(args.benchmark):raise ValueError('Foreign benchmark repository/path')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',evidence['account']):raise ValueError('Invalid admitted account')
    print(json.dumps(dict(benchmark=str(args.benchmark),output=str(args.output),
        production_arms=['routing'],new_control_training=False,resources=P.RESOURCES,
        recommendation=evidence['candidate_recommendation'],prospective_budget_gib=(P.budget()+P.RESERVE)/2**30),indent=2),flush=True)
    if args.mode=='plan':print('Read-only. No files/jobs changed; no GPU benchmark rerun.');return
    if args.output.exists():raise FileExistsError('Fresh output required; inspect previous submission journal')
    proposal=dict(schema=P.SCHEMA,platform='sporc',output=str(args.output),repo=str(ROOT),benchmark=str(args.benchmark),
        python=python,account=evidence['account'],resources=P.RESOURCES,task=P.TASK,production_arms=['routing'],
        authorizes_control_training=False,reviewed=True,evidence=evidence)
    # No Slurm submission happens until the frozen worker revalidates evidence,
    # legacy ownership, live limits and storage under cooperating registry locks.
    S.freeze(ROOT,args.output,proposal)
    print(S.command([python,'-B',args.output/'source/scripts/run_part_ev_routing_candidate.py',
        '--phase','dispatch','--output',args.output],env=S.environment(python)))
    print('Only routing train -> evaluate -> report submitted. Passed benchmark files and other jobs unchanged.')


if __name__=='__main__':launch(parse())
