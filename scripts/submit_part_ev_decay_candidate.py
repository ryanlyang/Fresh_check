#!/usr/bin/env python3
"""Attach candidate-only decay production after an existing Tigris summary."""
import argparse
import json
from pathlib import Path
import platform
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_decay_candidate import protocol as P,submission as S

ROOT=Path(__file__).resolve().parents[1]


def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('plan','attach','dispatch','review','status','resume'))
    parser.add_argument('--benchmark',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--summary-job')
    parser.add_argument('--reviewed',action='store_true');args=parser.parse_args(argv)
    if args.mode in ('attach','dispatch','resume') and not args.reviewed:parser.error('Explicit --reviewed required')
    if (args.mode in ('plan','attach'))!=(args.benchmark is not None):parser.error('Use --benchmark only for a fresh plan/attachment')
    if (args.mode in ('plan','attach'))!=(args.summary_job is not None):parser.error('Use --summary-job only for a fresh plan/attachment')
    if args.summary_job and not re.fullmatch(r'[1-9][0-9]*',args.summary_job):parser.error('Invalid summary job ID')
    try:
        P.canonical(args.output)
        if args.output.parent!=ROOT/'checkpoints/part_ev_decay_candidate':raise ValueError('Wrong output registry')
        if args.benchmark:P.locations(ROOT,args.benchmark,args.output)
    except ValueError as exc:parser.error(str(exc))
    return args


def launch(args):
    if args.mode in ('dispatch','review','status','resume'):
        saved=P.load_launch(args.output)
        argv=[saved['python'],'-B',args.output/'source/scripts/run_part_ev_decay_candidate.py',
            '--phase',args.mode,'--output',args.output]
        if args.reviewed:argv.append('--reviewed')
        print(S.command(argv,env=S.environment(saved['python'])));return
    if platform.system()!='Linux' or platform.machine()!='aarch64':raise ValueError('Run on Tigris aarch64 Linux')
    legacy=P.checked(args.benchmark/'launch.json')
    if legacy.get('platform')!='tigris' or legacy.get('resources')!=P.RESOURCES:raise ValueError('Prepared one-GH200 Tigris decay benchmark required')
    python=legacy['python']
    if not Path(python).is_file() or not Path(python).is_absolute():raise ValueError('Missing admitted Tigris interpreter')
    evidence=json.loads(S.command([python,'-B',ROOT/'scripts/run_part_ev_decay_candidate.py',
        '--phase','inspect','--benchmark',args.benchmark,'--summary-job',args.summary_job],env=S.environment(python)))
    if evidence['repo']!=str(ROOT) or evidence['benchmark']!=str(args.benchmark):raise ValueError('Foreign benchmark repository/path')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',evidence['account']):raise ValueError('Invalid admitted account')
    print(json.dumps(dict(benchmark=str(args.benchmark),output=str(args.output),
        production_arms=['decay'],new_control_training=False,resources=P.RESOURCES,
        dependency='afterok:'+args.summary_job,dispatch_minutes=30,
        production_walltime='measured only after benchmark admission',prospective_budget_gib=(P.budget()+P.RESERVE)/2**30),indent=2),flush=True)
    if args.mode=='plan':print('Read-only. No files/jobs changed; no GPU benchmark rerun.');return
    if args.output.exists():raise FileExistsError('Fresh output required; inspect previous submission journal')
    proposal=dict(schema=P.SCHEMA,platform='tigris',output=str(args.output),repo=str(ROOT),benchmark=str(args.benchmark),
        python=python,account=evidence['account'],resources=P.RESOURCES,task=P.TASK,production_arms=['decay'],
        authorizes_control_training=False,reviewed=True,pending=evidence,summary_job=args.summary_job)
    # No Slurm submission happens until the frozen worker revalidates evidence,
    # legacy ownership, live limits and storage under cooperating registry locks.
    S.freeze(ROOT,args.output,proposal)
    print(S.command([python,'-B',args.output/'source/scripts/run_part_ev_decay_candidate.py',
        '--phase','attach','--output',args.output],env=S.environment(python)))
    print('Follow-up attached to the existing summary. Only decay production may be queued after raw-evidence admission. No benchmark rerun or full control training.')


if __name__=='__main__':launch(parse())
