#!/usr/bin/env python3
"""Independent Tigris duplicates; never changes queued Tigris campaigns."""
import argparse
import json
from pathlib import Path
import platform
import re
import sys
import shutil
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_ideas_tigris.context import Context
from part_ev_ideas_tigris.config import REGISTRY,RESOURCES
ROOT=Path(__file__).resolve().parents[1]


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=('plan','benchmark','pipeline','review','dispatch','resume','status'))
    p.add_argument('--model',choices=tuple(REGISTRY))
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--data',type=Path,default=Path('/home/ryreu/atlas/datasets/JetClass'))
    p.add_argument('--python');p.add_argument('--account',default='reu-aisocial')
    p.add_argument('--max-train-hours',type=int,default=480)
    p.add_argument('--max-evaluate-hours',type=int,default=24)
    p.add_argument('--reviewed',action='store_true')
    a=p.parse_args(argv)
    fresh=a.mode in ('plan','benchmark','pipeline')
    if fresh and a.model is None:p.error('Fresh launch requires --model')
    if not fresh and (a.model is not None or a.python is not None):p.error('Use only the frozen --output, not replacement model/interpreter')
    if a.mode in ('pipeline','dispatch','resume') and not a.reviewed:p.error('Explicit --reviewed authority required')
    if not 1<=a.max_train_hours<=480 or not 1<=a.max_evaluate_hours<=24:p.error('Invalid resource ceiling')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.account):p.error('Invalid account')
    base=ROOT/'checkpoints/part_ev_ideas_tigris'
    if not a.output.is_absolute() or a.output.absolute()!=a.output.resolve() or a.output.parent!=base:
        p.error('Output must be a canonical direct child of '+str(base))
    if fresh and a.python is None:a.python=RESOURCES['python']
    return a


def launch(a):
    if a.mode in ('review','dispatch','resume','status'):
        from part_ev_fullscale.protocol import read_json
        ctx=Context(read_json(a.output/'launch.json')['method']);P,S=ctx.protocol,ctx.submission
        saved=P.load_launch(a.output)
        argv=[saved['python'],'-B',a.output/'source/scripts/run_part_ev_ideas_tigris.py','--phase',a.mode,'--output',a.output]
        if a.mode=='resume':argv+=['--arm','candidate']
        if a.reviewed:argv+=['--reviewed']
        print(S.command(argv,env=S.environment(saved['python'],'tigris')));return
    ctx=Context(a.model);cfg=ctx.config;P,S=ctx.protocol,ctx.submission
    plan=dict(method=a.model,platform='tigris',candidate=cfg.TASKS[1],parameters=cfg.COUNTS,
        schedule='1M attempts, 50 checks, fresh seed 101, original Ranger',
        resources=RESOURCES,phases_minutes=S.MINUTES,full_trainings=1,
        control_policy='disposable benchmark reference only; no control production',
        auto_production=a.mode=='pipeline',prospective_budget_gib=(cfg.campaign_budget()+cfg.POLICY['reserve_bytes'])/2**30,
        storage_policy=cfg.STORAGE_POLICY,other_campaign_reservations='advisory_only')
    ancestor=a.output
    while not ancestor.exists():ancestor=ancestor.parent
    plan['currently_available_gib']=shutil.disk_usage(ancestor).free/2**30
    try:
        plan['source_commit']=S.command(['git','-C',ROOT,'rev-parse','HEAD'])
        plan['source_dirty']=bool(S.command(['git','-C',ROOT,'status','--porcelain','--untracked-files=all']))
    except (OSError,subprocess.CalledProcessError):plan['source_commit']='unavailable'
    print(json.dumps(plan,indent=2))
    if a.mode=='plan':print('Read-only. No files or jobs changed.');return
    if platform.system()!='Linux' or platform.machine()!=RESOURCES['machine']:
        raise ValueError('Submit on Tigris aarch64 Linux, not SPORC/x86_64')
    if not Path(a.python).is_absolute() or not Path(a.python).is_file():raise ValueError('Missing absolute Tigris Python')
    if not a.data.is_absolute() or a.data.absolute()!=a.data.resolve():raise ValueError('Canonical absolute dataset root required')
    if a.output.exists():raise FileExistsError('Use a fresh output; inspect old journal before retry')
    admission=json.loads(S.command([a.python,'-B',ROOT/'scripts/run_part_ev_ideas_tigris.py','--phase','inspect','--model',a.model],
        env=S.environment(a.python,'tigris')))
    proposal=dict(schema=cfg.SCHEMA,method=a.model,science_sha256=cfg.science_hash(),platform='tigris',
        output=str(a.output),repo=str(ROOT),python=str(Path(a.python).resolve()),data=str(a.data),account=a.account,
        resources=cfg.PLATFORMS['tigris'],tasks=cfg.TASKS,policy=cfg.POLICY,environment=admission,
        production_arms=['candidate'],auto_production=a.mode=='pipeline',
        reservation_bytes=cfg.campaign_budget() if a.mode=='pipeline' else cfg.POLICY['benchmark_bytes'],
        storage_policy=cfg.STORAGE_POLICY,max_train_hours=a.max_train_hours,max_evaluate_hours=a.max_evaluate_hours)
    with S.locks(ROOT,a.output.parent):
        P.check_storage(proposal)
        phases=['prepare','benchmark','summary']+(['dispatch'] if a.mode=='pipeline' else [])
        S.preflight(a.output,proposal,[S.request(a.output,proposal,p,script=ROOT/'sbatch/run_part_ev_ideas_tigris.sh') for p in phases])
        frozen=S.freeze(ROOT,a.output,proposal);previous=None
        for phase in phases:
            dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
            previous=S.submit_one(a.output,frozen,phase,prefix='pipeline',dependency=dependency)
    print('Campaign:',a.output)
    print('Benchmark-gated candidate-only production authorized.' if a.mode=='pipeline' else 'Benchmarks only; production needs a separate reviewed dispatch.')
    print('No existing SPORC or Tigris jobs, campaigns, environments or datasets changed; no automatic duplicate cancellation.')


if __name__=='__main__':launch(parse())
