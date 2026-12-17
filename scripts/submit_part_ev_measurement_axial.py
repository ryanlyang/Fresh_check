#!/usr/bin/env python3
"""Plan/queue the independent one-GH200 measurement-axial candidate."""
import argparse
import json
from pathlib import Path
import platform
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_tigris_direct import pipeline as direct
from part_ev_measurement_axial import protocol as P,submission as S
from part_ev_measurement_axial.frozen_route import load as frozen_launch
from part_ev_measurement_axial.config import (SCHEMA,SCIENCE,COUNTS,TASK,PLATFORM,POLICY,MINUTES,
                                      DEFAULT_ALLOCATION_HOURS,AMP_GRADIENT_POLICY,science_hash,budget)

ROOT=Path(__file__).resolve().parents[1]

def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--skip-benchmark',action='store_true',
        help='Fresh direct pipeline only. Request one unbenchmarked 20-day training allocation and 24 hours for evaluation.')
    parser.add_argument('--mode',required=True,choices=('plan','pipeline','review','dispatch','resume','status','reconcile','repair'))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--platform',choices=('tigris',))
    parser.add_argument('--data',type=Path,default=Path('/home/ryreu/atlas/datasets/JetClass'))
    parser.add_argument('--python');parser.add_argument('--account',default='reu-aisocial')
    parser.add_argument('--qos',help='Optional explicit live QoS; otherwise resolve the authenticated account default on Tigris')
    parser.add_argument('--max-train-hours',type=int,
        help='Required reviewed aggregate training ceiling for a benchmark pipeline. Optional for direct training.')
    parser.add_argument('--allocation-hours',type=int,default=DEFAULT_ALLOCATION_HOURS,
        help='Optional shorter per-job ceiling. Omit for benchmark-recommended production walltime within live scheduler limits and the reviewed aggregate budget; no five-day default.')
    parser.add_argument('--max-evaluate-hours',type=int,default=24)
    parser.add_argument('--reviewed',action='store_true')
    parser.add_argument('--use-previous',action='store_true')
    parser.add_argument('--journal');parser.add_argument('--phase');parser.add_argument('--job')
    args=parser.parse_args(argv)
    if args.skip_benchmark and args.mode not in ('plan','pipeline'):
        parser.error('--skip-benchmark applies only to a new plan or pipeline')
    if args.mode in ('pipeline','dispatch','resume','reconcile','repair') and not args.reviewed:parser.error('Explicit --reviewed authority required')
    if args.mode=='reconcile' and not all((args.journal,args.phase,args.job)):parser.error('Reconcile requires --journal --phase --job')
    if args.mode!='reconcile' and any((args.journal,args.phase,args.job)):parser.error('Reconciliation arguments only for reconcile')
    if args.use_previous and args.mode!='resume':parser.error('--use-previous only with reviewed resume')
    if not args.skip_benchmark and args.mode in ('plan','pipeline') and (args.max_train_hours is None or args.max_train_hours<1):parser.error('New pipeline/plan requires explicit --max-train-hours reviewed aggregate ceiling')
    if args.max_evaluate_hours<1 or (args.allocation_hours is not None and args.allocation_hours<1):parser.error('Positive reviewed cost/allocation ceilings required')
    if args.mode in ('review','dispatch','resume','status','reconcile','repair') and (args.platform or args.python):
        parser.error('Use frozen --output without replacement platform/interpreter')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',args.account):parser.error('Invalid account name')
    if args.qos is not None and not re.fullmatch(r'[A-Za-z0-9_.-]+',args.qos):parser.error('Invalid QoS name')
    args.output=args.output.resolve()
    return args

def proposal(args,*,inspect_environment=True):
    if args.output.parent!=ROOT/'checkpoints/part_ev_measurement_axial':raise ValueError('Use an owned output under checkpoints/part_ev_measurement_axial')
    P.locked_data_config_sha256((ROOT/'particle_transformer/data/JetClass/JetClass_full.yaml').read_bytes())
    python=str(Path(args.python or PLATFORM['python']).resolve())
    on_target=platform.system()=='Linux' and platform.machine()=='aarch64'
    env=None
    if inspect_environment and on_target:
        if Path(python).resolve()!=Path(PLATFORM['python']).resolve():raise ValueError('Use the existing specified Tigris environment')
        text=S.command([python,'-B',ROOT/'scripts/run_part_ev_measurement_axial.py','--phase','inspect'],
                       env=S.environment(python,ROOT))
        env=json.loads(text)
    qos=S.resolve_qos(args.account,args.qos) if inspect_environment and on_target else None
    return direct.configure(args,dict(schema=SCHEMA,science_sha256=science_hash(),repo=str(ROOT),output=str(args.output),
        platform='tigris',resources=PLATFORM,policy=POLICY,tasks=[TASK],python=python,environment=env,
        data=str(args.data.resolve()),account=args.account,qos=qos['qos'] if qos else args.qos,qos_preflight=qos,auto_production=True,
        max_train_hours=args.max_train_hours,max_evaluate_hours=args.max_evaluate_hours,
        allocation_limit_hours=args.allocation_hours,
        single_training_allocation=False,allow_segmented=True,max_continuations=8,
        storage_policy='owned_remaining_plus_reserve_v1',reservation_bytes=budget()))

def launch(args):
    if args.mode in ('review','dispatch','resume','status','reconcile','repair'):
        saved=frozen_launch(args.output,platform='tigris')
        command=[saved['python'],'-B',args.output/'source/scripts/run_part_ev_measurement_axial.py',
                 '--phase',args.mode,'--output',args.output]
        if args.reviewed:command.append('--reviewed')
        if args.use_previous:command.append('--use-previous')
        if args.mode=='reconcile':command+=['--journal',args.journal,'--intent-phase',args.phase,'--job',args.job]
        print(S.command(command,env=S.environment(saved['python'],args.output/'source')));return
    intended=proposal(args)
    preview=dict(science=SCIENCE,amp_gradient_policy=AMP_GRADIENT_POLICY,parameters=COUNTS['candidate'],tasks=[TASK],resources=PLATFORM,
        output=str(args.output),data=intended['data'],commit=S.command(['git','-C',ROOT,'rev-parse','HEAD']),
        phases_minutes=MINUTES,automatic_production=True,full_trainings=1,
        prospective_required_gib=(budget()+POLICY['reserve_bytes'])/2**30,
        currently_available_gib=S.shutil.disk_usage(ROOT).free/2**30,
        dirty_relevant_source=S.dirty_relevant(ROOT),environment_checked=intended['environment'] is not None,
        requested_allocation_limit_hours=intended['allocation_limit_hours'],
        single_training_allocation=intended['single_training_allocation'],
        aggregate_train_cost_limit_hours=intended['max_train_hours'],
        note='Full batch-512 1M-attempt/50-check candidate; disposable native benchmark is not a full control.')
    preview.update(direct.preview(intended,MINUTES))
    print(json.dumps(preview,indent=2))
    if args.mode=='plan':
        print('Read-only. No files/jobs changed. Run reviewed pipeline on Tigris.');return
    if intended['environment'] is None:raise ValueError('Queue on Linux aarch64 Tigris with its existing interpreter')
    phases=direct.phases(intended)
    intended['allocation_limit_hours']=S.allocation_limit(intended)
    direct.check_limits(intended)
    with P.file_lock(ROOT/'checkpoints/part_ev_measurement_axial/.submission.lock',blocking=False):
        P.check_storage(intended)
        # Validate live account/QoS/resources with the existing live wrapper,
        # before any real submission. Workers themselves will use frozen source.
        previews=[S.request(args.output,intended,p,script=ROOT/'sbatch/run_part_ev_measurement_axial.sh') for p in phases]
        S.preflight(args.output,intended,previews)
        frozen=S.freeze(ROOT,args.output,intended)
        print(json.dumps(S.finish_pipeline(args.output,frozen),indent=2))
    print('Campaign:',args.output)
    print(direct.NOTICE if direct.enabled(intended) else 'Benchmark-gated candidate production authorized.')
    print('Existing campaigns, queues, environments and data unchanged.')

if __name__=='__main__':launch(parse())
