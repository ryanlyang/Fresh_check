#!/usr/bin/env python3
"""Plan/queue the independent two-A100 relational-template candidate."""
import argparse
import json
from pathlib import Path
import platform
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_relational_compiled_sporc import protocol as P,submission as S
from part_ev_relational_compiled_sporc.config import (SCHEMA,SCIENCE,COUNTS,TASK,PLATFORM,POLICY,MINUTES,
                                      DEFAULT_ALLOCATION_HOURS,science_hash,budget)

ROOT=Path(__file__).resolve().parents[1]

def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('plan','benchmark','pipeline','review','dispatch','resume','maintenance-plan','status','reconcile','repair'))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--platform',choices=('sporc',))
    parser.add_argument('--data',type=Path,default=Path('/home/ryreu/atlas/datasets/JetClass'))
    parser.add_argument('--python');parser.add_argument('--account',default='reu-aisocial')
    parser.add_argument('--max-train-hours',type=int,default=960,
        help='Reviewed aggregate training cost ceiling; does not set each job walltime (default: 960 hours; maximum 40 days).')
    parser.add_argument('--allocation-hours',type=int,default=DEFAULT_ALLOCATION_HOURS,
        help='Maximum walltime per allocation; default 480 hours (20 days). Measured requests may be shorter; longer training uses bounded continuation.')
    parser.add_argument('--first-allocation-hours',type=int,
        help='Separate first-training request in hours; dispatch queues only that job, then waits for reviewed resume. Later jobs retain --allocation-hours.')
    parser.add_argument('--max-evaluate-hours',type=int,default=24)
    parser.add_argument('--reviewed',action='store_true')
    parser.add_argument('--use-previous',action='store_true')
    parser.add_argument('--resume-allocation-hours',type=int,
        help='Reviewed shorter per-job ceiling for this recovery only; never increases the frozen 20-day/40-day limits.')
    parser.add_argument('--maintenance-buffer-hours',type=int,
        help='For resume, calculate a shorter allocation cap from the next live A100 maintenance reservation. '
             'maintenance-plan previews it without submission (default buffer for that preview: 12 hours).')
    parser.add_argument('--journal');parser.add_argument('--phase');parser.add_argument('--job')
    args=parser.parse_args(argv)
    if args.mode in ('pipeline','dispatch','resume','reconcile','repair') and not args.reviewed:parser.error('Explicit --reviewed authority required')
    if args.mode=='reconcile' and not all((args.journal,args.phase,args.job)):parser.error('Reconcile requires --journal --phase --job')
    if args.mode!='reconcile' and any((args.journal,args.phase,args.job)):parser.error('Reconciliation arguments only for reconcile')
    if args.use_previous and args.mode!='resume':parser.error('--use-previous only with reviewed resume')
    if args.resume_allocation_hours is not None and (args.mode not in ('resume','maintenance-plan') or not 1<=args.resume_allocation_hours<=480):
        parser.error('--resume-allocation-hours requires resume/maintenance-plan and must be within 1..480')
    if args.maintenance_buffer_hours is not None and (args.mode not in ('resume','maintenance-plan') or args.maintenance_buffer_hours<1):
        parser.error('--maintenance-buffer-hours requires resume/maintenance-plan and must be positive')
    if args.first_allocation_hours is not None and (args.mode not in ('plan','benchmark','pipeline')
            or not 1<=args.first_allocation_hours<=min(args.allocation_hours,args.max_train_hours)):
        parser.error('--first-allocation-hours is a fresh-campaign choice within the per-job ceiling')
    if args.max_train_hours<1 or args.max_evaluate_hours<1 or (args.allocation_hours is not None and args.allocation_hours<1):parser.error('Positive reviewed cost/allocation ceilings required')
    if args.mode in ('review','dispatch','resume','maintenance-plan','status','reconcile','repair') and (args.platform or args.python):
        parser.error('Use frozen --output without replacement platform/interpreter')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',args.account):parser.error('Invalid account name')
    if args.allocation_hours>POLICY['max_allocation_hours'] or args.max_train_hours>POLICY['max_train_hours']:
        parser.error('At most 480 hours per allocation and 960 training hours across all allocations')
    args.output=args.output.resolve()
    return args

def proposal(args,*,inspect_environment=True):
    if args.output.parent!=ROOT/'checkpoints/part_ev_relational_compiled_sporc':raise ValueError('Use an owned output under checkpoints/part_ev_relational_compiled_sporc')
    python=str(Path(args.python or PLATFORM['python']).resolve())
    on_target=platform.system()=='Linux' and platform.machine()=='x86_64'
    env=None
    if inspect_environment and on_target:
        if Path(python).resolve()!=Path(PLATFORM['python']).resolve():raise ValueError('Use the existing specified SPORC environment')
        text=S.command([python,'-B',ROOT/'scripts/run_part_ev_relational_compiled_sporc.py','--phase','inspect'],
                       env=S.environment(python,ROOT))
        env=json.loads(text)
        if env.get('torch_cuda') is None or env.get('distributed_capabilities')!={'available':True,'nccl':True}:
            raise ValueError('The existing SPORC interpreter must provide CUDA/NCCL before submission')
    return dict(schema=SCHEMA,science_sha256=science_hash(),repo=str(ROOT),output=str(args.output),
        platform='sporc',resources=PLATFORM,policy=POLICY,tasks=[TASK],python=python,environment=env,
        data=str(args.data.resolve()),account=args.account,auto_production=args.mode=='pipeline',
        max_train_hours=args.max_train_hours,max_evaluate_hours=args.max_evaluate_hours,
        allocation_limit_hours=args.allocation_hours,
        first_allocation_hours=args.first_allocation_hours,
        pause_after_first_allocation=args.first_allocation_hours is not None,
        single_training_allocation=False,
        storage_policy='owned_remaining_plus_reserve_v1',reservation_bytes=budget())

def launch(args):
    if args.mode in ('review','dispatch','resume','maintenance-plan','status','reconcile','repair'):
        saved=P.load_launch(args.output)
        if args.mode=='maintenance-plan' or args.maintenance_buffer_hours is not None:
            from part_ev_relational_compiled_sporc.maintenance import window
            cap=window(S.command,saved,buffer_hours=args.maintenance_buffer_hours or 12,
                requested_hours=args.resume_allocation_hours)
            print(json.dumps(dict(maintenance_window=cap,preview_only=args.mode=='maintenance-plan',
                note='No recovery gate bypass. Resume uses the unchanged frozen controller.'),indent=2),flush=True)
            if args.mode=='maintenance-plan':return
            args.resume_allocation_hours=cap['resume_allocation_hours']
        command=[saved['python'],'-B',args.output/'source/scripts/run_part_ev_relational_compiled_sporc.py',
                 '--phase',args.mode,'--output',args.output]
        if args.reviewed:command.append('--reviewed')
        if args.use_previous:command.append('--use-previous')
        if args.resume_allocation_hours is not None:command+=['--resume-allocation-hours',str(args.resume_allocation_hours)]
        if args.mode=='reconcile':command+=['--journal',args.journal,'--intent-phase',args.phase,'--job',args.job]
        print(S.command(command,env=S.environment(saved['python'],args.output/'source')));return
    intended=proposal(args)
    preview=dict(science=SCIENCE,parameters=COUNTS['candidate'],tasks=[TASK],resources=PLATFORM,
        output=str(args.output),data=intended['data'],commit=S.command(['git','-C',ROOT,'rev-parse','HEAD']),
        phases_minutes=MINUTES,automatic_production=args.mode=='pipeline',full_trainings=1,
        prospective_required_gib=(budget()+POLICY['reserve_bytes'])/2**30,
        currently_available_gib=S.shutil.disk_usage(ROOT).free/2**30,
        dirty_relevant_source=S.dirty_relevant(ROOT),environment_checked=intended['environment'] is not None,
        requested_allocation_limit_hours=intended['allocation_limit_hours'],
        requested_first_allocation_hours=intended['first_allocation_hours'],
        pause_after_first_allocation=intended['pause_after_first_allocation'],
        single_training_allocation=intended['single_training_allocation'],
        aggregate_train_cost_limit_hours=intended['max_train_hours'],
        note='Full batch-512 1M-attempt/50-check candidate; disposable native benchmark is not a full control.')
    print(json.dumps(preview,indent=2))
    if args.mode=='plan':
        print('Read-only. No files/jobs changed. Run reviewed pipeline on SPORC.');return
    if intended['environment'] is None:raise ValueError('Queue on Linux x86_64 SPORC with its existing interpreter')
    phases=['prepare','benchmark','summary']+(['dispatch'] if args.mode=='pipeline' else [])
    actual_limit=S.allocation_limit(intended)
    if intended['first_allocation_hours'] is not None and actual_limit!=intended['allocation_limit_hours']:
        raise ValueError('Live partition cannot preserve the reviewed later-allocation ceiling; do not silently freeze a shorter maintenance profile')
    intended['allocation_limit_hours']=actual_limit
    from part_ev_relational_compiled_sporc.continuation import initial_limit
    initial_limit(intended)
    with P.file_lock(ROOT/'checkpoints/part_ev_relational_compiled_sporc/.submission.lock',blocking=False):
        P.check_storage(intended)
        # Validate live account/QoS/resources with the existing live wrapper,
        # before any real submission. Workers themselves will use frozen source.
        previews=[S.request(args.output,intended,p,script=ROOT/'sbatch/run_part_ev_relational_compiled_sporc.sh') for p in phases]
        S.preflight(args.output,intended,previews)
        frozen=S.freeze(ROOT,args.output,intended)
        print(json.dumps(S.finish_pipeline(args.output,frozen),indent=2))
    print('Campaign:',args.output)
    print('Benchmark-gated candidate production authorized.' if intended['auto_production'] else
          'Benchmarks only; later production requires reviewed dispatch.')
    print('Existing campaigns, queues, environments and data unchanged.')

if __name__=='__main__':launch(parse())
