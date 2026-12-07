#!/usr/bin/env python3
"""Plan/queue the independent one-GH200 common-origin candidate."""
import argparse
import json
from pathlib import Path
import platform
import re
from subprocess import CalledProcessError
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_origin_tracking import protocol as P,submission as S
from part_ev_origin_tracking.config import (SCHEMA,SCIENCE,COUNTS,TASK,PLATFORM,POLICY,MINUTES,
                                      science_hash,budget)

ROOT=Path(__file__).resolve().parents[1]

def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('audit','plan','benchmark','pipeline','review','dispatch','resume','status','reconcile'))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--platform',choices=('tigris',))
    parser.add_argument('--data',type=Path,default=Path('/home/ryreu/atlas/datasets/JetClass'))
    parser.add_argument('--python');parser.add_argument('--account',default='reu-aisocial')
    parser.add_argument('--max-train-hours',type=int,default=480)
    parser.add_argument('--max-evaluate-hours',type=int,default=24)
    parser.add_argument('--reviewed',action='store_true')
    parser.add_argument('--use-previous',action='store_true')
    parser.add_argument('--journal');parser.add_argument('--phase');parser.add_argument('--job')
    args=parser.parse_args(argv)
    if args.mode in ('pipeline','dispatch','resume','reconcile') and not args.reviewed:parser.error('Explicit --reviewed authority required')
    if args.mode=='reconcile' and not all((args.journal,args.phase,args.job)):parser.error('Reconcile requires --journal --phase --job')
    if args.mode!='reconcile' and any((args.journal,args.phase,args.job)):parser.error('Reconciliation arguments only for reconcile')
    if args.use_previous and args.mode!='resume':parser.error('--use-previous only with reviewed resume')
    if not 1<=args.max_train_hours<=480 or not 1<=args.max_evaluate_hours<=24:parser.error('Ceilings outside reviewed maximum')
    if args.mode in ('review','dispatch','resume','status','reconcile') and (args.platform or args.python):
        parser.error('Use frozen --output without replacement platform/interpreter')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',args.account):parser.error('Invalid account name')
    args.output=args.output.resolve()
    return args

def proposal(args,*,inspect_environment=True):
    if args.output.parent!=ROOT/'checkpoints/part_ev_origin_tracking':raise ValueError('Use an owned output under checkpoints/part_ev_origin_tracking')
    python=str(Path(args.python or PLATFORM['python']).resolve())
    on_target=platform.system()=='Linux' and platform.machine()=='aarch64'
    env=None
    if inspect_environment and on_target:
        if Path(python).resolve()!=Path(PLATFORM['python']).resolve():raise ValueError('Use the existing specified Tigris environment')
        text=S.command([python,'-B',ROOT/'scripts/run_part_ev_origin_tracking.py','--phase','inspect'],
                       env=S.environment(python,ROOT))
        env=json.loads(text)
    from part_ev_origin_tracking.audit import CONTRACT_SHA256
    return dict(schema=SCHEMA,science_sha256=science_hash(),repo=str(ROOT),output=str(args.output),
        measurement_contract_sha256=CONTRACT_SHA256,
        platform='tigris',resources=PLATFORM,policy=POLICY,tasks=[TASK],python=python,environment=env,
        data=str(args.data.resolve()),account=args.account,auto_production=args.mode=='pipeline',
        max_train_hours=args.max_train_hours,max_evaluate_hours=args.max_evaluate_hours,
        storage_policy='owned_remaining_plus_reserve_v1',reservation_bytes=budget())

def launch(args):
    from part_ev_origin_tracking import audit
    if args.mode=='audit':
        print(json.dumps(audit.report(),indent=2));return
    if args.mode in ('review','dispatch','resume','status','reconcile'):
        saved=P.load_launch(args.output)
        command=[saved['python'],'-B',args.output/'source/scripts/run_part_ev_origin_tracking.py',
                 '--phase',args.mode,'--output',args.output]
        if args.reviewed:command.append('--reviewed')
        if args.use_previous:command.append('--use-previous')
        if args.mode=='reconcile':command+=['--journal',args.journal,'--intent-phase',args.phase,'--job',args.job]
        try:
            print(S.command(command,env=S.environment(saved['python'],args.output/'source')))
        except CalledProcessError as exc:
            # Review is deliberately nonzero until admission passes. Preserve
            # its explanation rather than replacing it with a controller traceback.
            if exc.output:print(exc.output,end='' if exc.output.endswith('\n') else '\n')
            raise SystemExit(exc.returncode) from None
        return
    intended=proposal(args)
    preview=dict(science=SCIENCE,parameters=COUNTS['tracking'],tasks=[TASK],resources=PLATFORM,
        measurement_audit=audit.report(),
        output=str(args.output),data=intended['data'],commit=S.command(['git','-C',ROOT,'rev-parse','HEAD']),
        phases_minutes=MINUTES,automatic_production=args.mode=='pipeline',full_trainings=1,
        prospective_required_gib=(budget()+POLICY['reserve_bytes'])/2**30,
        currently_available_gib=S.shutil.disk_usage(ROOT).free/2**30,
        dirty_relevant_source=S.dirty_relevant(ROOT),environment_checked=intended['environment'] is not None,
        note='Full batch-512 1M-attempt/50-check candidate; disposable native benchmark is not a full control.')
    print(json.dumps(preview,indent=2))
    if args.mode=='plan':
        print('Read-only. Unknown historical producer is nonblocking; preparation and the GH200 benchmark '
              'must pass before automatic candidate production.');return
    audit.require_contract(intended['measurement_contract_sha256'])
    if intended['environment'] is None:raise ValueError('Queue on Linux aarch64 Tigris with its existing interpreter')
    phases=['prepare','benchmark','summary']+(['dispatch'] if args.mode=='pipeline' else [])
    with P.file_lock(ROOT/'checkpoints/part_ev_origin_tracking/.submission.lock',blocking=False):
        P.check_storage(intended)
        # Validate live account/QoS/resources with the existing live wrapper,
        # before any real submission. Workers themselves will use frozen source.
        previews=[S.request(args.output,intended,p,script=ROOT/'sbatch/run_part_ev_origin_tracking.sh') for p in phases]
        S.preflight(args.output,intended,previews)
        frozen=S.freeze(ROOT,args.output,intended);previous=None
        for phase in phases:
            dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
            previous=S.submit_one(args.output,frozen,phase,prefix='pipeline',dependency=dependency)
    print('Campaign:',args.output)
    print('Benchmark-gated candidate production authorized.' if intended['auto_production'] else
          'Benchmarks only; later production requires reviewed dispatch.')
    print('Existing campaigns, queues, environments and data unchanged.')

if __name__=='__main__':launch(parse())

