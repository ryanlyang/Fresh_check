#!/usr/bin/env python3
"""Independent two-A100 origin, radiation and covariance candidates."""
import argparse
import json
from pathlib import Path
import platform
import re
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc.config import MINUTES,REGISTRY,SUBMISSION_ORDER
from part_ev_frontier_sporc.memory_policy import POLICY as MEMORY_POLICY

ROOT=Path(__file__).resolve().parents[1]


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=('plan','benchmark','pipeline','review','dispatch','resume','status','reconcile'))
    p.add_argument('--model',choices=tuple(REGISTRY))
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--data',type=Path,default=Path('/home/ryreu/atlas/datasets/JetClass'))
    p.add_argument('--account',default='reu-aisocial')
    p.add_argument('--max-evaluate-hours',type=int,default=24)
    p.add_argument('--reviewed',action='store_true')
    p.add_argument('--use-previous',action='store_true')
    p.add_argument('--journal');p.add_argument('--phase');p.add_argument('--job')
    a=p.parse_args(argv)
    if a.mode in ('plan','benchmark','pipeline') and a.model is None:p.error('--model required for new candidates')
    if a.mode in ('pipeline','dispatch','resume','reconcile') and not a.reviewed:p.error('Explicit --reviewed authority required')
    if a.mode=='reconcile' and not all((a.journal,a.phase,a.job)):p.error('Reconcile requires --journal --phase --job')
    if a.mode!='reconcile' and any((a.journal,a.phase,a.job)):p.error('Reconcile arguments only for reconcile')
    if a.use_previous and a.mode!='resume':p.error('--use-previous only for reviewed resume')
    if not 1<=a.max_evaluate_hours<=24:p.error('Evaluation ceiling must be within 1..24 hours')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',a.account):p.error('Invalid account name')
    a.output=a.output.resolve();return a


def proposal(a,ctx,*,inspect_environment=True):
    cfg=ctx.config;S=ctx.submission
    if a.output.parent!=ROOT/'checkpoints/part_ev_readouts_sporc':raise ValueError('Use a fresh direct child of checkpoints/part_ev_readouts_sporc')
    python=cfg.RESOURCES['python'];env=None
    if inspect_environment and platform.system()=='Linux' and platform.machine()=='x86_64':
        env=json.loads(S.command([python,'-B',ROOT/'scripts/run_part_ev_readouts_sporc.py',
            '--phase','inspect','--model',cfg.method],env=S.environment(python,ROOT)))
    return dict(schema=cfg.SCHEMA,method=cfg.method,science_sha256=cfg.science_hash(),repo=str(ROOT),output=str(a.output),
        platform='sporc',resources=cfg.RESOURCES,policy=cfg.POLICY,tasks=[cfg.TASK],allocation=cfg.ALLOCATION,
        python=python,environment=env,data=str(a.data.resolve()),account=a.account,auto_production=a.mode=='pipeline',
        max_evaluate_hours=a.max_evaluate_hours,storage_policy='owned_remaining_no_foreign_reservations_v1',reservation_bytes=cfg.budget())


def frozen_controller(output):
    """Authenticate old snapshots, then let THEIR worker enforce their policy.

    A new live allocation default must not reinterpret an existing campaign or
    make its original reviewed resume/status commands unusable.
    """
    from part_ev_readouts_sporc import artifacts as A
    output=Path(output).resolve(strict=True);saved=A.checked(output/'launch.json')
    method=saved.get('method')
    if method not in REGISTRY:raise ValueError('Unknown frozen SPORC method')
    cfg=Context(method).config
    if (saved.get('schema')!=cfg.SCHEMA or saved.get('platform')!='sporc' or saved.get('output')!=str(output)
        or output.parent!=Path(saved['repo']).resolve()/'checkpoints/part_ev_readouts_sporc'
        or saved.get('source_sha256')!=A.verify_snapshot(output)
        or Path(saved['python']).resolve()!=Path(cfg.RESOURCES['python']).resolve()
        or not (output/'source/scripts/run_part_ev_readouts_sporc.py').is_file()):
        raise ValueError('Frozen SPORC controller source/location/interpreter changed')
    return saved


def launch(a):
    if a.mode in ('review','dispatch','resume','status','reconcile'):
        saved=frozen_controller(a.output);method=saved['method']
        if a.model is not None and a.model!=method:raise ValueError('Do not replace frozen model identity')
        ctx=Context(method);S=ctx.submission
        argv=[saved['python'],'-B',a.output/'source/scripts/run_part_ev_readouts_sporc.py','--phase',a.mode,'--output',a.output]
        if a.reviewed:argv.append('--reviewed')
        if a.use_previous:argv.append('--use-previous')
        if a.mode=='reconcile':argv+=['--journal',a.journal,'--intent-phase',a.phase,'--job',a.job]
        print(S.command(argv,env=S.environment(saved['python'],a.output/'source')));return
    ctx=Context(a.model);cfg=ctx.config;P=ctx.protocol;S=ctx.submission;intended=proposal(a,ctx)
    print(json.dumps(dict(model=cfg.method,title=cfg.title,parameters=cfg.COUNTS['candidate'],resources=cfg.RESOURCES,
        output=str(a.output),data=intended['data'],tasks=[cfg.TASK],allocation=cfg.ALLOCATION,phases_minutes=MINUTES,
        automatic_production=a.mode=='pipeline',full_trainings=1,reverse_submission_order=SUBMISSION_ORDER,
        memory_lifecycle=MEMORY_POLICY,
        prospective_required_gib=(cfg.budget()+cfg.POLICY['reserve_bytes'])/2**30,
        currently_available_gib=shutil.disk_usage(ROOT).free/2**30,
        dirty_relevant_source=S.dirty_relevant(ROOT),environment_checked=intended['environment'] is not None,
        note=f'Fixed {cfg.ALLOCATION["train_hours"]}h allocation; honest measured total estimate retained. Incomplete exit 75 requires reviewed resume, not weights-only restart.'),indent=2))
    if a.mode=='plan':print('Read-only. No files/jobs changed. Existing Tigris pipelines untouched.');return
    if intended['environment'] is None:raise ValueError('Queue on x86_64 Linux SPORC with its existing interpreter')
    phases=['prepare','benchmark','summary']+(['dispatch'] if a.mode=='pipeline' else [])
    with P.file_lock(ROOT/'checkpoints/part_ev_readouts_sporc/.submission.lock',blocking=False):
        P.check_storage(intended)
        S.preflight(a.output,intended,[S.request(a.output,intended,p,script=ROOT/'sbatch/run_part_ev_readouts_sporc.sh') for p in phases])
        frozen=S.freeze(ROOT,a.output,intended);previous=None
        for phase in phases:
            dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
            previous=S.submit_one(a.output,frozen,phase,prefix='pipeline',dependency=dependency)
    print('Campaign:',a.output)
    print('Benchmark-gated candidate production authorized.' if intended['auto_production'] else 'Benchmarks only; production requires reviewed dispatch.')
    print('No full control training or cross-model dependency. Existing campaigns/environments unchanged.')


if __name__=='__main__':launch(parse())
