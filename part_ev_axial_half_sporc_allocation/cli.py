"""Read-only planning and explicit start/resume; never submit in plan/status."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from . import policy as K,source
from .controller import Session


def parser():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--mode',required=True,choices=('plan','start','resume','status','review','repair','reconcile'))
    p.add_argument('--output',required=True,type=Path);p.add_argument('--reviewed',action='store_true')
    p.add_argument('--use-previous',action='store_true')
    p.add_argument('--journal');p.add_argument('--phase');p.add_argument('--job')
    return p


def control(argv=None):
    p=parser();a=p.parse_args(argv);a.output=a.output.resolve(strict=True)
    mutate=a.mode in ('start','resume','repair','reconcile')
    if mutate and not a.reviewed:p.error('Explicit --reviewed required')
    if a.use_previous and a.mode!='resume':p.error('--use-previous requires reviewed resume')
    if a.mode=='reconcile' and not all((a.journal,a.phase,a.job)):p.error('Reconciliation requires journal/phase/job')
    if a.mode not in ('repair','reconcile') and any((a.journal,a.phase,a.job)):p.error('Intent arguments only apply to repair/reconcile')
    if a.mode=='repair' and (not a.journal or a.phase or a.job):p.error('Repair requires --journal only')
    ctx=source.original(a.output,worker=mutate);P=ctx.protocol;S=ctx.port('submission')
    directory=P.owned(a.output,K.DIRECTORY);frozen=directory/'source'
    here=Path(__file__).resolve().parents[1]
    if a.mode=='plan':
        row=P.checked(a.output/'summary.json') if (a.output/'summary.json').exists() else {}
        print(json.dumps(dict(policy=K.POLICY,policy_sha256=K.POLICY_SHA256,output=str(a.output),
            first_training_minutes=K.FIRST_MINUTES,first_training_walltime=K.FIRST_WALLTIME,
            first_training_deadline=K.FIRST_DEADLINE,timezone=K.TIMEZONE,
            latest_first_start=K.LATEST_FIRST_START,maintenance_end=K.MAINTENANCE_END,
            first_submission_window_open=K.wall_time()<=K.LATEST_START_EPOCH,
            recorded_recommendation=row.get('recommendation'),recorded_admission=row.get('passed'),
            recorded_summary_failures=row.get('failures'),resume_max_minutes=K.RESUME_MAX_MINUTES,
            raw_admission_reconstruction='required again before production/recovery',
            automatic_next_training=False,submits_jobs=False),indent=2));return 0
    if here!=frozen:
        if not directory.exists():
            if a.mode!='start':raise ValueError('No frozen manual-allocation controller; use reviewed start first')
            with P.file_lock(a.output/'.manual_allocation.lock',blocking=False):
                source.freeze(P.load_launch(a.output)['repo'],a.output,P)
        source.verify(a.output)
        launch=P.load_launch(a.output);env=S.environment(launch['python'],a.output/'source')
        env['PYTHONPATH']=str(frozen)+os.pathsep+str(a.output/'source')
        command=[launch['python'],'-B',frozen/'scripts/submit_part_ev_axial_half_sporc_allocation.py',*(sys.argv[1:] if argv is None else argv)]
        return subprocess.run([str(x) for x in command],env=env,check=False).returncode
    source.verify(a.output);session=Session(a.output,ctx)
    if a.mode=='status':
        row=ctx.port('status').display(a.output)
        row['manual_allocation']=dict(policy=K.VERSION,first_training_minutes=K.FIRST_MINUTES,
            first_training_deadline=K.FIRST_DEADLINE,timezone=K.TIMEZONE,
            resume_max_minutes=K.RESUME_MAX_MINUTES,historical_summary_passed=False,
            automatic_next_training=False,requires_manual_resume_when_incomplete=not row['training_complete_marker'])
        print(json.dumps(row,indent=2));return 0
    with P.file_lock(a.output/'.manual_allocation.lock',blocking=False),session.installed():
        if a.mode=='start':row=session.start()
        elif a.mode=='resume':row=session.resume(use_previous=a.use_previous)
        elif a.mode=='repair':row=session.repair(a.journal)
        elif a.mode=='review':
            plan=session.scientific_plan();session.enrollment(plan);session.audit_requests(plan)
            row=dict(passed=True,admission_reconstructed=True,policy=K.VERSION,
                full_recommendation=plan['recommendation'],first_training_minutes=K.FIRST_MINUTES,
                resume_max_minutes=K.RESUME_MAX_MINUTES,original_summary_preserved=True,
                first_training_deadline=K.FIRST_DEADLINE,timezone=K.TIMEZONE,
                complete_training=(P.run_directory(a.output)/'training_complete.json').exists(),
                note='Completion marker presence is not a completion audit; evaluation retains the original full gate.')
        else:
            plan=session.scientific_plan();auth=session.load_auth(a.journal,plan)
            rows=P.read(a.output/(a.journal+'_submissions.json'))
            for item in rows:
                dependency=next((s.split('=',1)[1] for s in item['request'] if s.startswith('--dependency=')),None)
                with session.using(auth):expected=session.request(a.output,P.load_launch(a.output),item['phase'],dependency=dependency,plan=plan)
                if item['request']!=expected:raise ValueError('Unresolved intent differs from allocation policy')
            with session.using(auth):row=S.reconcile(a.output,a.journal,a.phase,a.job)
        print(json.dumps(row,indent=2));return 0


def worker(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--phase',required=True,choices=('train','complete','evaluate','report','stop-check'))
    a=p.parse_args(argv);a.output=a.output.resolve(strict=True);source.verify(a.output)
    if Path(__file__).resolve().parents[1]!=a.output/K.DIRECTORY/'source':raise ValueError('Use the frozen allocation controller')
    session=Session(a.output);P=session.P;S=session.S;job=os.environ.get('SLURM_JOB_ID','')
    with session.installed():
        if a.phase=='stop-check':
            print(json.dumps(session.stop_check(job),indent=2));return 0
        # The original worker below independently reconstructs raw admission
        # before any engine/GPU entry. Avoid duplicating that expensive audit.
        plan=session.bound_plan();session.audit_requests(plan)
        os.environ['EVAXIAL_HALF_ALLOCATION_ENTERING']='1'
        try:auth=session.for_job(plan,a.phase,job)
        finally:os.environ.pop('EVAXIAL_HALF_ALLOCATION_ENTERING',None)
        with session.using(auth):
            S.authenticate_worker(a.output,P.load_launch(a.output,worker=True),plan,a.phase)
            from part_ev_transformer_sporc.cli import worker as original_worker
            result=original_worker(K.PACKAGE,['--output',str(a.output),'--phase',a.phase])
            if a.phase=='report' and result==0:
                report=a.output/'production/reports/report.json'
                if P.checked(report).get('complete') is not True:raise ValueError('Original final report incomplete')
                P.write(session.directory/'report.json',P.hashed(dict(complete=True,policy=K.VERSION,
                    enrollment_sha256=session.enrollment(plan)['content_hash'],original_report_sha256=P.sha(report),
                    continuation_ledger_sha256=P.sha(P.run_directory(a.output)/'continuations.json'),
                    original_full_recommendation=plan['recommendation'],allocations=[dict(prefix=prefix,
                        phase=row['phase'],job=row['job'],requested_minutes=int(next(
                        x.split('=',1)[1] for x in row['request'] if x.startswith('--time='))))
                        for prefix,row in session.production_rows()])))
            return result
