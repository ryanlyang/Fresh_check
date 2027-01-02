#!/usr/bin/env python3
"""Review one post-checkpoint loader failure; preserve its bytes before normal resume."""
from contextlib import ExitStack
from datetime import datetime,timezone
import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def local(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


D=local('_rel_loader_review_diagnostic',Path(__file__).with_name('submit_part_ev_relational_loader_diagnostic.py'))
P=D.P
M=local('_rel_loader_review_window',ROOT/'part_ev_relational_compiled_sporc/maintenance.py')
SCHEMA='relational_reviewed_post_checkpoint_loader_failure_v1'


def original_stop_review(identity):
    """Require the real exception chronology: planned stop, then cleanup failure."""
    campaign=Path(identity['campaign']);job=D.DECL['failed_job']
    err=P.canonical(campaign/f'logs/evrelcompiled_sporc_train_000_{job}.err')
    out=P.canonical(campaign/f'logs/evrelcompiled_sporc_train_000_{job}.out')
    if err.stat().st_size+out.stat().st_size>256*2**20:raise ValueError('Original logs exceed the owned log budget')
    lines=err.read_text(errors='replace').splitlines()
    for rank in (0,1):
        prefix=f'[rank{rank}]: '
        tagged=[v[len(prefix):] for v in lines if v.startswith(prefix)]
        starts=[i for i,v in enumerate(tagged) if v.startswith('Traceback (most recent call last):')]
        P.require(len(starts)==2,'Both original exception traces required for each rank')
        first=tagged[starts[0]:starts[1]];second=tagged[starts[1]:]
        P.require('SystemExit: 75' in first
            and any('save(store,base,opt,scaler,state,spec,loaders,rank,world);raise SystemExit(75)' in v for v in first)
            and any('close_training_loaders(' in v for v in second)
            and any('Worker shutdown did not produce clean zero exits and a stopped pin thread' in v for v in second),
            'The first failure must be the planned saved-boundary stop, followed only by loader cleanup failure')
    commits=[];observed=[]
    for line in out.read_text(errors='replace').splitlines():
        if not line.startswith('{'):continue
        try:row=P.strict_json(line)
        except ValueError:continue
        if row.get('stage')=='training':observed.append(row['step'])
        if row.get('stage')=='validation_committed':commits.append(row)
    P.require(observed and max(observed)==300000 and commits and commits[-1]['check']==15 and commits[-1]['step']==300000,
        'Original log must end at the saved 300k/15-check boundary')
    committed=P.checked(Path(identity['run'])/'validation/check_15.json')
    P.require(commits[-1]['accuracy']==committed['accuracy'],'Committed validation/log accuracy differs')
    return dict(job_id=job,planned_stop_before_cleanup=True,both_rank_first_exceptions='SystemExit: 75',
        step=300000,checks=15,stderr=str(err),stdout=str(out),stderr_sha256=P.sha(err),stdout_sha256=P.sha(out))


def diagnostic_review(output,identity):
    """Reconstruct both ranks/cycles, rather than trust a green summary flag."""
    output=P.canonical(output);request=D.validate_bundle(output,identity)
    submission=P.checked(output/'submission.json');report=P.checked(output/'report.json')
    job=submission.get('job_id')
    P.require(submission.get('status')=='recorded' and re.fullmatch(r'[1-9][0-9]*',job or '')
        and submission.get('request')==request['request'],'Recorded diagnostic allocation required')
    P.require(report.get('schema')==D.DECL['schema'] and report.get('diagnostic_complete') is True
        and report.get('diagnostic_passed') is True and report.get('exact_cleanup_passed') is True
        and report.get('authorizes_training') is False and report.get('production_submission') is False
        and report.get('model_updates')==0 and report.get('authority')==identity['authority']
        and report.get('job_id')==job,'Complete non-admitting diagnostic evidence required')
    rows=report.get('ranks');P.require(isinstance(rows,list) and [r.get('rank') for r in rows]==[0,1],
        'Both ordered diagnostic ranks required')
    evidence=local('_rel_review_frozen_loader_evidence',Path(identity['source'])/'part_ev_relational_compiled_sporc/loader_evidence.py')
    files=['request.json','submission.json','report.json']
    for rank,row in enumerate(rows):
        name=f'rank_{rank}_result.json';P.require(P.checked(output/name)==row,'Rank result differs from report');files.append(name)
        P.require(row.get('declaration')==D.DECL and row.get('authority')==identity['authority']
            and row.get('request_sha256')==P.sha(output/'request.json') and row.get('job_id')==job
            and row.get('gpu')==identity['production']['runtime']['gpu']
            and all(row.get(k) is True for k in ('diagnostic_complete','diagnostic_passed','exact_cleanup_passed'))
            and row.get('authorizes_training') is False and row.get('production_submission') is False
            and row.get('model_updates')==0 and row.get('independent_test_opened') is False,'Rank identity/completeness changed')
        cycles=row.get('cycles');P.require(isinstance(cycles,list) and len(cycles)==D.DECL['cycles'],'Both fresh cycles required')
        expected_splits={'train','val'} if rank==0 else {'train'}
        for cycle in cycles:
            P.require(all(cycle.get(k) is True for k in ('passed','fresh_repeat_exact','private_generators_exact',
                'logical_cursors_exact','parent_torch_rng_exact')) and cycle.get('work_error') is None,'Cycle stream/RNG evidence failed')
            streams=cycle.get('streams');P.require(isinstance(streams,dict) and set(streams)==expected_splits,'Rank stream ownership changed')
            for split,stream in streams.items():
                count=D.DECL['train_batches' if split=='train' else 'validation_batches']
                keys={str(k) for k in (1,20,84,212,count)}
                P.require(stream.get('consumed')==count and set(stream.get('hashes',{}))==keys
                    and all(re.fullmatch(r'[0-9a-f]{64}',v) for v in stream['hashes'].values()),'Complete native stream fingerprints required')
            close=cycle['cleanup'];group=close.get('exact_group')
            P.require(close.get('exact_cleanup_passed') is True and close.get('exact_error') is None
                and close.get('original_function_restored') is True,'Exact frozen cleanup must pass without deferred acceptance')
            evidence.validate_group(group,rank,cuda=True)
            observed=close.get('exact_local_rows')
            P.require(isinstance(observed,list) and len(observed)==len(expected_splits)
                and {x.get('split') for x in observed}==expected_splits,'Complete exact local cleanup records required')
            for entry in observed:
                P.require(entry.get('passed') is True and entry.get('proof')==group[entry['split']],
                    'Original local cleanup evidence changed')
            later=close['post_check_observation'];after=later.get('rows')
            P.require(later.get('all_clean') is True and type(later.get('seconds')) in (int,float)
                and math.isfinite(later['seconds']) and later['seconds']>=0
                and isinstance(after,list) and len(after)==len(expected_splits)
                and {x.get('split') for x in after}==expected_splits,'Post-check worker inventory incomplete')
            for entry in after:
                P.require(entry.get('pin_thread_alive') is False and entry.get('workers')==group[entry['split']]['workers'],
                    'Later worker/pin state changed')
        P.require(cycles[0]['streams']==cycles[1]['streams'],'Fresh-cycle input fingerprints differ')
    return dict(job_id=job,path=str(output),request=submission['request'],
        files_sha256={n:P.sha(output/n) for n in files},all_four_cycles_reconstructed=True,
        original_long_lived_failure_reproduced=False)


def diagnostic_allocation(S,launch,review):
    job=review['job_id']
    text=S.command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2','--jobs='+job,
        '--format=JobIDRaw%32,User%64,Account%128,JobName%128,Partition%64,State%64,ExitCode%32,TimelimitRaw,AllocTRES%512,SubmitLine%8192,StdOut%2048,StdErr%2048'])
    rows=[line.split('|') for line in text.splitlines() if line.strip()]
    P.require(len(rows)==1 and len(rows[0])>=12,'Complete diagnostic allocation accounting required')
    ident,user,account,name,partition,state,exitcode,minutes,tres,line,stdout,stderr=[v.strip() for v in rows[0][:12]]
    actual=shlex.split(line);expected=review['request']
    P.require(ident==job and user==S.scheduler_user() and account==launch['account']
        and name=='evrel_loader_exit_diag' and partition=='tier3' and state=='COMPLETED'
        and exitcode=='0:0' and minutes=='45' and actual
        and Path(actual[0]).name==Path(expected[0]).name and actual[1:]==expected[1:],
        'Diagnostic owner/request/exit/walltime identity changed')
    values=dict(v.split('=',1) for v in tres.split(',') if '=' in v)
    gpu={k:int(v) for k,v in values.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
    P.require(values.get('cpu')=='8' and values.get('node')=='1' and gpu and all(v==2 for v in gpu.values())
        and set(gpu)<={'gres/gpu','gres/gpu:a100'},'Original two-A100 diagnostic resources required')
    mem=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMGT]?)',values.get('mem',''))
    P.require(mem is not None,'Diagnostic host memory accounting missing')
    size=float(mem.group(1))*1024**({'':0,'K':1,'M':2,'G':3,'T':4}[mem.group(2)])
    P.require(size==128*2**30,'Diagnostic host memory differs from request')
    for option,suffix,observed in (('--output=','out',stdout),('--error=','err',stderr)):
        pattern=str(Path(review['path'])/f'diagnostic_%j.{suffix}')
        submitted=[v[len(option):] for v in expected if v.startswith(option)]
        P.require(submitted==[pattern] and observed in (pattern,pattern.replace('%j',job)),
            'Diagnostic output/error path identity changed')
    return dict(job_id=job,user=user,account=account,state=state,exitcode=exitcode,request_sha256=P.digest(expected))


def archived_api(identity):
    sys.path.insert(0,identity['source'])
    from part_ev_relational_compiled_sporc import protocol as A,submission as S,recovery as R
    from part_ev_relational_compiled_sporc.context import Context
    from part_ev_relational_compiled_sporc.retention import CheckpointStore
    P.require(Path(S.__file__).resolve().is_relative_to(Path(identity['source'])),'Use the unchanged frozen controller')
    return dict(P=A,S=S,R=R,Context=Context,CheckpointStore=CheckpointStore)


def preflight(campaign,diagnostic,buffer_hours,api):
    """All substantial recovery checks run before the active flag can be archived."""
    identity=D.authenticate(campaign);review=diagnostic_review(diagnostic,identity);stop=original_stop_review(identity)
    A,S,R=api['P'],api['S'],api['R']
    launch=A.load_launch(campaign,worker=True);plan=A.load_production(campaign,worker=True)
    P.require(plan==identity['production'],'Frozen production reconstruction differs')
    P.require(not list(Path(campaign).glob('resume_*_submissions.json'))
        and not list(Path(campaign).glob('resume_*_allocation.json')),'This acknowledgement is scoped to the original first interruption only')
    states=S.job_states(set(identity['jobs']))
    P.require(set(states)==set(identity['jobs']) and all(v in S.TERMINAL for v in states.values()),'All old campaign jobs must be terminal')
    P.require(states[D.DECL['failed_job']]=='FAILED','Expected original failed training allocation required')
    allocation=diagnostic_allocation(S,launch,review)
    ctx=api['Context']();run=Path(identity['run']);store=api['CheckpointStore'](run,plan['content_hash']);payload=store.load()
    P.require(not (run/'reviewed_loader_failures'/D.DECL['failed_job']).exists(),
        'An existing partial/completed review must be inspected, not overwritten')
    P.require(payload is not None,'Complete latest checkpoint required')
    checks=ctx.engine.audit_resume(campaign,plan,payload)
    P.require(payload['state']['step']==300000 and len(checks)==15,'Verified 300k/15-check boundary required')
    import torch
    base,model,opt,_=ctx.runtime.fresh('candidate',torch.device('cpu'),1)
    try:
        for rank in (0,1):
            scaler=torch.amp.GradScaler('cpu',enabled=True)
            restored=ctx.restart.restore(payload,base,opt,scaler,ctx.engine.authority(plan),rank=rank,world=2,
                cuda_bytes=plan['runtime']['gpu']['cuda_rng_state_bytes'],apply_rng=False)
            ctx.restart.compare(restored,payload['state'],exact=True)
    finally:ctx.model.close(base)
    window=M.window(S.command,launch,buffer_hours=buffer_hours)
    accounting=R.training_accounting(campaign,launch,S)
    receipt=R.receipt(campaign,launch,plan,payload['state'],accounting,'resume_001',window['resume_allocation_hours'])
    from part_ev_relational_compiled_sporc.continuation import production_order
    requests=[S.request(campaign,launch,p,plan=plan,allocation_minutes=receipt['phases'].get(p,{}).get('minutes'))
        for p in production_order(plan)]
    budget=R.check_budget(launch,accounting,requests);S.preflight(campaign,launch,requests)
    P.require(D.authenticate(campaign)['authority']==identity['authority'],'Saved campaign changed during review')
    P.require(diagnostic_review(diagnostic,identity)==review,'Diagnostic changed during review')
    return identity,dict(schema=SCHEMA,authority=identity['authority'],artifacts_sha256=identity['artifacts_sha256'],
        diagnostic=review,diagnostic_allocation=allocation,original_stop_evidence=stop,
        checkpoint_audit=dict(passed=True,step=300000,checks=15,
            model_optimizer_scaler_exact_for_both_ranks=True,serialized_private_state_validated_for_both_ranks=True,
            private_rng_applied_on_cpu=False,training_updates_performed=0),
        maintenance_window=window,accounting=accounting,budget=budget,recovery_preview=receipt,
        operational_exception='Original long-lived shutdown cause remains unresolved; operator accepts risk of recurrence. '
            'This acknowledges only the post-checkpoint failure of job 22267877, not a model/health failure.',
        scientific_changes=False,frozen_source_changes=False,original_failure_reproduced=False,
        review_helper_sha256={str(p.relative_to(ROOT)):P.sha(p) for p in (
            Path(__file__),ROOT/'scripts/submit_part_ev_relational_loader_diagnostic.py',
            ROOT/'scripts/part_ev_relational_prefix_policy.py',ROOT/'part_ev_relational_compiled_sporc/maintenance.py')})


def acknowledge(identity,review,A,*,reviewed=False,accept_unresolved=False):
    """Commit review first, then move the exact active flag into retained history.

    Caller holds the original dispatch and training locks. No checkpoint,
    source snapshot, existing journal or missing stop receipt is rewritten.
    """
    P.require(reviewed is True and accept_unresolved is True,'Explicit review and acceptance of the unresolved cleanup cause required')
    audit=review.get('checkpoint_audit',{})
    P.require(review.get('schema')==SCHEMA and audit.get('passed') is True and audit.get('step')==300000
        and audit.get('checks')==15 and audit.get('model_optimizer_scaler_exact_for_both_ranks') is True
        and audit.get('serialized_private_state_validated_for_both_ranks') is True and audit.get('private_rng_applied_on_cpu') is False
        and audit.get('training_updates_performed')==0 and review.get('scientific_changes') is False
        and review.get('frozen_source_changes') is False,'Completed substantive recovery review required')
    current=D.authenticate(identity['campaign'])
    P.require(current['authority']==identity['authority'] and review['authority']==identity['authority'],
        'Original failure/checkpoint changed before acknowledgement')
    P.require(diagnostic_review(Path(review['diagnostic']['path']),identity)==review['diagnostic'],
        'Diagnostic proof changed before acknowledgement')
    P.require(original_stop_review(identity)==review['original_stop_evidence'],'Original exception evidence changed before acknowledgement')
    run=Path(identity['run']);active=run/'loader_failure.json'
    history=P.canonical(run/'reviewed_loader_failures'/D.DECL['failed_job'],exists=False)
    P.require(not history.exists(),'Existing review must not be overwritten or blindly retried')
    expected=identity['artifacts_sha256'][active.relative_to(Path(identity['campaign'])).as_posix()]
    P.require(P.sha(active)==expected,'Active loader failure changed')
    row=A.hashed(dict(review,operator_reviewed=True,approved_by=review['diagnostic_allocation']['user'],accept_unresolved_cleanup=True,
        approved_at_utc=datetime.now(timezone.utc).isoformat(),
        original_failure_sha256=expected,original_failure_archived_as='loader_failure.json'))
    A.check_storage(identity['launch'],production=True,extra=len(json.dumps(row).encode())+4096)
    history.mkdir(parents=True,exist_ok=False)
    A.write(history/'review.json',row)  # Durable review precedes the gate transition.
    P.require(P.sha(active)==expected,'Active failure changed before archival; review retained, gate remains blocked')
    active.rename(history/'loader_failure.json')
    A.sync_directory(history);A.sync_directory(run)
    P.require(P.sha(history/'loader_failure.json')==expected,'Archived failure bytes differ; stop for review')
    A.write(history/'resolution.json',A.hashed(dict(review_sha256=P.sha(history/'review.json'),
        original_failure_sha256=expected,active_failure_archived=True,
        note='Historical failure acknowledged after explicit review; future failures create a new active blocker.')))
    return dict(review=str(history/'review.json'),preserved_failure=str(history/'loader_failure.json'),
        source_and_checkpoint_unchanged=True)


def summary(identity,review,*,preview):
    return dict(preview_only=preview,failed_job=D.DECL['failed_job'],
        diagnostic_job=review['diagnostic']['job_id'],four_clean_cycles_reconstructed=True,
        checkpoint_audit=review['checkpoint_audit'],maintenance_window=review['maintenance_window'],
        budget=review['budget'],proposed_recovery_phases=review['recovery_preview']['phases'],
        operational_exception=review['operational_exception'],
        proposed_archive=str(Path(identity['run'])/'reviewed_loader_failures'/D.DECL['failed_job']/'loader_failure.json'),
        scientific_changes=False,frozen_source_changes=False)


def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('plan','resume'),default='plan')
    parser.add_argument('--campaign',required=True,type=Path);parser.add_argument('--diagnostic',required=True,type=Path)
    parser.add_argument('--maintenance-buffer-hours',type=int,default=12)
    parser.add_argument('--reviewed',action='store_true');parser.add_argument('--accept-unresolved-shutdown',action='store_true')
    args=parser.parse_args(argv)
    if args.mode=='resume' and not (args.reviewed and args.accept_unresolved_shutdown):
        parser.error('Resume requires --reviewed --accept-unresolved-shutdown; review archives the active failure into retained history')
    if args.maintenance_buffer_hours<1:parser.error('Positive maintenance buffer required')
    return args


def main(argv=None):
    args=parse(argv)
    if args.mode=='resume':
        for name in ('scripts/review_part_ev_relational_loader_failure.py',
            'scripts/submit_part_ev_relational_loader_diagnostic.py','scripts/part_ev_relational_prefix_policy.py',
            'part_ev_relational_compiled_sporc/maintenance.py'):
            subprocess.check_output(['git','-C',str(ROOT),'ls-files','--error-unmatch','--',name],text=True)
            status=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','--untracked-files=all','--',name],text=True)
            P.require(not status.strip(),'Commit/push/pull review helper before acknowledgement: '+name)
    campaign=P.canonical(args.campaign);diagnostic=P.canonical(args.diagnostic)
    identity=D.authenticate(campaign);api=archived_api(identity);A=api['P'];run=Path(identity['run'])
    with ExitStack() as locks:
        if args.mode=='resume':
            locks.enter_context(A.file_lock(campaign/'.dispatch.lock',blocking=False))
            locks.enter_context(A.file_lock(run/'.training.lock',blocking=False))
        identity,review=preflight(campaign,diagnostic,args.maintenance_buffer_hours,api)
        print(json.dumps(summary(identity,review,preview=args.mode=='plan'),indent=2),flush=True)
        if args.mode=='plan':return 0
        result=acknowledge(identity,review,A,reviewed=args.reviewed,accept_unresolved=args.accept_unresolved_shutdown)
        print(json.dumps(dict(review_committed=result),indent=2),flush=True)
    # The unchanged frozen controller reacquires its own locks and repeats all
    # admission/checkpoint/cost/resource checks before making durable intents.
    latest=M.window(api['S'].command,identity['launch'],buffer_hours=args.maintenance_buffer_hours)
    hours=min(latest['resume_allocation_hours'],review['maintenance_window']['resume_allocation_hours'])
    handoff=Path(result['review']).parent/'handoff.json'
    A.write(handoff,A.hashed(dict(review_sha256=P.sha(Path(result['review'])),maintenance_window=latest,
        resume_allocation_hours=hours,note='Frozen controller repeats all original recovery and submission gates.')))
    print(json.dumps(api['S'].resume(campaign,allocation_hours=hours),indent=2),flush=True)
    return 0


def cli(argv=None):
    """Use the frozen controller's environment before Python imports packages.

    Changing os.environ after startup cannot remove packages already found in
    the user site. The fresh interpreter still performs every original gate.
    """
    argv=list(sys.argv[1:] if argv is None else argv);args=parse(argv)
    campaign=P.canonical(args.campaign);diagnostic=P.canonical(args.diagnostic)
    identity=D.authenticate(campaign);api=archived_api(identity)
    env=api['S'].environment(identity['launch']['python'],Path(identity['source']))
    env['CUDA_VISIBLE_DEVICES']=''  # This is a CPU submission/review process.
    code=('import runpy,sys; script=sys.argv.pop(1); '
          'raise SystemExit(runpy.run_path(script,run_name="relational_review_worker")["main"](sys.argv[1:]))')
    # The child runs in frozen source, so resolve caller-relative paths first.
    forwarded=['--mode',args.mode,'--campaign',str(campaign),'--diagnostic',str(diagnostic),
        '--maintenance-buffer-hours',str(args.maintenance_buffer_hours)]
    if args.reviewed:forwarded.append('--reviewed')
    if args.accept_unresolved_shutdown:forwarded.append('--accept-unresolved-shutdown')
    command=[identity['launch']['python'],'-B','-c',code,str(Path(__file__).resolve()),*forwarded]
    return subprocess.call(command,env=env,cwd=identity['source'])


if __name__=='__main__':raise SystemExit(cli())
