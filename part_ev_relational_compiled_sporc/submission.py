"""Frozen-source, candidate-only Slurm submission with durable unknown intents."""
from contextlib import contextmanager
import io
import os
from pathlib import Path,PurePosixPath
import re
import shlex
import shutil
import subprocess
import tarfile
from . import protocol as P
from .config import MINUTES,POLICY,PLATFORM,SCHEMA,TASK,science_hash,budget

from .continuation import production_order,dispatch_order

JOB_ID=r'[1-9][0-9]*'
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
REQUIRED_FILES={'part_ev_relational_compiled_sporc/'+name+'.py' for name in ('__init__','context','config','precision','model','runtime','protocol','evidence','memory_evidence','benchmark','verification','population','restart','retention','engine','submission','status','continuation')}
from part_ev_relational_template.submission import REQUIRED_FILES as MODEL_FILES
REQUIRED_FILES|=MODEL_FILES
REQUIRED_FILES|={'part_ev_relational_compiled_sporc/'+name+'.py' for name in ('shape_audit','execution','restart_policy','restart_packets','restart_probe','restart_evidence','recovery')}
REQUIRED_FILES|={'part_ev_relational_compiled_sporc/'+name+'.py' for name in ('loaders','loader_evidence')}


def command(argv,**kwargs):
    return subprocess.check_output([str(x) for x in argv],text=True,**kwargs).strip()

def environment(python,source=None):
    env=dict(os.environ)
    for key in list(env):
        if key.startswith(('SBATCH_','SLURM_','NCCL_','TORCH_NCCL_','TORCHINDUCTOR_','TORCHDYNAMO_','TRITON_')) or key in (
            'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE',
            'MASTER_ADDR','MASTER_PORT','CUDA_VISIBLE_DEVICES','CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF',
            'CUBLAS_WORKSPACE_CONFIG','PYTHONHOME','EVRELATIONAL_STOP_FILE','EVRELATIONALTEMPLATE_STOP_FILE',
            'EVRELCOMPILED_SPORC_STOP_FILE','EVRELCOMPILED_SPORC_STARTED_AT'):
            env.pop(key,None)
    binary=Path(python).parent
    env.update(PATH=str(binary)+os.pathsep+env.get('PATH',''),PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    from .execution import K
    env=K.environment(env);env['TORCHINDUCTOR_COMPILE_THREADS']='1'
    env['LD_LIBRARY_PATH']=str(binary.parent/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    if source is not None:env['PYTHONPATH']=str(source)
    else:env.pop('PYTHONPATH',None)
    return env

def request(output,launch,phase,*,dependency=None,plan=None,script=None,allocation_minutes=None):
    train=phase=='train' or re.fullmatch(r'train_00[0-8]',phase) is not None
    if train or phase=='evaluate':
        if plan is None or plan.get('authorizes_training') is not True or plan.get('tasks')!=[TASK]:
            raise ValueError('Unadmitted production request')
        if train and launch.get('single_training_allocation',False):
            rec=plan['recommendation']
            if (phase!='train' or rec.get('segments')!=1 or rec.get('continuation_attempt_boundaries')!=[0,1000000]
                    or not isinstance(rec.get('train_allocations_minutes'),list) or len(rec['train_allocations_minutes'])!=1):
                raise ValueError('Single-training-allocation authority forbids segmented or incomplete requests')
        if train and plan['recommendation'].get('train_allocations_minutes'):
            if phase not in production_order(plan):raise ValueError('Undeclared train segment')
            index=0 if phase=='train' else int(phase[-3:])
            minutes=plan['recommendation']['train_allocations_minutes'][index]
        else:minutes=60*plan['recommendation']['train_hours' if train else 'evaluate_hours']
    else:
        if phase not in MINUTES:raise ValueError('Unknown phase')
        minutes=MINUTES[phase]
    if allocation_minutes is not None:
        if not train or type(allocation_minutes) is not int or allocation_minutes<=0:
            raise ValueError('Recovery walltime applies only to an admitted training phase')
        minutes=allocation_minutes
    if type(minutes) is not int or minutes<=0:raise ValueError('Positive integer walltime required')
    if 'allocation_limit_hours' in launch:
        limit=launch['allocation_limit_hours']
        if type(limit) is not int or limit<1 or minutes>60*limit:
            raise ValueError('Allocation request exceeds the frozen per-job walltime ceiling; never truncate measured work')
    gpu=train or phase in ('benchmark','evaluate');small=phase in ('summary','dispatch','report')
    cpus=8 if gpu else 2 if small else 8
    mem=128 if gpu else 16 if phase=='report' else 4 if small else 64
    output=Path(output)
    argv=['sbatch','--parsable','--job-name=evrelcompiled_sporc_'+phase,'--partition=tier3',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--cpus-per-task='+str(cpus),
        '--mem='+str(mem)+'G','--time='+str(minutes),'--output='+str(output/'logs/%x_%j.out'),
        '--error='+str(output/'logs/%x_%j.err'),'--export=ALL','--kill-on-invalid-dep=yes','--no-requeue']
    if gpu:
        if minutes*60<=POLICY['shutdown_margin']+60:raise ValueError('Allocation too short for safe warning')
        argv+=['--gres=gpu:a100:'+str(1 if phase=='evaluate' else 2),'--signal=B:TERM@900']
    if dependency:
        if not re.fullmatch(r'after(?:ok|any):[1-9][0-9]*(?::[1-9][0-9]*)*',dependency):
            raise ValueError('Invalid dependency')
        argv.append('--dependency='+dependency)
    argv+=[str(script or output/'source/sbatch/run_part_ev_relational_compiled_sporc.sh'),str(output),phase]
    return argv

def check_partition(launch,requests):
    text=command(['scontrol','show','partition','tier3','-o'])
    fields=dict(x.split('=',1) for x in text.split() if '=' in x)
    if fields.get('State')!='UP':raise ValueError('SPORC tier3 partition is not UP')
    limit=fields.get('MaxTime','')
    if limit!='UNLIMITED':
        found=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',limit)
        if not found:raise ValueError('Cannot establish live partition walltime')
        d,h,m,s=(int(x or 0) for x in found.groups());seconds=86400*d+3600*h+60*m+s
        if any(int(next(x.split('=',1)[1] for x in r if x.startswith('--time=')))*60>seconds for r in requests):
            raise ValueError('Measured recommendation exceeds live partition limit')

def preflight(output,launch,requests):
    for name in ('sbatch','scontrol','squeue','sacct'):
        if not shutil.which(name):raise ValueError('Missing Slurm command '+name)
    command(['squeue','--me','--noheader','--format=%i'])
    check_partition(launch,requests)
    reservations=command(['scontrol','show','reservation','-o'])
    if reservations.strip():print('Live reservation constraints (scheduler --test-only decides feasibility):\n'+reservations,flush=True)
    env=environment(launch['python'],Path(output)/'source')
    for row in requests:command([row[0],'--test-only',*row[1:]],env=env,stderr=subprocess.STDOUT)

def allocation_limit(launch):
    """S2 bound for later planning; scheduler test-only still checks each real request."""
    fields=dict(x.split('=',1) for x in command(['scontrol','show','partition','tier3','-o']).split() if '=' in x)
    if fields.get('State')!='UP':raise ValueError('SPORC tier3 partition is not UP')
    declared=launch['allocation_limit_hours'];value=fields.get('MaxTime','')
    if value=='UNLIMITED':return declared
    match=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',value)
    if not match:raise ValueError('Unknown live allocation limit')
    d,h,m,s=(int(v or 0) for v in match.groups());hours=(d*86400+h*3600+m*60+s)//3600
    if hours<1:raise ValueError('Live allocation too short')
    return min(declared,hours)

def enter_segment(output,plan,phase):
    """Authenticate the immediately preceding controlled stop, not just afterany."""
    order=production_order(plan)
    if phase not in order or not (phase=='train' or phase.startswith('train_')):raise ValueError('Undeclared train phase')
    if phase.startswith('train_') and int(phase[-3:])>0:
        current=os.environ.get('SLURM_JOB_ID');found=[]
        for path in Path(output).glob('*_submissions.json'):
            rows=journal(output,path.name[:-len('_submissions.json')])
            for index,row in enumerate(rows):
                if row.get('job')==current and row['phase']==phase:
                    if index==0:raise ValueError('Missing predecessor')
                    found.append(rows[index-1])
        if len(found)!=1:raise ValueError('Segment has no unique recorded predecessor')
        previous=found[0];run=P.run_directory(output)
        if (run/'training_complete.json').exists():
            from .engine import audit_training
            audit_training(output,plan)
        else:
            authenticate_stop(output,plan,previous['phase'],previous['job'])
            raw=command(['sacct','-X','--noheader','--parsable2','--jobs='+previous['job'],
                         '--format=JobIDRaw,User,Account,JobName,State,ExitCode'])
            fields=raw.strip().split('|');launch=P.load_launch(output)
            if (len(fields)<6 or fields[:4]!=[previous['job'],scheduler_user(),launch['account'],'evrelcompiled_sporc_'+previous['phase']]
                    or fields[4]!='FAILED' or fields[5]!='75:0'):
                raise ValueError('Predecessor was not the owned deliberate exit-75 allocation')
    boundaries=plan['recommendation'].get('continuation_attempt_boundaries')
    return None if not boundaries else boundaries[(0 if phase=='train' else int(phase[-3:]))+1]

def authenticate_stop(output,plan,phase,job):
    """Only an owned checkpointed stop may survive torchrun exit remapping."""
    if not re.fullmatch(JOB_ID,job):raise ValueError('Stop requires an owned allocation identity')
    run=P.run_directory(output);stop=P.checked(run/'stops'/f'{job}.json')
    if (stop.get('production_sha256')!=plan['content_hash'] or stop.get('job')!=job
            or stop.get('phase')!=phase or stop.get('controlled') is not True
            or stop.get('restart_sha256')!=P.sha(run/'restart_index.json')):
        raise ValueError('Unverified predecessor continuation commit')
    return stop


def record_stop(output,plan,phase):
    from . import runtime as R
    import time
    run=P.run_directory(output);index=P.checked(run/'restart_index.json');state=index['latest']['state']
    job=os.environ.get('SLURM_JOB_ID','')
    if not re.fullmatch(JOB_ID,job):raise ValueError('Stop requires an owned allocation identity')
    planned=R.ATTEMPT_LIMIT is not None and state['step']>=R.ATTEMPT_LIMIT
    deadline=time.monotonic()>=R.DEADLINE
    validation_margin=(state['phase']=='validation_pending' and state['validated_checks']<state['step']//20000
        and time.monotonic()+plan['recommendation']['validation_commit_seconds']>=R.DEADLINE)
    P.write(run/'stops'/f'{job}.json',P.hashed(dict(job=job,phase=phase,production_sha256=plan['content_hash'],
        controlled=bool(planned or deadline or validation_margin),reason='planned_attempt_boundary' if planned else 'allocation_deadline' if deadline else 'validation_margin' if validation_margin else 'external_stop',
        step=state['step'],restart_sha256=P.sha(run/'restart_index.json'))))

def dirty_relevant(repo):
    raw=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','-z','--untracked-files=all'])
    result=[]
    for record in raw.decode('utf-8').split('\0'):
        name=record[3:] if len(record)>2 and record[2]==' ' else record
        if name and P.source_allowed(name):result.append(name)
    return sorted(set(result))

def freeze(repo,output,proposal):
    repo,output=Path(repo).resolve(),Path(output).resolve()
    if output.parent!=repo/'checkpoints/part_ev_relational_compiled_sporc' or output.exists():
        raise ValueError('Fresh canonical relational-template SPORC output required')
    dirty=dirty_relevant(repo)
    if dirty:raise ValueError('Commit/push/pull relevant executable source before freezing: '+', '.join(dirty))
    commit=command(['git','-C',repo,'rev-parse','HEAD'])
    raw=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only','-z',commit])
    names=sorted(n for n in raw.decode('utf-8').split('\0') if n and P.source_allowed(n))
    required=set(P.SOURCE_FILES)|REQUIRED_FILES
    if not required<=set(names):raise ValueError('Required relational-template SPORC source is not committed')
    blob=subprocess.check_output(['git','-C',str(repo),'archive','--format=tar',commit,'--',*names])
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as archive:
        members=archive.getmembers()
        for member in members:
            p=PurePosixPath(member.name)
            if (p.is_absolute() or '..' in p.parts or '\\' in member.name or ':' in member.name
                    or '\n' in member.name or '\r' in member.name or not (member.isfile() or member.isdir())):
                raise ValueError('Unsafe source archive member')
        size=sum(m.size for m in members if m.isfile())
        if size>POLICY['source_bytes']:raise ValueError('Frozen source exceeds reviewed storage budget')
        output.mkdir(parents=True);(output/'logs').mkdir()
        for member in members:
            target=output/'source'/member.name
            if member.isdir():target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
    manifest=P.inventory(output/'source');P.write(output/'source_manifest.json',manifest)
    launch=P.hashed(dict(proposal,commit=commit,source_sha256=P.digest(manifest)))
    P.write(output/'launch.json',launch)
    checks=[f'{P.sha(output/n)}  {n}' for n in ('launch.json','source_manifest.json')]
    checks += [f'{v}  source/{k}' for k,v in sorted(manifest.items())]
    (output/'snapshot.sha256').write_text('\n'.join(checks)+'\n',encoding='utf-8')
    P.sync_directory(output);return launch

def journal(output,prefix):
    if not re.fullmatch(r'pipeline|production|resume_\d{3}',prefix):raise ValueError('Invalid journal prefix')
    path=Path(output)/(prefix+'_submissions.json');rows=P.read(path) if path.exists() else []
    if not isinstance(rows,list):raise ValueError('Malformed submission journal')
    if any(r.get('status')!='recorded' or not re.fullmatch(JOB_ID,r.get('job','')) for r in rows):
        raise ValueError('Unknown/ambiguous intent; reconcile with Slurm before any retry')
    if len({r['phase'] for r in rows})!=len(rows) or len({r['job'] for r in rows})!=len(rows):
        raise ValueError('Duplicate submission journal')
    allocation_path=Path(output)/(prefix+'_allocation.json');allocation=None
    if rows and prefix.startswith('resume_'):
        from .recovery import train_phase,validate_receipt
        if allocation_path.exists() or any(train_phase(r['phase']) for r in rows):
            launch=P.checked(Path(output)/'launch.json');plan=P.checked(Path(output)/'production.json')
            allocation=validate_receipt(output,launch,plan,prefix)
    for index,row in enumerate(rows):
        keys=('phase','request','cluster','launch_sha256')+(('recovery_sha256',) if allocation is not None else ())
        if row.get('intent_sha256')!=P.digest({k:row[k] for k in keys}):
            raise ValueError('Submission intent authority changed')
        if allocation is not None:
            if row.get('recovery_sha256')!=P.sha(allocation_path):raise ValueError('Recovery receipt bytes changed')
            previous=None if index==0 else rows[index-1]['job']
            dependency=None if previous is None else ('afterany:' if row['phase']=='complete' or row['phase'].startswith('train_') else 'afterok:')+previous
            minutes=allocation['phases'].get(row['phase'],{}).get('minutes')
            if row['request']!=request(output,launch,row['phase'],dependency=dependency,plan=plan,allocation_minutes=minutes):
                raise ValueError('Recovery request differs from its immutable allocation receipt')
    return rows

def submit_one(output,launch,phase,*,prefix,dependency=None,plan=None,allocation_minutes=None):
    if prefix=='production' and phase not in dispatch_order(plan,launch):
        raise ValueError('Deferred maintenance tail requires reviewed resume; dispatch cannot queue it')
    rows=journal(output,prefix)
    if any(r['phase']==phase for r in rows):raise ValueError('Phase already submitted')
    allocation_path=Path(output)/(prefix+'_allocation.json');allocation=None
    from .recovery import train_phase,validate_receipt
    if prefix.startswith('resume_') and (allocation_path.exists() or train_phase(phase)):
        allocation=validate_receipt(output,launch,plan,prefix)
        expected=allocation['phases'].get(phase,{}).get('minutes')
        if allocation_minutes!=expected:raise ValueError('Recovery walltime differs from its approved receipt')
    elif allocation_minutes is not None:raise ValueError('Walltime override requires an immutable recovery receipt')
    argv=request(output,launch,phase,dependency=dependency,plan=plan,allocation_minutes=allocation_minutes)
    row=dict(status='unknown',phase=phase,request=argv,cluster='sporc',launch_sha256=launch['content_hash'])
    if allocation is not None:row['recovery_sha256']=P.sha(allocation_path)
    keys=('phase','request','cluster','launch_sha256')+(('recovery_sha256',) if allocation is not None else ())
    row['intent_sha256']=P.digest({k:row[k] for k in keys})
    rows.append(row);P.write(Path(output)/(prefix+'_submissions.json'),rows)
    answer=command(argv,env=environment(launch['python'],Path(output)/'source'))
    found=re.fullmatch(r'('+JOB_ID+r')(?:;[A-Za-z0-9_.-]+)?',answer)
    if not found:raise ValueError('Ambiguous sbatch acknowledgement; durable intent retained')
    row.update(status='recorded',job=found.group(1));P.write(Path(output)/(prefix+'_submissions.json'),rows)
    with (Path(output)/(prefix+'_job_ids.tsv')).open('a',encoding='utf-8') as stream:
        stream.write(phase+'\t'+row['job']+'\n');stream.flush();os.fsync(stream.fileno())
    print(f"{phase} job: {row['job']}",flush=True);return row['job']


def finish_pipeline(output,launch,*,reviewed=False):
    """Initial submission or reviewed missing-tail repair; never duplicate a root."""
    output=Path(output)
    with P.file_lock(output/'.initial_pipeline.lock',blocking=False):
        rows=journal(output,'pipeline');order=['prepare','benchmark','summary']+(['dispatch'] if launch['auto_production'] else [])
        if [r['phase'] for r in rows]!=order[:len(rows)]:raise ValueError('Initial pipeline order changed')
        for index,row in enumerate(rows):
            dependency=None if index==0 else ('afterany:' if row['phase']=='summary' else 'afterok:')+rows[index-1]['job']
            if row['launch_sha256']!=launch['content_hash'] or row['request']!=request(output,launch,row['phase'],dependency=dependency):
                raise ValueError('Initial request authority changed')
        if len(rows)==len(order):return dict(status='already_queued',jobs={r['phase']:r['job'] for r in rows})
        if rows:
            if not reviewed:raise ValueError('Partial initial pipeline requires reviewed repair')
            states=job_states({r['job'] for r in rows})
            if any(v in TERMINAL and v!='COMPLETED' for v in states.values()):raise ValueError('Existing initial allocation failed; do not repair blindly')
        P.check_storage(launch)
        preflight(output,launch,[request(output,launch,p) for p in order[len(rows):]])
        previous=rows[-1]['job'] if rows else None;jobs={r['phase']:r['job'] for r in rows}
        for phase in order[len(rows):]:
            dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
            previous=submit_one(output,launch,phase,prefix='pipeline',dependency=dependency);jobs[phase]=previous
        return dict(status='queued',jobs=jobs)

def dispatch(output,*,reviewed=False):
    output=Path(output).resolve(strict=True);launch=P.load_launch(output,worker=True)
    if not launch['auto_production'] and not reviewed:raise ValueError('Reviewed production authority required')
    with P.file_lock(output/'.dispatch.lock',blocking=False):
        if not reviewed:authenticate_dispatch(output,launch)
        plan=P.production_spec(output);rows=journal(output,'production')
        order=dispatch_order(plan,launch);recorded=[r['phase'] for r in rows]
        if rows:
            if recorded!=order[:len(rows)] or P.checked(output/'production.json')!=plan:
                raise ValueError('Partial production authority/order changed')
            if recorded==order:return dict(status='already_submitted',jobs={r['phase']:r['job'] for r in rows})
            if not reviewed:raise ValueError('Partial chain requires reviewed reconciliation before continuing')
            # Confirm existing allocations, never submit another train.
            states=job_states({r['job'] for r in rows})
            if any(v in TERMINAL and v!='COMPLETED' for v in states.values()):
                raise ValueError('Existing partial chain failed; use terminal-job resume')
        P.check_storage(launch,production=True)
        missing=order[len(rows):]
        requests=[request(output,launch,p,plan=plan) for p in missing]
        from .recovery import training_accounting,check_budget
        if any(p=='train' or p.startswith('train_') for p in missing):
            # Preserve the initial full-chain reservation across a reviewed
            # partial-submission repair, including a still-running first job.
            # Every original request was reserved before its first submission.
            # Recovery uses separate terminal-job actual-elapsed accounting.
            cost=P.hashed(dict(production_sha256=plan['content_hash'],
                reserved=check_budget(launch,dict(elapsed_seconds=0),
                    [request(output,launch,p,plan=plan) for p in production_order(plan)])))
            path=output/'production_allocation_budget.json'
            if path.exists() and P.checked(path)!=cost:raise ValueError('Initial allocation cost authority changed')
            if rows and not path.exists():raise ValueError('Missing initial full-chain cost reservation')
            if rows and any(output.glob('resume_*_submissions.json')):raise ValueError('Recovery already started; do not repair the original chain')
            if not rows:
                import sys
                accounted=training_accounting(output,launch,sys.modules[__name__])
                check_budget(launch,accounted,requests)
            if not path.exists():P.write(path,cost)
        preflight(output,launch,requests)
        P.write(output/'production.json',plan);P.write(output/'production/campaign.json',plan)
        jobs={r['phase']:r['job'] for r in rows};previous=rows[-1]['job'] if rows else None
        for phase in missing:
            previous=submit_one(output,launch,phase,prefix='production',plan=plan,
                                dependency=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous)
            jobs[phase]=previous
        return dict(status='submitted',jobs=jobs,production=str(output/'production'),
            pause_after_first_allocation=launch.get('pause_after_first_allocation',False),
            deferred_phases=[p for p in production_order(plan) if p not in order])


def verify_log_paths(output,name,job,argv,stdout,stderr):
    """sacct may retain the exact submitted pattern instead of expanding it."""
    if not re.fullmatch(JOB_ID,job):raise ValueError('Invalid allocation log job identity')
    for option,suffix,observed in (('--output=','out',stdout),('--error=','err',stderr)):
        pattern=str(Path(output)/f'logs/%x_%j.{suffix}')
        expanded=str(Path(output)/f'logs/{name}_{job}.{suffix}')
        submitted=[v[len(option):] for v in argv if v.startswith(option)]
        if submitted!=[pattern] or observed not in (pattern,expanded):
            raise ValueError('Actual allocation output paths changed: '+str(dict(
                option=option,submitted=submitted,observed=observed,pattern=pattern,expanded=expanded)))


def reconcile(output,prefix,phase,job):
    """Explicitly adopt an acknowledged-by-Slurm job; never infer nonexistence."""
    if not re.fullmatch(r'pipeline|production|resume_\d{3}',prefix) or not re.fullmatch(JOB_ID,job):
        raise ValueError('Invalid reconciliation journal/job')
    output=Path(output).resolve(strict=True);launch=P.load_launch(output,worker=True)
    with P.file_lock(output/'.dispatch.lock',blocking=False):
        path=output/(prefix+'_submissions.json');rows=P.read(path)
        matches=[r for r in rows if r['phase']==phase and r['status']=='unknown']
        if len(matches)!=1 or any(r.get('job')==job for r in rows):raise ValueError('No unique unresolved intent')
        row=matches[0]
        for other in output.glob('*_submissions.json'):
            if any(r.get('job')==job for r in P.read(other)):
                raise ValueError('Job already belongs to a recorded allocation; cannot adopt twice')
        allocation_path=output/(prefix+'_allocation.json');allocation=None
        if prefix.startswith('resume_') and (allocation_path.exists() or phase=='train' or phase.startswith('train_')):
            from .recovery import validate_receipt
            allocation=validate_receipt(output,launch,P.checked(output/'production.json'),prefix)
            if row.get('recovery_sha256')!=P.sha(allocation_path):raise ValueError('Recovery receipt bytes changed')
        keys=('phase','request','cluster','launch_sha256')+(('recovery_sha256',) if allocation is not None else ())
        if row['launch_sha256']!=launch['content_hash'] or row['intent_sha256']!=P.digest({k:row[k] for k in keys}):
            raise ValueError('Unresolved intent changed')
        if allocation is not None:
            index=rows.index(row);previous=None if index==0 else rows[index-1].get('job')
            dependency=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous
            if row['request']!=request(output,launch,phase,dependency=dependency,
                    plan=P.checked(output/'production.json'),allocation_minutes=allocation['phases'].get(phase,{}).get('minutes')):
                raise ValueError('Unresolved recovery request changed')
        text=command(['scontrol','show','job',job,'-o'])
        fields={m.group(1):m.group(2).strip() for m in re.finditer(r'(?:^|\s)(\w+)=(.*?)(?=\s\w+=|$)',text)}
        name='evrelcompiled_sporc_'+phase
        expected=dict(JobId=job,JobName=name,Account=launch['account'])
        if (any(fields.get(k)!=v for k,v in expected.items())
                or not fields.get('UserId','').endswith('('+str(os.getuid())+')')
                or shlex.split(fields.get('SubmitLine',''))!=row['request']):
            raise ValueError('Slurm job does not uniquely match this owned submission intent')
        verify_log_paths(output,name,job,row['request'],fields.get('StdOut'),fields.get('StdErr'))
        row.update(status='recorded',job=job,reconciliation=dict(verified='scontrol_submitline_user_paths_v1'))
        P.write(path,rows);journal(output,prefix)
        return dict(status='intent_reconciled',phase=phase,job=job,
            note='No new job submitted. Reviewed dispatch can finish a partial production tail.')

def job_states(jobs):
    text=command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2','--jobs='+','.join(sorted(jobs)),
                  '--format=JobIDRaw%32,State%64'])
    result={}
    for line in text.splitlines():
        fields=line.strip().split('|')
        if len(fields)<2 or fields[0] not in jobs or fields[0] in result:raise ValueError('Unrecognized accounting row')
        result[fields[0]]=fields[1].split()[0].rstrip('+')
    if set(result)!=set(jobs):raise ValueError('Accounting incomplete; no duplicate allocation permitted')
    return result


def scheduler_user():
    import pwd
    return pwd.getpwuid(os.getuid()).pw_name


def allocation_identity(jobs,launch,*,required_state='COMPLETED'):
    """Actual completed allocation, exit, command, dependency and path authority."""
    text=command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2',
        '--jobs='+','.join(sorted(jobs)),
        '--format=JobIDRaw%32,JobName%128,User%64,Account%128,Partition%64,State%64,AllocTRES%512,ExitCode%32,SubmitLine%8192,StdOut%2048,StdErr%2048'])
    result={};owner=scheduler_user();output=Path(launch['output'])
    submitted={r['phase']:r for r in journal(output,'pipeline')}
    for line in text.splitlines():
        fields=[v.strip() for v in line.split('|')]
        if len(fields)<11 or fields[0] not in jobs or fields[0] in result:raise ValueError('Unrecognized allocation identity row')
        job,name,user,account,partition,state,tres,exitcode,submitline,stdout,stderr=fields[:11]
        phase=jobs[job];values=dict(x.split('=',1) for x in tres.split(',') if '=' in x)
        gpu={k:int(v) for k,v in values.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
        expected_name='evrelcompiled_sporc_'+phase
        if (name!=expected_name or user!=owner or account!=launch['account'] or partition!='tier3'
                or state!=required_state or exitcode!='0:0'):raise ValueError('Allocation owner/name/account/partition/exit changed')
        expected=submitted[phase]['request'];actual=shlex.split(submitline)
        if not actual or Path(actual[0]).name!=Path(expected[0]).name or actual[1:]!=expected[1:]:raise ValueError('Actual allocation command/dependency changed')
        verify_log_paths(output,expected_name,job,expected,stdout,stderr)
        expected_cpu=8 if phase=='benchmark' else 2 if phase=='dispatch' else 8
        if int(values.get('cpu','0'))!=expected_cpu or int(values.get('node','0'))!=1:
            raise ValueError('Actual allocation CPU/node resources changed')
        memory=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMGT]?)',values.get('mem',''))
        if not memory:raise ValueError('Unrecognized allocated host memory')
        memory_bytes=float(memory.group(1))*1024**({'':0,'K':1,'M':2,'G':3,'T':4}[memory.group(2)])
        if memory_bytes!=(128 if phase=='benchmark' else 4 if phase=='dispatch' else 64)*2**30:raise ValueError('Actual host allocation changed')
        if phase=='benchmark':
            if not gpu or any(v!=2 for v in gpu.values()) or any(k not in ('gres/gpu','gres/gpu:a100') for k in gpu):
                raise ValueError('Benchmark did not allocate exactly two A100s')
        elif any(gpu.values()):raise ValueError('Preparation unexpectedly allocated GPU')
        result[job]=dict(phase=phase,user=user,account=account,partition=partition,state=state,gpus=gpu,
            exit_code=exitcode,command=actual,stdout=stdout,stderr=stderr,resources=values)
    if set(result)!=set(jobs):raise ValueError('Incomplete allocation identity; no admission')
    return result

def authenticate_dispatch(output,launch):
    current=os.environ.get('SLURM_JOB_ID','');rows=journal(output,'pipeline')
    matches=[r for r in rows if r['phase']=='dispatch' and r.get('job')==current]
    if len(matches)!=1:raise ValueError('Automatic dispatch requires its recorded queued allocation')
    return allocation_identity({current:'dispatch'},launch,required_state='RUNNING')

def authenticate_benchmark(output,evidence,launch):
    """Bind raw evidence to this output's completed prepare/two-A100 allocations."""
    rows=journal(output,'pipeline');phases=[r['phase'] for r in rows]
    expected=['prepare','benchmark','summary']+(['dispatch'] if launch['auto_production'] else [])
    if phases!=expected:raise ValueError('Incomplete or unexpected initial pipeline authority')
    for index,row in enumerate(rows):
        dependency=None if index==0 else ('afterany:' if row['phase']=='summary' else 'afterok:')+rows[index-1]['job']
        if (row['launch_sha256']!=launch['content_hash'] or
                row['request']!=request(output,launch,row['phase'],dependency=dependency)):
            raise ValueError('Initial pipeline request/dependency changed')
    benchmark=rows[1]['job'];prepare=rows[0]['job']
    if evidence.get('job_id')!=benchmark:raise ValueError('Raw evidence belongs to a different benchmark allocation')
    states=job_states({prepare,benchmark})
    if any(state!='COMPLETED' for state in states.values()):
        raise ValueError('Prepare/benchmark allocation is not authenticated COMPLETED')
    allocation=allocation_identity({prepare:'prepare',benchmark:'benchmark'},launch)
    return dict(prepare_job=prepare,benchmark_job=benchmark,states=states,
                allocation_sha256=P.digest(allocation))

def resume(output,*,use_previous=False,allocation_hours=None):
    output=Path(output).resolve(strict=True);launch=P.load_launch(output,worker=True)
    from . import engine,runtime as R,restart as S
    from .retention import CheckpointStore
    import torch
    with P.file_lock(output/'.dispatch.lock',blocking=False),P.file_lock(P.run_directory(output)/'.training.lock',blocking=False):
        plan=P.load_production(output,worker=True)
        rows=[]
        for path in output.glob('*_submissions.json'):
            prefix=path.name[:-len('_submissions.json')]
            rows.extend(journal(output,prefix))
        known={r['job'] for r in rows}
        if not known or any(v not in TERMINAL for v in job_states(known).values()):
            raise ValueError('All old chain jobs must be terminal before explicit resume')
        run=P.run_directory(output);store=CheckpointStore(run,plan['content_hash'])
        if (run/'health_failure.json').exists():raise ValueError('Recorded numerical health failure requires scientific review; no automatic recovery')
        if (run/'loader_failure.json').exists():raise ValueError('Loader shutdown failure requires review; no automatic recovery')
        recovered_state=None
        if (run/'training_complete.json').exists():
            if use_previous:raise ValueError('Do not roll back an already complete training')
            engine.audit_training(output,plan);phases=['complete','evaluate','report']
            report_path=Path(output)/'production/reports/report.json'
            if report_path.exists():
                report=P.checked(report_path)
                if report.get('complete') is not True or report.get('production_sha256')!=plan['content_hash']:
                    raise ValueError('Completed report authority changed')
                return dict(status='already_complete',jobs={})
        else:
            row=store.load() if not use_previous else None
            if use_previous:
                # Audit the selected previous payload BEFORE publishing its pointer.
                index=P.checked(store.pointer);entry=index.get('previous')
                if entry is None:raise ValueError('No previous generation')
                path=P.owned(run,entry['file'])
                if P.sha(path)!=entry['sha256']:raise ValueError('Previous payload corrupt')
                from part_ev_fullscale.checkpoint import trusted_load
                row=trusted_load(path)
            if row is None:raise ValueError('No complete restart; do not reset an interrupted run')
            model,opt,scaler=R.fresh('candidate',torch.device('cpu'))
            scaler=torch.amp.GradScaler('cpu',enabled=True)
            S.restore(row,model,opt,scaler,engine.authority(plan),apply_rng=False,
                      cuda_bytes=plan['runtime']['gpu']['cuda_rng_state_bytes'])
            engine.verify_history(run,row['state'],plan)
            recovered_state=row['state']
            phases=production_order(plan)
        number=1
        while (output/f'resume_{number:03d}_submissions.json').exists():number+=1
        if number>POLICY['max_resumes']:raise ValueError('Reviewed bounded resume budget exhausted; do not add allocations')
        P.check_storage(launch,production=True)
        prefix=f'resume_{number:03d}';allocation=None
        from .recovery import training_accounting,check_budget,receipt
        import sys
        if recovered_state is not None:
            accounted=training_accounting(output,launch,sys.modules[__name__])
            allocation=receipt(output,launch,plan,recovered_state,accounted,prefix,allocation_hours)
        elif allocation_hours is not None:raise ValueError('Recovery allocation ceiling applies only to unfinished training')
        def minutes(phase):return None if allocation is None else allocation['phases'].get(phase,{}).get('minutes')
        requests=[request(output,launch,p,plan=plan,allocation_minutes=minutes(p)) for p in phases]
        if allocation is not None:check_budget(launch,accounted,requests)
        preflight(output,launch,requests)
        if use_previous:store.select_previous(reviewed=True)
        if allocation is not None:
            path=output/(prefix+'_allocation.json')
            if path.exists() and P.checked(path)!=allocation:raise ValueError('Existing recovery allocation receipt differs; inspect it before retrying')
            if not path.exists():P.write(path,allocation)
        jobs={};previous=None
        for phase in phases:
            previous=submit_one(output,launch,phase,prefix=prefix,plan=plan,
                                allocation_minutes=minutes(phase),
                                dependency=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous)
            jobs[phase]=previous
        return dict(status='resume_submitted',jobs=jobs,use_previous=use_previous,
            recovery_allocation=None if allocation is None else prefix+'_allocation.json')
