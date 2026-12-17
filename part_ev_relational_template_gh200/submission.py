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

from .continuation import production_order
from . import direct as D

JOB_ID=r'[1-9][0-9]*'
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
REQUIRED_FILES={'part_ev_relational_template_gh200/'+name+'.py' for name in ('__init__','context','config','precision','model','runtime','protocol','evidence','memory_evidence','benchmark','verification','population','restart','retention','engine','submission','status','continuation')}
from part_ev_relational_template.submission import REQUIRED_FILES as MODEL_FILES
REQUIRED_FILES|=MODEL_FILES
REQUIRED_FILES.add('part_ev_relational_template_gh200/shape_audit.py')
REQUIRED_FILES.add('part_ev_relational_template_gh200/execution.py')
REQUIRED_FILES.add('part_ev_relational_template_gh200/direct.py')
REQUIRED_FILES|={'part_ev_relational_template_gh200/'+name+'.py' for name in ('restart_policy','restart_packets','restart_probe','restart_evidence')}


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
            'EVRELATIONAL_GH200_STOP_FILE','EVRELATIONAL_GH200_STARTED_AT'):
            env.pop(key,None)
    binary=Path(python).parent
    env.update(PATH=str(binary)+os.pathsep+env.get('PATH',''),PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    env['OMP_NUM_THREADS']='4'
    from .execution import K
    env=K.environment(env)
    env['LD_LIBRARY_PATH']=str(binary.parent/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    if source is not None:env['PYTHONPATH']=str(source)
    else:env.pop('PYTHONPATH',None)
    return env

def request(output,launch,phase,*,dependency=None,plan=None,script=None):
    D.validate_phase(launch,phase,plan)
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
    if type(minutes) is not int or minutes<=0:raise ValueError('Positive integer walltime required')
    if train:
        if (phase!='train' or launch.get('single_training_allocation') is not True
                or launch.get('production_walltime_minutes')!=28800 or minutes!=28800):
            raise ValueError('Only an admitted exact twenty-day training request is allowed')
    if 'allocation_limit_hours' in launch:
        limit=launch['allocation_limit_hours']
        if type(limit) is not int or limit<1 or minutes>60*limit:
            raise ValueError('Allocation request exceeds the frozen per-job walltime ceiling; never truncate measured work')
    gpu=train or phase in ('benchmark','evaluate');small=phase in ('summary','dispatch','report')
    distributed=train or phase=='benchmark'
    nodes=2 if distributed else 1
    cpus=12 if gpu else 2 if small else 8
    mem=128 if gpu else 16 if phase=='report' else 4 if small else 64
    output=Path(output)
    argv=['sbatch','--parsable','--job-name=evrelational_gh200_'+phase+D.suffix(launch),'--partition=tigris',
        '--account='+launch['account'],'--nodes='+str(nodes),'--ntasks='+str(nodes),'--ntasks-per-node=1','--cpus-per-task='+str(cpus),
        '--mem='+str(mem)+'G','--time='+str(minutes),'--output='+str(output/'logs/%x_%j.out'),
        '--error='+str(output/'logs/%x_%j.err'),'--export=ALL','--kill-on-invalid-dep=yes','--no-requeue']
    if gpu:
        if minutes*60<=POLICY['shutdown_margin']+60:raise ValueError('Allocation too short for safe warning')
        argv+=['--gres=gpu:gh200:1','--signal=B:TERM@900']
    if dependency:
        if not re.fullmatch(r'after(?:ok|any):[1-9][0-9]*(?::[1-9][0-9]*)*',dependency):
            raise ValueError('Invalid dependency')
        argv.append('--dependency='+dependency)
    argv+=[str(script or output/'source/sbatch/run_part_ev_relational_template_gh200.sh'),str(output),phase]
    return argv

def check_partition(launch,requests):
    text=command(['scontrol','show','partition','tigris','-o'])
    fields=dict(x.split('=',1) for x in text.split() if '=' in x)
    if fields.get('State')!='UP':raise ValueError('GH200 tigris partition is not UP')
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
    requests=list(requests)
    if D.enabled(launch) and any(row[-1] in ('prepare','dispatch') for row in requests):
        requests.append(request(Path(output),launch,'train',plan=D.preflight_plan(launch),script=requests[0][-3]))
    benchmarks=[row for row in requests if '--job-name=evrelational_gh200_benchmark' in row]
    if benchmarks:
        # Resource feasibility only. This request is never submitted and grants
        # no production authority; admission still reconstructs the full proof.
        # Preserve the caller's existing launcher: the initial preflight runs
        # before the frozen output/source exists; later calls use that snapshot.
        probe=[('--time=28800' if a.startswith('--time=') else a) for a in benchmarks[0]]
        requests.append(probe)
    check_partition(launch,requests)
    reservations=command(['scontrol','show','reservation','-o'])
    if reservations.strip():print('Live reservation constraints (scheduler --test-only decides feasibility):\n'+reservations,flush=True)
    env=environment(launch['python'],Path(output)/'source')
    for row in requests:
        try:command([row[0],'--test-only',*row[1:]],env=env,stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as error:
            detail=error.output or '(Slurm returned no diagnostic output)'
            if isinstance(detail,bytes):detail=detail.decode('utf-8',errors='replace')
            minutes=next(a.split('=',1)[1] for a in row if a.startswith('--time='))
            raise ValueError(f'Slurm preflight rejected {row[-1]} ({minutes} minutes, exit {error.returncode}):\n{detail.strip()}') from error

def allocation_limit(launch):
    """S2 bound for later planning; scheduler test-only still checks each real request."""
    fields=dict(x.split('=',1) for x in command(['scontrol','show','partition','tigris','-o']).split() if '=' in x)
    if fields.get('State')!='UP':raise ValueError('GH200 tigris partition is not UP')
    declared=launch['allocation_limit_hours'];value=fields.get('MaxTime','')
    if value=='UNLIMITED':return declared
    match=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',value)
    if not match:raise ValueError('Unknown live allocation limit')
    d,h,m,s=(int(v or 0) for v in match.groups());hours=(d*86400+h*3600+m*60+s)//3600
    if hours<1:raise ValueError('Live allocation too short')
    if declared!=480 or hours<480:raise ValueError('The full requested twenty-day allocation is unavailable; never shorten it')
    return 480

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
            if (len(fields)<6 or fields[:4]!=[previous['job'],scheduler_user(),launch['account'],'evrelational_gh200_'+previous['phase']]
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
    validation_margin=(not D.enabled(plan) and state['phase']=='validation_pending' and state['validated_checks']<state['step']//20000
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
    if output.parent!=repo/'checkpoints/part_ev_relational_template_gh200' or output.exists():
        raise ValueError('Fresh canonical relational-template GH200 output required')
    dirty=dirty_relevant(repo)
    if dirty:raise ValueError('Commit/push/pull relevant executable source before freezing: '+', '.join(dirty))
    commit=command(['git','-C',repo,'rev-parse','HEAD'])
    raw=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only','-z',commit])
    names=sorted(n for n in raw.decode('utf-8').split('\0') if n and P.source_allowed(n))
    required=set(P.SOURCE_FILES)|REQUIRED_FILES
    if not required<=set(names):raise ValueError('Required relational-template GH200 source is not committed')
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
    for row in rows:
        if row.get('intent_sha256')!=P.digest({k:row[k] for k in ('phase','request','cluster','launch_sha256')}):
            raise ValueError('Submission intent authority changed')
    return rows

def submit_one(output,launch,phase,*,prefix,dependency=None,plan=None):
    rows=journal(output,prefix)
    if any(r['phase']==phase for r in rows):raise ValueError('Phase already submitted')
    argv=request(output,launch,phase,dependency=dependency,plan=plan)
    row=dict(status='unknown',phase=phase,request=argv,cluster='tigris',launch_sha256=launch['content_hash'])
    row['intent_sha256']=P.digest({k:row[k] for k in ('phase','request','cluster','launch_sha256')})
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
        rows=journal(output,'pipeline');order=D.phases(launch) if D.enabled(launch) else ['prepare','benchmark','summary']+(['dispatch'] if launch['auto_production'] else [])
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
        order=production_order(plan);recorded=[r['phase'] for r in rows]
        if rows:
            if recorded!=order[:len(rows)] or P.checked(D.dispatch_file(output,launch))!=plan:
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
        preflight(output,launch,requests)
        D.write_request(P,output,launch,plan,rows)
        jobs={r['phase']:r['job'] for r in rows};previous=rows[-1]['job'] if rows else None
        for phase in missing:
            previous=submit_one(output,launch,phase,prefix='production',plan=plan,
                                dependency=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous)
            jobs[phase]=previous
        return dict(status='submitted',jobs=jobs,production=str(output/'production'))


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
        if row['launch_sha256']!=launch['content_hash'] or row['intent_sha256']!=P.digest(
                {k:row[k] for k in ('phase','request','cluster','launch_sha256')}):
            raise ValueError('Unresolved intent changed')
        text=command(['scontrol','show','job',job,'-o'])
        fields={m.group(1):m.group(2).strip() for m in re.finditer(r'(?:^|\s)(\w+)=(.*?)(?=\s\w+=|$)',text)}
        name='evrelational_gh200_'+phase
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
    if D.enabled(launch):
        import sys
        return D.authenticate_allocations(sys.modules[__name__],jobs,launch,required_state=required_state)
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
        expected_name='evrelational_gh200_'+phase
        if (name!=expected_name or user!=owner or account!=launch['account'] or partition!='tigris'
                or state!=required_state or exitcode!='0:0'):raise ValueError('Allocation owner/name/account/partition/exit changed')
        expected=submitted[phase]['request'];actual=shlex.split(submitline)
        if not actual or Path(actual[0]).name!=Path(expected[0]).name or actual[1:]!=expected[1:]:raise ValueError('Actual allocation command/dependency changed')
        verify_log_paths(output,expected_name,job,expected,stdout,stderr)
        expected_cpu=24 if phase=='benchmark' else 2 if phase=='dispatch' else 8
        expected_nodes=2 if phase=='benchmark' else 1
        if int(values.get('cpu','0'))!=expected_cpu or int(values.get('node','0'))!=expected_nodes:
            raise ValueError('Actual allocation CPU/node resources changed')
        memory=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMGT]?)',values.get('mem',''))
        if not memory:raise ValueError('Unrecognized allocated host memory')
        memory_bytes=float(memory.group(1))*1024**({'':0,'K':1,'M':2,'G':3,'T':4}[memory.group(2)])
        if memory_bytes!=(256 if phase=='benchmark' else 4 if phase=='dispatch' else 64)*2**30:raise ValueError('Actual host allocation changed')
        if phase=='benchmark':
            if not gpu or any(v!=2 for v in gpu.values()) or any(k not in ('gres/gpu','gres/gpu:gh200') for k in gpu):
                raise ValueError('Benchmark did not allocate exactly two GH200s')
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
    """Bind raw evidence to this output's completed prepare/two-GH200 allocations."""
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

def resume(output,*,use_previous=False):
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
            phases=production_order(plan)
        number=1
        while (output/f'resume_{number:03d}_submissions.json').exists():number+=1
        if number>POLICY['max_resumes']:raise ValueError('Reviewed bounded resume budget exhausted; do not add allocations')
        P.check_storage(launch,production=True)
        preflight(output,launch,[request(output,launch,p,plan=plan) for p in phases])
        if use_previous:store.select_previous(reviewed=True)
        prefix=f'resume_{number:03d}';jobs={};previous=None
        if D.enabled(plan) and phases[0]=='train':
            P.write(output/(prefix+'_origin.json'),P.hashed(dict(production_sha256=plan['content_hash'],
                reviewed=True,first_phase='train',restart_index_sha256=P.sha(store.pointer),measured_feasibility=False)))
        for phase in phases:
            previous=submit_one(output,launch,phase,prefix=prefix,plan=plan,
                                dependency=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous)
            jobs[phase]=previous
        return dict(status='resume_submitted',jobs=jobs,use_previous=use_previous)
