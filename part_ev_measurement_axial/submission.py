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
from part_ev_tigris_direct import pipeline as direct
from . import protocol as P
from .config import MINUTES,POLICY,PLATFORM,SCHEMA,TASK,science_hash,budget

from .continuation import production_order

JOB_ID=r'[1-9][0-9]*'
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
REQUIRED_FILES={'part_ev_measurement_axial/'+name+'.py' for name in ('restart_probe','overflow_probe',
    '__init__','config','inputs','pairs','attention','block','model','oracle','fixtures','verification','packets','controls','frozen_route',
    'precision','observations','runtime','protocol','evidence','benchmark','quality','health','continuation',
    'restart','retention','engine','metrics','submission','status','diagnostics','streams','stream_probe','audit_probe')}

def command(argv,**kwargs):
    return subprocess.check_output([str(x) for x in argv],text=True,**kwargs).strip()

def environment(python,source=None):
    env=dict(os.environ)
    for key in list(env):
        if key.startswith(('SBATCH_','SLURM_','NCCL_','TORCH_NCCL_')) or key in (
            'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE',
            'MASTER_ADDR','MASTER_PORT','CUDA_VISIBLE_DEVICES','CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF',
            'CUBLAS_WORKSPACE_CONFIG','PYTHONHOME','EVMEASUREMENTAXIAL_STOP_FILE'):
            env.pop(key,None)
    binary=Path(python).parent
    env.update(PATH=str(binary)+os.pathsep+env.get('PATH',''),PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    env['LD_LIBRARY_PATH']=str(binary.parent/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    if source is not None:env['PYTHONPATH']=str(source)
    else:env.pop('PYTHONPATH',None)
    return env

def request(output,launch,phase,*,dependency=None,plan=None,script=None):
    direct.validate_phase(launch,phase,plan)
    train=phase=='train' or re.fullmatch(r'train_00[0-8]',phase) is not None
    if train or phase=='evaluate':
        if plan is None or plan.get('authorizes_training') is not True or plan.get('tasks')!=[TASK]:
            raise ValueError('Unadmitted production request')
        if train and launch.get('single_training_allocation',False):
            rec=plan['recommendation']
            if (phase!='train' or rec.get('segments')!=1 or rec.get('continuation_attempt_boundaries')!=[0,1000000]
                    or not isinstance(rec.get('train_allocations_minutes'),list) or len(rec['train_allocations_minutes'])!=1):
                raise ValueError('Full-walltime production authority forbids segmented or incomplete requests')
        if train and plan['recommendation'].get('train_allocations_minutes'):
            if phase not in production_order(plan):raise ValueError('Undeclared train segment')
            index=0 if phase=='train' else int(phase[-3:])
            minutes=plan['recommendation']['train_allocations_minutes'][index]
        else:minutes=60*plan['recommendation']['train_hours' if train else 'evaluate_hours']
    else:
        if phase not in MINUTES:raise ValueError('Unknown phase')
        minutes=MINUTES[phase]
    if type(minutes) is not int or minutes<=0:raise ValueError('Positive integer walltime required')
    if 'allocation_limit_hours' in launch:
        limit=launch['allocation_limit_hours']
        if type(limit) is not int or limit<1 or minutes>60*limit:
            raise ValueError('Allocation request exceeds the frozen per-job walltime ceiling; never truncate measured work')
    gpu=train or phase in ('benchmark','evaluate')
    cpu_resources={'prepare':(4,16),'summary':(4,16),'dispatch':(2,8),'complete':(2,8),'report':(4,32)}
    cpus,mem=(12,128) if gpu else cpu_resources[phase]
    output=Path(output)
    argv=['sbatch','--parsable','--job-name=evmeasurementaxial_tigris_'+phase+direct.suffix(launch),'--partition=tigris',
        '--account='+launch['account'],'--nodes=1','--ntasks=1','--cpus-per-task='+str(cpus),
        '--mem='+str(mem)+'G','--time='+str(minutes),'--output='+str(output/'logs/%x_%j.out'),
        '--error='+str(output/'logs/%x_%j.err'),'--export=ALL','--kill-on-invalid-dep=yes','--no-requeue']
    if launch.get('qos'):argv.append('--qos='+launch['qos'])
    if gpu:
        if minutes*60<=POLICY['shutdown_margin']+60:raise ValueError('Allocation too short for safe warning')
        argv+=['--gres=gpu:gh200:1','--signal=B:TERM@900']
    if dependency:
        if not re.fullmatch(r'after(?:ok|any):[1-9][0-9]*(?::[1-9][0-9]*)*',dependency):
            raise ValueError('Invalid dependency')
        argv.append('--dependency='+dependency)
    argv+=[str(script or output/'source/sbatch/run_part_ev_measurement_axial.sh'),str(output),phase]
    return argv

def check_requested_training_budget(output,launch,requests):
    """Reserve full requested times, including reviewed recovery; never hide retries."""
    existing=[]
    for path in Path(output).glob('*_submissions.json'):
        for row in journal(output,path.name[:-len('_submissions.json')]):existing.append(row['request'])
    total=0
    for argv in existing+requests:
        if argv[-1]=='train' or re.fullmatch(r'train_00[0-8]',argv[-1]):
            total+=int(next(v.split('=',1)[1] for v in argv if v.startswith('--time=')))
    if launch.get('max_train_hours') is not None and total>60*launch['max_train_hours']:raise ValueError('Reviewed aggregate requested training allocation ceiling exhausted')
    return total

def check_partition(launch,requests):
    text=command(['scontrol','show','partition','tigris','-o'])
    fields=dict(x.split('=',1) for x in text.split() if '=' in x)
    if fields.get('State')!='UP':raise ValueError('Tigris partition is not UP')
    limit=fields.get('MaxTime','')
    if limit!='UNLIMITED':
        found=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',limit)
        if not found:raise ValueError('Cannot establish live partition walltime')
        d,h,m,s=(int(x or 0) for x in found.groups());seconds=86400*d+3600*h+60*m+s
        if any(int(next(x.split('=',1)[1] for x in r if x.startswith('--time=')))*60>seconds for r in requests):
            raise ValueError('Measured recommendation exceeds live partition limit')

def preflight(output,launch,requests):
    for name in ('sbatch','scontrol','squeue','sacct','sacctmgr'):
        if not shutil.which(name):raise ValueError('Missing Slurm command '+name)
    queued=command(['squeue','--array','--me','--noheader','--format=%i|%q'])
    qos=resolve_qos(launch['account'],launch.get('qos'))
    if direct.enabled(launch) and any(argv[-1] in ('train','prepare','dispatch') for argv in requests):
        live=allocation_limit(dict(launch,qos_preflight=qos))
        direct.check_limits(dict(launch,allocation_limit_hours=live))
    if launch.get('qos')!=qos['qos']:raise ValueError('Actual account/QoS differs from frozen initial preflight')
    if launch.get('qos_preflight',{}).get('cluster')!=qos['cluster']:raise ValueError('Actual Slurm cluster changed')
    limits=[r.split('|') for r in qos['qos_policy'].splitlines() if r.split('|')[0]==qos['qos']]
    submitted=sum(line.strip().split('|')[-1]==qos['qos'] for line in queued.splitlines() if line.strip())
    if len(limits)!=1:raise ValueError('Ambiguous live QoS submit limit')
    value=limits[0][4] if len(limits[0])>4 else ''
    if value and value not in ('UNLIMITED','NONE','-1'):
        if not value.isdigit() or submitted+len(requests)>int(value):raise ValueError('Whole requested pipeline exceeds live QoS submitted-job allowance')
    check_partition(launch,requests)
    reservations=command(['scontrol','show','reservation','-o'])
    if reservations.strip():print('Live reservation constraints (scheduler --test-only decides feasibility):\n'+reservations,flush=True)
    env=environment(launch['python'],Path(output)/'source')
    for row in requests:command([row[0],'--test-only',*row[1:]],env=env,stderr=subprocess.STDOUT)

def resolve_qos(account,requested=None):
    user=scheduler_user()
    config=command(['scontrol','show','config'])
    match=re.search(r'(?m)^\s*ClusterName\s*=\s*(\S+)\s*$',config)
    if not match:raise ValueError('Cannot authenticate current Slurm cluster')
    cluster=match.group(1)
    raw=command(['sacctmgr','--noheader','--parsable2','show','assoc',f'Cluster={cluster}',f'User={user}',f'Account={account}',
                 'format=Partition,DefaultQOS,QOS,MaxWall'])
    rows=[line.strip().split('|')[:4] for line in raw.splitlines() if line.strip()]
    preferred=[r for r in rows if len(r)==4 and r[0]=='tigris'] or [r for r in rows if len(r)==4 and r[0]=='']
    if not preferred:raise ValueError('Cannot authenticate user/account association for Tigris')
    choices={r[1] for r in preferred if r[1]}
    qos=requested or (next(iter(choices)) if len(choices)==1 else None)
    if not qos or not re.fullmatch('[A-Za-z0-9_.-]+',qos):raise ValueError('Supply --qos when the live default is ambiguous')
    if any(r[2] and qos not in r[2].split(',') and not any(qos==x.lstrip('+') for x in r[2].split(',')) for r in preferred):
        raise ValueError('QoS not in authenticated association allowance')
    limits=command(['sacctmgr','--noheader','--parsable2','show','qos',f'Name={qos}',
                    'format=Name,MaxWall,MaxTRESPJ,MaxJobsPU,MaxSubmitPU'])
    if not any(line.split('|')[0]==qos for line in limits.splitlines()):raise ValueError('Cannot authenticate live QoS policy')
    return dict(qos=qos,user=user,account=account,cluster=cluster,associations=preferred,qos_policy=limits)

def wall_seconds(value):
    if value in ('','UNLIMITED','INFINITE','NONE','-1'):return None
    days=0
    if '-' in value:
        d,value=value.split('-',1)
        if not d.isdigit():raise ValueError('Unknown Slurm walltime')
        days=int(d)
        parts=value.split(':')
        if len(parts)==1:parts+=['0','0']
        elif len(parts)==2:parts+=['0']
    else:
        parts=value.split(':')
        if len(parts)==1:parts=['0',parts[0],'0']
        elif len(parts)==2:parts=['0']+parts
    if len(parts)!=3 or not all(p.isdigit() for p in parts):raise ValueError('Unknown Slurm walltime')
    h,m,s=map(int,parts)
    return days*86400+h*3600+m*60+s

def allocation_limit(launch):
    """S2 bound for later planning; scheduler test-only still checks each real request."""
    fields=dict(x.split('=',1) for x in command(['scontrol','show','partition','tigris','-o']).split() if '=' in x)
    if fields.get('State')!='UP':raise ValueError('Tigris partition is not UP')
    declared=launch['allocation_limit_hours'] or launch['max_train_hours']
    if direct.enabled(launch):
        if 'MaxTime' not in fields:raise ValueError('Cannot establish live partition walltime')
        declared=declared or direct.TRAIN_HOURS
    value=fields.get('MaxTime','')
    values=[value]
    qos=launch.get('qos_preflight')
    if qos is not None:
        values.extend(r[3] for r in qos['associations'])
        values.extend(line.split('|')[1] for line in qos['qos_policy'].splitlines() if line.split('|')[0]==qos['qos'])
    limits=[declared]
    for value in values:
        seconds=wall_seconds(value)
        if seconds is None:continue
        hours=seconds//3600
        if hours<1:raise ValueError('Live allocation too short')
        limits.append(hours)
    return min(limits)

def enter_segment(output,plan,phase):
    """Authenticate the immediately preceding controlled stop, not just afterany."""
    if direct.enabled(plan):return direct.verify_origin(P,journal,output,plan,phase)
    order=production_order(plan)
    if phase not in order or not (phase=='train' or phase.startswith('train_')):raise ValueError('Undeclared train phase')
    if phase.startswith('train_') and int(phase[-3:])>0:
        current=os.environ.get('SLURM_JOB_ID');found=[]
        for path in Path(output).glob('*_submissions.json'):
            rows=journal(output,path.name[:-len('_submissions.json')])
            for index,row in enumerate(rows):
                if row.get('job')==current and row['phase']==phase:
                    if index==0:
                        prefix=path.name[:-len('_submissions.json')]
                        if not re.fullmatch(r'resume_\d{3}',prefix):raise ValueError('Missing predecessor')
                        origin=P.checked(Path(output)/(prefix+'_origin.json'))
                        run=P.run_directory(output)
                        if (origin.get('production_sha256')!=plan['content_hash'] or origin.get('reviewed') is not True
                                or origin.get('first_phase')!=phase or origin.get('restart_index_sha256')!=P.sha(run/'restart_index.json')):
                            raise ValueError('Unverified reviewed recovery origin')
                        found.append(None)
                    else:found.append(rows[index-1])
        if len(found)!=1:raise ValueError('Segment has no unique recorded predecessor')
        previous=found[0];run=P.run_directory(output)
        if previous is None:pass  # Explicit reviewed recovery, not an automatic successor.
        elif (run/'training_complete.json').exists():
            from .engine import audit_training
            audit_training(output,plan)
        else:
            stop=P.checked(run/'stops'/f"{previous['job']}.json")
            if (stop.get('production_sha256')!=plan['content_hash'] or stop.get('job')!=previous['job']
                    or stop.get('phase')!=previous['phase'] or stop.get('controlled') is not True
                    or stop.get('restart_sha256')!=P.sha(run/'restart_index.json')):
                raise ValueError('Unverified predecessor continuation commit')
            raw=command(['sacct','-X','--noheader','--parsable2','--jobs='+previous['job'],
                         '--format=JobIDRaw,User,Account,JobName,State,ExitCode'])
            fields=raw.strip().split('|');launch=P.load_launch(output)
            if (len(fields)<6 or fields[:4]!=[previous['job'],scheduler_user(),launch['account'],'evmeasurementaxial_tigris_'+previous['phase']]
                    or fields[4]!='FAILED' or fields[5]!='75:0'):
                raise ValueError('Predecessor was not the owned deliberate exit-75 allocation')
    boundaries=plan['recommendation'].get('continuation_attempt_boundaries')
    return None if not boundaries else boundaries[(0 if phase=='train' else int(phase[-3:]))+1]

def record_stop(output,plan,phase):
    from . import runtime as R
    import time
    run=P.run_directory(output);index=P.checked(run/'restart_index.json');state=index['latest']['state']
    job=os.environ.get('SLURM_JOB_ID','')
    if not re.fullmatch(JOB_ID,job):raise ValueError('Stop requires an owned allocation identity')
    planned=R.ATTEMPT_LIMIT is not None and state['step']>=R.ATTEMPT_LIMIT
    deadline=time.monotonic()>=R.DEADLINE
    validation_margin=(state['phase']=='validation_pending' and state['validated_checks']<state['step']//20000
        and not direct.enabled(plan) and time.monotonic()+plan['recommendation']['validation_seconds']/50>=R.DEADLINE)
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
    if output.parent!=repo/'checkpoints/part_ev_measurement_axial' or output.exists():
        raise ValueError('Fresh canonical measurement_axial-geometry output required')
    dirty=dirty_relevant(repo)
    if dirty:raise ValueError('Commit/push/pull relevant executable source before freezing: '+', '.join(dirty))
    commit=command(['git','-C',repo,'rev-parse','HEAD'])
    raw=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only','-z',commit])
    names=sorted(n for n in raw.decode('utf-8').split('\0') if n and P.source_allowed(n))
    required=set(P.SOURCE_FILES)|REQUIRED_FILES
    if not required<=set(names):raise ValueError('Required measurement_axial-geometry source is not committed')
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
        # Git may normalize Windows CRLF to LF. Verify the actual archive
        # before creating any output, rather than discovering it in prepare.
        P.locked_data_config_sha256(archive.extractfile('particle_transformer/data/JetClass/JetClass_full.yaml').read())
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
    if direct.enabled(launch) and ';' in answer and answer.split(';',1)[1]!=launch.get('qos_preflight',{}).get('cluster'):
        raise ValueError('Foreign/unknown Slurm cluster acknowledgement; durable intent retained')
    row.update(status='recorded',job=found.group(1));P.write(Path(output)/(prefix+'_submissions.json'),rows)
    with (Path(output)/(prefix+'_job_ids.tsv')).open('a',encoding='utf-8') as stream:
        stream.write(phase+'\t'+row['job']+'\n');stream.flush();os.fsync(stream.fileno())
    print(f"{phase} job: {row['job']}",flush=True);return row['job']


def finish_pipeline(output,launch,*,reviewed=False):
    """Initial submission or reviewed missing-tail repair; never duplicate a root."""
    output=Path(output)
    with P.file_lock(output/'.initial_pipeline.lock',blocking=False):
        rows=journal(output,'pipeline');order=direct.phases(launch)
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
            if recorded!=order[:len(rows)] or P.checked(direct.dispatch_file(output,launch))!=plan:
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
        check_requested_training_budget(output,launch,requests)
        preflight(output,launch,requests)
        direct.write_request(P,output,launch,plan,rows)
        jobs={r['phase']:r['job'] for r in rows};previous=rows[-1]['job'] if rows else None
        for phase in missing:
            previous=submit_one(output,launch,phase,prefix='production',plan=plan,
                                dependency=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous)
            jobs[phase]=previous
        return dict(status='submitted',jobs=jobs,production=str(output/'production'))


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
        fields=parse_scontrol(text)
        name='evmeasurementaxial_tigris_'+phase+direct.suffix(launch)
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


def parse_scontrol(text):
    key=r'[A-Za-z][A-Za-z0-9_:/]*';fields={}
    for match in re.finditer(r'(?:^|\s)('+key+r')=(.*?)(?=\s'+key+r'=|$)',text):
        if match.group(1) in fields:raise ValueError('Duplicate scontrol field')
        fields[match.group(1)]=match.group(2).strip()
    return fields


def verify_log_paths(output,name,job,argv,stdout,stderr):
    """Accept only the submitted Slurm patterns or their exact owned expansions."""
    if not re.fullmatch(JOB_ID,job):raise ValueError('Invalid allocation log identity')
    for option,suffix,observed in (('--output=','out',stdout),('--error=','err',stderr)):
        pattern=str(Path(output)/f'logs/%x_%j.{suffix}')
        expanded=str(Path(output)/f'logs/{name}_{job}.{suffix}')
        submitted=[v[len(option):] for v in argv if v.startswith(option)]
        if submitted!=[pattern] or observed not in (pattern,expanded):
            raise ValueError('Actual allocation output paths changed: '+str(dict(
                option=option,submitted=submitted,observed=observed,pattern=pattern,expanded=expanded)))


def allocation_identity(jobs,launch,*,required_state='COMPLETED',plan=None):
    """Actual completed allocation, exit, command, dependency and path authority."""
    text=command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2',
        '--jobs='+','.join(sorted(jobs)),
        '--format=JobIDRaw%32,JobName%128,User%64,Account%128,Partition%64,State%64,AllocTRES%512,ExitCode%32,SubmitLine%8192,StdOut%2048,StdErr%2048,QOS%128'])
    result={};owner=scheduler_user();output=Path(launch['output'])
    submitted={}
    for path in output.glob('*_submissions.json'):
        prefix=path.name[:-len('_submissions.json')]
        for r in journal(output,prefix):
            if r['job'] in jobs:
                if r['job'] in submitted:raise ValueError('Job recorded under multiple authorities')
                submitted[r['job']]=r
    for line in text.splitlines():
        fields=[v.strip() for v in line.split('|')]
        if len(fields)<12 or fields[0] not in jobs or fields[0] in result:raise ValueError('Unrecognized allocation identity row')
        job,name,user,account,partition,state,tres,exitcode,submitline,stdout,stderr=fields[:11]
        if fields[11]!=launch.get('qos'):raise ValueError('Actual allocation QoS differs')
        phase=jobs[job];values=dict(x.split('=',1) for x in tres.split(',') if '=' in x)
        gpu={k:int(v) for k,v in values.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
        expected_name='evmeasurementaxial_tigris_'+phase+direct.suffix(launch)
        if (name!=expected_name or user!=owner or account!=launch['account'] or partition!='tigris'
                or state!=required_state or exitcode!='0:0'):raise ValueError('Allocation owner/name/account/partition/exit changed')
        if (job not in submitted or submitted[job]['phase']!=phase or submitted[job]['launch_sha256']!=launch['content_hash']
                or submitted[job]['cluster']!='tigris'):raise ValueError('Unrecorded/mismatched allocation authority')
        expected=submitted[job]['request'];actual=shlex.split(submitline)
        dependency=next((v.split('=',1)[1] for v in expected if v.startswith('--dependency=')),None)
        canonical=request(output,launch,phase,dependency=dependency,plan=plan)
        if canonical!=expected:raise ValueError('Recorded allocation differs from frozen request')
        if not actual or Path(actual[0]).name!=Path(expected[0]).name or actual[1:]!=expected[1:]:raise ValueError('Actual allocation command/dependency changed')
        verify_log_paths(output,expected_name,job,actual,stdout,stderr)
        is_gpu=phase in ('benchmark','evaluate','train') or phase.startswith('train_')
        cpu_resources={'prepare':(4,16),'summary':(4,16),'dispatch':(2,8),'complete':(2,8),'report':(4,32)}
        expected_cpu,expected_mem=(12,128) if is_gpu else cpu_resources[phase]
        if int(values.get('cpu','0'))!=expected_cpu or int(values.get('node','0'))!=1:
            raise ValueError('Actual allocation CPU/node resources changed')
        memory=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMGT]?)',values.get('mem',''))
        if not memory:raise ValueError('Unrecognized allocated host memory')
        memory_bytes=float(memory.group(1))*1024**({'':0,'K':1,'M':2,'G':3,'T':4}[memory.group(2)])
        if memory_bytes!=expected_mem*2**30:raise ValueError('Actual host allocation changed')
        if is_gpu:
            if not gpu or any(v!=1 for v in gpu.values()) or any(k not in ('gres/gpu','gres/gpu:gh200') for k in gpu):
                raise ValueError('Benchmark did not allocate exactly one GH200')
        elif any(gpu.values()):raise ValueError('Preparation unexpectedly allocated GPU')
        result[job]=dict(phase=phase,user=user,account=account,partition=partition,state=state,gpus=gpu,
            exit_code=exitcode,command=actual,stdout=stdout,stderr=stderr,resources=values)
    if set(result)!=set(jobs):raise ValueError('Incomplete allocation identity; no admission')
    return result

def authenticate_worker(output,launch,plan,phase):
    current=os.environ.get('SLURM_JOB_ID','')
    if not re.fullmatch(JOB_ID,current):raise ValueError('Production worker requires its owned queued allocation')
    return allocation_identity({current:phase},launch,required_state='RUNNING',plan=plan)

def authenticate_dispatch(output,launch):
    current=os.environ.get('SLURM_JOB_ID','');rows=journal(output,'pipeline')
    matches=[r for r in rows if r['phase']=='dispatch' and r.get('job')==current]
    if len(matches)!=1:raise ValueError('Automatic dispatch requires its recorded queued allocation')
    return allocation_identity({current:'dispatch'},launch,required_state='RUNNING')

def authenticate_benchmark(output,evidence,launch):
    """Bind raw evidence to this output's completed prepare/GH200 allocations."""
    rows=journal(output,'pipeline');phases=[r['phase'] for r in rows]
    expected=['prepare','benchmark','summary','dispatch']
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
            report_path=Path(output)/'production/reports/measurement_axial_report.json'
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
            order=production_order(plan);training=order[:-3]
            boundaries=plan['recommendation']['continuation_attempt_boundaries'];state=row['state']
            index=next((i for i,stop in enumerate(boundaries[1:]) if stop>state['step'] or
                stop==state['step'] and (state['validated_checks']<state['step']//20000 or state['step']==1000000)),len(training)-1)
            phases=training[index:]+order[-3:]
        number=1
        while (output/f'resume_{number:03d}_submissions.json').exists():number+=1
        if number>POLICY['max_resumes']:raise ValueError('Reviewed bounded resume budget exhausted; do not add allocations')
        P.check_storage(launch,production=True)
        requests=[request(output,launch,p,plan=plan) for p in phases]
        check_requested_training_budget(output,launch,requests)
        preflight(output,launch,requests)
        if use_previous:store.select_previous(reviewed=True)
        prefix=f'resume_{number:03d}';jobs={};previous=None
        P.write(output/(prefix+'_origin.json'),P.hashed(dict(reviewed=True,production_sha256=plan['content_hash'],
          first_phase=phases[0],restart_index_sha256=P.sha(store.pointer),old_jobs=sorted(known))))
        for phase in phases:
            previous=submit_one(output,launch,phase,prefix=prefix,plan=plan,
                                dependency=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous)
            jobs[phase]=previous
        return dict(status='resume_submitted',jobs=jobs,use_previous=use_previous)
