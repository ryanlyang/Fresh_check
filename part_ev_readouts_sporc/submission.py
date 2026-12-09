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
from types import SimpleNamespace
from .config import MINUTES




def create(ctx):
    cfg=ctx.config;P=ctx.protocol;POLICY=cfg.POLICY;PLATFORM=cfg.RESOURCES;SCHEMA=cfg.SCHEMA;TASK=cfg.TASK
    ALLOCATION=cfg.ALLOCATION
    science_hash=cfg.science_hash;budget=cfg.budget
    JOB_ID=r'[1-9][0-9]*'
    TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
    
    def command(argv,**kwargs):
        return subprocess.check_output([str(x) for x in argv],text=True,**kwargs).strip()
    
    def environment(python,source=None):
        env=dict(os.environ)
        for key in list(env):
            if key.startswith(('SBATCH_','SLURM_','NCCL_','TORCH_NCCL_')) or key in (
                'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE',
                'MASTER_ADDR','MASTER_PORT','CUDA_VISIBLE_DEVICES','CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE',
                'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF',
                'CUBLAS_WORKSPACE_CONFIG','PYTHONHOME','EVREADOUTS_STOP_FILE','EVFRONT_STOP_FILE',
                'EVORIGIN_STOP_FILE','EVRADIATION_STOP_FILE','EVCOVARIANCE_STOP_FILE',
                'EVIDEAS_STOP_FILE','EVSG_STOP_FILE','EVRF_STOP_FILE','EVMB_STOP_FILE','EVTEMPLATE_STOP_FILE'):
                env.pop(key,None)
        binary=Path(python).parent
        env.update(PATH=str(binary)+os.pathsep+env.get('PATH',''),PYTHONNOUSERSITE='1',
            PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',
            MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        env['LD_LIBRARY_PATH']=str(binary.parent/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
        if source is not None:env['PYTHONPATH']=str(source)
        else:env.pop('PYTHONPATH',None)
        return env
    
    def request(output,launch,phase,*,dependency=None,plan=None,script=None):
        if phase in ('train','evaluate'):
            if plan is None or plan.get('authorizes_training') is not True or plan.get('tasks')!=[TASK]:
                raise ValueError('Unadmitted production request')
            minutes=60*(ALLOCATION['train_hours'] if phase=='train' else plan['recommendation']['evaluate_hours'])
            if plan.get('allocation')!=ALLOCATION:raise ValueError('Frozen allocation authority changed')
            if phase=='train' and plan['recommendation']['train_hours']!=ALLOCATION['train_hours']:
                raise ValueError('Recommendation differs from frozen train allocation')
        else:
            if phase not in MINUTES:raise ValueError('Unknown phase')
            minutes=MINUTES[phase]
        if type(minutes) is not int or minutes<=0:raise ValueError('Positive integer walltime required')
        gpu=phase in ('benchmark','train','evaluate');small=phase in ('summary','dispatch','report')
        cpus=cfg.RESOURCES['cpus'] if gpu else 2 if small else 8
        mem=128 if gpu else 8 if phase=='report' else 4 if small else 64
        output=Path(output)
        argv=['sbatch','--parsable','--job-name=evreadouts_'+cfg.method+'_'+phase,'--partition=tier3',
            '--account='+launch['account'],'--nodes=1','--ntasks=1','--cpus-per-task='+str(cpus),
            '--mem='+str(mem)+'G','--time='+str(minutes),'--output='+str(output/'logs/%x_%j.out'),
            '--error='+str(output/'logs/%x_%j.err'),'--export=ALL','--kill-on-invalid-dep=yes','--no-requeue']
        if gpu:
            if minutes*60<=POLICY['shutdown_margin']+60:raise ValueError('Allocation too short for safe warning')
            argv+=['--gres=gpu:a100:'+str(1 if phase=='evaluate' else 2),
                    '--signal=B:TERM@'+str(3600 if phase=='train' else 900)]
        if dependency:
            if not re.fullmatch(r'after(?:ok|any):[1-9][0-9]*(?::[1-9][0-9]*)*',dependency):
                raise ValueError('Invalid dependency')
            argv.append('--dependency='+dependency)
        argv+=[str(script or output/'source/sbatch/run_part_ev_readouts_sporc.sh'),str(output),phase]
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
        for name in ('sbatch','scontrol','squeue'):
            if not shutil.which(name):raise ValueError('Missing Slurm command '+name)
        command(['squeue','--me','--noheader','--format=%i'])
        check_partition(launch,requests)
        command(['scontrol','show','reservation','-o'])
        env=environment(launch['python'],Path(output)/'source')
        for row in requests:command([row[0],'--test-only',*row[1:]],env=env,stderr=subprocess.STDOUT)
    
    def dirty_relevant(repo):
        raw=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','-z','--untracked-files=all'])
        result=[]
        for record in raw.decode('utf-8').split('\0'):
            name=record[3:] if len(record)>2 and record[2]==' ' else record
            if name and P.source_allowed(name):result.append(name)
        return sorted(set(result))
    
    def freeze(repo,output,proposal):
        repo,output=Path(repo).resolve(),Path(output).resolve()
        if output.parent!=repo/'checkpoints/part_ev_readouts_sporc' or output.exists():
            raise ValueError('Fresh canonical SPORC output required')
        dirty=dirty_relevant(repo)
        if dirty:raise ValueError('Commit/push/pull relevant executable source before freezing: '+', '.join(dirty))
        commit=command(['git','-C',repo,'rev-parse','HEAD'])
        raw=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only','-z',commit])
        names=sorted(n for n in raw.decode('utf-8').split('\0') if n and P.source_allowed(n))
        required=set(P.SOURCE_FILES)|{'part_ev_readouts_sporc/model.py','part_ev_readouts_sporc/protocol.py',
            'part_ev_readouts_sporc/config.py','part_ev_readouts_sporc/runtime.py'}
        if not required<=set(names):raise ValueError('Required SPORC source is not committed')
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
        row=dict(status='unknown',phase=phase,request=argv,cluster='sporc',launch_sha256=launch['content_hash'])
        row['intent_sha256']=P.digest({k:row[k] for k in ('phase','request','cluster','launch_sha256')})
        rows.append(row);P.write(Path(output)/(prefix+'_submissions.json'),rows)
        answer=command(argv,env=environment(launch['python'],Path(output)/'source'))
        found=re.fullmatch(r'('+JOB_ID+r')(?:;[A-Za-z0-9_.-]+)?',answer)
        if not found:raise ValueError('Ambiguous sbatch acknowledgement; durable intent retained')
        row.update(status='recorded',job=found.group(1));P.write(Path(output)/(prefix+'_submissions.json'),rows)
        with (Path(output)/(prefix+'_job_ids.tsv')).open('a',encoding='utf-8') as stream:
            stream.write(phase+'\t'+row['job']+'\n');stream.flush();os.fsync(stream.fileno())
        print(f"{phase} job: {row['job']}",flush=True);return row['job']
    
    def dispatch(output,*,reviewed=False):
        output=Path(output).resolve(strict=True);launch=P.load_launch(output,worker=True)
        if not launch['auto_production'] and not reviewed:raise ValueError('Reviewed production authority required')
        with P.file_lock(output/'.dispatch.lock',blocking=False):
            plan=P.production_spec(output);rows=journal(output,'production')
            order=['train','evaluate','report'];recorded=[r['phase'] for r in rows]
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
            preflight(output,launch,requests)
            P.write(output/'production.json',plan);P.write(output/'production/campaign.json',plan)
            jobs={r['phase']:r['job'] for r in rows};previous=rows[-1]['job'] if rows else None
            for phase in missing:
                previous=submit_one(output,launch,phase,prefix='production',plan=plan,
                                    dependency=None if previous is None else 'afterok:'+previous)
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
            fields={m.group(1):m.group(2).strip() for m in re.finditer(r'(?:^|\s)(\w+)=(.*?)(?=\s\w+=|$)',text)}
            name='evreadouts_'+cfg.method+'_'+phase
            expected=dict(JobId=job,JobName=name,Account=launch['account'],
                StdOut=str(output/f'logs/{name}_{job}.out'),StdErr=str(output/f'logs/{name}_{job}.err'))
            if (any(fields.get(k)!=v for k,v in expected.items())
                    or not fields.get('UserId','').endswith('('+str(os.getuid())+')')
                    or shlex.split(fields.get('SubmitLine',''))!=row['request']):
                raise ValueError('Slurm job does not uniquely match this owned submission intent')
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

    def resume(output,*,use_previous=False):
        output=Path(output).resolve(strict=True);launch=P.load_launch(output,worker=True)
        from .retention import CheckpointStore
        engine=ctx.engine
        with P.file_lock(output/'.dispatch.lock',blocking=False),P.file_lock(P.run_directory(output)/'.training.lock',blocking=False):
            plan=P.load_production(output,worker=True);rows=[]
            for path in output.glob('*_submissions.json'):rows.extend(journal(output,path.name[:-len('_submissions.json')]))
            known={r['job'] for r in rows}
            if not known or any(v not in TERMINAL for v in job_states(known).values()):
                raise ValueError('All previous chain jobs must be terminal before reviewed continuation')
            run=P.run_directory(output);store=CheckpointStore(run,plan['content_hash'])
            if (run/'health_failure.json').exists():raise ValueError('Physics health failure requires separate data/physics review')
            if (run/'training_complete.json').exists():
                if use_previous:raise ValueError('Do not roll back complete training')
                engine.audit_training(output,plan);phases=['evaluate','report']
                path=output/'production/reports/report.json'
                if path.exists():
                    row=P.checked(path)
                    if row.get('complete') is not True or row.get('production_sha256')!=plan['content_hash']:raise ValueError('Completed report authority changed')
                    return dict(status='already_complete',jobs={})
            else:
                row=store.load() if not use_previous else None
                if use_previous:
                    index=P.checked(store.pointer);entry=index.get('previous')
                    if entry is None:raise ValueError('No previous generation')
                    path=P.owned(run,entry['file'])
                    if P.sha(path)!=entry['sha256']:raise ValueError('Previous generation corrupt')
                    from part_ev_fullscale.checkpoint import trusted_load
                    row=trusted_load(path)
                if row is None:raise ValueError('No complete training state; never reset from best weights')
                engine.audit_resume(output,plan,row);phases=['train','evaluate','report']
            number=1
            while (output/f'resume_{number:03d}_submissions.json').exists():number+=1
            if number>ALLOCATION['max_resumes']:raise ValueError('Bounded reviewed resume allowance exhausted')
            P.check_storage(launch,production=True)
            preflight(output,launch,[request(output,launch,p,plan=plan) for p in phases])
            if use_previous:store.select_previous(reviewed=True)
            previous=None;jobs={}
            for phase in phases:
                previous=submit_one(output,launch,phase,prefix=f'resume_{number:03d}',plan=plan,
                    dependency=None if previous is None else 'afterok:'+previous)
                jobs[phase]=previous
            return dict(status='resume_submitted',jobs=jobs,train_allocation_hours=ALLOCATION['train_hours'],use_previous=use_previous)
    
    def scheduler_user():
        import pwd
        return pwd.getpwuid(os.getuid()).pw_name


    def allocation_identity(jobs,launch):
        """Authenticate scheduler ownership/resources as well as completion state."""
        text=command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2',
            '--jobs='+','.join(sorted(jobs)),
            '--format=JobIDRaw%32,JobName%128,User%64,Account%128,Partition%64,State%64,AllocTRES%512'])
        result={};owner=scheduler_user()
        for line in text.splitlines():
            fields=[v.strip() for v in line.split('|')]
            if len(fields)<7 or fields[0] not in jobs or fields[0] in result:
                raise ValueError('Unrecognized allocation identity row')
            job,name,user,account,partition,state,tres=fields[:7]
            phase=jobs[job];values=dict(x.split('=',1) for x in tres.split(',') if '=' in x)
            gpu={k:int(v) for k,v in values.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
            if (name!='evreadouts_'+cfg.method+'_'+phase or user!=owner or account!=launch['account']
                    or partition!='tier3' or state!='COMPLETED'):
                raise ValueError('Benchmark allocation owner/name/account/partition/state changed')
            if phase=='benchmark':
                if not gpu or any(v!=2 for v in gpu.values()) or any(
                        k not in ('gres/gpu','gres/gpu:a100') for k in gpu):
                    raise ValueError('Benchmark did not allocate exactly two A100 GPU')
            elif any(gpu.values()):raise ValueError('Preparation unexpectedly allocated a GPU')
            result[job]=dict(phase=phase,user=user,account=account,partition=partition,state=state,gpus=gpu)
        if set(result)!=set(jobs):raise ValueError('Incomplete allocation identity; no admission')
        return result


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
        if evidence.get('scheduler',{}).get('benchmark_job')!=benchmark:raise ValueError('Raw evidence belongs to a different benchmark allocation')
        states=job_states({prepare,benchmark})
        if any(state!='COMPLETED' for state in states.values()):
            raise ValueError('Prepare/benchmark allocation is not authenticated COMPLETED')
        allocation=allocation_identity({prepare:'prepare',benchmark:'benchmark'},launch)
        return dict(prepare_job=prepare,benchmark_job=benchmark,states=states,
                    allocation_sha256=P.digest(allocation))


    exports=locals()
    return SimpleNamespace(**{name:exports[name] for name in ('command','environment','request','check_partition','preflight','dirty_relevant','freeze','journal','submit_one','dispatch','reconcile','job_states','resume','scheduler_user','allocation_identity','authenticate_benchmark')},TERMINAL=TERMINAL,JOB_ID=JOB_ID)
