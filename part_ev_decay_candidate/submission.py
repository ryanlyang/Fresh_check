"""Decay-only Slurm requests, durable journals and legacy-owner interlock."""
from contextlib import contextmanager,ExitStack
import io
import os
from pathlib import Path,PurePosixPath
import re
import subprocess
import tarfile
from . import protocol as P


def command(argv,**kwargs):return subprocess.check_output([str(x) for x in argv],text=True,**kwargs).strip()


def environment(python,*,source=None):
    env={k:v for k,v in os.environ.items() if not k.startswith(('SBATCH_','SLURM_','NCCL_','TORCH_NCCL_'))}
    for key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE',
        'MASTER_ADDR','MASTER_PORT','CUDA_VISIBLE_DEVICES','PYTHONPATH','EVDH_STOP_FILE',
        'CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','CUBLAS_WORKSPACE_CONFIG'):
        env.pop(key,None)
    binary=Path(python).parent
    env.update(PATH=str(binary)+os.pathsep+env.get('PATH',''),
        LD_LIBRARY_PATH=str(binary.parent/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH',''),
        PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    if source:env['PYTHONPATH']=str(source)
    return env


def request(output,launch,phase,*,dependency=None,spec=None):
    if phase not in ('dispatch','train','evaluate','report'):raise ValueError('Only decay follow-up/production phases are supported')
    gpu=phase in ('train','evaluate')
    if gpu:
        if spec is None or spec.get('production_arms')!=['decay'] or spec.get('authorizes_control_training') is not False:
            raise ValueError('Measured decay-only production admission required')
        minutes=60*spec['models'][0][phase+'_hours']
    else:minutes=30 if phase=='dispatch' else 60
    row=['sbatch','--parsable','--job-name=evdhc_'+phase,'--partition=tigris',
        '--account='+launch['account'],'--nodes=1','--ntasks=1',
        '--cpus-per-task='+str(12 if gpu else 2),'--mem='+str(128 if gpu else 4 if phase=='dispatch' else 8)+'G',
        '--time='+str(minutes),'--output='+str(Path(output)/'logs/%x_%j.out'),
        '--error='+str(Path(output)/'logs/%x_%j.err'),'--export=ALL','--kill-on-invalid-dep=yes','--no-requeue']
    if gpu:row+=['--gres=gpu:gh200:1','--signal=B:USR1@900']
    if dependency:row+=['--dependency='+dependency]
    return row+[str(Path(output)/'source/sbatch/run_part_ev_decay_candidate.sh'),str(output),phase]


def preflight(output,launch,*,spec=None,phases=('dispatch',)):
    import shutil
    for tool in ('sbatch','scontrol','squeue'):
        if not shutil.which(tool):raise ValueError('Missing Slurm command '+tool)
    command(['squeue','--me','--noheader','--format=%i'])
    requests=[request(output,launch,p,spec=spec,dependency='afterok:'+launch['summary_job'] if p=='dispatch' else None) for p in phases]
    fields=dict(x.split('=',1) for x in command(['scontrol','show','partition','tigris','-o']).split() if '=' in x)
    if fields.get('State')!='UP':raise ValueError('tigris is not UP')
    limit=fields.get('MaxTime','');maximum=max(int(next(a.split('=',1)[1] for a in r if a.startswith('--time='))) for r in requests)
    if limit!='UNLIMITED':
        match=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',limit)
        if not match:raise ValueError('Cannot establish live partition walltime')
        days,hours,minutes,seconds=[int(x or 0) for x in match.groups()]
        if maximum*60>days*86400+hours*3600+minutes*60+seconds:raise ValueError('Recommendation exceeds live partition limit; never clamp')
    for row in requests:
        command([row[0],'--test-only',*row[1:]],env=environment(launch['python']),stderr=subprocess.STDOUT)


def freeze(repo,output,proposal):
    repo,output=Path(repo),Path(output)
    if output.exists():raise FileExistsError('Fresh output required; inspect old journals before retry')
    dirty=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','-z','--untracked-files=all'])
    for record in dirty.decode('utf-8').split('\0'):
        # -z leaves spaces unquoted; rename records additionally contain the
        # original path without a status prefix, which is checked as well.
        name=record[3:] if len(record)>2 and record[2]==' ' else record
        if name.endswith(('.py','.sh','.yaml','.yml')):
            raise ValueError('Commit/push/pull relevant source before freezing: '+name)
    commit=command(['git','-C',repo,'rev-parse','HEAD'])
    blob=subprocess.check_output(['git','-C',str(repo),'archive','--format=tar',commit])
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as archive:
        members=archive.getmembers()
        for m in members:
            p=PurePosixPath(m.name)
            if (p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name
                    or '\n' in m.name or '\r' in m.name or not (m.isdir() or m.isfile())):
                raise ValueError('Unsafe archive member: '+m.name)
        required={'part_ev_decay_candidate/backend.py','scripts/run_part_ev_decay_candidate.py','sbatch/run_part_ev_decay_candidate.sh'}
        if not required.issubset({m.name for m in members}):raise ValueError('New files are not committed')
        output.parent.mkdir(parents=True,exist_ok=True)
        output.mkdir();(output/'logs').mkdir()
        for m in members:
            path=output/'source'/m.name
            if m.isdir():path.mkdir(parents=True,exist_ok=True)
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(archive.extractfile(m).read())
    manifest=P.inventory(output/'source');P.write(output/'source_manifest.json',manifest)
    launch=P.hashed(dict(proposal,commit=commit,source_sha256=P.digest(manifest)))
    P.write(output/'launch.json',launch)
    lines=[f'{P.sha(output/n)}  {n}' for n in ('launch.json','source_manifest.json')]
    lines += [f'{v}  source/{k}' for k,v in sorted(manifest.items())]
    (output/'snapshot.sha256').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return launch


def journal(output,prefix='production'):
    path=Path(output)/(prefix+'_submissions.json');rows=P.read(path) if path.exists() else []
    if (any(r.get('status')!='recorded' or not re.fullmatch(r'\d+',r.get('job','')) for r in rows)
            or len({r['phase'] for r in rows})!=len(rows) or len({r['job'] for r in rows})!=len(rows)):
        raise ValueError('Uncertain or duplicate submission journal; reconcile before retrying')
    return rows


def submit_one(output,launch,phase,*,prefix='production',dependency=None,spec=None):
    rows=journal(output,prefix)
    if phase in {r['phase'] for r in rows}:raise ValueError('Phase already submitted')
    argv=request(output,launch,phase,dependency=dependency,spec=spec)
    entry=dict(phase=phase,arm='decay',status='unknown',request=argv);rows.append(entry)
    path=Path(output)/(prefix+'_submissions.json');P.write(path,rows)
    answer=command(argv,env=environment(launch['python']))
    match=re.fullmatch(r'(\d+)(?:;[A-Za-z0-9_.-]+)?',answer)
    if not match:raise ValueError('Ambiguous sbatch reply; reconcile saved intent, do not retry blindly')
    entry.update(status='recorded',job=match.group(1));P.write(path,rows)
    with (Path(output)/(prefix+'_job_ids.tsv')).open('a',encoding='utf-8') as stream:
        stream.write(phase+'\t'+entry['job']+'\n');stream.flush();os.fsync(stream.fileno())
    print(phase+' job: '+entry['job'],flush=True)
    return entry['job']


@contextmanager
def locks(launch,backend):
    with ExitStack() as stack:
        stack.enter_context(backend.S.locks(launch['repo'],Path(launch['benchmark']).parent))
        stack.enter_context(backend.P.file_lock(Path(launch['output']).parent/'.submission.lock'))
        yield


def owner_path(launch):
    # The ORIGINAL dispatcher reads this path too, blocking accidental paired
    # control dispatch once the separate decay-only output owns the work.
    return Path(launch['benchmark']).parent/('tigris_'+launch['pending']['legacy_science_sha256']+'.production-owner.json')


def owner(launch,spec):
    return dict(output=launch['output'],benchmark=launch['benchmark'],campaign_sha256=spec['content_hash'],
        schema=P.SCHEMA,production_arms=['decay'],authorizes_control_training=False)


def live_summary(launch):
    """Reject a mistaken dependency even if an unrelated job has a valid ID."""
    data=command(['scontrol','show','job',launch['summary_job'],'-o'])
    # Values such as Command/StdOut may contain spaces. Split on field labels,
    # not on every whitespace character, and require each label to be unique.
    # Slurm also emits compound labels (AllocNode:Sid, CPUs/Task,
    # ReqB:S:C:T, Socks/Node). They must terminate the preceding value too.
    labels=list(re.finditer(r'(?:^|\s)([A-Za-z][A-Za-z0-9_:/]*)=',data))
    fields={m[1]:data[m.end():labels[i+1].start() if i+1<len(labels) else len(data)].strip()
        for i,m in enumerate(labels)}
    if len(fields)!=len(labels):raise ValueError('Duplicate Slurm job identity fields')
    benchmark=Path(launch['benchmark'])
    expected=dict(JobId=launch['summary_job'],JobName='evdh_tigris_summary',Partition='tigris',
        Command=str(benchmark/'source/sbatch/run_part_ev_decay_hypotheses.sh'),
        StdOut=str(benchmark/'logs'/('evdh_tigris_summary_'+launch['summary_job']+'.out')))
    mismatches=[f'{k}: expected {v!r}, observed {fields.get(k)!r}' for k,v in expected.items() if fields.get(k)!=v]
    if fields.get('JobState') not in ('PENDING','RUNNING','COMPLETING','COMPLETED'):
        mismatches.append('JobState: observed '+repr(fields.get('JobState')))
    if mismatches:
        raise ValueError('Summary dependency check failed; no follow-up queued: '+'; '.join(mismatches))


def attach(output,launch,backend):
    """Queue one CPU dispatcher; no benchmark pass or GPU time is assumed yet."""
    output=Path(output)
    with locks(launch,backend):
        marker=output.parent/(P.digest(dict(benchmark=launch['benchmark']))+'.followup-owner.json')
        if marker.exists() and P.read(marker)!=dict(output=str(output),summary_job=launch['summary_job']):
            raise ValueError('Another follow-up is already attached to this decay benchmark')
        rows=journal(output,'followup')
        if rows:
            if {r['phase'] for r in rows}!={'dispatch'} or not marker.exists():raise ValueError('Partial attachment; reconcile before retry')
            return dict(status='already_attached',dispatch=rows[0]['job'])
        if owner_path(launch).exists() or any((Path(launch['benchmark'])/n).exists() for n in ('production.json','production_submissions.json')):
            raise ValueError('Decay production already has an owner or submission intent')
        live_summary(launch);P.storage(output);preflight(output,launch)
        P.write(marker,dict(output=str(output),summary_job=launch['summary_job']))
        job=submit_one(output,launch,'dispatch',prefix='followup',dependency='afterok:'+launch['summary_job'])
        return dict(status='attached',dispatch=job,dependency='afterok:'+launch['summary_job'],
            production_arms=['decay'],authorizes_control_training=False,
            note='Only a CPU dispatcher queued; it must independently admit the completed benchmark before submitting training.')


def dispatch(output,launch,spec,backend):
    output=Path(output)
    with locks(launch,backend):
        for name in ('production.json','production_submissions.json','production_job_ids.tsv'):
            if (Path(launch['benchmark'])/name).exists():raise ValueError('Original production exists or has submission intents; reconcile first')
        original_runs=Path(launch['benchmark'])/'production/runs'
        if original_runs.exists() and any(original_runs.iterdir()):raise ValueError('Original benchmark already has production artifacts')
        path=owner_path(launch);expected=owner(launch,spec)
        if path.exists() and P.read(path)!=expected:raise ValueError('An existing Tigris production owns this comparison; no duplicate submitted')
        rows=journal(output)
        if rows:
            if ({r['phase'] for r in rows}!={'train','evaluate','report'} or not path.exists()
                    or P.checked(output/'production.json')!=spec):raise ValueError('Partial chain; reconcile, do not blindly retry')
            return dict(status='already_submitted',jobs={r['phase']:r['job'] for r in rows})
        P.storage(output);preflight(output,launch,spec=spec,phases=('train','evaluate','report'))
        P.write(output/'production.json',spec);P.write(output/'production/campaign.json',spec)
        P.write(path,expected)
        train=submit_one(output,launch,'train',spec=spec)
        evaluate=submit_one(output,launch,'evaluate',dependency='afterok:'+train,spec=spec)
        report=submit_one(output,launch,'report',dependency='afterok:'+evaluate,spec=spec)
        return dict(status='submitted',jobs=dict(train=train,evaluate=evaluate,report=report),
            production_arms=['decay'],authorizes_control_training=False,output=str(output))


def resume(output,launch,spec,backend,engine):
    output=Path(output)
    with locks(launch,backend):
        if P.read(owner_path(launch))!=owner(launch,spec):raise ValueError('Decay-only owner differs')
        rows=journal(output)
        if {r['phase'] for r in rows}!={'train','evaluate','report'}:raise ValueError('Original chain incomplete; reconcile first')
        latest={r['phase']:r['job'] for r in rows};attempts=sorted(output.glob('resume_[0-9][0-9][0-9]_submissions.json'))
        for path in attempts:
            records=journal(output,path.name.removesuffix('_submissions.json'))
            if {r['phase'] for r in records} not in ({'train','evaluate','report'},{'evaluate','report'}):
                raise ValueError('Partial recovery journal; reconcile first')
            latest.update({r['phase']:r['job'] for r in records})
        states=backend.S.job_states(set(latest.values()))
        terminal={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED','SPECIAL_EXIT'}
        if any(s not in terminal for s in states.values()):raise ValueError('Prior jobs still active; no duplicate submitted')
        if (output/'production/reports/decay_candidate_report.json').exists():raise ValueError('Completed report exists')
        run=output/'production/runs'/P.TASK['run_id']/'seed_101'
        complete=(run/'training_complete.json').exists()
        if complete:engine.audit_training(output,spec,'decay')
        elif (run/'last.pt').exists():
            import torch
            base,_,opt,_=backend.R.fresh('decay',torch.device('cpu'),1,training_world=1)
            scaler=torch.amp.GradScaler('cpu',enabled=True)
            engine.restore(run/'last.pt',base,opt,scaler,spec,'decay',0,1)
        elif list((run/'validation').glob('check_*.json')) or list((run/'selected').glob('*.pt')):
            raise ValueError('Artifacts without complete restart; never reset')
        P.storage(output);preflight(output,launch,spec=spec,phases=('train','evaluate','report'))
        if len(attempts)>=999:raise ValueError('Recovery ledger exhausted')
        prefix=f'resume_{len(attempts)+1:03d}';jobs={};dependency=None
        if not complete:
            jobs['train']=submit_one(output,launch,'train',prefix=prefix,spec=spec)
            dependency='afterok:'+jobs['train']
        jobs['evaluate']=submit_one(output,launch,'evaluate',prefix=prefix,dependency=dependency,spec=spec)
        jobs['report']=submit_one(output,launch,'report',prefix=prefix,dependency='afterok:'+jobs['evaluate'],spec=spec)
        return dict(status='recovery_submitted',jobs=jobs,restart='latest_complete_state_not_best_weights',
            note='No jobs cancelled; original one-GH200 stream and full schedule retained. Replay consumes walltime.')
