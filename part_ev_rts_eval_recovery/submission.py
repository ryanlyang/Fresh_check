"""Separate durable eval/report ledger; original admission and workers stay frozen."""
from contextlib import ExitStack
import io
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import subprocess
import tarfile
from . import protocol as P


def command(argv,**kw):return subprocess.check_output([str(x) for x in argv],text=True,**kw).strip()


def request(output,launch,phase,dependency=None):
    if phase not in launch['phases'] or phase not in ('evaluate','report'):raise ValueError('No training or benchmark authority')
    gpu=phase=='evaluate'
    row=['sbatch','--parsable','--job-name=evrts_support_retry_'+phase,'--partition=tigris',
        '--account='+launch['evidence']['fixed']['account'],'--nodes=1','--ntasks=1',
        '--cpus-per-task='+('8' if gpu else '4'),'--mem='+('128G' if gpu else '16G'),
        '--time='+str(60*(launch['hours'] if gpu else 1)),
        '--output='+str(Path(output)/'logs/%x_%j.out'),'--error='+str(Path(output)/'logs/%x_%j.err'),
        '--export=ALL','--kill-on-invalid-dep=yes','--no-requeue']
    if gpu:row+=['--gres=gpu:gh200:1','--signal=USR1@900']
    if dependency:row+=['--dependency=afterok:'+dependency]
    return row+[str(Path(output)/'source/sbatch/run_part_ev_rts_eval_recovery.sh'),str(output),phase]


def states(jobs):
    text=command(['sacct','-X','--noheader','--parsable2','--jobs='+','.join(sorted(jobs)),'--format=JobIDRaw,State,ExitCode'])
    rows={}
    for line in text.splitlines():
        fields=line.strip().split('|')
        if len(fields)<3 or fields[0] not in jobs or fields[0] in rows:raise ValueError('Unrecognized accounting row')
        rows[fields[0]]=dict(state=fields[1].split()[0].rstrip('+'),exit_code=fields[2])
    if set(rows)!=set(jobs):raise ValueError('Incomplete accounting; no retry authorized')
    terminal={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED','SPECIAL_EXIT'}
    if any(r['state'] not in terminal for r in rows.values()):raise ValueError('Prior original/recovery jobs still active; no duplicate submitted')
    return rows


def preflight(output,launch):
    for tool in ('sbatch','sacct','scontrol','squeue'):
        if not shutil.which(tool):raise ValueError('Missing Slurm tool '+tool)
    command(['squeue','--me','--noheader','--format=%i'])
    fields=dict(s.split('=',1) for s in command(['scontrol','show','partition','tigris','-o']).split() if '=' in s)
    if fields.get('State')!='UP':raise ValueError('Tigris not UP')
    limit=fields.get('MaxTime')
    if limit!='UNLIMITED':
        m=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',limit or '')
        if not m:raise ValueError('Cannot establish partition limit')
        d,h,m,s=(int(v or 0) for v in m.groups())
        if launch['hours']*3600>d*86400+h*3600+m*60+s:raise ValueError('Retry exceeds partition limit')
    for phase in launch['phases']:
        row=request(output,launch,phase)
        command([row[0],'--test-only',*row[1:]],env=P.environment(launch['python']),stderr=subprocess.STDOUT)


def freeze(repo,output,proposal):
    repo,output=Path(repo),Path(output)
    if output.exists():raise FileExistsError('Fresh recovery output required; inspect prior ledger')
    dirty=command(['git','-C',repo,'status','--porcelain','--untracked-files=all'])
    if any(line.endswith(('.py','.sh','.yaml','.yml')) for line in dirty.splitlines()):raise ValueError('Commit/push/pull source before freezing')
    commit=command(['git','-C',repo,'rev-parse','HEAD'])
    blob=subprocess.check_output(['git','-C',str(repo),'archive','--format=tar',commit])
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as archive:
        members=archive.getmembers()
        for m in members:
            path=PurePosixPath(m.name)
            if path.is_absolute() or '..' in path.parts or any(c in m.name for c in ('\\',':','\n','\r')) or not(m.isfile() or m.isdir()):
                raise ValueError('Unsafe source archive entry')
        required={'part_ev_rts_eval_recovery/protocol.py','scripts/run_part_ev_rts_eval_recovery.py','sbatch/run_part_ev_rts_eval_recovery.sh'}
        if not required<={m.name for m in members}:raise ValueError('Recovery source is not committed')
        output.mkdir(parents=True);(output/'logs').mkdir()
        for m in members:
            path=output/'source'/m.name
            if m.isdir():path.mkdir(parents=True,exist_ok=True)
            else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.extractfile(m).read())
    manifest={p.relative_to(output/'source').as_posix():P.sha(p) for p in (output/'source').rglob('*') if p.is_file()}
    P.write(output/'source_manifest.json',manifest)
    launch=P.hashed(dict(proposal,commit=commit,source_sha256=P.digest(manifest)));P.write(output/'launch.json',launch)
    checks=[(P.sha(output/n),n) for n in ('launch.json','source_manifest.json')]+[(v,'source/'+n) for n,v in sorted(manifest.items())]
    (output/'snapshot.sha256').write_text(''.join(h+'  '+n+'\n' for h,n in checks),encoding='utf-8')
    return launch


def journal(output):
    path=Path(output)/'submissions.json';rows=P.read(path) if path.exists() else []
    if (any(r.get('status')!='recorded' or not re.fullmatch(r'\d+',r.get('job','')) for r in rows)
        or len({r['phase'] for r in rows})!=len(rows) or len({r['job'] for r in rows})!=len(rows)):
        raise ValueError('Unknown/partial submission intent; reconcile, do not blindly retry')
    return rows


def owner_path(launch):return Path(launch['output']).parent/(P.digest(launch['campaign'])+'.owner.json')
def owner(launch):return dict(output=launch['output'],campaign=launch['campaign'],launch_sha256=launch['content_hash'])


def dispatch(output,launch):
    output=Path(output);repo=Path(launch['repo'])
    with ExitStack() as locks:
        for path in (repo/'checkpoints/part_ev_state_production/.submission.lock',repo/'checkpoints/part_ev_rts_tigris/.submission.lock',output.parent/'.submission.lock'):
            locks.enter_context(P.file_lock(path))
        current=P.inspect(launch['campaign']);P.verify_evidence(launch,current)
        if current['report_complete']:raise ValueError('Original report already exists; no duplicate evaluation')
        path=owner_path(launch)
        if path.exists() and P.read(path)!=owner(launch):raise ValueError('Another recovery already owns this original evaluation')
        rows=journal(output)
        if rows:
            if {r['phase'] for r in rows}!=set(launch['phases']) or not path.exists():raise ValueError('Partial recovery chain; reconcile first')
            return dict(status='already_submitted',jobs={r['phase']:r['job'] for r in rows})
        prior=states(set(current['fixed']['jobs'].values()))
        if prior[current['fixed']['jobs']['train']]['state']!='COMPLETED':raise ValueError('Original training allocation must be complete')
        # Only remaining predictions/report output, not another full training budget.
        needed=4*2**30+(50-current['completed_files'])*100000*48*2+256*2**20
        if shutil.disk_usage(output).free<needed:raise OSError('Insufficient recovery output headroom; nothing deleted')
        preflight(output,launch);P.write(path,owner(launch));jobs={};previous=None
        for phase in launch['phases']:
            argv=request(output,launch,phase,previous);entry=dict(status='unknown',phase=phase,request=argv);rows.append(entry)
            P.write(output/'submissions.json',rows)
            reply=command(argv,env=P.environment(launch['python']));m=re.fullmatch(r'(\d+)(?:;[A-Za-z0-9_.-]+)?',reply)
            if not m:raise ValueError('Ambiguous Slurm reply; inspect saved intent before retry')
            previous=m.group(1);entry.update(status='recorded',job=previous);P.write(output/'submissions.json',rows)
            with (output/'job_ids.tsv').open('a',encoding='utf-8') as stream:stream.write(phase+'\t'+previous+'\n');stream.flush();os.fsync(stream.fileno())
            jobs[phase]=previous;print(phase+' job: '+previous,flush=True)
        return dict(status='submitted',jobs=jobs,campaign=launch['campaign'],completed_files_reused=current['completed_files'],
            note='Only unfinished evaluation and report. No training or benchmark submitted; original admission unchanged.')
