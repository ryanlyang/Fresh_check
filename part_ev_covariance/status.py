"""Read-only committed metadata/log progress; no checkpoint or dataset reads."""
import json
from pathlib import Path
import re
import subprocess
import time
from . import protocol as P

def submissions(output):
    result=[]
    for path in sorted(Path(output).glob('*_submissions.json')):
        rows=P.read(path)
        if not isinstance(rows,list):raise ValueError('Malformed submission journal')
        result.extend(dict(row,journal=path.name) for row in rows)
    return result


def recorded_pipeline(output,rows):
    """Cheap metadata display, explicitly NOT an admission or payload audit."""
    output=Path(output);phases={r['phase']:r for r in rows if r.get('journal')=='pipeline_submissions.json'}
    benchmark=output/'benchmark.json';summary=output/'summary.json'
    raw=P.checked(benchmark) if benchmark.exists() else None
    saved=P.checked(summary) if summary.exists() else None
    return dict(prepare_job=phases.get('prepare',{}).get('job'),
        benchmark_job=phases.get('benchmark',{}).get('job'),summary_job=phases.get('summary',{}).get('job'),
        benchmark_complete=None if raw is None else raw.get('complete'),
        saved_summary_passed=None if saved is None else saved.get('passed'),
        dispatcher_job=phases.get('dispatch',{}).get('job'),
        production_jobs={r['phase']:r.get('job') for r in rows
                         if r.get('journal')=='production_submissions.json'},
        note='Recorded metadata only. Review revalidates raw gates and Slurm allocation identity; dispatch repeats that audit.')

def display(output):
    output=Path(output);run=P.run_directory(output);checks=[];step=0;phase='queued_or_unstarted'
    pointer=run/'restart_index.json'
    if pointer.exists():
        index=P.checked(pointer);state=index['latest']['state'];step=state['step'];phase=state['phase']
        for record in state['checks']:
            path=P.owned(run,record['file'])
            if P.sha(path)!=record['sha256']:raise ValueError('Committed status record changed')
            checks.append(P.checked(path))
    latest=None
    for path in (output/'logs').glob('evcovariance_tigris_train_*.out'):
        with path.open(encoding='utf-8',errors='replace') as stream:
            for line in stream:
                if not line.startswith('{'):continue
                try:row=json.loads(line)
                except json.JSONDecodeError:continue
                if row.get('stage')=='training' and row.get('step',-1)>=step:
                    step=row['step'];latest=dict(row,log=str(path),age_seconds=max(0,time.time()-path.stat().st_mtime))
    target=(len(checks)+1)*20000;complete=(run/'training_complete.json').exists()
    progress=None if complete else dict(next_check=len(checks)+1,target_update=target,
        last_observed_attempt=step,percent_to_boundary=100*max(0,min(1,(step-(target-20000))/20000)),
        validation_pending=step>=target)
    rows=submissions(output);ids={r['job'] for r in rows if r.get('status')=='recorded' and re.fullmatch(r'[1-9]\d*',r.get('job',''))}
    scheduler='No recorded jobs'
    if ids:
        try:scheduler=subprocess.check_output(['squeue','--jobs='+','.join(sorted(ids)),
            '--noheader','--format=%i|%T|%j|%M|%l|%R'],text=True,stderr=subprocess.STDOUT,timeout=30).strip()
        except (OSError,subprocess.SubprocessError) as exc:scheduler='Unavailable: '+str(exc)
    return dict(phase=phase,checks=checks,progress=progress,last_log=latest,submissions=rows,scheduler=scheduler,
        attempts=dict(last_observed=step,target=1000000,percent=100*step/1000000),
        validations=dict(committed=len(checks),target=50),
        pipeline=recorded_pipeline(output,rows),
        training_complete_marker=complete,evaluation_complete_marker=(run/'full_validation/metrics.json').exists(),
        note='Committed metadata plus last logged attempt; marker presence is not a payload/hash audit. Validation has no live percentage. ETA excludes queue/replay/stalls. Read-only.')

def allocated_cost(output):
    rows=[r for r in submissions(output) if r['phase'] in ('benchmark','train','evaluate')]
    result=dict(jobs=[],gpu_hours=None,note='Scheduler elapsed time times allocated GPU count; includes retries, not queue time.')
    try:
        if not rows or any(r.get('status')!='recorded' for r in rows):raise ValueError('Unknown GPU allocation intent')
        ids={r['job'] for r in rows}
        text=subprocess.check_output(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2','--jobs='+','.join(sorted(ids)),
            '--format=JobIDRaw%32,State%64,ElapsedRaw,AllocTRES%512'],text=True,stderr=subprocess.STDOUT,timeout=30)
        seen=set()
        for line in text.splitlines():
            fields=line.split('|')
            if len(fields)<4 or fields[0] not in ids or fields[0] in seen:raise ValueError('Invalid scheduler accounting row')
            job,state,elapsed,tres=fields[:4];seen.add(job);seconds=int(elapsed)
            if seconds<0:raise ValueError('Negative scheduler elapsed time')
            count=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',tres)
            if count:gpus=int(count.group(1))
            else:
                typed=re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)(?=,|$)',tres)
                if seconds and not typed:raise ValueError('Missing allocated GPU count')
                gpus=sum(int(v) for v in typed)
            result['jobs'].append(dict(job=job,state=state,elapsed_seconds=seconds,gpus=gpus,gpu_hours=seconds*gpus/3600))
        if seen!=ids:raise ValueError('Incomplete scheduler accounting')
        result['gpu_hours']=sum(r['gpu_hours'] for r in result['jobs'])
    except (OSError,ValueError,subprocess.SubprocessError) as exc:result['unavailable']=str(exc)
    return result
