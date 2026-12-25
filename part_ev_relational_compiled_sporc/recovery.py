"""Owned elapsed-cost accounting and immutable shorter recovery allocations."""
from copy import deepcopy
import math
from pathlib import Path
import re
import shlex
from . import protocol as P
from .config import POLICY,TASK,SCHEMA


def train_phase(phase):return phase=='train' or re.fullmatch(r'train_00[0-8]',phase) is not None


def training_accounting(output,launch,S):
    """Slurm reads only; missing, active, unowned or changed records block recovery."""
    records={}
    for path in sorted(Path(output).glob('*_submissions.json')):
        for row in S.journal(output,path.name[:-len('_submissions.json')]):
            if train_phase(row['phase']):
                if row['launch_sha256']!=launch['content_hash']:raise ValueError('Training cost launch identity changed')
                if row['job'] in records:raise ValueError('Duplicate owned training job')
                records[row['job']]=row
    if not records:return dict(jobs=[],elapsed_seconds=0)
    text=S.command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2','--jobs='+','.join(sorted(records)),
        '--format=JobIDRaw%32,User%64,Account%128,JobName%128,Partition%64,State%64,ElapsedRaw,TimelimitRaw,AllocTRES%512,SubmitLine%8192,StdOut%2048,StdErr%2048'])
    result=[];seen=set();owner=S.scheduler_user()
    for line in text.splitlines():
        f=[v.strip() for v in line.split('|')]
        if len(f)<12 or f[0] not in records or f[0] in seen:raise ValueError('Incomplete/duplicate training cost accounting')
        job,user,account,name,partition,state,elapsed,minutes,tres,command,stdout,stderr=f[:12]
        row=records[job];seen.add(job);phase=row['phase'];expected=row['request'];actual=shlex.split(command)
        if (user!=owner or account!=launch['account'] or partition!='tier3'
                or name!='evrelcompiled_sporc_'+phase or state.split()[0].rstrip('+') not in S.TERMINAL):
            raise ValueError('Training cost requires owned terminal allocations')
        if not actual or Path(actual[0]).name!=Path(expected[0]).name or actual[1:]!=expected[1:]:
            raise ValueError('Training cost allocation command changed')
        S.verify_log_paths(output,name,job,expected,stdout,stderr)
        seconds=int(elapsed);limit=int(minutes)
        expected_minutes=int(next(x.split('=',1)[1] for x in expected if x.startswith('--time=')))
        if seconds<0 or limit!=expected_minutes:raise ValueError('Training cost elapsed/walltime identity changed')
        values=dict(x.split('=',1) for x in tres.split(',') if '=' in x)
        gpu={k:int(v) for k,v in values.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
        if seconds and (not gpu or any(v!=2 for v in gpu.values())
                or any(k not in ('gres/gpu','gres/gpu:a100') for k in gpu)):
            raise ValueError('Training cost is not an actual two-A100 allocation')
        result.append(dict(job=job,phase=phase,elapsed_seconds=seconds,time_limit_minutes=limit,
            user=user,account=account,state=state,request_sha256=P.digest(expected)))
    if seen!=set(records):raise ValueError('Training elapsed accounting missing jobs; never assume zero')
    return dict(jobs=sorted(result,key=lambda r:int(r['job'])),elapsed_seconds=sum(r['elapsed_seconds'] for r in result))


def check_budget(launch,accounting,requests):
    minutes=sum(int(next(a.split('=',1)[1] for a in row if a.startswith('--time=')))
        for row in requests if train_phase(row[-1]))
    used=accounting['elapsed_seconds'];cap=launch['max_train_hours']*3600
    if type(used) is not int or used<0 or used+minutes*60>cap:
        raise ValueError('Training allocation budget exceeded: actual elapsed plus new reserved requests must fit the frozen total')
    return dict(elapsed_seconds=used,new_reserved_minutes=minutes,total_limit_seconds=cap,
        remaining_after_reservations_seconds=cap-used-minutes*60)


def estimate(plan,benchmark,state,cap_hours):
    """Recompute remaining segment work, including restore/replay/startup/validation."""
    from .continuation import production_order
    rec=plan['recommendation'];m=benchmark['models']['candidate']
    if type(cap_hours) is not int or not 1<=cap_hours<=POLICY['max_allocation_hours']:raise ValueError('Invalid recovery allocation ceiling')
    step=state['step'];checks=state['validated_checks']
    if (type(step) is not int or not 0<=step<=1000000 or type(checks) is not int or not 0<=checks<=50
            or checks>step//20000 or state['train_batches_consumed']!=step
            or state['validation_batches_consumed']!=checks*2500):raise ValueError('Recovery state counters differ')
    tau=rec['seconds_per_attempt'];tv=m['validation']['seconds'];tr=m['io']['restart_seconds'];tw=m['io']['weights_seconds']
    cold=rec['cold_start_seconds'];audit=rec['admission_audit_seconds'];replay=m['replay_timing']
    values=(tau,tv,tr,tw,cold,audit,replay['train_seconds_per_batch'],replay['val_seconds_per_batch'])
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in values):raise ValueError('Recovery timing incomplete')
    result={};boundaries=rec['continuation_attempt_boundaries'];previous=step
    for index,phase in enumerate(p for p in production_order(plan) if train_phase(p)):
        stop=boundaries[index+1];pending=max(0,max(stop,previous)//20000-checks)
        early=previous>=stop and checks==previous//20000
        replay_cost=0 if early else previous*replay['train_seconds_per_batch']+checks*2500*replay['val_seconds_per_batch']
        base=cold+audit+replay_cost+tr
        # A shorter recovery allocation must at least restore/replay and have
        # room to transactionally commit one full check before its shutdown.
        safe_minutes=math.ceil((POLICY['shutdown_margin']+61)/60)
        minimum=max(safe_minutes,math.ceil((1.30*(base+(10*tv+tr+tw if pending else 0))+max(900,tr))/60))
        work=max(0,stop-previous)*tau+pending*10*tv+(math.ceil(max(0,stop-previous)/1000)+2*pending+5)*tr+(pending+1)*tw
        needed=max(safe_minutes,math.ceil((1.30*(base+work)+max(900,tr))/60))
        requested=min(needed,cap_hours*60)
        if requested<minimum:raise ValueError('Recovery allocation too short for measured restore/replay and validation commit')
        result[phase]=dict(minutes=requested,estimated_required_minutes=needed,minimum_minutes=minimum,
            permits_partial_progress=requested<needed,target_attempt=stop)
        previous=max(previous,stop);checks=max(checks,previous//20000)
    return result


def receipt(output,launch,plan,state,accounting,prefix,cap_hours):
    if not re.fullmatch(r'resume_00[1-8]',prefix):raise ValueError('Bounded recovery journal required')
    if cap_hours is None:cap_hours=launch['allocation_limit_hours']
    if type(cap_hours) is not int or not 1<=cap_hours<=launch['allocation_limit_hours']:
        raise ValueError('Recovery ceiling may only shorten the frozen per-allocation limit')
    phases=estimate(plan,P.checked(Path(output)/'benchmark.json'),state,cap_hours)
    return P.hashed(dict(schema=SCHEMA+'_recovery_request',prefix=prefix,production_sha256=plan['content_hash'],
        launch_sha256=launch['content_hash'],source_sha256=plan['source_sha256'],allocation_limit_hours=cap_hours,
        state=deepcopy(state),accounting=accounting,phases=phases))


def validate_receipt(output,launch,plan,prefix):
    row=P.checked(Path(output)/(prefix+'_allocation.json'))
    if (row['schema']!=SCHEMA+'_recovery_request' or row['prefix']!=prefix
            or row['production_sha256']!=plan['content_hash'] or row['launch_sha256']!=launch['content_hash']
            or row['source_sha256']!=plan['source_sha256']
            or not 1<=row['allocation_limit_hours']<=launch['allocation_limit_hours']):
        raise ValueError('Recovery allocation authority changed')
    expected=estimate(plan,P.checked(Path(output)/'benchmark.json'),row['state'],row['allocation_limit_hours'])
    if row['phases']!=expected:raise ValueError('Recovery allocation estimate changed')
    reserved=sum(v['minutes'] for v in expected.values())*60
    if row['accounting']['elapsed_seconds']+reserved>launch['max_train_hours']*3600:
        raise ValueError('Recovery allocation exceeds frozen total training budget')
    return row


def completed_cost(output,launch,plan,S):
    """Report only authenticated terminal training allocations, including recovery."""
    accounted=training_accounting(output,launch,S)
    budget=check_budget(launch,accounted,[])
    if not accounted['jobs']:raise ValueError('Completed reporting requires actual owned training cost evidence')
    row=P.hashed(dict(production_sha256=plan['content_hash'],accounting=accounted,budget=budget,
        training_allocation_hours=accounted['elapsed_seconds']/3600,
        training_gpu_hours=2*accounted['elapsed_seconds']/3600))
    path=Path(output)/'training_allocation_cost.json'
    if path.exists() and P.checked(path)!=row:raise ValueError('Completed training allocation cost changed')
    if not path.exists():P.write(path,row)
    return row
