"""Exact owned pending-chain cancellation with a held-state race check."""
import os
import shlex
from . import policy as K


def rows(session,plan):
    S=session.S;launch=session.P.load_launch(session.output,worker=True)
    result=S.journal(session.output,K.PREVIOUS_PREFIX)
    if [(r['phase'],r['job']) for r in result]!=list(K.OLD_JOBS.items()):
        raise ValueError('Only the exact recorded five-day chain may be replaced')
    auth=session.previous.load_auth(K.PREVIOUS_PREFIX,plan)
    for index,row in enumerate(result):
        dependency=None if index==0 else ('afterany:' if row['phase']=='complete' else 'afterok:')+result[index-1]['job']
        with session.previous.using(auth):
            expected=session.previous.request(session.output,launch,row['phase'],dependency=dependency,plan=plan)
        if row['request']!=expected:raise ValueError('Previous five-day request/dependency changed')
    return result


def pending(session,plan,*,held=False):
    S=session.S;launch=session.P.load_launch(session.output,worker=True)
    result=rows(session,plan);observed=[]
    session.no_progress(plan)
    for row in result:
        fields=S.parse_scontrol(S.command(['scontrol','show','job',row['job'],'-o'],
            env=S.environment(launch['python'],session.output/'source')))
        name=session.ctx.C.JOB_STEM+'_'+row['phase']
        required=dict(JobId=row['job'],JobName=name,Account=launch['account'],QOS=launch['qos'],
            Partition='tier3',JobState='PENDING',RunTime='00:00:00',Restarts='0')
        if (any(fields.get(k)!=v for k,v in required.items())
            or not fields.get('UserId','').endswith('('+str(os.getuid())+')')
            or shlex.split(fields.get('SubmitLine',''))!=row['request']):
            raise ValueError('Refusing cancellation: exact owned PENDING/never-run checks failed for '+row['job'])
        if held and fields.get('Reason')!='JobHeldUser':
            raise ValueError('Every target must remain user-held before cancellation')
        S.verify_log_paths(session.output,name,row['job'],row['request'],fields.get('StdOut'),fields.get('StdErr'))
        observed.append(dict(job=row['job'],phase=row['phase'],state=fields['JobState'],reason=fields.get('Reason')))
    return observed


def terminal_proof(session,plan):
    """Terminal accounting proves that the replaced train never allocated or ran."""
    S=session.S;P=session.P;launch=P.load_launch(session.output,worker=True)
    result=rows(session,plan);owner=S.scheduler_user();observed={}
    fields='JobIDRaw%32,JobName%128,User%64,Account%128,Partition%64,State%64,ExitCode%32,Start%64,End%64,ElapsedRaw,AllocTRES%512,SubmitLine%8192,StdOut%2048,StdErr%2048,QOS%128'
    text=S.command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2',
        '--jobs='+','.join(sorted(K.OLD_JOBS.values())),'--format='+fields],
        env=S.environment(launch['python'],session.output/'source'))
    for line in text.splitlines():
        f=[v.strip() for v in line.split('|')]
        if len(f)==16 and f[-1]=='':f.pop()
        if len(f)!=15 or f[0] in observed:raise ValueError('Incomplete/duplicate replacement accounting')
        job,name,user,account,partition,state,exitcode,start,end,elapsed,tres,submitline,stdout,stderr,qos=f
        matches=[r for r in result if r['job']==job]
        if len(matches)!=1:raise ValueError('Foreign replacement accounting job')
        row=matches[0];actual=shlex.split(submitline);expected=row['request']
        if (name!=session.ctx.C.JOB_STEM+'_'+row['phase'] or user!=owner or account!=launch['account']
            or partition!='tier3' or qos!=launch['qos'] or not actual
            or actual[0].rsplit('/',1)[-1]!=expected[0].rsplit('/',1)[-1] or actual[1:]!=expected[1:]):
            raise ValueError('Replacement job owner/command/account/QoS differs')
        normalized=state.split()[0].rstrip('+')
        if normalized not in S.TERMINAL:raise ValueError('Every replaced chain job must be terminal before a new training job')
        S.verify_log_paths(session.output,name,job,actual,stdout,stderr)
        if row['phase']=='train' and (normalized not in ('CANCELLED','DEADLINE')
            or start not in ('None','Unknown') or elapsed!='0' or tres!='' or end in ('','None','Unknown')):
            raise ValueError('Replaced train must be cancelled/expired with no start, elapsed time or allocated resources')
        observed[job]=dict(phase=row['phase'],state=state,exit_code=exitcode,start=start,end=end,
            elapsed_raw=elapsed,allocated_tres=tres,command=actual,stdout=stdout,stderr=stderr,
            user=user,account=account,partition=partition,qos=qos)
    if set(observed)!=set(K.OLD_JOBS.values()):raise ValueError('Replacement accounting incomplete')
    return P.hashed(dict(schema=K.VERSION,production_sha256=plan['content_hash'],
        previous_authority_sha256=session.previous.enrollment(plan)['content_hash'],
        previous_journal_sha256=P.sha(session.output/(K.PREVIOUS_PREFIX+'_submissions.json')),
        original_never_started_sha256=session.previous.never_started(plan)['content_hash'],jobs=observed))
