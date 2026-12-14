#!/usr/bin/env python3
"""Preview/cancel exactly one owned, unstarted scalar/vector production chain."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_scalar_vector_sporc import protocol as P,submission as S
from part_ev_scalar_vector_sporc.continuation import production_order

ROOT=Path(__file__).resolve().parents[1]


def parse_scontrol(text):
    # Real records contain keys such as AllocNode:Sid, CPUs/Task and
    # ReqB:S:C:T. Treating only \w+ as a key silently appends these fields to
    # their predecessor (notably Partition) and rejects an otherwise exact job.
    key=r'[A-Za-z][A-Za-z0-9_:/]*'
    pairs=[(m.group(1),m.group(2).strip()) for m in re.finditer(r'(?:^|\s)('+key+r')=(.*?)(?=\s'+key+r'=|$)',text)]
    if len({k for k,_ in pairs})!=len(pairs):raise ValueError('Duplicate Slurm metadata field')
    return dict(pairs)


def inspect(campaign,expected,*,held=False):
    launch=P.load_launch(campaign);plan=P.checked(campaign/'production.json')
    if (plan.get('authorizes_training') is not True or plan.get('launch_sha256')!=launch['content_hash']
            or P.checked(campaign/'production/campaign.json')!=plan):
        raise ValueError('Production authority changed')
    rows=S.journal(campaign,'production');ids=[r['job'] for r in rows]
    if set(ids)!=set(expected) or len(ids)!=len(expected) or [r['phase'] for r in rows]!=production_order(plan):
        raise ValueError('Expected job IDs must match the entire recorded production chain')
    if list(campaign.glob('resume_*_submissions.json')):
        raise ValueError('Recovery journal exists; this is not a pristine unstarted chain')
    if any((campaign/'production').rglob('restart_index.json')) or any((campaign/'production').rglob('training_complete.json')):
        raise ValueError('Training progress exists; refusing cancellation')
    observed=[]
    for index,row in enumerate(rows):
        dep=None if index==0 else ('afterany:' if row['phase']=='complete' or row['phase'].startswith('train_') else 'afterok:')+ids[index-1]
        if (row['launch_sha256']!=launch['content_hash']
                or row['request']!=S.request(campaign,launch,row['phase'],dependency=dep,plan=plan)):
            raise ValueError('Recorded chain request or dependency changed')
        text=S.command(['scontrol','show','job',row['job'],'-o'])
        fields=parse_scontrol(text)
        name='evscalarvector_sporc_'+row['phase']
        required=dict(JobId=row['job'],JobName=name,Account=launch['account'],Partition='tier3',
            JobState='PENDING',RunTime='00:00:00',Restarts='0')
        mismatches={k:dict(actual=fields.get(k),expected=v) for k,v in required.items() if fields.get(k)!=v}
        uid='('+str(os.getuid())+')'
        if not fields.get('UserId','').endswith(uid):mismatches['UserId']=dict(actual=fields.get('UserId'),expected_uid_suffix=uid)
        try:submitted=shlex.split(fields.get('SubmitLine',''))
        except ValueError:submitted=None
        if submitted!=row['request']:mismatches['SubmitLine']=dict(actual=fields.get('SubmitLine'),expected=row['request'])
        if mismatches:
            raise ValueError('Refusing job '+row['job']+': exact owned PENDING/never-run checks failed: '+json.dumps(mismatches,sort_keys=True))
        if held and fields.get('Reason')!='JobHeldUser':raise ValueError('Every target must remain user-held before cancellation')
        S.verify_log_paths(campaign,name,row['job'],row['request'],fields.get('StdOut'),fields.get('StdErr'))
        observed.append(dict(job=row['job'],phase=row['phase'],state=fields['JobState'],reason=fields.get('Reason')))
    return observed


def cancel(campaign,expected):
    with P.file_lock(campaign/'.dispatch.lock',blocking=False):
        rows=inspect(campaign,expected);ids=[r['job'] for r in rows]
        # Holding the whole verified pending chain closes the scheduling race.
        # If any check/command fails, never cancel or automatically release holds.
        try:
            S.command(['scontrol','hold',*ids])
            inspect(campaign,expected,held=True)
            S.command(['scancel',*ids])
            for _ in range(15):
                states=S.job_states(set(ids))
                if set(states)==set(ids) and all(v=='CANCELLED' for v in states.values()):
                    return dict(cancelled=ids,states=states,new_jobs_submitted=False,files_deleted=False)
                time.sleep(1)
            raise ValueError('Cancellation is not fully confirmed in accounting')
        except Exception as exc:
            raise RuntimeError('Replacement not submitted. Holds/cancellation may be partial; inspect these exact job IDs before any retry: '+','.join(ids)) from exc


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--expected-jobs',nargs='+',required=True)
    p.add_argument('--cancel',action='store_true');args=p.parse_args(argv)
    campaign=args.campaign.resolve(strict=True)
    if campaign.parent!=ROOT/'checkpoints/part_ev_scalar_vector_sporc':raise ValueError('Use a canonical scalar/vector campaign')
    if len(set(args.expected_jobs))!=len(args.expected_jobs) or any(not re.fullmatch(S.JOB_ID,j) for j in args.expected_jobs):
        raise ValueError('Explicit unique numeric job IDs required')
    rows=inspect(campaign,args.expected_jobs)
    print(json.dumps(dict(targets=rows,cancel_requested=args.cancel,new_jobs_submitted=False),indent=2),flush=True)
    if args.cancel:print(json.dumps(cancel(campaign,args.expected_jobs),indent=2),flush=True)
    else:print('Read-only preview; no files/jobs changed.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
