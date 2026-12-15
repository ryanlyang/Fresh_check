#!/usr/bin/env python3
"""Preview/replace exact owned pending Tigris pipelines; preserve already-full chains."""
import argparse
from contextlib import ExitStack
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import re
import shlex
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_latent_forest.submission import parse_scontrol,verify_log_paths

ROOT=Path(__file__).resolve().parents[1]
PREFIXES=dict(scalar_vector='evscalarvector_tigris_',particle_field='evparticlefield_tigris_',
    relational_template='evreltemplate_tigris_',latent_forest='evlatentforest_tigris_')
ORDER=['prepare','benchmark','summary','dispatch']


def components(model):
    if model not in PREFIXES:raise ValueError('Unknown Tigris model')
    package='part_ev_'+model
    return (import_module(package+'.protocol'),import_module(package+'.submission'),
            import_module('scripts.submit_'+package))


def control(S,job):
    return parse_scontrol(S.command(['scontrol','show','job',job,'-o']))


def owned_identity(fields,job,name,account=None):
    expected=dict(JobId=job,JobName=name,Partition='tigris')
    if account is not None:expected['Account']=account
    if any(fields.get(k)!=v for k,v in expected.items()) or not fields.get('UserId','').endswith('('+str(os.getuid())+')'):
        raise ValueError('Exact owned Tigris job identity changed: '+job)


def inspect_target(model,benchmark,tag,*,held=False,replacement_prepared=False):
    P,S,CLI=components(model)
    first=control(S,benchmark);owned_identity(first,benchmark,PREFIXES[model]+'benchmark')
    args=shlex.split(first.get('SubmitLine',''))
    if len(args)<4 or args[-1]!='benchmark':raise ValueError('Cannot identify exact benchmark submission')
    campaign=Path(args[-2])
    expected_parent=ROOT/'checkpoints'/('part_ev_'+model)
    if (not campaign.is_absolute() or campaign.is_symlink() or campaign.parent!=expected_parent
            or campaign.resolve(strict=True)!=campaign
            or args[-3]!=str(campaign/'source/sbatch'/('run_part_ev_'+model+'.sh'))):
        raise ValueError('Noncanonical owned campaign/source path')
    if model in ('scalar_vector','particle_field'):
        # Route old approved numerical schemas without imposing live rules on
        # their workers. The old source itself remains immutable and unchanged.
        launch=import_module('part_ev_'+model+'.frozen_route').load(campaign,platform='tigris')
    else:launch=P.load_launch(campaign)
    if launch.get('auto_production') is not True:raise ValueError('Expected an initially queued automatic-dispatch pipeline')
    if type(launch.get('single_training_allocation',False)) is not bool:raise ValueError('Malformed frozen allocation policy')
    rows=S.journal(campaign,'pipeline')
    if [row['phase'] for row in rows]!=ORDER or rows[1]['job']!=benchmark:
        raise ValueError('Benchmark does not identify the complete recorded initial pipeline')
    for i,row in enumerate(rows):
        dep=None if i==0 else ('afterany:' if row['phase']=='summary' else 'afterok:')+rows[i-1]['job']
        if row['launch_sha256']!=launch['content_hash'] or row['request']!=S.request(campaign,launch,row['phase'],dependency=dep):
            raise ValueError('Recorded initial pipeline request/dependency changed')
    if args!=rows[1]['request']:raise ValueError('Live benchmark command differs from the recorded request')
    verify_log_paths(campaign,first['JobName'],benchmark,rows[1]['request'],first.get('StdOut'),first.get('StdErr'))
    owned_identity(first,benchmark,PREFIXES[model]+'benchmark',launch['account'])
    result=dict(model=model,campaign=str(campaign),benchmark=benchmark,launch=launch,
        action='keep_already_full_walltime' if launch.get('single_training_allocation') is True else 'replace_pending_pipeline',
        replacement=str(expected_parent/(model+'_s101_'+tag)),targets=[])
    if result['action']=='keep_already_full_walltime':return result
    if (any(campaign.glob('production*_submissions.json')) or any(campaign.glob('resume_*_submissions.json'))
            or any((campaign/n).exists() for n in ('production','production.json','benchmark.json','summary.json'))):
        raise ValueError('Benchmark/production evidence or progress exists; refusing unstarted replacement')
    if Path(result['replacement']).exists() and not replacement_prepared:
        raise FileExistsError('Replacement output exists; inspect its journals, never duplicate or overwrite it')
    states=S.job_states({row['job'] for row in rows})
    if states[rows[0]['job']]!='COMPLETED':raise ValueError('Preparation must already be complete')
    for row in rows[1:]:
        fields=control(S,row['job']);name=PREFIXES[model]+row['phase']
        owned_identity(fields,row['job'],name,launch['account'])
        if (states[row['job']]!='PENDING' or fields.get('JobState')!='PENDING'
                or fields.get('RunTime')!='00:00:00' or fields.get('Restarts')!='0'
                or shlex.split(fields.get('SubmitLine',''))!=row['request']):
            raise ValueError('Every replacement target must be exact, PENDING and never run: '+row['job'])
        if held and fields.get('Priority')!='0':raise ValueError('Pending cancellation target is not held at priority zero')
        verify_log_paths(campaign,name,row['job'],row['request'],fields.get('StdOut'),fields.get('StdErr'))
        result['targets'].append(dict(job=row['job'],phase=row['phase']))
    return result


def prospective(row):
    P,S,CLI=components(row['model']);old=row['launch'];output=Path(row['replacement'])
    args=CLI.parse(['--mode','pipeline','--platform','tigris','--reviewed','--output',str(output),
        '--data',old['data'],'--account',old['account'],'--python',old['python'],
        '--max-train-hours',str(old['max_train_hours']),'--max-evaluate-hours',str(old['max_evaluate_hours'])])
    launch=CLI.proposal(args)
    if launch['environment'] is None or launch.get('single_training_allocation') is not True:
        raise ValueError('Replacement requires the actual target environment and full single-allocation policy')
    if S.dirty_relevant(ROOT):raise ValueError('Commit/push/pull relevant source before replacing any pending job')
    launch['allocation_limit_hours']=S.allocation_limit(launch)
    P.check_storage(launch)
    S.preflight(output,launch,[S.request(output,launch,p,script=ROOT/'sbatch'/('run_part_ev_'+row['model']+'.sh')) for p in ORDER])
    launch['replacement_of']=dict(campaign=row['campaign'],launch_sha256=old['content_hash'],targets=row['targets'])
    return launch


def preview(targets,tag):
    rows=[inspect_target(model,job,tag) for model,job in targets]
    if len({r['campaign'] for r in rows})!=len(rows):raise ValueError('Duplicate target campaign')
    return rows


def replace(targets,tag):
    rows=preview(targets,tag);work=[r for r in rows if r['action']=='replace_pending_pipeline']
    if not work:return dict(status='already_full_walltime',kept=[r['campaign'] for r in rows],submitted=[])
    prepared=[];held_ids=[]
    with ExitStack() as locks:
        for row in sorted(work,key=lambda r:r['campaign']):
            P,S,_=components(row['model']);campaign=Path(row['campaign'])
            locks.enter_context(P.file_lock(campaign.parent/'.submission.lock',blocking=False))
            locks.enter_context(P.file_lock(campaign/'.dispatch.lock',blocking=False))
            locks.enter_context(P.file_lock(campaign/'.initial_pipeline.lock',blocking=False))
        # Re-authenticate under locks, then preflight every replacement before
        # holding or cancelling anything. No prepare/benchmark is run locally.
        for row in work:
            checked=inspect_target(row['model'],row['benchmark'],tag)
            if checked!=row:raise ValueError('Pending replacement authority changed during inspection')
            prepared.append((row,prospective(row)))
        # Freeze fresh immutable outputs first. A failure leaves old jobs alone.
        for row,launch in prepared:
            _,S,_=components(row['model'])
            launch.update(S.freeze(ROOT,Path(row['replacement']),launch))
        try:
            for row,_ in prepared:
                _,S,_=components(row['model']);ids=[r['job'] for r in row['targets']]
                held_ids.extend(ids);S.command(['scontrol','hold',*ids])
            for row,_ in prepared:
                # Only this internal recheck allows the output just frozen by
                # us; old identity, progress and held-state checks remain strict.
                checked=inspect_target(row['model'],row['benchmark'],tag,held=True,replacement_prepared=True)
                if checked['targets']!=row['targets'] or checked['launch']!=row['launch']:
                    raise ValueError('Held target authority changed')
            for row,_ in prepared:
                _,S,_=components(row['model']);S.command(['scancel',*[r['job'] for r in reversed(row['targets'])]])
            for _ in range(15):
                confirmed=True
                for row,_ in prepared:
                    _,S,_=components(row['model']);ids={r['job'] for r in row['targets']}
                    if any(v!='CANCELLED' for v in S.job_states(ids).values()):confirmed=False
                if confirmed:break
                time.sleep(1)
            else:raise ValueError('Cancellation not fully confirmed; no replacement jobs submitted')
            submitted=[]
            for row,launch in prepared:
                _,S,_=components(row['model'])
                submitted.append(dict(model=row['model'],output=row['replacement'],pipeline=S.finish_pipeline(Path(row['replacement']),launch)))
            return dict(status='replaced',cancelled=held_ids,submitted=submitted,
                kept=[r['campaign'] for r in rows if r['action']=='keep_already_full_walltime'])
        except BaseException as error:
            raise RuntimeError('Replacement stopped. Holds/cancellation/submission may be partial; no automatic retry or hold release. '
                'Inspect old job IDs '+','.join(held_ids)+' and fresh output journals '+','.join(r['replacement'] for r,_ in prepared)) from error


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',action='append',required=True,metavar='MODEL:BENCHMARK_JOB')
    parser.add_argument('--tag',required=True,help='Fresh replacement suffix, e.g. fullwalltime1')
    parser.add_argument('--replace',action='store_true');parser.add_argument('--reviewed',action='store_true')
    args=parser.parse_args(argv)
    if args.replace and not args.reviewed:parser.error('Replacement requires --reviewed')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',args.tag):parser.error('Use a canonical fresh tag')
    targets=[]
    for text in args.target:
        match=re.fullmatch(r'(scalar_vector|particle_field|relational_template|latent_forest):([1-9][0-9]*)',text)
        if not match:parser.error('Invalid model or exact numeric benchmark job ID')
        targets.append(match.groups())
    if len({m for m,_ in targets})!=len(targets) or len({j for _,j in targets})!=len(targets):parser.error('Unique models and benchmark IDs required')
    if platform.system()!='Linux' or platform.machine()!='aarch64':raise ValueError('Run on the Tigris aarch64 login host')
    if args.replace:result=replace(targets,args.tag)
    else:
        rows=preview(targets,args.tag)
        result=dict(read_only=True,targets=[{k:v for k,v in r.items() if k!='launch'} for r in rows],
            note='No jobs or files changed. Actual replacement repeats guards and preflights before cancellation.')
    print(json.dumps(result,indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
