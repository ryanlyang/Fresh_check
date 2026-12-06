#!/usr/bin/env python3
"""One bounded debug isolation job; no production or benchmark-retry modes."""
import argparse
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_modes_isolation import protocol as P

ROOT=Path(__file__).resolve().parents[1]


def command(argv,**kwargs):return subprocess.check_output([str(a) for a in argv],text=True,**kwargs).strip()


def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('plan','submit','review'),required=True)
    parser.add_argument('--campaign',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--account',default='reu-aisocial');parser.add_argument('--reviewed',action='store_true')
    args=parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.account):parser.error('Invalid account')
    args.output=P.canonical(args.output)
    if args.output.parent!=ROOT/'checkpoints/part_ev_modes_isolation':parser.error('Use the modes isolation registry')
    if args.mode!='review':
        if args.campaign is None:parser.error('--campaign required')
        args.campaign=P.canonical(args.campaign)
        if args.output==args.campaign or args.output.is_relative_to(args.campaign) or args.campaign.is_relative_to(args.output):
            parser.error('Diagnostic and donor must be disjoint')
    return args


def request(output,account):
    return ['sbatch','--parsable','--job-name=evmm_isolate','--partition=debug','--account='+account,
        '--nodes=1','--ntasks=1','--cpus-per-task=8','--mem=128G','--gres=gpu:a100:2',
        '--time=01:00:00','--signal=B:USR1@300','--no-requeue','--export=ALL',
        '--output='+str(output/'logs/%x_%j.out'),'--error='+str(output/'logs/%x_%j.err'),
        str(output/'source/sbatch/run_part_ev_modes_isolation.sh'),str(output)]


def check_partition():
    text=command(['scontrol','show','partition','debug','-o'])
    fields=dict(w.split('=',1) for w in text.split() if '=' in w)
    if fields.get('PartitionName')!='debug' or fields.get('State')!='UP':raise ValueError('debug is not UP; no fallback')
    limit=fields.get('MaxTime','')
    if limit in ('UNLIMITED','INFINITE'):return
    match=re.fullmatch(r'(?:(\d+)-)?(\d+):(\d+):(\d+)',limit)
    if not match:raise ValueError('Cannot parse debug MaxTime')
    d,h,m,s=(int(v or 0) for v in match.groups())
    if d*86400+h*3600+m*60+s<P.POLICY['walltime_seconds']:raise ValueError('debug does not allow one hour')


def launch(args):
    if args.mode=='review':
        P.load_plan(args.output)
        if (args.output/'report.json').exists():print((args.output/'report.json').read_text(encoding='utf-8'))
        else:
            print('No complete isolation report; inspect logs/error_rank_*.json. No admission.')
            for path in sorted(args.output.glob('error_rank_*.json')):print(path.read_text(encoding='utf-8'))
        return
    if args.output.exists():raise FileExistsError('Use a fresh output; inspect any existing submission intent')
    spec,settings,artifacts=P.donor(args.campaign)
    print('One debug isolation job: 2 same-node A100s, 8 CPUs, 128 GiB RAM, one-hour walltime.')
    print('Four-way head/checkpoint comparison, head-only derivatives and identical-gradient backbone replay.')
    print('Synthetic fixtures only; no optimizer updates, ROOT reads, tolerance changes or production authorization.')
    if args.mode=='plan':print('Read-only. No files or jobs changed.');return
    if not args.reviewed:raise ValueError('Submission requires --reviewed')
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise ValueError('Submit on SPORC x86_64')
    if not os.access(settings['python'],os.X_OK):raise ValueError('Frozen interpreter unavailable')
    if any(not shutil.which(n) for n in ('git','sbatch','scontrol')):raise ValueError('Missing submission tools')
    if command(['git','-C',ROOT,'status','--porcelain','--untracked-files=all','--',*P.FILES]):
        raise ValueError('Commit/push/pull all isolation files first')
    commit=command(['git','-C',ROOT,'rev-parse','HEAD'])
    frozen={n:subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+n]) for n in P.FILES}
    if any((ROOT/n).read_bytes()!=content for n,content in frozen.items()):raise ValueError('Isolation source differs from commit')
    env={k:v for k,v in os.environ.items() if not k.startswith(('SBATCH_','SLURM_','NCCL_','TORCH_NCCL_'))}
    for key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','GROUP_RANK',
                'ROLE_RANK','ROLE_WORLD_SIZE','PYTHONPATH','PYTHONHOME','CUDA_VISIBLE_DEVICES','EVMM_STOP_FILE'):
        env.pop(key,None)
    check_partition();test=request(args.output,args.account);test[-2]=str(ROOT/'sbatch/run_part_ev_modes_isolation.sh')
    command([test[0],'--test-only',*test[1:]],env=env,stderr=subprocess.STDOUT)
    registry=args.output.parent;registry.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (registry/'.submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.output.exists():raise FileExistsError('Output already exists; no duplicate submission')
        if shutil.disk_usage(registry).free<2*P.POLICY['output_budget_bytes']:raise OSError('Keep 512 MiB free; nothing deleted')
        args.output.mkdir();(args.output/'logs').mkdir()
        for name,content in frozen.items():
            path=args.output/'source'/name;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream:stream.write(content)
        inventory={n:P.sha(args.output/'source'/n) for n in P.FILES}
        plan=dict(schema=P.SCHEMA,policy=P.POLICY,output=str(args.output),repo=str(ROOT),campaign=str(args.campaign),
            campaign_sha256=spec['content_hash'],artifacts=artifacts,account=args.account,python=settings['python'],
            diagnostic_commit=commit,diagnostic_source=inventory,authorizes_training=False,
            authorizes_benchmark_retry=False,changes_tolerances=False)
        plan['content_hash']=P.digest(plan);P.write_new(args.output/'plan.json',plan)
        with (args.output/'diagnostic.sha256').open('x',encoding='utf-8') as stream:
            for name in ('plan.json',*('source/'+n for n in P.FILES)):stream.write(P.sha(args.output/name)+'  '+name+'\n')
        cmd=request(args.output,args.account)
        P.write_new(args.output/'submission_intent.json',dict(status='unknown_until_ledger_written',request=cmd))
        answer=command(cmd,env=env);match=re.fullmatch(r'(\d+)(?:;[A-Za-z0-9_.-]+)?',answer)
        if not match:raise ValueError('Ambiguous sbatch reply; reconcile intent, do not resubmit: '+answer)
        with (args.output/'submitted_job_ids.tsv').open('x',encoding='utf-8') as stream:
            stream.write('diagnostic\t'+match.group(1)+'\n');stream.flush();os.fsync(stream.fileno())
    print('Isolation job:',match.group(1));print('Output:',args.output)
    print('Review:',shlex.join(['bash',str(ROOT/'sbatch/submit_part_ev_modes_isolation.sh'),
        '--mode','review','--output',str(args.output)]))
    print('Donor files, benchmarks, production queues and environments unchanged.')


if __name__=='__main__':launch(parse())
