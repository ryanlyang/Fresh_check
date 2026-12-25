"""Prepare one independent diagnostic, explicitly submit once, or review read-only."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from . import protocol as P,policy as K

def request(output,launch):
    output=P.plain(output);runner=output/'source/sbatch/run_part_ev_axial_memory.sh'
    return ['sbatch','--parsable','--job-name=evaxial_memory_diag','--partition=tier3',
        '--account='+launch['account'],'--qos='+launch['qos'],'--nodes=1','--ntasks=1',
        '--cpus-per-task=8','--mem=128G','--gres=gpu:a100:2','--time=120','--signal=B:TERM@900',
        '--no-requeue','--export=ALL','--chdir='+str(output),'--output='+str(output/'logs/%x_%j.out'),
        '--error='+str(output/'logs/%x_%j.err'),str(runner),str(output)]

def context(output):
    root=P.plain(output)/'source'
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(root):raise ValueError('Use only frozen diagnostic dependencies')
    from part_ev_measurement_axial_sporc.context import context as original
    return original()

def journal(output,launch,req):
    row=P.checked(Path(output)/'submission.json');args=request(output,launch)
    if (row.get('diagnostic_sha256')!=req['content_hash'] or row.get('request')!=args
        or row.get('request_sha256')!=K.digest(args) or row.get('status') not in ('unknown','recorded')):
        raise ValueError('Changed diagnostic submission intent')
    if row['status']=='recorded' and not re.fullmatch(r'[1-9][0-9]*',row.get('job','')):raise ValueError('Invalid recorded job')
    return row

def authenticate_job(output,*,required_state='COMPLETED',job=None,allow_unknown=False):
    req,launch,_,_=P.load(output);c=context(output);S=c.port('submission');row=journal(output,launch,req)
    if row['status']!='recorded' and not allow_unknown:raise ValueError('Unknown submission needs explicit reconciliation')
    current=job or os.environ.get('SLURM_JOB_ID') or row.get('job')
    if not isinstance(current,str) or not re.fullmatch(r'[1-9][0-9]*',current):raise ValueError('Owned job ID required')
    if row['status']=='recorded' and current!=row['job']:raise ValueError('Foreign diagnostic job')
    text=S.command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2','--jobs='+current,
        '--format=JobIDRaw%32,User%64,Account%128,Partition%64,QOS%128,JobName%128,State%64,ExitCode%32,AllocTRES%512,ReqTRES%512,SubmitLine%8192,StdOut%2048,StdErr%2048'])
    lines=[[value.strip() for value in line.split('|')] for line in text.splitlines() if line.strip()]
    if len(lines)!=1 or len(lines[0])<13:raise ValueError('Unique actual allocation required')
    ident,user,account,partition,qos,name,state,exit_code,tres,requested_tres,command,stdout,stderr=lines[0][:13]
    args=shlex.split(command);expected=row['request']
    if (ident!=current or user!=S.scheduler_user() or account!=launch['account'] or partition!='tier3' or name!='evaxial_memory_diag'
        or qos!=launch['qos'] or required_state is not None and state!=required_state
        or required_state in ('COMPLETED','RUNNING') and exit_code!='0:0'
        or not args or Path(args[0]).name!=Path(expected[0]).name or args[1:]!=expected[1:]):
        raise ValueError('Actual diagnostic owner/resources/command/state changed')
    # A pending unknown acknowledgement can be reconciled from the exact
    # requested resources. Worker entry and final review require allocated TRES.
    if state=='PENDING' and required_state is None:tres=requested_tres
    values=dict(v.split('=',1) for v in tres.split(',') if '=' in v)
    gpu={k:int(v) for k,v in values.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
    memory=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMGT]?)',values.get('mem',''))
    if (values.get('cpu')!='8' or values.get('node')!='1' or not gpu
        or any(k not in ('gres/gpu','gres/gpu:a100') or v!=2 for k,v in gpu.items())
        or not memory or float(memory.group(1))*1024**({'':0,'K':1,'M':2,'G':3,'T':4}[memory.group(2)])!=128*2**30):
        raise ValueError('Actual two-A100 diagnostic resource allocation changed')
    S.verify_log_paths(output,'evaxial_memory_diag',current,args,stdout,stderr)
    return dict(job=current,state=state,exit_code=exit_code,user=user,request_sha256=row['request_sha256'])

def submit(output):
    req,launch,prepared,_=P.load(output);c=context(output);S=c.port('submission');path=Path(output)/'submission.json'
    with c.protocol.file_lock(Path(output)/'.submission.lock',blocking=False):
        if path.exists():
            saved=journal(output,launch,req)
            if saved['status']=='unknown':raise ValueError('Unknown acknowledgement: inspect and reconcile; never resubmit blindly')
            return dict(status='already_submitted',job=saved['job'],authorizes_training=False)
        if c.protocol.runtime_environment()!=prepared['environment']:raise ValueError('Original installed environment changed before submission')
        args=request(output,launch);P.reserve(output,K.POLICY['raw_limit']);S.preflight(output,launch,[args])
        row=dict(status='unknown',diagnostic_sha256=req['content_hash'],request=args,request_sha256=K.digest(args))
        c.protocol.write(path,P.sealed(row))
        answer=S.command(args,env=S.environment(launch['python'],Path(output)/'source'))
        match=re.fullmatch(r'([1-9][0-9]*)(?:;([A-Za-z0-9_.-]+))?',answer)
        if not match or match[2] is not None and match[2]!=launch['qos_preflight']['cluster']:
            raise ValueError('Unknown diagnostic acknowledgement; durable intent retained')
        row.update(status='recorded',job=match[1]);c.protocol.write(path,P.sealed(row))
        return dict(status='submitted',job=match[1],minutes=120,gpus=2,authorizes_training=False)

def control(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--mode',required=True,choices=('plan','prepare','submit','review','status','reconcile'))
    parser.add_argument('--base-run',type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--reviewed',action='store_true');parser.add_argument('--job')
    a=parser.parse_args(argv);a.output=P.plain(a.output)
    if a.mode in ('prepare','submit','reconcile') and not a.reviewed:parser.error('Explicit --reviewed required')
    if a.mode in ('plan','prepare') and a.base_run is None:parser.error('--base-run required for plan/prepare')
    if a.mode!='reconcile' and a.job:parser.error('--job applies only to reconciliation')
    if a.mode=='reconcile' and not a.job:parser.error('Reconciliation requires --job')
    if a.mode=='plan':
        launch,_,benchmark,_=P.base_identity(P.plain(a.base_run))
        row=dict(policy=K.POLICY,resources=K.RESOURCES,output=str(a.output),base_job=benchmark['job_id'],
            request=request(a.output,launch),submits_jobs=False,authorizes_training=False)
    elif a.mode=='prepare':row=P.prepare(a.base_run,a.output,Path(__file__).resolve().parents[1])
    else:
        req,launch,_,_=P.load(a.output);frozen=a.output/'source'
        if Path(__file__).resolve().parents[1]!=frozen:
            env=dict(os.environ,PYTHONPATH=str(frozen),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
            for name in list(env):
                if name.startswith(('SLURM_','SBATCH_','NCCL_','TORCH_NCCL_')) or name in ('PYTHONHOME','RANK','WORLD_SIZE','LOCAL_RANK'):
                    env.pop(name,None)
            return subprocess.run([launch['python'],'-B',str(frozen/'scripts/submit_part_ev_axial_memory.py'),
                *(sys.argv[1:] if argv is None else argv)],env=env,cwd=a.output,check=False).returncode
        if not P.same_interpreter(sys.executable,req['python']):raise ValueError('Original interpreter required')
        if a.mode=='submit':row=submit(a.output)
        elif a.mode=='status':
            row=dict(authorizes_training=False,submission=P.checked(a.output/'submission.json') if (a.output/'submission.json').exists() else None,
                progress=P.checked(a.output/'progress.json') if (a.output/'progress.json').exists() else None,
                results_present=(a.output/'results/report.json').exists(),error_present=(a.output/'results/error.json').exists(),
                note='Read-only metadata display; no qualification or scheduler reconstruction.')
            for file,keys in [('report',('complete','diagnostic_passed','seconds')),('error',('stage','error','seconds'))]:
                path=a.output/('results/'+file+'.json')
                if path.exists():
                    item=P.checked(path);row[file]={key:item.get(key) for key in keys}
        elif a.mode=='reconcile':
            c=context(a.output)
            with c.protocol.file_lock(a.output/'.submission.lock',blocking=False):
                saved=journal(a.output,launch,req)
                identity=authenticate_job(a.output,required_state=None,job=a.job,allow_unknown=True)
                saved.pop('content_hash');saved.update(status='recorded',job=identity['job']);c.protocol.write(a.output/'submission.json',P.sealed(saved))
                row=dict(status='reconciled',identity=identity,authorizes_training=False)
        else:
            identity=authenticate_job(a.output);report=P.checked(a.output/'results/report.json')
            if report['request_sha256']!=req['content_hash'] or report['source_sha256']!=req['source_sha256'] or report['job']!=identity['job']:
                raise ValueError('Result/source/allocation identity changed')
            from .evidence import review_raw
            row=review_raw(a.output,report,context(a.output));row['allocation']=identity
        print(json.dumps(row,indent=2,allow_nan=False));return 0
    print(json.dumps(row,indent=2,allow_nan=False));return 0
