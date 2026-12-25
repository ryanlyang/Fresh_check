"""One independent diagnostic submission, allocation authentication and review."""
import argparse
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from . import protocol as P,policy as K


def context(output):
    root=Path(output)/'source'
    c=importlib.import_module('part_ev_reciprocal_refinement_v2_sporc.context').context()
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(root):raise ValueError('Use only frozen diagnostic source: '+name)
    return c


def request(output,launch):
    output=P.plain(output)
    if any(not re.fullmatch('[A-Za-z0-9_.-]+',launch.get(k,'')) for k in ('account','qos')):raise ValueError('Recorded account/QoS required')
    return ['sbatch','--parsable','--job-name='+K.JOB_NAME,'--partition=tier3','--account='+launch['account'],
        '--qos='+launch['qos'],'--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=16G','--gres=gpu:a100:1',
        '--time=45','--signal=B:TERM@120','--no-requeue','--export=ALL','--chdir='+str(output),
        '--output='+str(output/'logs/%x_%j.out'),'--error='+str(output/'logs/%x_%j.err'),
        str(output/'source/sbatch/run_part_ev_reciprocal_core_precision.sh'),str(output)]


def intent(output,req,launch):
    row=P.checked(Path(output)/'submission.json')
    if (row.get('diagnostic_sha256')!=req['content_hash'] or row.get('request')!=request(output,launch)
        or row.get('status') not in ('unknown','recorded')):raise ValueError('Diagnostic submission intent changed')
    return row


def authenticate(output,*,state='COMPLETED',job=None,unknown=False):
    req,launch,_,_=P.load(output);S=context(output).port('submission');row=intent(output,req,launch)
    current=job or os.environ.get('SLURM_JOB_ID') or row.get('job')
    if not isinstance(current,str) or not re.fullmatch('[1-9][0-9]*',current):raise ValueError('Actual owned job required')
    if row['status']=='unknown' and not unknown or row['status']=='recorded' and current!=row['job']:raise ValueError('Unknown or foreign job')
    text=S.command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2','--jobs='+current,
        '--format=JobIDRaw%32,User%64,Account%128,Partition%64,QOS%128,JobName%128,State%64,ExitCode%32,AllocTRES%512,ReqTRES%512,SubmitLine%8192,StdOut%2048,StdErr%2048'])
    lines=[x.strip().split('|') for x in text.splitlines() if x.strip()]
    if len(lines)!=1 or len(lines[0])<13:raise ValueError('Unique actual allocation required')
    ident,user,account,partition,qos,name,actual,exit_code,allocated,wanted,command,stdout,stderr=lines[0][:13]
    argv=shlex.split(command);expected=row['request']
    if (ident!=current or user!=S.scheduler_user() or account!=launch['account'] or partition!='tier3' or qos!=launch['qos']
        or name!=K.JOB_NAME or state is not None and actual!=state or state in ('COMPLETED','RUNNING') and exit_code!='0:0'
        or not argv or Path(argv[0]).name!=Path(expected[0]).name or argv[1:]!=expected[1:]):raise ValueError('Actual allocation owner/request/state changed')
    values=dict(v.split('=',1) for v in (wanted if state is None and actual=='PENDING' else allocated).split(',') if '=' in v)
    gpu={k:int(v) for k,v in values.items() if k=='gres/gpu' or k.startswith('gres/gpu:')}
    memory=re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)([KMGT]?)',values.get('mem',''))
    if (values.get('cpu')!='4' or values.get('node')!='1' or not gpu
        or any(k not in ('gres/gpu','gres/gpu:a100') or v!=1 for k,v in gpu.items()) or not memory
        or float(memory[1])*1024**({'':0,'K':1,'M':2,'G':3,'T':4}[memory[2]])!=16*2**30):raise ValueError('Actual one-A100/four-CPU/16-GiB resources changed')
    S.verify_log_paths(output,K.JOB_NAME,current,argv,stdout,stderr)
    return dict(job=current,state=actual,exit_code=exit_code,user=user,request_sha256=K.digest(expected))


def submit(output):
    req,launch,spec,_=P.load(output);c=context(output);S=c.port('submission');path=Path(output)/'submission.json'
    with c.protocol.file_lock(Path(output)/'.submission.lock',blocking=False):
        if path.exists():
            row=intent(output,req,launch)
            if row['status']=='unknown':raise ValueError('Unknown acknowledgement; inspect and reconcile, never resubmit blindly')
            return dict(status='already_submitted',job=row['job'],authorizes_training=False)
        if c.protocol.runtime_environment()!=spec['environment']:raise ValueError('Original installed environment changed')
        P.reserve(output,K.RAW_LIMIT);args=request(output,launch);S.preflight(output,launch,[args])
        row=dict(status='unknown',diagnostic_sha256=req['content_hash'],request=args)
        c.protocol.write(path,P.sealed(row))
        answer=S.command(args,env=S.environment(launch['python'],Path(output)/'source'))
        match=re.fullmatch(r'([1-9][0-9]*)(?:;sporc)?',answer)
        if not match:raise ValueError('Unknown acknowledgement; durable intent retained')
        row.update(status='recorded',job=match[1]);c.protocol.write(path,P.sealed(row))
        return dict(status='submitted',job=match[1],resources=K.RESOURCES,authorizes_training=False)


def run(output):
    # Slurm may start before the submitter records its acknowledgement. The
    # worker can authenticate that exact owned RUNNING request independently;
    # further submission still blocks until any unknown intent is reconciled.
    req,launch,spec,b=P.load(output);c=context(output);identity=authenticate(output,state='RUNNING',unknown=True)
    if c.protocol.runtime_environment()!=spec['environment']:raise ValueError('Original installed environment changed')
    import torch
    from . import compute as C
    core=importlib.import_module('part_ev_reciprocal_refinement_v2.core_probe')
    from scripts.review_part_ev_reciprocal_v2_core_replay import bank_identity
    banks=[v['checks']['active_amp']['force_bank'] for v in b['checks']['independent']]
    for bank in banks:bank_identity(core,bank)
    if not P.same_interpreter(sys.executable,req['python']):raise ValueError('Original interpreter required')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0)!=(8,0):raise ValueError('Exactly one actual A100 required')
    torch.cuda.set_device(0);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not True:raise ValueError('Original native True reduction baseline required')
    results=Path(output)/'results';results.mkdir(exist_ok=False)
    P.write(results/'started.json',P.sealed(dict(job=identity['job'],request_sha256=req['content_hash'],source_sha256=req['source_sha256'],scope=K.SCOPE)))
    start=time.monotonic();deadline=start+45*60-120;stopped=[False]
    if os.environ.get('SLURM_JOB_END_TIME','').isdigit():deadline=min(deadline,start+int(os.environ['SLURM_JOB_END_TIME'])-time.time()-120)
    def stop(*args):stopped[0]=True
    for name in ('SIGTERM','SIGUSR1'):signal.signal(getattr(signal,name),stop)
    def alive():
        if stopped[0] or (Path(output)/'.stop').exists() or time.monotonic()>=deadline:raise TimeoutError('Incomplete diagnostic after stop/deadline')
    def progress(**row):
        print(json.dumps(dict(row,seconds=time.monotonic()-start,authorizes_training=False)),flush=True)
    try:
        def old(rank,index):
            ref=dict(banks[rank]['cases'][index]['raw'],file=f"probes/local_rank{rank}/"+banks[rank]['cases'][index]['raw']['file'])
            return P.tensor_load(Path(output)/'inputs',ref)
        raw=C.collect(core,torch.device('cuda',0),lambda name,v:(alive(),P.save(output,name,v))[1],old,alive=alive,progress=progress)
        alive();summary=C.summary(raw);torch.cuda.synchronize()
        gpu=dict(name=torch.cuda.get_device_name(0),capability=[8,0],total_memory=torch.cuda.get_device_properties(0).total_memory,
            allocated_peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved(),
            driver=c.port('submission').command(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']))
        P.load(output)
        report=dict(schema=K.SCHEMA,complete=True,scope=K.SCOPE,authorizes_training=False,changes_admission=False,adopts_alternative=False,
            job=identity['job'],request_sha256=req['content_hash'],source_sha256=req['source_sha256'],hardware=gpu,
            torch=torch.__version__,raw=raw,summary=summary,seconds=time.monotonic()-start)
        P.write(results/'report.json',P.sealed(report));print(json.dumps(dict(complete=True,summary=summary,authorizes_training=False),indent=2),flush=True)
    except BaseException as error:
        P.write(results/'error.json',P.sealed(dict(schema=K.SCHEMA,complete=False,authorizes_training=False,
            request_sha256=req['content_hash'],job=identity['job'],error=type(error).__name__+': '+str(error),seconds=time.monotonic()-start)))
        raise


def review(output):
    req,launch,spec,b=P.load(output);c=context(output);identity=authenticate(output)
    if c.protocol.runtime_environment()!=spec['environment']:raise ValueError('Original installed environment changed')
    import torch
    from . import compute as C
    core=importlib.import_module('part_ev_reciprocal_refinement_v2.core_probe');torch.set_num_threads(2)
    from scripts.review_part_ev_reciprocal_v2_core_replay import bank_identity
    for proof in b['checks']['independent']:bank_identity(core,proof['checks']['active_amp']['force_bank'])
    report=P.checked(Path(output)/'results/report.json')
    if (report.get('schema')!=K.SCHEMA or report.get('complete') is not True or report.get('scope')!=K.SCOPE
        or report.get('job')!=identity['job'] or report.get('request_sha256')!=req['content_hash']
        or report.get('source_sha256')!=req['source_sha256'] or any(report.get(k) is not False for k in ('authorizes_training','changes_admission','adopts_alternative'))):raise ValueError('Complete source/job-bound diagnostic required')
    raw=report['raw'];C.summary(raw)  # Require all six banks and four traces first.
    cache={};rebuilt=[]
    for row in raw['banks']:
        value=P.tensor_load(Path(output)/'results',row['raw'])
        if (value['case']!=row['case'] or value['power']!=row['power'] or value['reduction'] is not row['reduction']):raise ValueError('Bank packet identity changed')
        checks=C.case_checks(core,value);key=(row['power'],tuple(row['case']))
        if key not in cache:cache[key]=C.role(core,key[1],torch.device('cpu'),2.**key[0],scalar=True)[0]
        checks['regenerated_cpu_reference']=C.compare_roles(core,value['roles']['cpu_scalar_amp'],cache[key],row['case'][0],2.**row['power'])
        if row['reduction'] and row['power']==-20:
            checks['old_gpu_reproduction']=[]
            for rank in (0,1):
                bank=b['checks']['independent'][rank]['checks']['active_amp']['force_bank'];index=list(K.CASES).index(tuple(row['case']))
                ref=dict(bank['cases'][index]['raw'],file=f"probes/local_rank{rank}/"+bank['cases'][index]['raw']['file'])
                checks['old_gpu_reproduction'].append(C.old_checks(core,value,P.tensor_load(Path(output)/'inputs',ref)))
        rebuilt.append(dict(row,checks=checks))
    traces=[]
    for row in raw['traces']:
        value=P.tensor_load(Path(output)/'results',row['raw'])
        if value['case']!=row['case'] or value['reduction'] is not row['reduction']:raise ValueError('Trace identity changed')
        traces.append(dict(row,checks=C.trace_checks(value)))
    result=C.summary(dict(banks=rebuilt,traces=traces));P.load(output)
    return dict(schema=K.SCHEMA,complete=True,authorizes_training=False,changes_admission=False,adopts_alternative=False,
        source_sha256=req['source_sha256'],allocation=identity,summary=result,
        note='Independent raw-packet reconstruction, not production admission or adoption of a changed scale/reduction policy.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--mode',choices=('plan','prepare','submit','run','review','status','reconcile'),required=True)
    p.add_argument('--base-run',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--reviewed',action='store_true');p.add_argument('--job')
    a=p.parse_args(argv);a.output=P.plain(a.output)
    if a.mode in ('prepare','submit','reconcile') and not a.reviewed:p.error('--reviewed required for preparation/submission/reconciliation')
    if a.mode in ('plan','prepare') and a.base_run is None:p.error('--base-run required')
    if (a.mode=='reconcile')!=(a.job is not None):p.error('--job applies only to reconciliation')
    if a.mode=='plan':
        launch,_,b,_,_=P.base(P.plain(a.base_run));row=dict(scope=K.SCOPE,resources=K.RESOURCES,original_job=b['job_id'],
            request=request(a.output,launch),maximum_source_GiB=K.SOURCE_LIMIT/2**30,maximum_copied_input_GiB=K.INPUT_LIMIT/2**30,
            maximum_raw_GiB=K.RAW_LIMIT/2**30,submits_jobs=False)
    elif a.mode=='prepare':
        row=P.prepare(a.base_run,a.output,Path(__file__).resolve().parents[1]);row=dict(output=str(a.output),source_sha256=row['source_sha256'],resources=K.RESOURCES,submits_jobs=False)
    else:
        req,launch,_,_=P.load(a.output);frozen=a.output/'source'
        if Path(__file__).resolve().parents[1]!=frozen:
            env=dict(os.environ,PYTHONPATH=str(frozen),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
            for name in list(env):
                if name.startswith(('SLURM_','SBATCH_','NCCL_','TORCH_NCCL_')) or name in ('PYTHONHOME','RANK','LOCAL_RANK','WORLD_SIZE'):env.pop(name,None)
            return subprocess.run([launch['python'],'-B',str(frozen/'scripts/manage_part_ev_reciprocal_core_precision.py'),*(sys.argv[1:] if argv is None else argv)],env=env,cwd=a.output,check=False).returncode
        if not P.same_interpreter(sys.executable,req['python']):raise ValueError('Original existing interpreter required')
        if a.mode=='submit':row=submit(a.output)
        elif a.mode=='run':run(a.output);return 0
        elif a.mode=='review':os.environ['CUDA_VISIBLE_DEVICES']='';row=review(a.output)
        elif a.mode=='status':row=dict(authorizes_training=False,submission=P.checked(a.output/'submission.json') if (a.output/'submission.json').exists() else None,
            report_present=(a.output/'results/report.json').exists(),error_present=(a.output/'results/error.json').exists())
        else:
            c=context(a.output)
            with c.protocol.file_lock(a.output/'.submission.lock',blocking=False):
                saved=intent(a.output,req,launch)
                if saved['status']!='unknown':raise ValueError('Only an unknown intent may be reconciled')
                identity=authenticate(a.output,state=None,job=a.job,unknown=True)
                saved.pop('content_hash');saved.update(status='recorded',job=identity['job']);c.protocol.write(a.output/'submission.json',P.sealed(saved));row=dict(status='reconciled',allocation=identity)
    print(json.dumps(row,indent=2,allow_nan=False));return 0
