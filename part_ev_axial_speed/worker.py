"""Bounded disposable two-A100 experiment. No production or evaluation entrypoint."""
from copy import deepcopy
import gc
import os
from pathlib import Path
import sys
import time
import torch
from . import policy as K,protocol as P,proofs as V,measure as M
from .runtime import ExecutionContext

def isolated(output):
    root=P.plain(output)/'source'
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(root):raise ValueError('Project import escaped frozen diagnostic: '+name)

def health_probe(c,device):
    from torch.utils._python_dispatch import TorchDispatchMode
    from .health import finite_state
    class Reads(TorchDispatchMode):
        def __init__(self):super().__init__();self.count=0
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            if '_local_scalar_dense' in str(func):self.count+=1
            return func(*args,**(kwargs or {}))
    result=[];inputs={}
    for kind in ('finite','late_nan','early_inf','float_nan','empty'):
        raw={'parameters':[torch.ones(3,device=device) for _ in range(595)],'cache':(.5,None,{})}
        if kind=='late_nan':raw['parameters'][-1][-1]=float('nan')
        if kind=='early_inf':raw['parameters'][0][0]=float('inf')
        if kind=='float_nan':raw['scalar']=float('nan')
        if kind=='empty':raw={}
        inputs[kind]=c.source('restart').cpu_copy(raw)
        with Reads() as old:a=c.source('runtime').finite_state(raw)
        with Reads() as new:b=finite_state(raw)
        result.append(dict(case=kind,actual=b,reference=a,legacy_scalar_reads=old.count,batched_scalar_reads=new.count))
    if not all(r['actual']==r['reference']==(r['case'] in ('finite','empty')) for r in result):raise ValueError('Changed health truth table')
    if result[0]['batched_scalar_reads']>=result[0]['legacy_scalar_reads']:raise ValueError('Scalar-read reduction unobserved')
    return dict(passed=True,cases=result,inputs=inputs)

def qualify(raw,fn):
    try:return fn(raw)
    except (ValueError,KeyError,TypeError,RuntimeError) as e:return dict(passed=False,error=type(e).__name__+': '+str(e))

def run(output):
    output=P.plain(output);request,launch,prepared,baseline=P.load(output)
    if Path(__file__).resolve().parents[1]!=output/'source':raise ValueError('Run the frozen diagnostic worker')
    isolated(output)
    if not P.same_interpreter(sys.executable,request['python']):raise ValueError('Use the original existing interpreter')
    from part_ev_measurement_axial_sporc.context import context
    from .cli import authenticate_job
    c=context();C=ExecutionContext(c,'nested','legacy');R=C.runtime
    if c.C.MASS_POLICY!='native_fp32_materialized_mass_finite_program_v1':raise ValueError('Reviewed axial mass policy required')
    if c.protocol.runtime_environment()!=prepared['environment']:raise ValueError('Original installed environment changed')
    authenticate_job(output,required_state='RUNNING')
    rank,world,device,gpu=R.setup(launch)
    if world!=2 or device.type!='cuda':raise ValueError('Actual two-A100 execution required')
    gpu['cuda_rng_state_bytes']=torch.cuda.get_rng_state().numel()
    if gpu!=baseline['runtime']['gpu']:raise ValueError('Original A100/driver identity changed')
    if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not True:raise ValueError('Precision backend changed')
    started=time.monotonic();deadline=min(started+K.RESOURCES['minutes']*60-K.POLICY['shutdown_seconds'],
        time.monotonic()+float(os.environ['SLURM_JOB_END_TIME'])-time.time()-K.POLICY['shutdown_seconds'])
    report=dict(schema=K.SCHEMA,request_sha256=request['content_hash'],source_sha256=request['source_sha256'],
        base_job=request['base_job'],job=os.environ['SLURM_JOB_ID'],complete=False,diagnostic_passed=False,
        authorizes_training=False,gpu=gpu,world_size=world,qualification=[],timings=[],profiles=[],continuations={})
    stage='entry'
    def publish(name,row):return P.save(output,name,row)
    def progress(name):
        nonlocal stage
        stage=name
        c.protocol.write(output/'progress.json',P.sealed(dict(stage=stage,seconds=time.monotonic()-started,
            job=report['job'],authorizes_training=False)))
        print(__import__('json').dumps(dict(stage=stage,authorizes_training=False)),flush=True)
    def setup(mode,health):
        x=ExecutionContext(c,mode,health,request_sha256=request['content_hash']);x.runtime.DEADLINE=deadline;return x
    R.DEADLINE=deadline
    try:
        def initial_identity():
            model=c.model.build_model(trim=False)
            try:
                value=c.runtime.parameter_digest(model)
                if value!=baseline['models']['candidate']['initial_parameter_sha256']:
                    raise ValueError('Fresh initial state differs from the original benchmark')
                return value
            finally:c.model.close(model)
        report['initial_parameter_sha256']=R.root_call(initial_identity,rank,world)
        R.root_call(lambda:progress('independent_math'),rank,world)
        def math():
            raw=V.independent_math(c);return dict(raw=publish('math.pt',raw),checks=V.validate_math(raw,c))
        report['math']=R.root_call(math,rank,world)
        health=R.all_call(lambda:health_probe(c,device),world)
        report['health']=R.gather(R.all_call(lambda:publish(f'health/rank{rank}.pt',health),world),world)
        for mode in ('stage_only','tile_only'):
            for amp in (False,True):
                for n,seed in K.POLICY['parity_cases']:
                    R.root_call(lambda:progress(f'parity_{mode}_{amp}_{n}_{seed}'),rank,world)
                    raw=R.all_call(lambda:V.parity_case(c,mode,n,seed,device,amp=amp,rank=rank),world)
                    item=dict(rank=rank,mode=mode,amp=amp,n=n,seed=seed,
                        raw=R.all_call(lambda:publish(f'parity/rank{rank}_{mode}_{amp}_n{n}_s{seed}.pt',raw),world),
                        checks=qualify(raw,lambda d:V.validate_parity(d,c)))
                    report['qualification'].extend(R.gather(item,world));del raw;gc.collect();torch.cuda.empty_cache()
        for mode,health in K.ARMS:
            tag=K.arm_name(mode,health);x=setup(mode,health)
            R.root_call(lambda:progress('continuation_'+tag),rank,world)
            def save(name,row):return R.root_call(lambda:publish(f'continuation/{tag}_{name}.pt',row),rank,world)
            result=V.continuation(x,device,rank,world,publish=save,load=lambda ref:P.tensor_load(output,ref))
            report['continuations'][tag]=R.gather(result,world)
        for repeat,order in enumerate((K.ARMS,tuple(reversed(K.ARMS)))):
            for n in K.POLICY['shapes']:
                for mode,health in order:
                    tag=K.arm_name(mode,health);x=setup(mode,health)
                    R.root_call(lambda:progress(f'timing_{repeat}_{n}_{tag}'),rank,world)
                    result=M.timed(x,n,device,rank,world)
                    report['timings'].append(dict(repeat=repeat,arm=tag,particles=n,ranks=R.gather(result,world)))
        for n in K.POLICY['profile_shapes']:
            for mode,health in K.POLICY['profile_arms']:
                tag=K.arm_name(mode,health);x=setup(mode,health)
                R.root_call(lambda:progress(f'profile_{n}_{tag}'),rank,world)
                reference=M.witness(x,n,device,rank,world)
                actual=M.witness(x,n,device,rank,world,output=output,
                    trace_path=output/f'results/traces/rank{rank}_{tag}_n{n}.json')
                actual['trace']['file']=Path(actual['trace']['file']).relative_to(output/'results').as_posix()
                row=dict(rank=rank,arm=tag,particles=n,raw=R.all_call(lambda:publish(
                    f'profiles/rank{rank}_{tag}_n{n}.pt',dict(actual=actual,reference=reference)),world),
                    checks=qualify(actual,lambda a:M.compare_witness(a,reference,c)))
                report['profiles'].extend(R.gather(row,world));del actual,reference
        R.root_call(lambda:progress('independent_review'),rank,world)
        report['complete']=True;report['seconds']=time.monotonic()-started
        def finish():
            checks=review_raw(output,report,c);report['review']=checks
            report['diagnostic_passed']=checks['passed'];P.write(output/'results/report.json',P.sealed(report))
        R.root_call(finish,rank,world);isolated(output);return report
    except BaseException as error:
        report.update(complete=False,error=type(error).__name__+': '+str(error),stage=stage,seconds=time.monotonic()-started)
        R.root_call(lambda:c.protocol.write(output/'results/error.json',P.sealed(report)),rank,world);raise
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

def review_raw(output,report,c):
    """Reconstruct qualification from arrays, not saved green verdicts."""
    from .measure import compare_witness
    request,_,_,baseline=P.load(output)
    if (report.get('schema')!=K.SCHEMA or report.get('request_sha256')!=request['content_hash']
        or report.get('source_sha256')!=request['source_sha256'] or report.get('world_size')!=2
        or report.get('base_job')!=request['base_job'] or report.get('gpu')!=baseline['runtime']['gpu']
        or report.get('initial_parameter_sha256')!=baseline['models']['candidate']['initial_parameter_sha256']):
        raise ValueError('Diagnostic result/source/hardware identity changed')
    if report.get('complete') is not True or report.get('authorizes_training') is not False:raise ValueError('Incomplete/non-diagnostic report')
    math=V.validate_math(P.tensor_load(output,report['math']['raw']),c)
    if len(report['health'])!=2:raise ValueError('Both health-probe ranks required')
    from .health import finite_state
    for ref in report['health']:
        raw=P.tensor_load(output,ref)
        if [r['case'] for r in raw['cases']]!=['finite','late_nan','early_inf','float_nan','empty']:
            raise ValueError('Health truth-table coverage')
        for row in raw['cases']:
            inputs=raw['inputs'][row['case']];expected=row['case'] in ('finite','empty')
            if not (finite_state(inputs)==c.source('runtime').finite_state(inputs)==row['actual']==row['reference']==expected):
                raise ValueError('Health truth-table reconstruction failed')
        first=raw['cases'][0]
        if first['legacy_scalar_reads']!=595 or first['batched_scalar_reads']!=1:raise ValueError('Actual finite-predicate scalar reads')
    expected={(r,m,a,n,s) for r in (0,1) for m in ('stage_only','tile_only') for a in (False,True) for n,s in K.POLICY['parity_cases']}
    seen=set();qualified={m:True for m in K.MODES};failures=[];active={m:set() for m in ('stage_only','tile_only')}
    for item in report['qualification']:
        key=(item['rank'],item['mode'],item['amp'],item['n'],item['seed'])
        if key not in expected or key in seen:raise ValueError('Duplicate/unexpected numerical case')
        seen.add(key);raw=P.tensor_load(output,item['raw'])
        if any(raw[k]!=item[k] for k in ('mode','amp','n','seed')):raise ValueError('Numerical packet identity changed')
        verdict=qualify(raw,lambda d:V.validate_parity(d,c));qualified[item['mode']]&=verdict['passed']
        if not verdict['passed']:failures.append(dict(case=str(key),error=verdict['error']))
        for name,g in raw['actual']['gradients'].items():
            if bool(g.isfinite().all()) and bool(g.ne(0).any()):active[item['mode']].add(name)
    if seen!=expected:raise ValueError('Missing numerical cases')
    for mode,names in active.items():
        if len(names)!=595:qualified[mode]=False;failures.append(dict(mode=mode,error='Inactive parameter routes'))
    expected_timing={(repeat,K.arm_name(m,h),n) for repeat in (0,1) for m,h in K.ARMS for n in K.POLICY['shapes']}
    timing={};total=report['gpu']['total_memory']
    for item in report['timings']:
        key=(item['repeat'],item['arm'],item['particles'])
        if key not in expected_timing or key in timing:raise ValueError('Timing case coverage')
        if [x['rank'] for x in item['ranks']]!=[0,1]:raise ValueError('Both timing ranks required')
        c.port('evidence').host([row['host'] for row in item['ranks']])
        rates=[]
        for row in item['ranks']:
            if K.arm_name(row['mode'],row['health'])!=item['arm'] or row['particles']!=item['particles']:
                raise ValueError('Timing execution identity differs')
            if (row['global_batch']!=512 or row['local_batch']!=256 or row['profiled'] is not False
                or row['steps']!=40 or row['warmup']!=10 or len(row['history'])!=40
                or [w['steps'] for w in row['windows']]!=[20,20]
                or [r['attempt'] for r in row['history']]!=list(range(11,51))
                or any(not 0<w['seconds']<float('inf') for w in row['windows'])):raise ValueError('Complete unprofiled timing required')
            p=row['peaks']
            if not 0<p['allocated']<=p['reserved']<.9*total or p['ooms']!=0:
                qualified[row['mode']]=False;failures.append(dict(case=str(key),error='Transient memory gate'))
            if row['skips']!=sum(r['skipped'] for r in row['history']) or row['skips']/40>=.05:
                qualified[row['mode']]=False;failures.append(dict(case=str(key),error='AMP skip gate'))
            rates.extend(w['seconds']/w['steps'] for w in row['windows'])
        timing[key]=max(rates)
    if set(timing)!=expected_timing:raise ValueError('Missing complete timing arms')
    if set(report['continuations'])!={K.arm_name(m,h) for m,h in K.ARMS}:raise ValueError('Continuation coverage')
    for tag,rows in report['continuations'].items():
        if len(rows)!=2:raise ValueError('Both restart ranks required')
        proof=rows[0];split=P.tensor_load(output,proof['split']);reference=P.tensor_load(output,proof['uninterrupted'])
        mode,health=next((m,h) for m,h in K.ARMS if K.arm_name(m,h)==tag)
        execution=ExecutionContext(c,mode,health,request_sha256=request['content_hash'])
        expected_authority=execution.authority;model=execution.model.build_model(trim=False)
        execution.restart.validate_payload(split,model,expected_authority,cuda_bytes=report['gpu']['cuda_rng_state_bytes'],world=2)
        execution.restart.validate_payload(reference,model,expected_authority,cuda_bytes=report['gpu']['cuda_rng_state_bytes'],world=2)
        if split['state']['successful_updates']!=19 or reference['state']['successful_updates']!=28:raise ValueError('Populated restart clock')
        if reference['state']['amp_skipped_steps']<=split['state']['amp_skipped_steps']:raise ValueError('Missing genuine tail overflow')
        if len(proof['restored'])!=2 or len(proof.get('immediate',[]))!=2:raise ValueError('Repeated exact restoration witnesses required')
        for ref in proof['immediate']:
            immediate=P.tensor_load(output,ref)
            execution.restart.validate_payload(immediate,model,expected_authority,cuda_bytes=report['gpu']['cuda_rng_state_bytes'],world=2)
            c.restart.compare(immediate,split,exact=True)
        for ref in proof['restored']:
            actual=P.tensor_load(output,ref)
            execution.restart.validate_payload(actual,model,expected_authority,cuda_bytes=report['gpu']['cuda_rng_state_bytes'],world=2)
            c.restart.compare(actual,reference)
            for a,b in zip(actual['rank_states'],reference['rank_states']):
                for key in ('rng','modes','scaler','loader_generators','streams'):c.restart.compare(a[key],b[key],exact=True)
        c.model.close(model)
    expected_profiles={(r,K.arm_name(m,h),n) for r in (0,1) for m,h in K.POLICY['profile_arms'] for n in K.POLICY['profile_shapes']}
    seen=set()
    for item in report['profiles']:
        key=(item['rank'],item['arm'],item['particles'])
        if key not in expected_profiles or key in seen:raise ValueError('Profile coverage')
        seen.add(key);raw=P.tensor_load(output,item['raw']);trace=raw['actual']['trace'];path=P.owned(output/'results',trace['file'])
        for role in ('actual','reference'):
            a=raw[role]
            if (a['rank'],K.arm_name(a['mode'],a['health']),a['particles'])!=key:raise ValueError('Profile execution identity differs')
        if path.stat().st_size!=trace['bytes'] or P.sha(path)!=trace['sha256']:raise ValueError('Changed full-shape trace')
        verdict=qualify(raw,lambda d:compare_witness(d['actual'],d['reference'],c))
        if not verdict['passed']:failures.append(dict(case=str(key),error=verdict['error']))
    if seen!=expected_profiles:raise ValueError('Missing paired full-shape profiles')
    rates={}
    for m,h in K.ARMS:
        tag=K.arm_name(m,h)
        rates[tag]={str(n):max(timing[(repeat,tag,n)] for repeat in (0,1)) for n in K.POLICY['shapes']}
    return dict(passed=not failures,authorizes_training=False,math=math,failures=failures,
        mode_numerical_memory_qualified=qualified,conservative_seconds_per_attempt=rates,
        policy='No speed measurement authorizes production; fresh complete benchmark required.')
