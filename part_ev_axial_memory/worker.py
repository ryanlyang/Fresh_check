"""One isolated two-rank disposable phase; OOM never reuses a CUDA process."""
from pathlib import Path
import os
import sys
import time
import torch
from . import policy as K,protocol as P,measure as M,proofs as V,oom as O
from .runtime import ExecutionContext

def command(output,python,phase,mode,repeat=None):
    args=[str(python),'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=2','--max_restarts=0',
        str(Path(output)/'source/scripts/run_part_ev_axial_memory.py'),'--output',str(output),'--phase',phase,'--mode',mode]
    if repeat is not None:args+=['--repeat',str(repeat)]
    return args

def run(output,phase,mode,repeat=None):
    output=P.plain(output);identifier=K.phase_id(phase,mode,repeat)
    req,launch,prepared,base=P.load(output)
    if Path(__file__).resolve().parents[1]!=output/'source' or not P.same_interpreter(sys.executable,req['python']):raise ValueError('Frozen original interpreter/source required')
    from .cli import context
    c=context(output);intent=P.checked(output/'results/phases'/identifier/'intent.json')
    if c.C.METHOD!='measurement_axial' or c.C.MASS_POLICY!='native_fp32_materialized_mass_finite_program_v1':raise ValueError('Original reviewed axial candidate/mass policy required')
    if (intent['request_sha256']!=req['content_hash'] or intent['job']!=os.environ.get('SLURM_JOB_ID')
        or intent['command']!=command(output,launch['python'],phase,mode,repeat)):raise ValueError('Child invocation differs from owned intent')
    if c.protocol.runtime_environment()!=prepared['environment']:raise ValueError('Original installed environment changed')
    x=ExecutionContext(c,mode,request_sha256=req['content_hash']);R=x.runtime
    rank,world,device,gpu=R.setup(launch)
    gpu['cuda_rng_state_bytes']=torch.cuda.get_rng_state().numel()
    peers=R.gather(gpu,world)
    if world!=2 or device.type!='cuda' or any(g!=base['runtime']['gpu'] for g in peers):raise ValueError('Actual original two-A100 GPU/driver identity required')
    backend=dict(tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    if backend!=dict(tf32=False,cudnn_tf32=False,cudnn_benchmark=False,fp16_reduced_precision_reduction=True):raise ValueError('Original precision backend required')
    R.DEADLINE=time.monotonic()+max(0,float(os.environ['SLURM_JOB_END_TIME'])-time.time()-K.POLICY['shutdown_seconds'])
    header=dict(schema=K.SCHEMA,phase=phase,phase_id=identifier,mode=mode,repeat=repeat,job=intent['job'],
        request_sha256=req['content_hash'],source_sha256=req['source_sha256'],rank=rank,world_size=2,gpu=gpu,peers=peers,backend=backend,authorizes_training=False)
    directory=output/'results/phases'/identifier
    # Only this ExecutionContext's disposable runtime is guarded. Preserve the
    # original successful all_call and do not patch shared production globals.
    R.all_call=O.guarded_all_call(R.all_call,lambda error:O.terminate(error,
        directory=directory,header=header,device=device,origin='before_distributed_error_conversion'))
    try:
        R.root_call(lambda:P.write(directory/'started.json',P.sealed(dict(header,status='phase_started'))),rank,world)
        if phase=='timing':
            rows=[]
            for n in K.POLICY['shapes']:
                row=M.timed(x,n,device,rank,world)
                if row['initial_parameter_sha256']!=base['models']['candidate']['initial_parameter_sha256']:raise ValueError('Fresh initializer changed')
                rows.append(row)
            result=dict(header,status='complete',timings=R.gather(rows,world))
        elif phase=='math':
            def math():
                raw=V.independent_math(c);ref=P.save(output,'qualification/math.pt',raw)
                return dict(raw=ref,checks=V.validate_math(raw,c))
            result=dict(header,status='complete',math=R.root_call(math,rank,world))
        elif phase=='qualification':
            cases=[]
            for amp in (False,True):
                for n,seed in K.POLICY['parity_cases']:
                    raw=V.parity_case(c,mode,n,seed,device,amp=amp,rank=rank)
                    ref=P.save(output,f'qualification/rank{rank}_{amp}_{n}_{seed}.pt',raw)
                    # Raw evidence is retained even when a new mode fails.
                    try:check=V.validate_parity(raw,c)
                    except (ValueError,RuntimeError,KeyError,TypeError) as e:check=dict(passed=False,error=type(e).__name__+': '+str(e))
                    cases.append(dict(rank=rank,mode=mode,amp=amp,n=n,seed=seed,raw=ref,checks=check))
            result=dict(header,status='complete',cases=R.gather(cases,world))
        else:
            def save(name,row):return R.root_call(lambda:P.save(output,'continuation/'+name+'.pt',row),rank,world)
            proof=V.continuation(x,device,rank,world,publish=save,load=lambda ref:P.tensor_load(output,ref))
            result=dict(header,status='complete',continuation=R.gather(proof,world))
        R.root_call(lambda:P.write(directory/'result.json',P.sealed(result)),rank,world)
    except M.MemoryLimit as error:
        result=dict(header,status='memory_limit',memory=error.rows)
        R.root_call(lambda:P.write(directory/'result.json',P.sealed(result)),rank,world)
        raise SystemExit(42)
    except torch.cuda.OutOfMemoryError as error:
        O.terminate(error,directory=directory,header=header,device=device,origin='direct_worker_exception')
    except BaseException as error:
        if not isinstance(error,SystemExit):P.write(directory/f'error_rank{rank}.json',P.sealed(dict(header,status='error',error_type=type(error).__name__,error=type(error).__name__+': '+str(error)[:2000])))
        raise
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
