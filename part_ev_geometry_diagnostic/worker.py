"""One original method per process, with exactly one A100 or labelled CPU mode."""
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from . import protocol as P
from .policy import SCHEMA,SCOPE,RESOURCES,ROLES,WARMUP_CALLS,GRADIENT_CASES,FORWARD_LENGTHS,FORWARD_SEEDS,case_names


def isolated(output,method):
    allowed=(output/'source',output/'bases'/method/'source')
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None):
            if not any(P.plain(module.__file__).is_relative_to(root) for root in allowed):
                raise ValueError('Project import escaped selected frozen sources: '+name)

def original_geometry(output,method,expected):
    """Read only the authenticated copied tensors; never the original run or ROOT."""
    import torch
    from . import compute as C
    benchmark=P.checked(output/'bases'/method/'benchmark.json');out={name:{} for name in expected}
    for proof in benchmark['checks']['independent']:
        root=output/'inputs'/method
        def load(ref):return P.tensor_load(root,dict(ref,file=proof['root']+'/'+ref['file']))
        amp=proof['checks']['active_amp'];shared=load(amp['shared_state'])
        expected_keys={f'n{n}_s{s}' for s in FORWARD_SEEDS for n in FORWARD_LENGTHS}
        if set(shared['geometries'])!=expected_keys:raise ValueError('Complete original forward geometry keys required')
        for ref,(n,seed) in zip(amp['cases'],GRADIENT_CASES):
            raw=load(ref);name=f'gradient_n{n}_s{seed}'
            if (raw['n'],raw['seed'])!=(n,seed) or not C.bit_equal(raw['inputs'][2],expected[name]['vectors']) or not C.bit_equal(raw['inputs'][3],expected[name]['mask']):
                raise ValueError('Original gradient geometry/input identity changed')
            out[name][str(proof['rank'])]=C.cpu(raw['geometry'])
        for seed in FORWARD_SEEDS:
            for n in FORWARD_LENGTHS:
                out[f'forward_n{n}_s{seed}'][str(proof['rank'])]=C.cpu(shared['geometries'][f'n{n}_s{seed}'])
    return out

def gpu_preflight(output,method,request,device_name):
    import torch
    spec=P.checked(output/'bases'/method/'campaign.json')
    if not P.same_interpreter(sys.executable,request['python']):raise ValueError('Original existing interpreter required')
    if device_name=='cpu':return dict(device='CPU_ONLY_NOT_A100_ADMISSION',environment_verified=False)
    if (platform.system()!='Linux' or platform.machine()!='x86_64' or not torch.cuda.is_available()
        or torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0)
        or torch.cuda.get_device_capability(0)!=(8,0)):
        raise ValueError('Exactly one visible A100 on Linux x86_64 required')
    torch.cuda.set_device(0)
    if os.environ.get('SLURM_JOB_PARTITION')!='tier3' or not os.environ.get('SLURM_JOB_ID','').isdigit():raise ValueError('Actual tier3 diagnostic allocation required')
    runtime=importlib.import_module('part_ev_'+method+'_sporc.protocol').runtime_environment()
    if runtime!=spec['environment']:raise ValueError('Original installed environment changed')
    drivers=set(subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().splitlines())
    if len(drivers)!=1:raise ValueError('One installed GPU driver identity required')
    return dict(device='actual_single_A100',gpu=torch.cuda.get_device_name(0),capability=[8,0],driver=next(iter(drivers)),
        total_memory=torch.cuda.get_device_properties(0).total_memory,environment_verified=True)

def graph_text(native):
    import torch
    row={}
    for name in ('delta_phi','delta_r2'):
        fn=getattr(native,name);row[name]=dict(code=str(getattr(fn,'code','unavailable')),graph=str(getattr(fn,'graph','unavailable')))
    try:row['last_optimized_graph']=str(torch.jit.last_executed_optimized_graph())
    except RuntimeError:row['last_optimized_graph']='unavailable'
    if len(json.dumps(row))>256*2**10:raise ValueError('Bounded graph witness exceeded')
    return row

def collect(output,method,device_name):
    output=P.plain(output);request=P.load(output)
    session=P.checked(output/'results/session.json')
    if (session['source_sha256']!=request['source_sha256'] or session['device']!=device_name or session['scope']!=SCOPE
        or session['job_id']!=os.environ.get('SLURM_JOB_ID')):raise ValueError('Owned diagnostic session required')
    if P.plain(Path(__file__).parents[1])!=output/'source':raise ValueError('Run the frozen diagnostic worker')
    result=output/'results'/method;result.mkdir(exist_ok=False);stage='remote_preflight'
    sys.path.insert(0,str(output/'bases'/method/'source'));isolated(output,method)
    try:
        import torch
        from . import compute as C
        torch.set_num_threads(RESOURCES['threads'])
        hardware=gpu_preflight(output,method,request,device_name)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        native=importlib.import_module('weaver.nn.model.ParticleTransformer')
        fixtures=importlib.import_module('part_ev_'+method+'.fixtures')
        verification=importlib.import_module('part_ev_'+method+'.verification')
        source_config=importlib.import_module('part_ev_'+method+'.config')
        source_evidence=importlib.import_module('part_ev_'+method+'.evidence')
        policy=source_config.AMP_GRADIENT_POLICY
        if tuple(map(tuple,policy['gradient_cases']))!=GRADIENT_CASES or tuple(policy['forward_lengths'])!=FORWARD_LENGTHS or tuple(policy['forward_seeds'])!=FORWARD_SEEDS:
            raise ValueError('Original fixed geometry fixture inventory changed')
        rows=C.cases(fixtures);original=original_geometry(output,method,rows)
        roles=ROLES if device_name=='cuda' else ROLES[:2]
        record=dict(schema=SCHEMA,method=method,source_sha256=request['methods'][method]['source_sha256'],
            diagnostic_source_sha256=request['source_sha256'],scope=SCOPE,hardware=hardware,
            original_job_id=P.checked(output/'bases'/method/'benchmark.json')['job_id'],job_id=os.environ.get('SLURM_JOB_ID'),
            native_source_sha256=P.sha(native.__file__),torch=torch.__version__,roles=list(roles),cases={},complete=False)
        start=time.monotonic()
        for name,row in rows.items():
            stage=name
            if 'SLURM_JOB_END_TIME' in os.environ and time.time()>=float(os.environ['SLURM_JOB_END_TIME'])-90:raise TimeoutError('Incomplete diagnostic before allocation end')
            raw=dict(name=name,vectors=row['vectors'],mask=row['mask'],kind=row['kind'],n=row['n'],seed=row['seed'],
                scalar=C.scalar_reference(row['vectors']),roles={},original_geometry=original[name])
            for role in roles:
                device=torch.device('cuda' if role.startswith('cuda') else 'cpu')
                dtype=torch.float64 if role.endswith('fp64') else torch.float32
                v=row['vectors'].to(device=device,dtype=dtype);i,j=torch.tril_indices(v.shape[-1],v.shape[-1],device=device)
                def whole():
                    with torch.no_grad(),torch.autocast(device.type,enabled=False):
                        return verification.geometry(v) if dtype==torch.float32 else native.pairwise_lv_fts(v[:,:,i],v[:,:,j],num_outputs=4)
                history=[C.cpu(whole()) for _ in range(WARMUP_CALLS)]
                graph=graph_text(native)
                with torch.no_grad(),torch.autocast(device.type,enabled=False):
                    literal=C.expanded(v);helpers=C.expanded(v,native=native)
                raw['roles'][role]=dict(native_calls=history,native_graph_after_warmup=graph,
                    expanded=C.cpu(literal),native_helpers=C.cpu(helpers),native_after_trace=C.cpu(whole()))
            if device_name=='cuda':
                cpu_trace=raw['roles']['cpu_fp32']['native_helpers'];gpu_trace=raw['roles']['cuda_fp32']['native_helpers']
                def override(trace):return dict(i=trace['coordinates_i'],j=trace['coordinates_j'])
                with torch.no_grad(),torch.autocast('cuda',enabled=False):
                    a=C.expanded(row['vectors'].cuda(),native=native,override=override(cpu_trace))
                with torch.no_grad():b=C.expanded(row['vectors'],native=native,override=override(gpu_trace))
                raw['coordinate_substitutions']=dict(cuda_with_cpu_coordinates=C.cpu(a['output']),cpu_with_cuda_coordinates=C.cpu(b['output']),
                    note='Separate materialized counterfactuals, not replacements for native calls or unique causal percentages.')
            # Check the original gate against its own native source as well as
            # the independent diagnostic reconstruction. Failures remain data.
            raw['original_gate']={}
            candidates=dict(original[name])
            if device_name=='cuda':candidates['new_cuda']=raw['roles']['cuda_fp32']['native_calls'][-1]
            for key,value in candidates.items():
                error=None
                try:source_evidence.validate_geometry(row['vectors'],value)
                except ValueError as e:error=str(e)
                reconstructed=C.original_gate(row['vectors'],value)
                if reconstructed['passed']!=(error is None):raise ValueError('Original gate reconstruction disagrees with frozen verifier')
                raw['original_gate'][key]=dict(**reconstructed,frozen_verifier_error=error)
            C.validate_packet(raw,name,row,roles=roles)
            ref=P.save(output/'results',method+'/'+name+'.pt',raw)
            C.validate_packet(P.tensor_load(output/'results',ref),name,row,roles=roles)
            record['cases'][name]=dict(raw=ref,input_sha256=C.tensor_hash(row['vectors']),mask_sha256=C.tensor_hash(row['mask']))
            print(json.dumps(dict(stage='geometry_case',method=method,case=name,authorizes_training=False),allow_nan=False),flush=True)
        isolated(output,method);P.load(output)
        if list(record['cases'])!=case_names():raise ValueError('Complete case order required')
        record.update(complete=True,seconds=time.monotonic()-start)
        P.write(result/'report.json',P.sealed(record));return 0
    except BaseException as error:
        P.write(result/'error.json',dict(schema=SCHEMA,stage=stage,complete=False,authorizes_training=False,
            error=type(error).__name__+': '+str(error),source_sha256=request['source_sha256']))
        raise
