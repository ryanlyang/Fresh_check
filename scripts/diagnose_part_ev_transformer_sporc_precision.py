#!/usr/bin/env python3
"""Synthetic frozen-source diagnosis only. No loaders, Slurm, updates or admission."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

METHODS=('mixed_orthogonal','reciprocal_refinement')
LIMIT=2*2**30

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
    return h.hexdigest()

def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read(path):
    def unique(items):
        row={}
        for k,v in items:
            if k in row:raise ValueError('Duplicate JSON key')
            row[k]=v
        return row
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique)

def checked(path):
    row=read(path)
    if row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):raise ValueError('Changed authority: '+str(path))
    return row

def plain(path):
    p=Path(path).absolute()
    if any(x.is_symlink() for x in (p,*p.parents)):raise ValueError('Symlink path forbidden')
    return p.resolve()

def inventory(source):
    row={}
    for p in sorted(source.rglob('*')):
        if p.is_symlink():raise ValueError('Snapshot symlink')
        if p.is_file():row[p.relative_to(source).as_posix()]=sha(p)
    if not row:raise ValueError('Empty source')
    return row

def authenticate(campaign):
    campaign=plain(campaign);source=campaign/'source';manifest=read(campaign/'source_manifest.json')
    if inventory(source)!=manifest:raise ValueError('Frozen source changed')
    launch=checked(campaign/'launch.json');spec=checked(campaign/'campaign.json')
    methods=[m for m in METHODS if launch.get('schema')=='part_ev_'+m+'_sporc_v1']
    if len(methods)!=1:raise ValueError('Expected an original mixed/reciprocal SPORC campaign')
    if (launch.get('output')!=str(campaign) or launch.get('source_sha256')!=digest(manifest)
        or spec.get('source_sha256')!=launch['source_sha256'] or spec.get('schema')!=launch['schema']
        or spec.get('science_sha256')!=launch.get('science_sha256') or spec.get('launch_sha256')!=launch['content_hash']
        or spec.get('authorizes_training') is not False):raise ValueError('Campaign authority mismatch')
    return methods[0],launch,spec,manifest

def write(path,row):
    # New isolated diagnostic output only; originals are never writable here.
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(row,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def compare(a,b,*,rtol,atol,norm=False):
    import torch
    row=dict(passed=False,rtol=rtol,atol=atol,unit='L2' if norm else 'element')
    if a is None or b is None:return dict(row,reason='missing')
    if a.shape!=b.shape or not a.numel():return dict(row,reason='shape_or_empty')
    a,b=a.detach().double(),b.detach().double()
    if not bool(a.isfinite().all()&b.isfinite().all()):return dict(row,reason='nonfinite')
    error=a-b;ref=float(b.norm());l2=float(error.norm());limit=atol+rtol*ref
    ratio=l2/limit if norm else float((error.abs()/(atol+rtol*b.abs())).max())
    return dict(row,passed=ratio<=1,maximum_tolerance_ratio=ratio,l2_error=l2,reference_l2=ref,
        allowed_l2=limit if norm else None,max_abs_error=float(error.abs().max()),elements=a.numel())

def gradient_report(a,b,Q,parity,*,amp):
    if a.keys()!=b.keys():raise ValueError('Gradient inventories differ')
    rows={}
    for name,value in a.items():
        refs=Q.gradient_units(name,b[name])
        for unit,x in Q.gradient_units(name,value).items():
            rows[unit]=compare(x,refs[unit],norm=amp,rtol=parity['amp_gradient_rtol' if amp else 'active_gradient_rtol'],
                atol=parity['amp_gradient_atol' if amp else 'active_gradient_atol'])
    failed=[k for k,v in rows.items() if not v['passed']]
    worst=sorted(((v['maximum_tolerance_ratio'],k) for k,v in rows.items() if 'maximum_tolerance_ratio' in v),reverse=True)[:10]
    return dict(units=rows,failed_units=failed,failed_count=len(failed),worst=worst)

def state_hash(state):
    h=hashlib.sha256()
    for name,t in state.items():
        x=t.detach().cpu().contiguous();h.update(name.encode());h.update(str((x.dtype,tuple(x.shape))).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()

@contextmanager
def trace(model,scale):
    """Observation-only hooks; cotangents are unscaled in FP32/64."""
    import torch
    rows={};handles=[];backward=[]
    selected={'mod.embed','mod.pair_embed.reference.embed.heads.0.0'}
    selected.update(n for n,_ in model.named_modules() if n.startswith(('mod.blocks.','mod.macros.')) and n.count('.')==2)
    def observe(name):
        def hook(module,args,out):
            if not hasattr(out,'detach'):return
            if name in rows:raise ValueError('Duplicate observation')
            row=dict(output=out.detach().cpu().clone());rows[name]=row
            if out.requires_grad:
                def cotangent(g):row['cotangent']=g.detach().cpu().to(torch.float64 if g.dtype==torch.float64 else torch.float32)/scale
                backward.append(out.register_hook(cotangent))
        return hook
    try:
        for name,module in model.named_modules():
            if name in selected:handles.append(module.register_forward_hook(observe(name)))
        yield rows
    finally:
        for h in handles+backward:h.remove()

def run_role(M,V,arm,n,seed,role,scale,device,*,instrument=True):
    import torch
    m=M.nonzero_clone(M.build_model(arm,trim=False,checkpointed=False),seed).eval().to(device)
    if role=='fp64':m=m.double()
    before=state_hash(m.state_dict());raw=V.fixtures.batch(2,n,seed=seed)
    xs=V.values(raw,device,torch.float64 if role=='fp64' else torch.float32)
    # Match each source probe: reciprocal also differentiates public features;
    # mixed does not. Do not change the requested backward merely for tracing.
    input_gradients=hasattr(m,'refinement_arm')
    if input_gradients:xs[1].requires_grad_()
    geo=V.geometry(V.values(raw,device)[2]);native=m.mod.use_amp;m.mod.use_amp=role=='fp16' and device.type=='cuda'
    from contextlib import nullcontext
    try:
        with trace(m,scale) if instrument else nullcontext({}) as observed:
            with V.fixed_geometry(m,geo),torch.autocast(device.type,dtype=torch.float16,enabled=role=='fp16'):
                logits=m(*xs);loss=(logits*torch.arange(1,11,device=device,dtype=torch.float64 if role=='fp64' else torch.float32)/10).sum()
            (loss*scale).backward()
        gradients={k:p.grad.detach().cpu().clone()/scale if p.grad is not None else None for k,p in m.named_parameters()}
        if any(g is None for g in gradients.values()):raise ValueError('Disconnected parameter')
        if state_hash(m.state_dict())!=before:raise ValueError('Diagnostic changed model/BN')
        return dict(logits=logits.detach().cpu(),gradients=gradients,input_gradient=xs[1].grad.detach().cpu()/scale if input_gradients else None,
            scale=scale,initial_sha256=before,traces=observed,geometry=geo.cpu(),
            master_dtype=str(next(m.parameters()).dtype),zero_gradient_elements=sum(int((g==0).sum()) for g in gradients.values()))
    finally:m.mod.use_amp=native

def summarize(roles,Q,parity,*,input_gradients):
    rows={}
    for a,b in (('fp32','fp64'),('fp16_s1','fp32'),('fp16_s1','fp64'),('fp16_s256','fp32'),('fp16_s256','fp64')):
        amp=a.startswith('fp16');x,y=roles[a],roles[b]
        row=dict(gradients=gradient_report(x['gradients'],y['gradients'],Q,parity,amp=amp))
        row['logits']=[compare(c,d,rtol=.002 if amp else 2e-5,atol=.002 if amp else 2e-6,norm=amp) for c,d in zip(x['logits'],y['logits'])]
        if input_gradients:row['input_gradient']=compare(x['input_gradient'],y['input_gradient'],rtol=.01 if amp else 2e-5,atol=.001 if amp else 2e-4,norm=amp)
        row['traces']={name:{field:compare(value,y['traces'][name][field],rtol=.01,atol=.001,norm=True)
            for field,value in obs.items()} for name,obs in x['traces'].items()}
        rows[a+'_vs_'+b]=row
    return rows

def save_raw(output,name,row):
    import torch
    path=output/name
    # Bound every individual packet and aggregate output; never discard a case.
    import io
    f=io.BytesIO();torch.save(row,f);data=f.getvalue()
    if len(data)>128*2**20 or sum(p.stat().st_size for p in output.iterdir() if p.is_file())+len(data)>LIMIT:raise ValueError('Diagnostic storage bound exceeded')
    with path.open('xb') as handle:handle.write(data);handle.flush();os.fsync(handle.fileno())
    return dict(file=name,sha256=sha(path),bytes=path.stat().st_size)

def forward_bank(V,Q,device,output):
    """Collect every failure in the EXACT native forward bank, without admission.

    Only the diagnostic's comparison observer continues past numerical failures;
    model computation, bank, bounds and production verifier are untouched.
    """
    import inspect
    original=Q.close;comparisons=[]
    def observe(a,b,*,rtol,atol,norm=False):
        caller=inspect.currentframe().f_back
        label={k:caller.f_locals[k] for k in ('n','seed','k','j','role') if k in caller.f_locals and isinstance(caller.f_locals[k],(str,int))}
        del caller
        row=compare(a,b,rtol=rtol,atol=atol,norm=norm);comparisons.append(dict(context=label,comparison=row))
        return row
    try:
        Q.close=observe
        cases,_=V.forward_bank(device,amp=True,packet_root=None)
    finally:Q.close=original
    refs=[save_raw(output,f'forward_n{r["n"]}_s{r["seed"]}.pt',r) for r in cases]
    return dict(comparisons=comparisons,failed_count=sum(not r['comparison']['passed'] for r in comparisons),cases=refs,
        authorizes_training=False,scope='original candidate forward bank; no optimizer or parameter changes')

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args(argv);campaign=plain(args.campaign);output=plain(args.output)
    method,launch,spec,manifest=authenticate(campaign)
    if output.is_relative_to(campaign) or campaign.is_relative_to(output):raise ValueError('Diagnostic must be separate from original campaign')
    if output.exists():raise FileExistsError('Use a fresh diagnostic output')
    source=campaign/'source';sys.dont_write_bytecode=True;sys.path.insert(0,str(source))
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None) and not Path(module.__file__).resolve().is_relative_to(source):raise ValueError('Project already imported outside frozen source')
    modules=[importlib.import_module('part_ev_'+method+'.'+name) for name in ('model','verification','packets','config')]
    M,V,Q,C=modules
    import torch
    torch.set_num_threads(2);device=torch.device(args.device)
    if device.type=='cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability()!=(8,0):raise ValueError('Use exactly one visible A100 for the rank-local diagnostic')
        if str(Path(sys.executable).resolve())!=str(Path(launch['python']).resolve()):raise ValueError('Use the original existing interpreter')
        P=importlib.import_module('part_ev_'+method+'_sporc.protocol')
        if P.runtime_environment()!=spec['environment']:raise ValueError('Original environment changed')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction:raise ValueError('Preserve original FP16 reduction policy')
    output.mkdir(parents=True,exist_ok=False)
    metadata=dict(schema='transformer_sporc_precision_diagnostic_v1',authorizes_training=False,method=method,
        campaign=str(campaign),source_sha256=digest(manifest),launch_sha256=launch['content_hash'],script_sha256=sha(__file__),
        device='actual_rank_local_A100' if device.type=='cuda' else 'CPU_FP16_EMULATION_NOT_GPU_ADMISSION',
        torch=torch.__version__,python=sys.version,gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
        diagnostic_scales=[1,256],production_precision_changed=False,data='synthetic_only_no_data_loaders')
    write(output/'request.json',metadata);write(output/'source_manifest.json',manifest)
    (output/'diagnose.py').write_bytes(Path(__file__).read_bytes())
    results={};started=time.monotonic()
    for arm in ('candidate','control'):
        for n,seed in C.AMP_GRADIENT_POLICY['gradient_cases']:
            roles={}
            for label,role,scale in (('fp64','fp64',1),('fp32','fp32',1),('fp16_s1','fp16',1),('fp16_s256','fp16',256)):
                roles[label]=run_role(M,V,arm,n,seed,role,scale,device)
            if any(roles[k]['initial_sha256']!=roles['fp32']['initial_sha256'] for k in ('fp16_s1','fp16_s256')):raise ValueError('Scaled probes changed initialization')
            row=summarize(roles,Q,C.PARITY,input_gradients=method=='reciprocal_refinement')
            key=f'{arm}_n{n}_s{seed}';ref=save_raw(output,key+'.pt',dict(roles=roles,n=n,seed=seed,arm=arm))
            results[key]=dict(raw=ref,comparisons=row)
            write(output/(key+'.json'),results[key])
            print(json.dumps(dict(case=key,failed_gradient_units={k:r['gradients']['failed_count'] for k,r in row.items()},worst={k:r['gradients']['worst'][:3] for k,r in row.items()},authorizes_training=False)),flush=True)
    forward=forward_bank(V,Q,device,output) if device.type=='cuda' else dict(skipped='CPU emulation is not the native CUDA AMP forward bank',authorizes_training=False)
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None) and not Path(module.__file__).resolve().is_relative_to(source):raise ValueError('Dependency escaped frozen source')
    if authenticate(campaign)[3]!=manifest:raise ValueError('Original campaign changed during diagnosis')
    write(output/'report.json',dict(metadata,complete=True,seconds=time.monotonic()-started,cases=results,forward_bank=forward,
        scope='Synthetic diagnosis only; DDP, restart, runtime and complete production admission still required'))
    return 0

if __name__=='__main__':raise SystemExit(main())
