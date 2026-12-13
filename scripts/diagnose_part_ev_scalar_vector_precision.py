#!/usr/bin/env python3
"""Read-only fixed-fixture AMP diagnosis; never admits or submits a campaign."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
FILES=('model.py','attention.py','block.py','norm.py','geometry.py','fixtures.py','config.py')

def frozen_manifest(source):
    manifest=source.parent/'source_manifest.json'
    if not manifest.exists():
        if source.name=='source':raise ValueError('Frozen source requires its original manifest')
        return None
    expected=json.loads(manifest.read_text(encoding='utf-8'));actual={}
    for path in source.rglob('*'):
        if path.is_symlink():raise ValueError('Frozen source symlink forbidden')
        if path.is_file():actual[path.relative_to(source).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected:raise ValueError('Frozen source inventory/content differs from original manifest')
    return hashlib.sha256(manifest.read_bytes()).hexdigest()

def comparison(actual,reference,rtol,atol):
    """Retain failed witnesses too, so every tensor is examined before exit."""
    if actual is None or reference is None:
        return dict(passed=False,reason='missing_gradient')
    row=dict(shape=list(actual.shape),reference_shape=list(reference.shape),
        actual_dtype=str(actual.dtype),reference_dtype=str(reference.dtype),rtol=rtol,atol=atol)
    if actual.shape!=reference.shape or not actual.numel():
        return dict(row,passed=False,reason='layout_or_empty')
    a,b=actual.detach().double().flatten(),reference.detach().double().flatten()
    finite=torch.isfinite(a)&torch.isfinite(b)
    if not bool(finite.all()):return dict(row,passed=False,reason='nonfinite',nonfinite_elements=int((~finite).sum()))
    error=(a-b).abs();ratio=error/(atol+rtol*b.abs());index=int(ratio.argmax())
    return dict(row,passed=bool((ratio<=1).all()),elements=a.numel(),worst_flat_index=index,
        actual=float(a[index]),reference=float(b[index]),maximum_error=float(error.max()),
        maximum_tolerance_ratio=float(ratio[index]),error_l2=float(error.norm()),reference_l2=float(b.norm()))

def source_modules(source):
    source=Path(source).resolve(strict=True)
    manifest=frozen_manifest(source)
    package=source/'part_ev_scalar_vector'
    if not all((package/name).is_file() for name in FILES):raise ValueError('Complete scalar/vector source required')
    sys.path.insert(0,str(source))
    modules=[importlib.import_module('part_ev_scalar_vector.'+name) for name in ('model','fixtures')]
    for name,module in tuple(sys.modules.items()):
        if name=='part_ev_scalar_vector' or name.startswith('part_ev_scalar_vector.'):
            file=getattr(module,'__file__',None)
            if file is not None and not Path(file).resolve().is_relative_to(source):
                raise ValueError('Already imported scalar/vector code differs from requested source; use a fresh process')
    return modules,{name:hashlib.sha256((package/name).read_bytes()).hexdigest() for name in FILES},manifest

def parameter_digest(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        x=value.detach().cpu().contiguous().numpy()
        digest.update(name.encode());digest.update(str((x.shape,x.dtype)).encode());digest.update(x.tobytes())
    return digest.hexdigest()

def run(source=ROOT,*,device='cpu',scales=(1.,)):
    device=torch.device(device)
    if device.type not in ('cpu','cuda'):raise ValueError('CPU emulation or actual CUDA device only')
    if device.type=='cuda':
        if not torch.cuda.is_available():raise ValueError('Run CUDA diagnostics inside an allocated GPU job')
        if device.index is None:device=torch.device('cuda',0)
        torch.cuda.set_device(device)
    if not scales or any(not 0<float(s)<float('inf') for s in scales):raise ValueError('Positive finite scales required')
    (models,fixtures),hashes,manifest=source_modules(source)
    report=dict(schema='scalar_vector_precision_diagnostic_v1',diagnostic_only=True,authorizes_training=False,
        optimizer_updates=0,root_data_opened=False,source=str(Path(source).resolve()),source_sha256=hashes,source_manifest_sha256=manifest,
        execution='actual_cuda' if device.type=='cuda' else 'cpu_fp16_emulation_not_GPU_evidence',
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,torch_threads=torch.get_num_threads(),
        gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,cases=[])
    previous=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        for n,seed in ((3,618),(7,1770)):
            model=models.build_model(trim=False,checkpointed=False).to(device).eval()
            if sum(p.numel() for p in model.parameters())!=2472074 or len(list(model.parameters()))!=277:
                raise ValueError('Full frozen scalar/vector topology required')
            x,p,mask=fixtures.core(2,n,dtype=torch.float32,seed=seed)
            x,p,mask=x.to(device),p.to(device),mask.to(device)
            with torch.autocast(device.type,enabled=False):reference=model.forward_core(x,p,mask)
            with torch.autocast(device.type,dtype=torch.float16):actual=model.forward_core(x,p,mask)
            weights=torch.arange(1,11,device=device,dtype=torch.float32)[None]/10
            parameters=tuple(model.parameters())
            expected=torch.autograd.grad((reference.float()*weights).sum(),parameters,allow_unused=True)
            trials=[]
            for scale in scales:
                gradients=torch.autograd.grad((actual.float()*weights).sum()*scale,parameters,
                    retain_graph=True,allow_unused=True)
                rows={name:comparison(None if a is None else a.float()/scale,b,1e-2,1e-3)
                    for (name,_),a,b in zip(model.named_parameters(),gradients,expected)}
                failed=[name for name,row in rows.items() if not row['passed']]
                trials.append(dict(loss_scale=float(scale),gradients=rows,gradient_tensors=len(rows),
                    failed_tensors=failed,all_gradients_passed=not failed))
            report['cases'].append(dict(n=n,seed=seed,parameters=2472074,parameter_sha256=parameter_digest(model),
                cotangent='sum(logits * arange(1,11)/10)',value=comparison(actual,reference,2e-3,2e-3),trials=trials))
            del model,actual,reference,gradients,expected
        report['all_comparisons_passed']=all(c['value']['passed'] and all(t['all_gradients_passed'] for t in c['trials']) for c in report['cases'])
        return report
    finally:torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=previous

def safe_output(path,source):
    """New diagnostic files only, outside frozen sources/campaign namespaces."""
    path=Path(path).resolve()
    if path.exists():raise FileExistsError('Refuse to overwrite an existing diagnostic')
    if any(p in ('checkpoints','source') for p in path.parts) or path.is_relative_to(Path(source).resolve()/'part_ev_scalar_vector'):
        raise ValueError('Write outside campaigns and frozen/model source directories')
    return path

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT,help='Read-only project root, optionally a failed campaign source snapshot')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--scales',type=float,nargs='+',default=[1.],help='Diagnostic loss scaling only; no optimizer runs')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv);path=safe_output(args.output,args.source) if args.output else None
    if args.threads<1:parser.error('Positive thread count required')
    previous_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        row=run(args.source,device=args.device,scales=args.scales)
    finally:torch.set_num_threads(previous_threads)
    encoded=json.dumps(row,indent=2,allow_nan=False)
    if path:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8',newline='\n') as stream:stream.write(encoded+'\n')
    def worst(trial):
        name,item=max(trial['gradients'].items(),key=lambda p:p[1].get('maximum_tolerance_ratio',float('inf')))
        return dict(tensor=name,maximum_tolerance_ratio=item.get('maximum_tolerance_ratio'),reason=item.get('reason'))
    summary=dict(execution=row['execution'],authorizes_training=False,all_comparisons_passed=row['all_comparisons_passed'],
        cases=[dict(n=c['n'],forward=c['value'],trials=[dict(loss_scale=t['loss_scale'],failed_tensors=t['failed_tensors'],
            worst=worst(t))
            for t in c['trials']]) for c in row['cases']],output=str(path) if path else None)
    print(json.dumps(summary if path else row,indent=2,allow_nan=False))
    return 0 if row['all_comparisons_passed'] else 1

if __name__=='__main__':raise SystemExit(main())
