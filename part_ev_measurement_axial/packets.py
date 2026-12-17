"""Owned raw tensor packets and independently reconstructable numerical units."""
from pathlib import Path
import re
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
from . import protocol as P

def save(root,relative,row,*,limit):
    path=P.owned(root,relative)
    if path.exists():raise ValueError('Raw proof path already exists: '+relative)
    atomic_torch_save(row,path);P.sync_directory(path.parent)
    if path.stat().st_size>limit:raise ValueError('Raw proof packet exceeds declared storage bound')
    return dict(file=relative,sha256=P.sha(path),bytes=path.stat().st_size)

def load(root,ref):
    if set(ref)!={'file','sha256','bytes'}:raise ValueError('Raw packet identity coverage')
    path=P.owned(root,ref['file'])
    if not path.is_file() or path.stat().st_size!=ref['bytes'] or P.sha(path)!=ref['sha256']:raise ValueError('Changed/missing raw evidence')
    try:return trusted_load(path)
    except Exception as error:raise ValueError('Unreadable owned raw proof packet: '+ref['file']) from error

def extend_numerical_state(root,ref,execution):
    if ref.get('file')!='probes/numerical_state.pt':raise ValueError('Only the provisional numerical proof may be replaced')
    shared=load(root,ref)
    if 'execution' in shared:raise ValueError('Numerical proof already extended')
    shared['execution']=execution
    replacement=save(root,'probes/numerical_state_complete.pt',shared,limit=128*2**20)
    old=P.owned(root,ref['file'])
    if P.sha(old)!=ref['sha256']:raise ValueError('Old numerical proof changed before owned reclamation')
    old.unlink();P.sync_directory(old.parent)
    return replacement

def close(a,b,*,rtol,atol,norm=False):
    if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('Numerical witness shape/dtype mismatch')
    a,b=a.detach().double(),b.detach().double()
    if not bool(a.isfinite().all()&b.isfinite().all()):raise ValueError('Nonfinite raw numerical evidence')
    error=(a-b).abs()
    if norm:
        e=float(torch.linalg.vector_norm(a-b));limit=atol+rtol*float(torch.linalg.vector_norm(b));ratio=e/limit
    else:
        limits=atol+rtol*b.abs();ratio=float((error/limits).max()) if error.numel() else 0.;e=float(error.max()) if error.numel() else 0.
    if ratio>1:
        detail=(f'l2_error={e}, limit={limit}, reference_l2={float(torch.linalg.vector_norm(b))}, '
                f'max_abs_error={float(error.max())}' if norm else f'max_abs_error={e}')
        raise ValueError(f'Numerical bound exceeded: ratio={ratio}, {detail}')
    return dict(maximum_error=e,maximum_tolerance_ratio=ratio,elements=a.numel(),rtol=rtol,atol=atol,unit='L2' if norm else 'element')

def gradient_units(name,value):
    result={name:value}
    if re.search(r'(?:qkv(?:\.\d+)?\.weight|attn\.in_proj_weight)$',name):
        for i,key in enumerate(('Q','K','V')):result[name+':'+key]=value.chunk(3,0)[i]
    if name.endswith(('.ev','.state_output')):
        for h in range(8):result[name+f':head{h}']=value[h]
    return result

def compare_gradients(actual,reference,*,amp=False,context=''):
    if actual.keys()!=reference.keys() or len(actual)!=595:raise ValueError('All 595 gradient tensors required')
    results={}
    for name in actual:
        au,ru=gradient_units(name,actual[name]),gradient_units(name,reference[name])
        for key in au:
            try:
                results[key]=close(au[key].double(),ru[key].double(),rtol=.01 if amp else 2e-4,atol=.001 if amp else 2e-5,norm=amp)
            except ValueError as error:
                raise ValueError(f'Gradient unit={key} {context}: {error}') from error
    return results
