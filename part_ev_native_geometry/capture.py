"""Separate native coordinate readbacks, used only by qualification fixtures."""
import importlib.metadata
import ast
from pathlib import Path
import hashlib
import torch
from .policy import POLICY,POLICY_SHA256,NATIVE_SOURCES,require_policy
from .verifier import tensor_hash


def runtime_identity():
    return dict(torch=str(torch.__version__),torch_cuda=torch.version.cuda,
        weaver_core=importlib.metadata.version('weaver-core'))


def source_fingerprints(native):
    text=Path(native.__file__).read_text(encoding='utf-8');lines=text.splitlines(keepends=True);result={}
    for node in ast.parse(text).body:
        if isinstance(node,ast.FunctionDef) and node.name in NATIVE_SOURCES:
            start=min([node.lineno]+[d.lineno for d in node.decorator_list])-1
            result[node.name]=hashlib.sha256(''.join(lines[start:node.end_lineno]).encode()).hexdigest()
    return result


def capture(v,raw,*,version,binding):
    require_policy(version)
    from weaver.nn.model import ParticleTransformer as N
    sources=source_fingerprints(N)
    if sources!=NATIVE_SOURCES or runtime_identity()['weaver_core']!='0.4.17':
        raise ValueError('Exact qualified Weaver 0.4.17 geometry source required')
    if not isinstance(binding,dict) or v.dtype!=torch.float32 or v.device.type not in ('cpu','cuda'):
        raise ValueError('Bound native FP32 coordinate capture required')
    with torch.no_grad(),torch.autocast(v.device.type,enabled=False):
        i,j=torch.tril_indices(v.shape[-1],v.shape[-1],device=v.device)
        # Original pair helper argument shape [B,4,pairs], including all padding.
        ci=N.to_ptrapphim(v[:,:,i],False,eps=None);cj=N.to_ptrapphim(v[:,:,j],False,eps=None)
    return dict(format=POLICY['format'],policy_sha256=POLICY_SHA256,native_sources=sources,
        runtime=runtime_identity(),execution=v.device.type,binding=dict(binding),
        vectors_sha256=tensor_hash(v),geometry_sha256=tensor_hash(raw),i=i.cpu(),j=j.cpu(),
        coordinates_i=ci.cpu(),coordinates_j=cj.cpu())
