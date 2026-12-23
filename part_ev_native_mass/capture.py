"""Metadata for untouched native structural outputs; no model-path instrumentation."""
import hashlib
import importlib.metadata
import inspect
import torch
from .policy import POLICY,POLICY_SHA256,NATIVE_SOURCES,require_policy
from .verifier import layout,tensor_hash,require


def runtime_identity():
    return dict(torch=str(torch.__version__),torch_cuda=torch.version.cuda,
        weaver_core=importlib.metadata.version('weaver-core'))


def source_fingerprints(native):
    return {name:hashlib.sha256(inspect.getsource(getattr(native,name)).encode()).hexdigest() for name in NATIVE_SOURCES}


def capture(v,mask,geometry,*,version,binding,packed=False):
    require_policy(version)
    from weaver.nn.model import ParticleTransformer as N
    require(isinstance(binding,dict) and v.device.type in ('cpu','cuda'),'Bound structural mass capture required')
    sources=source_fingerprints(N)
    require(sources==NATIVE_SOURCES and runtime_identity()['weaver_core']=='0.4.17','Exact qualified native mass eager source required')
    g=(geometry[0].detach().cpu(),tuple(t.cpu() for t in geometry[1]),geometry[2]) if packed else geometry.detach().cpu()
    _,_,_,raw,pairs=layout(v.detach().cpu(),mask.detach().cpu(),g,packed=packed)
    return dict(format=POLICY['format'],policy_sha256=POLICY_SHA256,native_sources=sources,
        runtime=runtime_identity(),execution=v.device.type,binding=dict(binding),packed=packed,
        vectors_sha256=tensor_hash(v),mask_sha256=tensor_hash(mask),geometry_sha256=tensor_hash(raw),pairs_sha256=tensor_hash(pairs))
