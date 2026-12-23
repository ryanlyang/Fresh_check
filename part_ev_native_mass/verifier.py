"""Input-derived finite FP32 arithmetic set and an additional cancellation bound."""
from functools import lru_cache
from itertools import permutations
import hashlib
import math
import torch
from part_ev_native_geometry import scalar as S
from .policy import VERSION,POLICY,POLICY_SHA256,NATIVE_SOURCES,require_policy


def require(ok,message):
    if not ok:raise ValueError(message)


def tensor_hash(t):
    t=t.detach().cpu().contiguous()
    return hashlib.sha256(str((str(t.dtype),list(t.shape))).encode()+t.numpy().tobytes()).hexdigest()


@lru_cache(maxsize=65536)
def mass_options(left,right):
    """Independent rational FP32 finite programme; no native Torch mass helper."""
    require(len(left)==len(right)==4 and all(math.isfinite(x) and S.value(S.bits(x))==x
        for x in (*left,*right)),'Finite binary32 mass operands required')
    total=[S.rn(S.exact(a)+S.exact(b)) for a,b in zip(left,right)]
    squares=[S.rn(S.exact(x)**2) for x in total];values=set()
    for i,j,k in permutations(range(3)):
        spatial=S.rn(S.exact(S.rn(S.exact(squares[i])+S.exact(squares[j])))+S.exact(squares[k]))
        values.add(S.rn(S.exact(squares[3])-S.exact(spatial)))
    floor=S.value(S.bits(1e-8))
    return tuple((m,*S.transcend(S.exact(max(m,floor)),'ln',1)) for m in sorted(values))


def layout(v,mask,geometry,*,packed):
    require(isinstance(v,torch.Tensor) and v.device.type=='cpu' and v.dtype==torch.float32
        and v.ndim==3 and v.shape[1]==4 and 1<=v.shape[0] and 1<=v.shape[2]<=128,'Native CPU FP32 mass input shape')
    require(isinstance(mask,torch.Tensor) and mask.device.type=='cpu' and mask.dtype==torch.bool
        and mask.shape==(len(v),1,v.shape[-1]) and bool(mask.any(-1).all()),'Exact native boolean mass mask required')
    i,j=torch.tril_indices(v.shape[-1],v.shape[-1])
    if packed:
        b,p=(mask[:,0,i]&mask[:,0,j]).nonzero(as_tuple=True);ii,jj=i[p],j[p]
        require(isinstance(geometry,tuple) and len(geometry)==3 and type(geometry[2]) is int
            and geometry[2]==v.shape[-1] and isinstance(geometry[1],tuple) and len(geometry[1])==3,'Exact packed mass geometry layout required')
        raw=geometry[0]
        for a,z in zip(geometry[1],(b,ii,jj)):
            require(isinstance(a,torch.Tensor) and a.device.type=='cpu' and a.dtype==torch.int64
                and a.shape==z.shape and torch.equal(a,z),'Exact valid-only packed mass pair order required')
        require(isinstance(raw,torch.Tensor) and raw.shape==(len(b),4),'Complete packed native mass feature shape')
        observed=raw[:,3]
    else:
        b=torch.arange(len(v)).repeat_interleave(len(i));ii=i.repeat(len(v));jj=j.repeat(len(v));raw=geometry
        require(isinstance(raw,torch.Tensor) and raw.shape==(len(v),4,len(i)),'Complete dense native mass feature shape')
        observed=raw[:,3].flatten()
    require(raw.device.type=='cpu' and raw.dtype==torch.float32 and bool(raw.isfinite().all()),'Complete finite native FP32 mass features required')
    left=v[b,:,ii];right=v[b,:,jj]
    require(bool(left.isfinite().all()) and bool(right.isfinite().all()),'Finite mass operands on every native pair required')
    pairs=torch.stack((b,ii,jj))
    return left,right,observed,raw,pairs


def validate_numeric(v,mask,geometry,*,packed=False):
    """Numeric-only reconstruction; it cannot independently authorize training."""
    require_policy(VERSION)
    left,right,observed,_,pairs=layout(v,mask,geometry,packed=packed)
    for k,(a,b,x) in enumerate(zip(left.tolist(),right.tolist(),observed.tolist())):
        try:options=mass_options(tuple(a),tuple(b))
        except ValueError as error:raise ValueError('Unsupported mass arithmetic pair='+str(pairs[:,k].tolist())+': '+str(error)) from error
        require(any(lo<=x<=hi for _,lo,hi in options),
            'Structural mass finite-program mismatch pair='+str(pairs[:,k].tolist())+' actual='+str(x)+' options='+str(options))
    # Retain the existing input-derived eight-epsilon cancellation envelope.
    total=left.double()+right.double();exact=total[:,3].square()-total[:,:3].square().sum(1)
    bound=8*torch.finfo(torch.float32).eps*total.square().sum(1)
    low=(exact-bound).clamp_min(1e-8).log();high=(exact+bound).clamp_min(1e-8).log()
    require(bool(((observed.double()>=low-2e-6)&(observed.double()<=high+2e-6)).all()),
        'Native FP32 mass arithmetic roundoff envelope')
    return dict(passed=True,pairs=len(observed),mass_envelope_passed=True,
        policy_sha256=POLICY_SHA256,authorizes_training=False)


def validate(v,mask,geometry,witness,*,version,binding,execution,packed=False):
    require_policy(version)
    from .capture import runtime_identity,source_fingerprints
    from weaver.nn.model import ParticleTransformer as N
    left,right,observed,raw,pairs=layout(v,mask,geometry,packed=packed)
    keys={'format','policy_sha256','native_sources','runtime','execution','binding','packed',
        'vectors_sha256','mask_sha256','geometry_sha256','pairs_sha256'}
    require(isinstance(witness,dict) and set(witness)==keys,'Complete structural mass witness required')
    require(witness['format']==POLICY['format'] and witness['policy_sha256']==POLICY_SHA256
        and witness['native_sources']==source_fingerprints(N)==NATIVE_SOURCES,'Exact approved native mass policy/source identity')
    require(type(witness['packed']) is bool and witness['packed']==packed,'Native mass population changed')
    require(execution in ('cpu','cuda') and witness['execution']==execution
        and witness['runtime']==runtime_identity() and witness['runtime']['weaver_core']=='0.4.17','Native mass runtime/execution changed')
    require(isinstance(binding,dict) and witness['binding']==binding,'Structural mass source/job/rank/purpose binding changed')
    require(witness['vectors_sha256']==tensor_hash(v) and witness['mask_sha256']==tensor_hash(mask)
        and witness['geometry_sha256']==tensor_hash(raw) and witness['pairs_sha256']==tensor_hash(pairs),
        'Structural mass input/output/pair identity changed')
    return validate_numeric(v,mask,geometry,packed=packed)
