"""Independent coordinate admission and original-tolerance feature replay."""
import math
import torch
from . import scalar as S
from .policy import VERSION,POLICY,POLICY_SHA256,NATIVE_SOURCES,require_policy


def require(ok,message):
    if not ok:raise ValueError(message)


def tensor_hash(t):
    import hashlib
    t=t.detach().cpu().contiguous()
    return hashlib.sha256(str((str(t.dtype),list(t.shape))).encode()+t.numpy().tobytes()).hexdigest()


def inputs(v):
    require(isinstance(v,torch.Tensor) and v.device.type=='cpu' and v.dtype==torch.float32
        and v.ndim==3 and v.shape[1]==4 and 1<=v.shape[-1]<=128 and 1<=len(v)
        and bool(v.isfinite().all()),'Finite complete CPU FP32 native four-vectors required')
    return torch.tril_indices(v.shape[-1],v.shape[-1])


def validate_pool(shared,expected_keys):
    require(isinstance(shared.get('geometries'),dict) and set(shared['geometries'])==set(expected_keys)
        and isinstance(shared.get('geometry_witnesses'),dict)
        and set(shared['geometry_witnesses'])==set(expected_keys),'Complete forward coordinate witness inventory')


def qualify_coordinates(v,ci,cj):
    """Both occurrences are checked against each constituent, including padding."""
    require_policy(VERSION)
    i,j=inputs(v);shape=(len(v),3,len(i))
    for a in (ci,cj):
        require(isinstance(a,torch.Tensor) and a.device.type=='cpu' and a.dtype==torch.float32
            and tuple(a.shape)==shape and bool(a.isfinite().all()),'Complete finite FP32 coordinate witness required')
    lo=torch.empty(len(v),3,v.shape[-1],dtype=torch.float64);hi=torch.empty_like(lo)
    for b in range(len(v)):
        for k in range(v.shape[-1]):
            try:bounds=S.coordinate_bounds(*v[b,:,k].tolist(),
                sqrt_ulps=POLICY['sqrt_representable_steps'],div_ulps=POLICY['division_representable_steps'],
                log_ulps=POLICY['log_representable_steps'],atan_ulps=POLICY['atan2_representable_steps'])
            except ValueError as error:raise ValueError(f'Coordinate domain jet={b} particle={k}: {error}') from error
            for c,(a,z) in enumerate(bounds):lo[b,c,k]=a;hi[b,c,k]=z
    result={}
    for side,coordinates,idx in (('i',ci,i),('j',cj,j)):
        lower,upper=lo[:,:,idx],hi[:,:,idx];a=coordinates.double()
        good=(a>=lower)&(a<=upper)
        # The angle sign/axis branch is independent of a circular-distance test.
        vx=v[:,0,idx];vy=v[:,1,idx]
        good[:,2]&=(torch.signbit(coordinates[:,2])==torch.signbit(vy))
        good[:,2]&=coordinates[:,2].abs()<=S.rn(sum(S.pi_interval())/2)
        good[:,0]&=~torch.signbit(coordinates[:,0])
        require(bool(good.all()),'Coordinate qualification failed '+side+' at '+
                str((~good).nonzero()[:1].tolist()))
        middle=(lower+upper)/2;half=(upper-lower)/2
        usage=torch.where(half>0,(a-middle).abs()/half,torch.zeros_like(a))
        result[side]={name:float(usage[:,c].max()) for c,name in enumerate(('pt','rapidity','phi'))}
    return dict(passed=True,maximum_allowance_usage=result,occurrences=2*len(v)*len(i),
        includes_wrapped_and_diagonal=True,policy_sha256=POLICY_SHA256)


def replay(v,ci,cj):
    """Literal independent CPU equations, with original FP32 order and floors."""
    i,j=inputs(v)
    dr=ci[:,1]-cj[:,1];dp=(ci[:,2]-cj[:,2]+math.pi)%(2*math.pi)-math.pi
    delta=(dr.square()+dp.square()).sqrt();pt=torch.minimum(ci[:,0],cj[:,0])
    return torch.stack(((pt*delta).clamp_min(1e-8).log(),
        (pt/(ci[:,0]+cj[:,0]).clamp_min(1e-8)).clamp_min(1e-8).log(),
        delta.clamp_min(1e-8).log()),1)


def validate_arrays(v,raw,ci,cj):
    """Numeric-only API for historical diagnostic review; never training authority."""
    i,j=inputs(v)
    require(isinstance(raw,torch.Tensor) and raw.device.type=='cpu' and raw.dtype==torch.float32
        and raw.shape==(len(v),4,len(i)) and bool(raw.isfinite().all()),'Native feature shape/dtype/domain')
    stage_a=qualify_coordinates(v,ci,cj);expected=replay(v,ci,cj)
    error=(raw[:,:3].double()-expected.double()).abs()
    ratio=error/(POLICY['final_atol']+POLICY['final_rtol']*expected.double().abs())
    require(bool((ratio<=1).all()),f'Qualified-coordinate feature replay failed ratio={float(ratio.max())}')
    total=v.double()[:,:,i]+v.double()[:,:,j];exact=total[:,3].square()-total[:,:3].square().sum(1)
    bound=8*torch.finfo(torch.float32).eps*total.square().sum(1)
    low=(exact-bound).clamp_min(1e-8).log();high=(exact+bound).clamp_min(1e-8).log()
    require(bool(((raw[:,3].double()>=low-2e-6)&(raw[:,3].double()<=high+2e-6)).all()),
        'Native FP32 mass arithmetic roundoff envelope')
    return dict(passed=True,stage_a=stage_a,stage_b=dict(passed=True,
        maximum_tolerance_ratio=float(ratio.max()),rtol=POLICY['final_rtol'],atol=POLICY['final_atol']),
        mass_envelope_passed=True,authorizes_training=False)


def validate(v,raw,witness,*,version,binding,execution):
    require_policy(version)
    from .capture import runtime_identity
    i,j=inputs(v)
    keys={'format','policy_sha256','native_sources','runtime','execution','binding','vectors_sha256',
          'geometry_sha256','i','j','coordinates_i','coordinates_j'}
    require(isinstance(witness,dict) and set(witness)==keys,'Complete native coordinate witness inventory required')
    require(witness['format']==POLICY['format'] and witness['policy_sha256']==POLICY_SHA256
        and witness['native_sources']==NATIVE_SOURCES,'Bound native geometry policy/source identity required')
    require(execution in ('cpu','cuda') and witness['execution']==execution
        and witness['runtime']==runtime_identity(),'Native coordinate runtime/execution changed')
    require(isinstance(binding,dict) and witness['binding']==binding,'Native coordinate source/job/rank binding changed')
    require(witness['vectors_sha256']==tensor_hash(v) and witness['geometry_sha256']==tensor_hash(raw),
        'Coordinate witness input/whole-output identity changed')
    for key,idx in (('i',i),('j',j)):
        a=witness[key]
        require(isinstance(a,torch.Tensor) and a.device.type=='cpu' and a.dtype==torch.int64
            and a.shape==idx.shape and torch.equal(a,idx),'Native coordinate pair order changed')
    return validate_arrays(v,raw,witness['coordinates_i'],witness['coordinates_j'])
