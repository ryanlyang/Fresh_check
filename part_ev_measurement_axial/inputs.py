"""Complete native observations, fixed invertible conditioning, no missingness inference."""
import math
import torch
from .config import FAMILIES

def mixing_matrix(mixed=False):
    if not mixed:return torch.eye(23,dtype=torch.float64)
    k=torch.arange(23,dtype=torch.float64)[:,None]
    j=torch.arange(23,dtype=torch.float64)[None,:]
    value=math.sqrt(2/23)*torch.cos(math.pi*(j+.5)*k/23)
    value[0]=1/math.sqrt(23)
    return value

def validate_inputs(points,features,vectors,mask):
    if mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[2]<=128:
        raise ValueError('Native mask shape/capacity')
    b,_,n=mask.shape
    if any(t.shape!=(b,c,n) for t,c in zip((points,features,vectors),(2,17,4))):
        raise ValueError('Native input dimensions')
    if mask.dtype!=torch.bool and not bool((torch.isfinite(mask)&((mask==0)|(mask==1))).all()):
        raise ValueError('Mask must be finite binary or bool')
    valid=mask[:,0].bool()
    if not bool(valid.any(-1).all()):raise ValueError('Empty jet')
    for t in (points,features,vectors):
        if not bool(torch.isfinite(torch.where(valid[:,None],t,0)).all()):
            raise ValueError('Nonfinite valid observation')
    return valid

def canonical(points,features,vectors,valid,mixing):
    a=torch.cat((features,points,vectors),1).transpose(1,2)
    a=torch.where(valid[...,None],a,0)
    with torch.autocast(a.device.type,enabled=False):
        scale=a.new_tensor([1.]*19+[20.]*4,dtype=torch.float64)
        conditioned=torch.asinh(a.double()/scale)@mixing.double().T
    return conditioned if features.dtype==torch.float64 else conditioned.float()

def partition(coordinates):return [coordinates[...,list(indices)] for indices in FAMILIES]
