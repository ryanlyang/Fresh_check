"""Sensitive component sums, observer geometry and unchanged input conditioning."""
import torch
from .observations import finite,typed,observe,RECORD

def dtype(value):return torch.float64 if value.dtype==torch.float64 else torch.float32

def dot(a,b):
    with torch.autocast(a.device.type,enabled=False):
        aa=a.to(dtype(a));bb=b.to(dtype(a))
        product=aa*bb
        result=product[...,0]-product[...,1]-product[...,2]-product[...,3]
        if RECORD.get() is not None:
            with torch.no_grad():observe('contractions',signed=result,absolute_scale=product.abs().sum(-1))
        return typed('minkowski',result)

def norm2(v,observer,*,lab=True):
    with torch.autocast(v.device.type,enabled=False):
        value=v.to(dtype(v))
        result=value.square().sum(-1) if lab else 2*dot(value,observer).square()-dot(value,value)
        return typed('observer_norm',finite(result,'observer norm'))

def condition(momentum,valid,observer,*,lab=True):
    """Already E,px,py,pz ordered inputs; FP64 conditioning before FP32 banks."""
    with torch.autocast(momentum.device.type,enabled=False):
        p=torch.where(valid[...,None],momentum.double(),0)
        finite(p,'valid momenta')
        count=valid.sum(-1)
        if bool((count==0).any()):raise ValueError('Empty jet')
        t=p/20.
        if lab:squares=t.square().sum(-1)
        else:
            u=observer.double();projection=t[...,0]*u[0]-t[...,1]*u[1]-t[...,2]*u[2]-t[...,3]*u[3]
            self_product=t[...,0].square()-t[...,1].square()-t[...,2].square()-t[...,3].square()
            squares=2*projection.square()-self_product
        scale=(1+squares.sum(-1)/count).sqrt()
        q=t/scale[:,None,None]
        mean=q.sum(1)/count[:,None]
        typed('input_scale',scale);typed('input_mean',mean)
        output_dtype=torch.float64 if momentum.dtype==torch.float64 else torch.float32
        return q.to(output_dtype),mean.to(output_dtype),scale.log().to(output_dtype)
