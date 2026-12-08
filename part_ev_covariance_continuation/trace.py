"""Per-instance, detached observation of existing forwards; no second forward."""
from contextlib import contextmanager
import torch
from .protocol import POLICY


def saturation(x):
    # The real health collector compares FP64 moment['x'], NOT FP32 x>.99.
    q=x.detach().cpu().double();gap=(q.abs()-POLICY['threshold']).abs()
    finite=bool(torch.isfinite(q).all())
    ulp=float(torch.nextafter(torch.tensor(.99,dtype=torch.float32),torch.tensor(float('inf')))-torch.tensor(.99,dtype=torch.float32))
    return dict(count=int((q.abs()>POLICY['threshold']).sum()),elements=q.numel(),finite=finite,
        minimum_distance=float(gap.min()) if gap.numel() and finite else None,
        fp32_ulp_at_threshold=ulp,
        within_ulp_band={str(n):int((gap<=n*ulp).sum()) for n in (1,2,4,16,64)})


def threshold_difference(actual,reference):
    a=actual['projection'];b=reference['projection'];am=actual['valid'];bm=reference['valid']
    left=saturation(a);right=saturation(b)
    row=dict(actual=left,reference=right,shapes_equal=a.shape==b.shape,
        masks_equal=torch.equal(am,bm),actual_projection_calls=actual['projection_calls'],reference_projection_calls=reference['projection_calls'])
    if a.shape!=b.shape:return dict(row,crossing_comparison_available=False)
    aa=a.double();bb=b.double();cross=(aa.abs()>.99)!=(bb.abs()>.99)
    locations=cross.nonzero();examples=[]
    for index in locations[:POLICY['max_threshold_examples']]:
        pos=tuple(index.tolist());examples.append(dict(index=list(pos),actual=float(aa[pos]),reference=float(bb[pos]),
            actual_distance=abs(abs(float(aa[pos]))-.99),reference_distance=abs(abs(float(bb[pos]))-.99)))
    error=(aa-bb).abs();selected=error[cross]
    return dict(row,crossing_comparison_available=True,crossings=len(locations),net_count_difference=left['count']-right['count'],
        maximum_crossing_value_difference=float(selected.max()) if selected.numel() and bool(torch.isfinite(selected).all()) else (0. if not selected.numel() else None),
        examples=examples,examples_bounded=len(locations)>len(examples),
        all_crossings_within_64_fp32_ulp=bool((selected<=64*left['fp32_ulp_at_threshold']).all()))


class Capture:
    def __init__(self):self.clear()
    def clear(self):self.values={};self.calls=0
    def take(self,base):
        if self.calls!=1 or 'projection' not in self.values:raise ValueError('Expected exactly one observed covariance projection per attempt')
        gradients={n:p.grad.detach().cpu().clone() if p.grad is not None else None for n,p in base.named_parameters()}
        return dict(self.values,projection_calls=self.calls,gradients=gradients)


@contextmanager
def observe(base,enabled):
    recorder=Capture();handles=[];head=base.mod.covariance
    if not enabled:yield recorder;return
    if 'project' in head.__dict__:raise ValueError('Existing per-instance projection override is not supported')
    original=head.project
    def projection(h,valid):
        x=original(h,valid);recorder.calls+=1
        if recorder.calls>1:raise ValueError('Multiple covariance projections in one traced attempt')
        recorder.values.update(projection=x.detach().cpu().clone(),valid=valid.detach().cpu().clone())
        return x
    def save(name):
        def hook(_module,_args,result):recorder.values[name]=result.detach().cpu().clone()
        return hook
    try:
        head.project=projection
        handles=[base.mod.fc.register_forward_hook(save('native_logits')),
                 head.register_forward_hook(save('correction')),base.register_forward_hook(save('logits'))]
        yield recorder
    finally:
        for handle in handles:handle.remove()
        if 'project' in head.__dict__:del head.__dict__['project']
