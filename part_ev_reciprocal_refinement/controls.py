"""Disposable mechanism controls. No control is a production task."""
from copy import deepcopy
import torch
from torch import nn
from .model import build_model
from .refinement import force

class UnsharedMacro(nn.Module):
    def __init__(self,source):
        super().__init__();self.copies=nn.ModuleList([deepcopy(source),deepcopy(source)])
        for item in self.copies:item.steps=1
    def forward(self,x,a,b,v):
        for item in self.copies:x=item.pure(x,a,b,v,False)
        return x

def model(kind,*,calibration=None,**kwargs):
    if kind not in ('one_sided','one_sided_unscaled','unanchored','unshared','one_step'):raise ValueError('Declared disposable control only')
    m=build_model('one_sided' if kind.startswith('one_sided') else 'unanchored' if kind=='unanchored' else 'candidate',**kwargs)
    if kind=='one_sided':
        if calibration is None:raise ValueError('Frozen synthetic norm calibration required')
        for macro,row in zip(m.mod.macros,calibration['macros']):macro.scale=row['c']
    if kind=='unshared':m.mod.macros=nn.ModuleList([UnsharedMacro(macro) for macro in m.mod.macros])
    if kind=='one_step':
        for macro in m.mod.macros:macro.steps=1
    return m

def calibrate():
    from .fixtures import learning_batch
    from .verification import values,fixed_geometry,geometry
    from .observations import collect
    m=build_model(trim=False,checkpointed=False).double().eval();v=values(learning_batch(),torch.device('cpu'),torch.float64)
    rows=[]
    # collect() intentionally retains only two jets for bounded routine health;
    # calibration instead hooks full macro inputs and evaluates both primary steps.
    handles=[];snapshots={}
    for k,macro in enumerate(m.mod.macros):
        handles.append(macro.register_forward_pre_hook(lambda module,args,k=k:snapshots.__setitem__(k,tuple(t.detach().clone() for t in args))))
    try:
        with torch.no_grad(),fixed_geometry(m,geometry(v[2])):m(*v)
    finally:
        for handle in handles:handle.remove()
    for k,macro in enumerate(m.mod.macros):
        x,a,b,valid=snapshots[k];rec=[];one=[];sender=[];receiver=[];states=[]
        for _ in range(2):
            with torch.no_grad():
                g,d=force(x,a,b,valid,macro.P,macro.T,macro.t_raw,macro.q_raw,details=True)
                _,o=force(x,a,b,valid,macro.P,macro.T,macro.t_raw,macro.q_raw,mode='one_sided',details=True)
                rec.append(d['separating']);one.append(o['separating']);receiver.append(d['receiver']);sender.append(d['sender']);states.append(x.clone())
                x=torch.where(valid[...,None],x-.5*macro.t_raw.sigmoid()*g,0)
        r=torch.cat([t.flatten() for t in rec]);o=torch.cat([t.flatten() for t in one]);nr=float(r.square().sum());no=float(o.square().sum())
        if min(nr,no)<=1e-8:raise ValueError('Degenerate fixed norm calibration')
        c=(nr/no)**.5
        rows.append(dict(c=c,reciprocal_squared_norm=nr,one_sided_squared_norm=no,matched_squared_norm=c*c*no,
                         cosine=float(torch.nn.functional.cosine_similarity(r[None],o[None])),
                         receiver_norms=[float(t.norm()) for t in receiver],sender_norms=[float(t.norm()) for t in sender],
                         snapshots=states,anchor=a,bias=b,valid=valid,parameters={n:p.detach().clone() for n,p in macro.named_parameters()}))
    return dict(definition='B20_N9_S719101_frozen_native_BN_dropout_off_FP64_before_ROOT',macros=rows)

def reconstruct(raw):
    from .restart import compare
    compare(raw,calibrate(),exact=True)

def jacobian_spectra():
    """Small disposable force-map Jacobians; no classification-success criterion."""
    from .core_checks import inputs
    xs,v=inputs((4,1,2,5,3,1770,False));x,a,b,P,T,t,q=xs
    out={}
    for mode in ('reciprocal','one_sided'):
        matrix=torch.autograd.functional.jacobian(lambda xx:force(xx,a,b,v,P,T,t,q,mode=mode),x).reshape(x.numel(),x.numel())
        out[mode]=torch.linalg.svdvals(matrix).detach()
    return out
