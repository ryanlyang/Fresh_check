"""Typed sampled coding witnesses; only bounded sign crossings may change counts."""
import math
import hashlib
import torch

def identity(value):
    h=hashlib.sha256()
    def add(x):
        h.update(type(x).__name__.encode())
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy();h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x):add(k);add(x[k])
        elif isinstance(x,(tuple,list)):
            for v in x:add(v)
        else:h.update(repr(x).encode())
    add(value);return h.hexdigest()

def sampled(raw,valid,module):
    selected=valid[:2]&(valid[:2].cumsum(-1)<=8)
    positions=selected.nonzero();b,n=positions.unbind(-1)
    take=lambda x:None if x is None else x[n,b]
    return dict(positions=positions,valid=valid[:2],raw_dictionary=module.raw_dictionary,threshold_raw=module.threshold_raw,
      step_raw=module.step_raw,**{k:take(raw[k]) for k in ('x','a','t1','c1','reconstruction','feedback','t2','c2','returned')},
      descriptive=dict(tokens=valid.sum(),singletons=(valid.sum(-1)==1).sum(),c1_used=(raw['c1']>0).masked_fill(~valid.T[...,None],False).sum((0,1)),
        c2_used=(raw['c2']>0).sum((0,1)),returned_used=(raw['returned']>0).sum((0,1))))

def detach_sample(row):
    if isinstance(row,torch.Tensor):return row.detach().cpu().clone()
    if isinstance(row,dict):return {k:detach_sample(v) for k,v in row.items()}
    return row

def validate_sample(row):
    from .packets import close
    required={'positions','valid','raw_dictionary','threshold_raw','step_raw','x','a','t1','c1','reconstruction','feedback','t2','c2','returned'}
    if set(row)!=required:raise ValueError('Complete coding-health raw witness required')
    pos=row['positions'];count=len(pos)
    if pos.ndim!=2 or pos.shape[1]!=2 or count<1 or count>16 or pos.dtype!=torch.int64:raise ValueError('Sample identity coverage')
    if (pos[:,0]<0).any() or (pos[:,0]>1).any() or (pos[:,1]<0).any():raise ValueError('Sample identities')
    valid=row['valid']
    if valid.dtype!=torch.bool or valid.ndim!=2 or valid.shape[0]>2 or not 1<=valid.shape[1]<=128:raise ValueError('Actual post-trim sample mask')
    if not torch.equal(pos,(valid&(valid.cumsum(-1)<=8)).nonzero()):raise ValueError('Sample is not the first8 valid constituents')
    for key,value in row.items():
        if not isinstance(value,torch.Tensor) or not bool(value.isfinite().all()):raise ValueError('Nonfinite/missing coding witness: '+key)
    w=row['raw_dictionary'].double();d=w/(w.square().sum(-1,keepdim=True)+1e-6).sqrt()
    lam=1e-4+torch.logaddexp(row['threshold_raw'].double(),torch.zeros(512,dtype=torch.float64))
    eta=.2*row['step_raw'].double().sigmoid()
    if w.shape!=(512,128) or eta.shape!=(2,) or row['x'].shape!=(count,128):raise ValueError('Coding witness topology')
    for key in ('a','t1','c1','feedback','t2','c2','returned'):
        if row[key].shape!=(count,512):raise ValueError('Coding witness dimensions')
    amp=row['returned'].dtype==torch.float16
    for key,reference in [('a',row['x'].double()@d.T),('reconstruction',row['c1'].double()@d),
                          ('feedback',(row['x'].double()-row['reconstruction'].double())@d.T)]:
        close(row[key].double(),reference,rtol=.01 if amp else 2e-4,atol=.001 if amp else 2e-5,norm=amp)
    close(row['t1'].double(),eta[0]*(row['a'].double()-lam),rtol=2e-4,atol=2e-5)
    close(row['t2'].double(),row['c1'].double()+eta[1]*(row['feedback'].double()-lam),rtol=2e-4,atol=2e-5)
    # Reconstruct rounded operations exactly. The FP64 oracle separately
    # checks the expanded polynomial and its derivatives.
    def expected_code(t):
        q=t.clamp(0.,.01);u=100.*q
        return torch.where(t<.01,(q*u)*(2.-u),t)
    if any(not torch.equal(row[c],expected_code(row[t])) for c,t in [('c1','t1'),('c2','t2')]):
        raise ValueError('Forged coding activity/preactivation')
    if not torch.equal(row['returned'],row['c2'].to(row['returned'].dtype)):raise ValueError('Forged code boundary activity')
    diag=expected_code(row['c1'].double()+eta[1]*(row['a'].double()-d.square().sum(-1)*row['c1'].double()-lam))
    return dict(c1_active=int((row['t1']>0).sum()),c2_active=int((row['t2']>0).sum()),
      cast_active=int((row['returned']>0).sum()),feedback_norm=float((row['feedback']-row['a']).double().norm()),
      second_revision_norm=float((row['c2']-row['c1']).double().norm()),
      offdiagonal_code_difference_norm=float((row['c2'].double()-diag).norm()))

def validate(row):
    if not isinstance(row,dict) or row.get('schema')!='sparse_code_health_v2':raise ValueError('Sparse health schema')
    if row['events']<1 or row['valid_particles']<row['events']:raise ValueError('Health population')
    if set(row['blocks'])!={str(i) for i in range(8)}:raise ValueError('All eight coding-health blocks')
    for sample in row['blocks'].values():validate_sample(sample)
    for name,value in row['gradients'].items():
        if value['elements']<1 or type(value['finite']) is not bool:raise ValueError('Gradient witness: '+name)
        if value['finite'] and (not math.isfinite(value['norm']) or value['norm']<0):raise ValueError('Gradient norm witness')
        if not value['finite'] and not row['skipped']:raise ValueError('Unrecovered overflow')
    if (len(row['gradients'])!=293 or len(row['bn_counters'])!=13 or type(row['attempt']) is not int or row['attempt']<1
            or any(type(v) is not int or v!=row['attempt'] for v in row['bn_counters'].values())):raise ValueError('Native gradient/BN health coverage/attempt')

def compare_observations(a,b):
    validate(a);validate(b)
    if a.keys()!=b.keys() or a['gradients'].keys()!=b['gradients'].keys():raise ValueError('Health coverage changed')
    from .restart import compare
    differences=[]
    for key in a:
        if key not in ('gradients','blocks') and a[key]!=b[key]:raise ValueError('Discrete health changed: '+key)
    for block,reference in b['blocks'].items():
        actual=a['blocks'][block]
        compare(actual['positions'],reference['positions'],exact=True)
        compare(actual['valid'],reference['valid'],exact=True)
        for key in ('raw_dictionary','threshold_raw','step_raw','t1','t2'):
            compare(actual[key],reference[key],path='sample.'+key)
        # Every remaining tensor was independently reconstructed above from its
        # own raw operands, including the exact cubic and boundary-cast laws.
        # A half-precision GEMM/cast ulp is not a new preactivation tolerance.
        for key in ('t1','t2'):
            crossing=(actual[key]>0)!=(reference[key]>0)
            if crossing.any():differences.append(dict(block=block,preactivation=key,sign_crossings=int(crossing.sum())))
    for name,ref in b['gradients'].items():
        row=a['gradients'][name]
        if row.keys()!=ref.keys() or row['elements']!=ref['elements'] or row['finite']!=ref['finite']:raise ValueError('Gradient health identity')
        if row['finite']:
            if abs(row['norm']-ref['norm'])>min(1e-4,1e-5+1e-4*abs(ref['norm'])):raise ValueError('Gradient health trajectory bound')
        elif row['norm'] is not None or ref['norm'] is not None:raise ValueError('Nonfinite norm witness')
    return differences

def summary(row,occupancy=None):
    """Bounded descriptive diagnostics; no density target or corrective training."""
    result={}
    for k,sample in row['blocks'].items():
        value=validate_sample(sample);w=sample['raw_dictionary'].double()
        d=w/(w.square().sum(-1,keepdim=True)+1e-6).sqrt();singular=torch.linalg.svdvals(d)
        norms=d.norm(dim=-1);cos=d/d.norm(dim=-1,keepdim=True).clamp_min(1e-30)
        coherence=cos@cos.T;coherence.fill_diagonal_(0)
        value.update(raw_atom_norm_min=float(w.norm(dim=-1).min()),effective_norm_min=float(norms.min()),
          effective_norm_max=float(norms.max()),spectral_norm_squared=float(singular[0].square()),
          max_absolute_coherence=float(coherence.abs().max()),
          lambda_min=float((1e-4+torch.logaddexp(sample['threshold_raw'],torch.zeros_like(sample['threshold_raw']))).min()),
          lambda_max=float((1e-4+torch.logaddexp(sample['threshold_raw'],torch.zeros_like(sample['threshold_raw']))).max()),
          steps=(.2*sample['step_raw'].sigmoid()).tolist())
        if occupancy is not None:
            o=occupancy[k];tokens=int(o['tokens']);value['valid_tokens']=tokens
            for name in ('c1_used','c2_used','returned_used'):
                counts=o[name];value[name]=counts.tolist();value[name+'_unused']=int((counts==0).sum())
                value[name+'_density']=float(counts.sum())/(tokens*512)
        result[k]=value
    return result
