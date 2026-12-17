"""Bounded raw operator witnesses, independent reconstruction and sensitivity policy."""
from copy import deepcopy
import hashlib
import torch
from .observations import ACTIVE

def observe(index,raw):
    row=ACTIVE.get()
    if row is None:return
    key=str(index)
    if key in row.setdefault('blocks',{}):raise ValueError('Duplicate Cayley health publication')
    with torch.no_grad():
        m,r,z=raw['M'],raw['R'],raw['Z'];sv=torch.linalg.svdvals(m)
        residual=(m@z-r).norm(dim=(-1,-2))/(sv[...,0]*z.norm(dim=(-1,-2))+r.norm(dim=(-1,-2))+1e-30)
        condition=sv[...,0]/sv[...,-1]
        finite=all(bool(v.isfinite().all()) for v in raw.values() if isinstance(v,torch.Tensor) and v.is_floating_point())
        checks=dict(finite=finite,maximum_residual=float(residual.max()),maximum_condition=float(condition.max()),
            events=raw['valid'].shape[0],valid_particles=int(raw['valid'].sum()),singletons=int((raw['valid'].sum(-1)==1).sum()))
        sample={k:v.detach().cpu().clone() if k=='theta' else v[:2].detach().cpu().clone()
                for k,v in raw.items()}
        # alpha is broadcast across jets; expand its single batch axis for an
        # unambiguous independently reconstructable sampled witness.
        sample['alpha']=raw['alpha'].expand(raw['q'].shape[0],-1,-1,-1)[:2].detach().cpu().clone()
        sample['all_jet']=checks;sample['sample_jets']=list(range(min(2,raw['q'].shape[0])))
        row['blocks'][key]=sample

def validate_sample(sample):
    from . import oracle as O,packets as Q
    required={'q','k','v','valid','theta','F','b','U','alpha','G','M','R','Z','Y','returned','all_jet','sample_jets'}
    if set(sample)!=required or sample['valid'].dtype!=torch.bool:raise ValueError('Complete typed transport sample required')
    q,k,v=sample['q'],sample['k'],sample['v'];valid=sample['valid'];theta=sample['theta']
    if q.shape!=k.shape or q.shape[1:]!=(2,valid.shape[1],8) or v.shape!=(*q.shape[:3],16) or theta.shape!=(2,):raise ValueError('Sample transport shape')
    if sample['sample_jets']!=list(range(len(valid))) or not 1<=len(valid)<=2:raise ValueError('First-two-jet sample identity')
    expected,ref=O.transport(q.double(),k.double(),v.double(),valid,theta.double())
    double=q.dtype==torch.float64;rtol,atol=(1e-8,1e-10) if double else (2e-5,2e-6)
    for key in ('F','b','U','alpha','G','M','R','Z','Y'):
        Q.close(sample[key].double(),ref[key],rtol=rtol,atol=atol)
    if not torch.equal(sample['returned'],sample['Y'].to(v.dtype)):raise ValueError('Exact native transport cast')
    sv=torch.linalg.svdvals(sample['M'].double());rr=sample['R'].double();zz=sample['Z'].double()
    residual=float(((sample['M'].double()@zz-rr).norm(dim=(-1,-2))/(sv[...,0]*zz.norm(dim=(-1,-2))+rr.norm(dim=(-1,-2))+1e-30)).max())
    condition=float((sv[...,0]/sv[...,-1]).max())
    if residual>(1e-12 if double else 2e-6) or condition>7.001:raise ValueError('Actual small solve residual/condition')
    flags=sample['all_jet']
    if (flags.keys()!={'finite','maximum_residual','maximum_condition','events','valid_particles','singletons'} or flags['finite'] is not True
            or not 0<=flags['maximum_residual']<=(1e-12 if double else 2e-6) or not 1<=flags['maximum_condition']<=7.001
            or type(flags['events']) is not int or flags['events']<len(valid) or type(flags['valid_particles']) is not int
            or not flags['events']<=flags['valid_particles']<=flags['events']*128 or not 0<=flags['singletons']<=flags['events']):raise ValueError('All-jet numerical-health coverage')
    norm_errors=[];mean_errors=[];gram_errors=[];center_errors=[];cast_errors=[];motion=[]
    for bi in range(len(valid)):
        for hi in range(2):
            indices=torch.where(valid[bi])[0];u=sample['U'][bi,hi,indices].double();a=sample['alpha'][bi,hi,0,0].double();r=u.shape[-1]//2
            j=torch.zeros(2*r,2*r,dtype=torch.float64);j[:r,r:]=torch.eye(r);j[r:,:r]=-torch.eye(r)
            s=a*(u@j@u.T);eye=torch.eye(len(indices),dtype=torch.float64);c=torch.linalg.solve(eye-s/2,eye+s/2)
            orth=float((c.T@c-eye).norm()/len(indices)**.5);constant=float((c.sum(-1)-1).abs().max())
            if orth>(1e-10 if double else 5e-5) or constant>(1e-10 if double else 5e-5):raise ValueError('Orthogonality/constant mode')
            x=v[bi,hi,indices].double();y=sample['Y'][bi,hi,indices].double();xc=x-x.mean(0);yc=y-y.mean(0)
            gram=float((y.T@y-x.T@x).norm()/max(float((x.T@x).norm()),1e-30))
            center=float((yc.T@yc-xc.T@xc).norm()/max(float((xc.T@xc).norm()),1e-30))
            if gram>(1e-10 if double else 1e-4) or center>(1e-10 if double else 1e-4):raise ValueError('Full/centered channel-Gram preservation')
            cast=float(abs(sample['returned'][bi,hi,indices].double().norm()-y.norm())/max(float(y.norm()),1e-30))
            if cast>2e-3:raise ValueError('Boundary cast norm error')
            norm_errors.append(orth);mean_errors.append(constant);gram_errors.append(gram);center_errors.append(center);cast_errors.append(cast);motion.append(float((y-x).norm()))
    return dict(maximum_residual=residual,maximum_condition=condition,orthogonality=max(norm_errors),constant=max(mean_errors),
        full_gram_error=max(gram_errors),centered_gram_error=max(center_errors),cast_norm_error=max(cast_errors),motion_norm=max(motion))

def identity(row):
    from .restart_probe import state_hash
    return state_hash(row)

def validate(row):
    if row.get('schema')!='mixed_cayley_health_v1' or set(row.get('blocks',{}))!={'4','5','6','7'}:raise ValueError('Four modified block health inventory')
    for sample in row['blocks'].values():validate_sample(sample)
    gradients=row['gradients']
    if len(gradients)!=293 or len(row['bn_counters'])!=13 or any(v!=row['attempt'] for v in row['bn_counters'].values()):raise ValueError('Complete gradient/BN/attempt health')
    for g in gradients.values():
        if set(g)!={'norm','elements','finite'} or type(g['elements']) is not int or g['elements']<1:raise ValueError('Typed gradient witness')
        if g['finite']:
            if g['norm'] is None or not torch.isfinite(torch.tensor(g['norm'])) or g['norm']<0:raise ValueError('Gradient norm')
        elif g['norm'] is not None or not row['skipped']:raise ValueError('Unrecovered overflow witness')

def compare_observations(a,b):
    from .restart import compare
    from . import oracle as O,packets as Q
    validate(a);validate(b)
    for key in a:
        if key not in ('blocks','gradients') and a[key]!=b[key]:raise ValueError('Discrete health state changed')
    for block,ref in b['blocks'].items():
        actual=a['blocks'][block];compare(actual['valid'],ref['valid'],exact=True)
        compare(actual['theta'],ref['theta']);compare(actual['sample_jets'],ref['sample_jets'],exact=True)
        for key in ('q','k','v'):Q.close(actual[key].double(),ref[key].double(),rtol=.002,atol=.002,norm=True)
        # Dense sensitivity is checked per jet/head, before the native output cast.
        _,ar=O.transport(actual['q'].double(),actual['k'].double(),actual['v'].double(),actual['valid'],actual['theta'].double())
        _,br=O.transport(ref['q'].double(),ref['k'].double(),ref['v'].double(),ref['valid'],ref['theta'].double())
        for bi in range(len(ref['valid'])):
            for hi in range(2):
                va=actual['v'][bi,hi].double();vb=ref['v'][bi,hi].double();mask=ref['valid'][bi]
                va=va[mask];vb=vb[mask];ya=actual['Y'][bi,hi,mask].double();yb=ref['Y'][bi,hi,mask].double()
                bound=(va-vb).norm()+torch.linalg.matrix_norm(ar['dense'][bi][hi]['S']-br['dense'][bi][hi]['S'],ord=2)*vb.norm()+1e-4*(1+va.norm()+vb.norm())
                if (ya-yb).norm()>bound:raise ValueError('Cayley trajectory sensitivity bound')
    if a['gradients'].keys()!=b['gradients'].keys():raise ValueError('Gradient health coverage changed')
    for name,ref in b['gradients'].items():
        value=a['gradients'][name]
        if value['elements']!=ref['elements'] or value['finite']!=ref['finite']:raise ValueError('Gradient discrete health')
        if value['finite'] and abs(value['norm']-ref['norm'])>min(1e-4,1e-5+1e-4*abs(ref['norm'])):raise ValueError('Gradient norm trajectory bound')
    return []

def summary(row,unused=None):return {block:validate_sample(sample) for block,sample in row['blocks'].items()}
