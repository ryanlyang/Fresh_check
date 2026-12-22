"""Materialized equations and a scalar FP64 oracle; no candidate imports."""
import hashlib
import math
import torch
from .policy import EPS,ORIGINAL_RTOL,ORIGINAL_ATOL,WARMUP_CALLS,fixture_cases,CONTROL_NAMES


def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(cpu(v) for v in value)
    return value

def tensor_hash(t):
    t=t.detach().cpu().contiguous();h=hashlib.sha256(str((str(t.dtype),list(t.shape))).encode())
    h.update(t.numpy().tobytes());return h.hexdigest()

def bit_equal(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    return torch.equal(a.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        b.detach().cpu().contiguous().reshape(-1).view(torch.uint8))

def validate_inputs(v,mask):
    if (v.dtype!=torch.float32 or v.ndim!=3 or v.shape[1]!=4 or not 1<=v.shape[-1]<=128
        or mask.dtype!=torch.bool or mask.shape!=(len(v),1,v.shape[-1])
        or not bool(mask.any(-1).all()) or not bool(v.isfinite().all())):
        raise ValueError('Finite FP32 synthetic four-vectors, boolean nonempty mask, N<=128 required')

def cases(fixtures):
    rows={}
    for name,n,seed in fixture_cases():
        raw=fixtures.batch(2,n,seed=seed)[0]
        rows[name]=dict(vectors=raw['pf_vectors'],mask=raw['pf_mask'],kind='original_fixture',n=n,seed=seed)
    def add(name,v,mask=None):
        if v.ndim==2:v=v.T[None].expand(2,-1,-1).clone()
        v=v.float();mask=torch.ones(len(v),1,v.shape[-1],dtype=torch.bool) if mask is None else mask
        rows[name]=dict(vectors=v,mask=mask,kind='control',n=v.shape[-1],seed=None)
    add('hand_values',torch.tensor([[3.,0.,0.,5.],[0.,4.,0.,5.]],dtype=torch.float64))
    phi=torch.tensor([math.pi-2**-16,-math.pi+2**-16],dtype=torch.float64)
    add('wrap_boundary',torch.stack((3*phi.cos(),3*phi.sin(),phi*0,phi*0+5),-1))
    add('signed_pi_boundary',torch.tensor([[-3.,0.,0.,5.],[-3.,-0.,0.,5.]],dtype=torch.float64))
    dup=fixtures.batch(2,7,seed=765)[0]['pf_vectors'][:,:,:1].expand(-1,-1,7).clone();add('duplicates',dup)
    add('near_collinear',torch.tensor([[1e-6,1e-10,1e-6,1.],[1e-6,-1e-10,1e-6,1.],[1e-6,0.,1e-6,1.]],dtype=torch.float64))
    add('floor_neighborhood',torch.tensor([[0.,0.,0.,1.],[1e-4,0.,0.,1.],[1e-4,1e-8,0.,1.]],dtype=torch.float64))
    wrapped=fixtures.batch(2,17,seed=2409,counts=[3,1])[0]
    add('wrapped_padding',wrapped['pf_vectors'],wrapped['pf_mask'])
    order=torch.randperm(17,generator=torch.Generator().manual_seed(765))
    add('permuted_padding',wrapped['pf_vectors'][:,:,order],wrapped['pf_mask'][:,:,order])
    if set(rows)-{n for n,_,_ in fixture_cases()}!=set(CONTROL_NAMES):raise ValueError('Fixed controls changed')
    for row in rows.values():validate_inputs(row['vectors'],row['mask'])
    return rows

def coordinates(x):
    # Separate literal operations; this is deliberately NOT a trace claim for
    # a fused native kernel. All tensors remain in the requested execution dtype.
    pt2=x[:,0].square()+x[:,1].square();pt=pt2.sqrt()
    denominator=(x[:,3]-x[:,2]).clamp_min(1e-20)
    ratio=(2*x[:,2])/denominator;argument=1+ratio
    return dict(pt2=pt2,pt=pt,rapidity_denominator=denominator,rapidity_ratio=ratio,
        rapidity_argument=argument,rapidity=.5*argument.log(),phi=torch.atan2(x[:,1],x[:,0]))

def finish(a,b,ci,cj,*,native=None):
    drap=ci['rapidity']-cj['rapidity'];unwrapped=ci['phi']-cj['phi']
    shifted=unwrapped+math.pi;remainder=shifted%(2*math.pi);wrapped=remainder-math.pi
    explicit_r2=drap.square()+wrapped.square()
    # Native whole calls pass [B,1,pairs] split views to the scripted helper.
    # Preserve that rank/stride boundary rather than silently profiling a 2-D
    # helper variant; the stored stage arrays remain [B,pairs].
    r2=explicit_r2 if native is None else native.delta_r2(ci['rapidity'][:,None],ci['phi'][:,None],
        cj['rapidity'][:,None],cj['phi'][:,None])[:,0]
    delta=r2.sqrt();minimum=torch.minimum(ci['pt'],cj['pt']);ptsum=ci['pt']+cj['pt']
    kt=minimum*delta;z=minimum/ptsum.clamp_min(EPS);total=a+b
    explicit_m2=total[:,3].square()-total[:,:3].square().sum(1)
    m2=explicit_m2 if native is None else native.to_m2(total,eps=None)[:,0]
    clipped=dict(kt=kt.clamp_min(EPS),z=z.clamp_min(EPS),delta=delta.clamp_min(EPS),mass2=m2.clamp_min(EPS))
    features=torch.stack(tuple(clipped[k].log() for k in ('kt','z','delta','mass2')),1)
    stages=dict(delta_rapidity=drap,unwrapped_phi=unwrapped,shifted_phi=shifted,phi_remainder=remainder,
        wrapped_phi=wrapped,explicit_r2=explicit_r2,used_r2=r2,delta=delta,pt_minimum=minimum,pt_sum=ptsum,
        kt=kt,z=z,pair_total=total,explicit_mass2=explicit_m2,mass2=m2,**{'clipped_'+k:v for k,v in clipped.items()})
    return features,stages

def expanded(v,*,native=None,override=None):
    i,j=torch.tril_indices(v.shape[-1],v.shape[-1],device=v.device);a,b=v[:,:,i],v[:,:,j]
    ci,cj=coordinates(a),coordinates(b)
    if native is not None:
        # Native helpers use their original coordinate implementation and
        # scripted delta_r2. Materialization can alter fusion versus whole calls.
        for x,c in ((a,ci),(b,cj)):
            xyz=native.to_ptrapphim(x,False,eps=None)
            c.update(pt=xyz[:,0],rapidity=xyz[:,1],phi=xyz[:,2])
    if override is not None:
        for key,c in (('i',ci),('j',cj)):
            for name in ('pt','rapidity','phi'):c[name]=override[key][name].to(device=v.device,dtype=v.dtype)
    output,stages=finish(a,b,ci,cj,native=native)
    return dict(i=i,j=j,coordinates_i=ci,coordinates_j=cj,stages=stages,output=output)

def scalar_reference(v):
    """Independent Python-math equations from exact serialized FP32 inputs.

    hypot/log1p/fsum intentionally provide a stable real-equation FP64 witness,
    not bit emulation of either native FP32 or native FP64 programs.
    """
    data=v.detach().cpu().double().transpose(1,2).tolist();n=v.shape[-1]
    i,j=torch.tril_indices(n,n);rows=[];coords=[]
    for jet in data:
        c=[(math.hypot(x,y),.5*math.log1p(2*z/max(e-z,1e-20)),math.atan2(y,x)) for x,y,z,e in jet]
        coords.append(c);features=[]
        for ii,jj in zip(i.tolist(),j.tolist()):
            a,b=jet[ii],jet[jj];pi,yi,fi=c[ii];pj,yj,fj=c[jj]
            wrapped=(fi-fj+math.pi)%(2*math.pi)-math.pi;delta=math.hypot(yi-yj,wrapped)
            total=[x+y for x,y in zip(a,b)]
            mass=math.fsum([total[3]**2,*[-x*x for x in total[:3]]])
            features.append([math.log(max(min(pi,pj)*delta,EPS)),math.log(max(min(pi,pj)/max(pi+pj,EPS),EPS)),
                math.log(max(delta,EPS)),math.log(max(mass,EPS))])
        rows.append(features)
    return dict(features=torch.tensor(rows,dtype=torch.float64).transpose(1,2),
        coordinates=torch.tensor(coords,dtype=torch.float64).transpose(1,2),i=i,j=j)

def compare(a,b):
    a,b=a.detach().cpu(),b.detach().cpu()
    if a.shape!=b.shape or not a.numel():raise ValueError('Complete same-shaped comparison arrays required')
    if not bool(a.isfinite().all()&b.isfinite().all()):
        return dict(finite=False,within_original_componentwise_bound=False)
    x,y=a.double(),b.double();delta=(x-y).abs();ratio=delta/(ORIGINAL_ATOL+ORIGINAL_RTOL*y.abs())
    flat=int(ratio.argmax());index=[];remaining=flat
    for size in reversed(ratio.shape):index.append(remaining%size);remaining//=size
    row=dict(finite=True,within_original_componentwise_bound=bool((ratio<=1).all()),
        maximum_tolerance_ratio=float(ratio.max()),max_abs_error=float(delta.max()),l2_error=float((x-y).norm()),
        worst_index=list(reversed(index)),actual=float(x.flatten()[flat]),reference=float(y.flatten()[flat]),
        rtol=ORIGINAL_RTOL,atol=ORIGINAL_ATOL,elements=a.numel())
    if a.dtype==b.dtype==torch.float32:
        def ordered(t):
            bits=t.contiguous().view(torch.int32).long()
            return torch.where(bits<0,-2147483648-bits,bits)
        row['maximum_fp32_ulp_distance']=int((ordered(a)-ordered(b)).abs().max())
    return row

def original_features(a,b,mask):
    result={name:compare(a[:,k],b[:,k]) for k,name in enumerate(('log_kt','log_z','log_delta'))}
    i,j=torch.tril_indices(mask.shape[-1],mask.shape[-1]);valid=mask[:,0,i]&mask[:,0,j]
    for name,pairs in (('valid_pairs',valid),('wrapped_pairs',~valid),('diagonal',(i==j)[None].expand(len(mask),-1))):
        if bool(pairs.any()):result[name]=compare(a[:,:3].masked_select(pairs[:,None]),b[:,:3].masked_select(pairs[:,None]))
    return result

def stage_differences(a,b):
    out=[]
    for group in ('coordinates_i','coordinates_j','stages'):
        if a[group].keys()!=b[group].keys():raise ValueError('Complete intermediate inventory required')
        for name in a[group]:
            x,y=a[group][name],b[group][name]
            out.append(dict(name=group+'.'+name,bitwise_equal=bit_equal(x,y),comparison=compare(x,y)))
    return dict(first_materialized_difference=next((r['name'] for r in out if not r['bitwise_equal']),None),stages=out,
        interpretation='Ordering describes separately materialized equations, not a unique causal attribution to native fused instructions.')

def original_gate(v,raw):
    """Reconstruct the existing gate, not a proposed replacement/envelope."""
    expected=expanded(v.float())['output'];features=original_features(raw,expected,torch.ones(len(v),1,v.shape[-1],dtype=torch.bool))
    i,j=torch.tril_indices(v.shape[-1],v.shape[-1]);total=v.double()[:,:,i]+v.double()[:,:,j]
    exact=total[:,3].square()-total[:,:3].square().sum(1)
    bound=8*torch.finfo(torch.float32).eps*total.square().sum(1)
    low=(exact-bound).clamp_min(EPS).log();high=(exact+bound).clamp_min(EPS).log()
    mass=bool(((raw[:,3].double()>=low-2e-6)&(raw[:,3].double()<=high+2e-6)).all())
    passed=mass and all(features[k]['within_original_componentwise_bound'] for k in ('log_kt','log_z','log_delta'))
    return dict(passed=passed,features=features,existing_mass_envelope_passed=mass,authorizes_training=False)

def validate_packet(raw,name,expected,*,roles):
    if raw['name']!=name or not bit_equal(raw['vectors'],expected['vectors']) or not bit_equal(raw['mask'],expected['mask']):
        raise ValueError('Synthetic input/case identity changed')
    if any(raw[k]!=expected[k] for k in ('kind','n','seed')):raise ValueError('Synthetic case metadata changed')
    validate_inputs(raw['vectors'],raw['mask']);i,j=torch.tril_indices(raw['vectors'].shape[-1],raw['vectors'].shape[-1])
    if not torch.equal(raw['scalar']['i'],i) or not torch.equal(raw['scalar']['j'],j):raise ValueError('Pair ordering changed')
    independent=scalar_reference(raw['vectors'])
    if raw['scalar'].keys()!=independent.keys() or any(not bit_equal(raw['scalar'][k],v) for k,v in independent.items()):raise ValueError('Scalar reference changed')
    if set(raw['roles'])!=set(roles):raise ValueError('Complete requested CPU/CUDA role inventory required')
    shape=(len(raw['vectors']),4,len(i))
    for value in raw['original_geometry'].values():
        if value.shape!=shape or value.dtype!=torch.float32 or not bool(value.isfinite().all()):raise ValueError('Original geometry shape/dtype changed')
    if any(role.startswith('cuda') for role in roles):
        changes=raw.get('coordinate_substitutions',{})
        if set(changes)!={'cuda_with_cpu_coordinates','cpu_with_cuda_coordinates','note'}:raise ValueError('Complete coordinate-substitution investigation required')
        for k in ('cuda_with_cpu_coordinates','cpu_with_cuda_coordinates'):
            if changes[k].shape!=shape or changes[k].dtype!=torch.float32 or not bool(changes[k].isfinite().all()):raise ValueError('Complete finite substitution arrays required')
    elif 'coordinate_substitutions' in raw:raise ValueError('CPU mode cannot claim CUDA substitutions')
    for role,row in raw['roles'].items():
        dtype=torch.float64 if role.endswith('fp64') else torch.float32
        shape=(len(raw['vectors']),4,len(i))
        if len(row['native_calls'])!=WARMUP_CALLS or any(x.shape!=shape or x.dtype!=dtype or not bool(x.isfinite().all()) for x in row['native_calls']):
            raise ValueError('Complete finite native call history required')
        if row['native_after_trace'].shape!=shape or row['native_after_trace'].dtype!=dtype or not bool(row['native_after_trace'].isfinite().all()):
            raise ValueError('Complete post-instrumentation native witness required')
        for key in ('expanded','native_helpers'):
            trace=row[key]
            if not torch.equal(trace['i'],i) or not torch.equal(trace['j'],j):raise ValueError('Trace pair ordering changed')
            rebuilt=expanded(raw['vectors'].to(dtype),native=None)
            if trace.keys()!=rebuilt.keys() or trace['stages'].keys()!=rebuilt['stages'].keys():raise ValueError('Complete trace inventory required')
            if trace['coordinates_i'].keys()!=rebuilt['coordinates_i'].keys() or trace['coordinates_j'].keys()!=rebuilt['coordinates_j'].keys():raise ValueError('Complete coordinate inventory required')
            if trace['output'].shape!=shape:raise ValueError('Complete trace output shape required')
            for group in ('coordinates_i','coordinates_j','stages'):
                for field,value in trace[group].items():
                    if value.shape!=rebuilt[group][field].shape:raise ValueError('Trace stage shape changed')
                    if role.startswith('cpu') and key=='expanded' and not bit_equal(value,rebuilt[group][field]):raise ValueError('CPU literal stage replay changed')
            for tensor in [trace['output'],*trace['stages'].values(),*trace['coordinates_i'].values(),*trace['coordinates_j'].values()]:
                if tensor.dtype!=dtype or not bool(tensor.isfinite().all()):raise ValueError('Finite trace dtype/inventory required')
            if role.startswith('cpu') and key=='expanded' and not bit_equal(trace['output'],rebuilt['output']):raise ValueError('CPU literal output replay changed')
