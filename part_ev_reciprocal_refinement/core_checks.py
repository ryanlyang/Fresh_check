"""Independent scalar-autodiff, tiny-loop and outer-derivative admission proofs."""
import math
import torch
from . import energy as E,packets as Q
from .refinement import force,two_steps

CASES=[(d,h,p,m,n,seed,symmetric) for d,h,p,m,ns in [(4,1,2,5,[1,2,3,7]),(128,8,16,512,[1,3,7])]
       for n in ns for seed in (101,1770,4291) for symmetric in (False,True)]

def inputs(case,dtype=torch.float64):
    d,h,p,m,n,seed,symmetric=case;g=torch.Generator().manual_seed(seed)
    x=torch.randn(2,n,d,generator=g,dtype=torch.float64);a=torch.randn(2,n,d,generator=g,dtype=torch.float64)
    P=torch.randn(h,p,d,generator=g,dtype=torch.float64);T=torch.randn(m,d,generator=g,dtype=torch.float64)
    b=torch.randn(2,h,n,n,generator=g,dtype=torch.float64)
    if symmetric:b=(b+b.transpose(-1,-2))/2
    valid=torch.ones(2,n,dtype=torch.bool)
    if n>1:valid[1,1::3]=False
    return tuple(v.to(dtype).requires_grad_() for v in (x,a,b,P,T,torch.tensor(0.,dtype=torch.float64),torch.tensor(math.log(4/15),dtype=torch.float64))),valid

def weighted(x):return (x*torch.linspace(.1,1.1,x.numel(),dtype=x.dtype,device=x.device).reshape_as(x)).sum()

def loop_energy(x,a,b,valid,P,T,t,q):
    """Tiny explicit scalar sums; no production RMS/softmax/force helper."""
    d=x.shape[-1];p=P.shape[1];beta=p**-.5;beta_d=d**-.5
    dictionary=[]
    for row in T:dictionary.append(row/torch.sqrt(sum(v*v for v in row)/d+1e-5))
    dictionary=torch.stack(dictionary);total=x.sum()*0
    for bi in range(len(valid)):
        indices=torch.where(valid[bi])[0].tolist()
        for hi in range(len(P)):
            u=[]
            for i in indices:
                z=torch.stack([sum(P[hi,c,k]*x[bi,i,k] for k in range(d)) for c in range(p)])
                u.append(z/torch.sqrt(sum(v*v for v in z)/p+1e-5))
            for ii,i in enumerate(indices):
                terms=[x.new_zeros(())]+[beta*sum(u[ii][c]*u[jj][c] for c in range(p))+b[bi,hi,i,j] for jj,j in enumerate(indices) if j!=i]
                total=total+torch.logsumexp(torch.stack(terms),0)/(2*beta)
        for i in indices:
            y=x[bi,i]/torch.sqrt(sum(v*v for v in x[bi,i])/d+1e-5)
            logits=torch.stack([beta_d*sum(row[c]*y[c] for c in range(d)) for row in dictionary])
            total=total-(torch.logsumexp(logits,0)-math.log(len(T))-sum(logits)/len(T))/beta_d
            total=total+.5*(.05+.95*q.sigmoid())*sum((x[bi,i,k]-a[bi,i,k])**2 for k in range(d))
    return total

def sender_test():
    u=torch.tensor([[1.,0.],[.7,.2],[-.3,.8]],dtype=torch.float64);r=u.clone().requires_grad_();s=u.clone().requires_grad_()
    scores=(r@s.T)/math.sqrt(2);scores=scores.masked_fill(torch.eye(3,dtype=torch.bool),-torch.inf)
    logits=torch.cat((scores,torch.zeros(3,1,dtype=u.dtype)),1);a=logits.softmax(-1)[:,:3]
    energy=torch.logsumexp(logits,-1).sum()*math.sqrt(2)/2
    gr,gs=torch.autograd.grad(energy,(r,s));er=.5*a@u;es=.5*a.T@u
    Q.close(gr,er,rtol=1e-7,atol=1e-9);Q.close(gs,es,rtol=1e-7,atol=1e-9)
    if float((gr+gs-a@u).norm())<=1e-4:raise ValueError('Sender isolation must detect one-sided substitution')
    return dict(receiver=gr,sender=gs,row_mass=a.sum(-1),one_sided_mismatch=float((gr+gs-a@u).norm()))

def finite_differences():
    case=(4,1,2,5,3,1770,False);xs,valid=inputs(case)
    scalar=loop_energy(*xs[:3],valid,*xs[3:]);literal=E.potential(*xs[:3],valid,*xs[3:])
    Q.close(scalar,literal,rtol=1e-8,atol=1e-10)
    gradients=torch.autograd.grad(scalar,(xs[0],))[0];analytic=force(*xs[:3],valid,*xs[3:])
    Q.close(analytic,gradients,rtol=1e-7,atol=1e-9)
    actual=two_steps(*xs[:3],valid,*xs[3:]);gs=torch.autograd.grad(weighted(actual),xs)
    g=torch.Generator().manual_seed(991);directions=tuple(torch.randn(v.shape,generator=g,dtype=v.dtype) for v in xs)
    size=sum(float(v.square().sum()) for v in directions)**.5;directions=tuple(v/size for v in directions)
    derivative=sum(float((v*d).sum()) for v,d in zip(gs,directions));records=[]
    for h in (1e-4,1e-5,1e-6):
        plus=tuple((v.detach()+h*d).requires_grad_() for v,d in zip(xs,directions));minus=tuple((v.detach()-h*d).requires_grad_() for v,d in zip(xs,directions))
        yp=E.finite_program(*plus[:3],valid,*plus[3:]);ym=E.finite_program(*minus[:3],valid,*minus[3:])
        central=float((weighted(yp)-weighted(ym))/(2*h))
        if abs(central-derivative)>1e-9+1e-7*abs(derivative):raise ValueError('Complete finite-program central difference')
        records.append(dict(h=h,actual=derivative,reference=central))
    errors=[abs(r['reference']-derivative) for r in records]
    if min(errors[1:])>=errors[0]:raise ValueError('Directional differences did not converge before roundoff')
    passed=torch.autograd.gradcheck(lambda *z:two_steps(*z[:3],valid,*z[3:]),xs,eps=1e-6,rtol=1e-3,atol=1e-5)
    return dict(gradcheck=bool(passed),directional=records,directions=directions,sender=sender_test())

def checks(*,packet_root=None):
    records=[]
    for case in CASES:
        raw,valid=inputs(case);actual=force(*raw[:3],valid,*raw[3:]);expected=E.scalar_force(*raw[:3],valid,*raw[3:])
        Q.close(actual,expected,rtol=1e-7,atol=1e-9)
        y=two_steps(*raw[:3],valid,*raw[3:]);ref=E.finite_program(*raw[:3],valid,*raw[3:])
        Q.close(y,ref,rtol=1e-8,atol=1e-10)
        ga=torch.autograd.grad(weighted(y),raw,retain_graph=True);gr=torch.autograd.grad(weighted(ref),raw)
        for a,b in zip(ga,gr):Q.close(a,b,rtol=1e-7,atol=1e-9)
        # Independent FP32 force/outer-gradient comparisons on the same cases.
        single=tuple(v.detach().float().requires_grad_() for v in raw)
        fs=force(*single[:3],valid,*single[3:]);fe=E.scalar_force(*single[:3],valid,*single[3:]);Q.close(fs,fe,rtol=2e-4,atol=2e-5)
        ys=two_steps(*single[:3],valid,*single[3:]);ye=E.finite_program(*single[:3],valid,*single[3:]);Q.close(ys,ye,rtol=2e-5,atol=2e-6)
        gas=torch.autograd.grad(weighted(ys),single,retain_graph=True);ges=torch.autograd.grad(weighted(ye),single)
        for a,b in zip(gas,ges):Q.close(a,b,rtol=2e-4,atol=2e-5)
        records.append(dict(case=case,inputs=tuple(v.detach() for v in raw),valid=valid,actual_force=actual.detach(),reference_force=expected.detach(),
          actual=y.detach(),reference=ref.detach(),actual_gradients=ga,reference_gradients=gr,
          fp32_force=fs.detach(),fp32_reference_force=fe.detach(),fp32_actual=ys.detach(),fp32_reference=ye.detach(),fp32_gradients=gas,fp32_reference_gradients=ges))
    from .property_checks import checks as property_checks
    properties=property_checks()
    fd=finite_differences();result=dict(passed=True,cases=len(CASES),gradcheck=fd['gradcheck'],directional=fd['directional'])
    if packet_root is not None:result['packet']=Q.save(packet_root,'probes/math/core_scalar.pt',dict(records=records,finite_differences=fd,properties=properties),limit=96*2**20)
    return result

def reconstruct(row,root):
    from .restart import compare
    raw=Q.load(root,row['packet'])
    from .property_checks import reconstruct as reconstruct_properties
    reconstruct_properties(raw['properties'])
    if row['cases']!=len(CASES) or len(raw['records'])!=len(CASES) or row['gradcheck'] is not True:raise ValueError('Complete scalar-force case population')
    for record,case in zip(raw['records'],CASES):
        xs,valid=inputs(case);compare(record['inputs'],tuple(v.detach() for v in xs),exact=True);compare(record['valid'],valid,exact=True)
        if tuple(record['case'])!=case:raise ValueError('Scalar fixture identity')
        f=E.scalar_force(*xs[:3],valid,*xs[3:]);y=E.finite_program(*xs[:3],valid,*xs[3:]);gs=torch.autograd.grad(weighted(y),xs)
        for key in ('actual_force','reference_force'):Q.close(record[key],f,rtol=1e-7,atol=1e-9)
        for key in ('actual','reference'):Q.close(record[key],y,rtol=1e-8,atol=1e-10)
        for key in ('actual_gradients','reference_gradients'):
            for a,b in zip(record[key],gs):Q.close(a,b,rtol=1e-7,atol=1e-9)
        single=tuple(v.detach().float().requires_grad_() for v in xs)
        f=E.scalar_force(*single[:3],valid,*single[3:]);y=E.finite_program(*single[:3],valid,*single[3:]);gs=torch.autograd.grad(weighted(y),single)
        for key in ('fp32_force','fp32_reference_force'):Q.close(record[key],f,rtol=2e-4,atol=2e-5)
        for key in ('fp32_actual','fp32_reference'):Q.close(record[key],y,rtol=2e-5,atol=2e-6)
        for key in ('fp32_gradients','fp32_reference_gradients'):
            for a,b in zip(record[key],gs):Q.close(a,b,rtol=2e-4,atol=2e-5)
    expected=finite_differences();compare(raw['finite_differences'],expected,exact=True)
    if row['directional']!=expected['directional']:raise ValueError('Reconstructed finite-difference claim')
