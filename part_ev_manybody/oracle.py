"""Tiny independent injective-tuple oracle. Never called in production tiles."""
from itertools import permutations
import torch

def enumerate_moments(a,b,c,pi,eligible):
    if a.shape[2]>6:raise ValueError('Independent explicit tuple oracle is limited to N<=6; never a production path')
    a,b,c=(torch.where(eligible[...,None],v,0) for v in (a,b,c))
    pi=torch.where(eligible[:,None],pi,0)
    result={k:[] for k in ('means','masses','rho','numerators','mu','sab','sac','sbc','tabc','b1','b2','b3')}
    for batch in range(len(a)):
        batch_rows={k:[] for k in result}
        for head in range(pi.shape[1]):
            rows={k:[] for k in result}
            for receiver in range(a.shape[1]):
                ids=eligible[batch,receiver].nonzero().flatten().tolist()
                aa,bb,cc=a[batch,receiver],b[batch,receiver],c[batch,receiver];w=pi[batch,head,receiver]
                zero=(aa.sum()+bb.sum()+cc.sum()+w.sum())*0
                vector=torch.zeros_like(aa[0])+zero
                add=lambda xs:sum(xs,zero)
                mus=[sum((w[j]*v[j] for j in ids),vector) for v in (aa,bb,cc)]
                mixed=[sum((w[j]*w[j]*v[j]*u[j] for j in ids),vector) for v,u in ((aa,bb),(aa,cc),(bb,cc))]
                tri=sum((w[j]*w[j]*w[j]*aa[j]*bb[j]*cc[j] for j in ids),vector)
                nums=[];zs=[];means=[];rhos=[]
                for order in (1,2,3):
                    tuples=list(permutations(ids,order));mass=zero
                    families=[vector for _ in range(3 if order<3 else 1)]
                    for assignment in tuples:
                        weight=w[assignment[0]]
                        for j in assignment[1:]:weight=weight*w[j]
                        mass=mass+weight
                        if order==1:values=[aa[assignment[0]],bb[assignment[0]],cc[assignment[0]]]
                        elif order==2:
                            j,k=assignment;values=[aa[j]*bb[k],aa[j]*cc[k],bb[j]*cc[k]]
                        else:
                            j,k,l=assignment;values=[(aa[j]*bb[k])*cc[l]]
                        families=[current+weight*value for current,value in zip(families,values)]
                    numerator=torch.cat(families,-1)
                    mean=numerator/mass if tuples else numerator
                    rho=mass/(mass+.001) if order>1 and tuples else mass/mass if tuples else zero
                    nums.append(numerator);zs.append(mass);means.append(mean);rhos.append(rho)
                for key,value in dict(means=means,masses=zs,rho=rhos,numerators=nums,mu=mus,
                        sab=mixed[0],sac=mixed[1],sbc=mixed[2],tabc=tri,
                        b1=add(w[j] for j in ids),b2=add(w[j]**2 for j in ids),b3=add(w[j]**3 for j in ids)).items():
                    rows[key].append(value)
            for key,values in rows.items():
                batch_rows[key].append([torch.stack([v[q] for v in values]) for q in range(len(values[0]))]
                    if isinstance(values[0],list) else torch.stack(values))
        for key,values in batch_rows.items():
            result[key].append([torch.stack([v[q] for v in values]) for q in range(len(values[0]))]
                if isinstance(values[0],list) else torch.stack(values))
    for key,values in result.items():
        result[key]=[torch.stack([v[q] for v in values]) for q in range(len(values[0]))] if isinstance(values[0],list) else torch.stack(values)
    return result

def oracle_head(self,r,eligible,*,summarize=False):
    """Independent view construction and full readout contractions."""
    clean=torch.where(eligible[...,None],r,0);dtype=torch.float64 if r.dtype==torch.float64 else torch.float32
    raw=self.factor(clean).to(dtype);scores=self.score(clean).to(dtype)
    with torch.autocast(r.device.type,enabled=False):
        roles=torch.where(eligible[...,None],raw.tanh(),0)
        a,b,c=roles.chunk(3,-1)
        weights=(1+.5*scores.tanh()).permute(0,3,1,2)
        weights=torch.where(eligible[:,None],weights,0)
        total=weights.sum(-1,keepdim=True)
        pi=weights/torch.where(eligible.any(-1)[:,None,:,None],total,torch.ones_like(total))
        fit=enumerate_moments(a,b,c,pi,eligible);output=None
        for v,rho,readout,families in zip(fit['means'],fit['rho'],(self.readout2,self.readout3,self.readout4),(3,3,1)):
            raw=rho[...,None]*v/(families**.5)
            norm=rho[...,None]*v/torch.sqrt(v.square().mean(-1,keepdim=True)+1e-4)/(families**.5)
            width=v.shape[-1]
            left=torch.einsum('hod,bhid->bhio',readout[...,:width],raw)
            right=torch.einsum('hod,bhid->bhio',readout[...,width:],norm)
            output=left if output is None else output+left
            output=output+right
    flags=torch.ones(output.shape[:-1]+(13,),device=r.device,dtype=torch.bool)
    if summarize:
        return output,flags,torch.zeros(output.shape[:-1]+(16,),device=r.device,dtype=output.dtype)
    return output,flags
