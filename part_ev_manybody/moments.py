"""Linear-in-senders injective product statistics; no tuple tensors."""
import torch
from .config import POLICY
from .observations import typed

HEALTH_NAMES=('inputs_finite','roles_bounded','probability_support','probability_sum',
    'probability_bounds','masses_finite','masses_bounded','mass_lower_bounds',
    'conditional_finite','conditional_bounded','reliability_finite')

def sensitive_dtype(tensor):return torch.float64 if tensor.dtype==torch.float64 else torch.float32

def normalize_positive(raw,eligible):
    """raw [B,H,C,N], mask [B,C,N]; guarded zeros before any division."""
    clean=torch.where(eligible[:,None],raw,0)
    total=clean.sum(-1,keepdim=True)
    support=eligible.any(-1)[:,None,:,None]
    return clean/torch.where(support,total,torch.ones_like(total))

def distinct_moments(a,b,c,pi,eligible,*,block='fixture'):
    if (a.ndim!=4 or b.shape!=a.shape or c.shape!=a.shape or eligible.shape!=a.shape[:-1]
            or eligible.dtype!=torch.bool or pi.ndim!=4
            or (pi.shape[0],pi.shape[2],pi.shape[3])!=eligible.shape):
        raise ValueError('Expected roles [B,C,N,R], pi [B,H,C,N], bool eligibility [B,C,N]')
    with torch.autocast(a.device.type,enabled=False):
        dtype=sensitive_dtype(a);mask=eligible[:,None];slack=POLICY['bound_slack']
        a,b,c=(torch.where(eligible[...,None],x.to(dtype),0) for x in (a,b,c))
        pi=typed('weights',torch.where(mask,pi.to(dtype),0),block)
        count=eligible.sum(-1)[:,None].expand(pi.shape[:-1]);safe_count=count.clamp_min(1).to(dtype)
        available=[count>=q for q in (1,2,3)]
        reduce=lambda w,v:torch.einsum('bhij,bijr->bhir',w,v)
        with torch.profiler.record_function('manybody.moments'):
            pi2=typed('powers',pi*pi,block);pi3=pi2*pi
            mu=[reduce(pi,v) for v in (a,b,c)]
            ab=a*b;sab=reduce(pi2,ab);tabc=reduce(pi3,ab*c)
            sac=reduce(pi2,a*c);sbc=reduce(pi2,b*c)
            b1=pi.sum(-1);b2=pi2.sum(-1);b3=pi3.sum(-1)
            typed('moments',mu[0],block)
        with torch.profiler.record_function('manybody.distinct_correction'):
            nums=[torch.cat(mu,-1),torch.cat((mu[0]*mu[1]-sab,mu[0]*mu[2]-sac,mu[1]*mu[2]-sbc),-1)]
            triple=(mu[0]*mu[1])*mu[2]-sab*mu[2]
            triple=triple-sac*mu[1];triple=triple-sbc*mu[0];triple=triple+2*tabc
            nums.append(triple)
            masses=[b1,b1*b1-b2,((b1*b1)*b1-(3*b1)*b2)+2*b3]
            nums=[torch.where(s[...,None],v,0) for s,v in zip(available,nums)]
            masses=[torch.where(s,z,0) for s,z in zip(available,masses)]
            typed('masses',masses[2],block)
            means=[torch.where(s[...,None],v/torch.where(s,z,torch.ones_like(z))[...,None],0)
                   for s,v,z in zip(available,nums,masses)]
            rho=[available[0].to(dtype)]
            for s,z in zip(available[1:],masses[1:]):
                rho.append(torch.where(s,z/torch.where(s,z+.001,torch.ones_like(z)),0))
            typed('means',means[2],block);typed('reliability',rho[2],block)
        finite_rows=lambda x:torch.isfinite(x).all(-1)
        role_finite=(finite_rows(a)&finite_rows(b)&finite_rows(c)).all(-1)[:,None].expand_as(count)
        role_bound=((a.abs()<=1+slack)&(b.abs()<=1+slack)&(c.abs()<=1+slack)).all((-1,-2))[:,None].expand_as(count)
        active=available[0];lower=1/(3*safe_count);upper=torch.minimum(torch.ones_like(lower),3/safe_count)
        probability_bound=(((pi>=lower[...,None]-slack)&(pi<=upper[...,None]+slack))|~mask).all(-1)
        prob_finite=torch.isfinite(pi).all(-1)&(pi>=-slack).all(-1)
        sum_ok=torch.where(active,(b1-1).abs()<=POLICY['sum_slack'],b1==0)
        mass_finite=torch.stack([torch.isfinite(z) for z in masses]).all(0)
        mass_bounded=torch.stack([(z>=-slack)&(z<=1+slack) for z in masses]).all(0)
        low2=(safe_count-1)/(9*safe_count);low3=(safe_count-1)*(safe_count-2)/(27*safe_count.square())
        lower_ok=((~available[1])|(masses[1]>=low2-slack))&((~available[2])|(masses[2]>=low3-slack))
        conditional_finite=torch.stack([finite_rows(v) for v in means]).all(0)
        conditional_bound=torch.stack([(v.abs()<=1+slack).all(-1) for v in means]).all(0)
        flags=torch.stack((role_finite,role_bound,prob_finite,sum_ok,probability_bound,mass_finite,
            mass_bounded,lower_ok,conditional_finite,conditional_bound,
            torch.stack([torch.isfinite(v)&(v>=0)&(v<=1) for v in rho]).all(0)),-1)
        return dict(means=means,masses=masses,rho=rho,available=available,count=count,pi=pi,
            numerators=nums,mu=mu,sab=sab,sac=sac,sbc=sbc,tabc=tabc,b1=b1,b2=b2,b3=b3,flags=flags)

def order_views(value,rho,*,family_count,block):
    with torch.autocast(value.device.type,enabled=False),torch.profiler.record_function('manybody.order_normalization'):
        energy=value.square().mean(-1,keepdim=True)
        raw=value/(family_count**.5)
        normalized=typed('rms',value*torch.rsqrt(energy+1e-4)/(family_count**.5),block)
        return rho[...,None]*raw,rho[...,None]*normalized
