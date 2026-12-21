"""Prospective verification investigation; never replaces the original gate.

Same operands, scalar potential, analytic program, objective and error bounds.
Internal scalar differentiation runs outside autocast; the two learned forward
maps remain AMP. Outer probe loss is multiplied by a fixed power of two, then
all seven FP32 leaf gradients are exactly unscaled and compared in original
units. This is not the production GradScaler or the full-model scale256 probe.
"""
import torch
from part_ev_reciprocal_refinement import energy as E,core_checks as C,force_bank as FB
from part_ev_reciprocal_refinement.refinement import force,two_steps
from .verification import compare

LOSS_SCALE=2**-20
POLICY='prospective_core_autocast_scope_and_fixed_downscale_v1'
NAMES=('state','anchor','bias','P','T','t_raw','q_raw')


def scalar_force(x,anchor,bias,valid,P,T,t_raw,q_raw):
    with torch.enable_grad():
        energy=E.potential(x,anchor,bias,valid,P,T,t_raw,q_raw)
        with torch.autocast(x.device.type,enabled=False):
            return torch.autograd.grad(energy,x,create_graph=True)[0]


def finite_program(x,anchor,bias,valid,P,T,t_raw,q_raw):
    for _ in range(2):
        g=scalar_force(x,anchor,bias,valid,P,T,t_raw,q_raw)
        with torch.autocast(x.device.type,enabled=False):
            x=torch.where(valid[...,None],x-(.5*t_raw.sigmoid())*g,0)
    return x


def run_case(case,device):
    sources,valid=FB.operands(case,device);roles={}
    for role in ('analytic_amp','scalar_amp','analytic_fp32'):
        xs=tuple(t.detach().clone().requires_grad_() for t in sources)
        with torch.autocast(device.type,dtype=torch.float16,enabled=role!='analytic_fp32'):
            f=(scalar_force if role=='scalar_amp' else force)(*xs[:3],valid,*xs[3:])
            y=(finite_program if role=='scalar_amp' else two_steps)(*xs[:3],valid,*xs[3:])
        # Backward is outside autocast; saved learned forward casts still govern
        # their own backwards. No learned contraction is promoted to FP32.
        gradients=torch.autograd.grad(C.weighted(y)*LOSS_SCALE,xs)
        scaled=[g.detach().cpu() for g in gradients]
        roles[role]=dict(force=f.detach().cpu(),output=y.detach().cpu(),
            gradients=[g/LOSS_SCALE for g in scaled],scaled_gradients=scaled)
    return dict(case=list(case),policy=POLICY,loss_scale=LOSS_SCALE,roles=roles)


def comparisons(raw):
    if raw.get('policy')!=POLICY or type(raw.get('loss_scale')) is not float or raw['loss_scale']!=LOSS_SCALE:
        raise ValueError('Exact prospective core scale and policy required')
    if tuple(raw.get('case',())) not in FB.CASES:raise ValueError('Original core case identity required')
    n=raw['case'][0];shape=(2,n,128)
    leaf_shapes=(shape,shape,(2,8,n,n),(8,16,128),(512,128),(),())
    roles=raw['roles']
    if set(roles)!={'analytic_amp','scalar_amp','analytic_fp32'}:raise ValueError('Every core role required')
    checks={}
    for role,row in roles.items():
        if len(row['scaled_gradients'])!=7 or len(row['gradients'])!=7:raise ValueError('Every core leaf gradient required')
        if row['force'].shape!=shape or row['output'].shape!=shape:raise ValueError('Complete original core force/output shapes required')
        if any(g.shape!=s or v.shape!=s for s,g,v in zip(leaf_shapes,row['gradients'],row['scaled_gradients'])):
            raise ValueError('Complete original core leaf shapes required')
        checks[role+'_finite']=dict(passed=all(t.dtype==torch.float32 and bool(t.isfinite().all())
            for t in [row['force'],row['output'],*row['gradients'],*row['scaled_gradients']]))
        checks[role+'_unscale']={name:dict(passed=s.dtype==g.dtype==torch.float32 and bool(s.isfinite().all())
            and bool(g.isfinite().all()) and torch.equal(s/LOSS_SCALE,g)) for name,s,g in zip(NAMES,row['scaled_gradients'],row['gradients'])}
    checks['force_amp_fp32']=[compare(a,b,rtol=.002,atol=.002,norm=True)
        for a,b in zip(roles['analytic_amp']['force'],roles['analytic_fp32']['force'])]
    for key in ('force','output'):
        checks[key+'_scalar']=compare(roles['analytic_amp'][key],roles['scalar_amp'][key],rtol=.01,atol=.001,norm=True)
    checks['outer_gradients']={name:compare(a,b,rtol=.01,atol=.001,norm=True)
        for name,a,b in zip(NAMES,roles['analytic_amp']['gradients'],roles['scalar_amp']['gradients'])}
    return checks
