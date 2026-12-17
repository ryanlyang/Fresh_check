"""Prospectively fixed small-denominator AMP/second-derivative bank."""
import torch
from . import core_checks as C,energy as E,packets as Q
from .refinement import force,two_steps
from .config import AMP_GRADIENT_POLICY as POLICY

CASES=[(n,s,scale) for s in POLICY['forward_seeds'] for n in POLICY['forward_lengths'] for scale in POLICY['core_scales']]

def operands(case,device):
    n,seed,scale=case
    xs,valid=C.inputs((128,8,16,512,n,seed,True),torch.float32)
    xs=list(xs);xs[0]=(xs[0].detach()*scale).requires_grad_()
    return tuple(t.detach().to(device).requires_grad_() for t in xs),valid.to(device)

def run_case(case,device):
    sources,valid=operands(case,device);result={}
    for role in ('analytic_amp','scalar_amp','analytic_fp32'):
        xs=tuple(t.detach().clone().requires_grad_() for t in sources)
        with torch.autocast(device.type,dtype=torch.float16,enabled=role!='analytic_fp32'):
            f=(E.scalar_force if role=='scalar_amp' else force)(*xs[:3],valid,*xs[3:])
            y=(E.finite_program if role=='scalar_amp' else two_steps)(*xs[:3],valid,*xs[3:])
            gradients=torch.autograd.grad(C.weighted(y),xs)
        result[role]=dict(force=f.detach().cpu(),output=y.detach().cpu(),gradients=[g.detach().cpu() for g in gradients])
    try:check_result(result)
    except ValueError as error:
        failure=ValueError('AMP force/outer gate failed at '+str(case)+': '+str(error))
        failure.raw=dict(case=list(case),roles=result)
        raise failure from error
    return result

def check_result(r):
    for a,b in zip(r['analytic_amp']['force'],r['analytic_fp32']['force']):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
    for key in ('force','output'):
        Q.close(r['analytic_amp'][key].double(),r['scalar_amp'][key].double(),rtol=.01,atol=.001,norm=True)
    for a,b in zip(r['analytic_amp']['gradients'],r['scalar_amp']['gradients']):Q.close(a.double(),b.double(),rtol=.01,atol=.001,norm=True)

def checks(device,*,packet_root=None):
    rows=[]
    for case in CASES:
        try:rows.append(dict(case=list(case),raw=run_case(case,device)))
        except ValueError as error:
            if packet_root is not None and hasattr(error,'raw'):
                Q.save(packet_root,'probes/math/failed_amp_force.pt',dict(error=str(error),raw=error.raw,device=device.type),limit=8*2**20)
            raise
    raw=dict(cases=rows,device=device.type,dtype='torch.float16',definition='Gaussian_X_scaled_only_core_seed_order_v1')
    return dict(passed=True,case_count=len(CASES),packet=Q.save(packet_root,'probes/math/amp_forces.pt',raw,limit=120*2**20)) if packet_root is not None else raw

def reconstruct(row,root):
    raw=Q.load(root,row['packet'])
    if row['case_count']!=len(CASES) or raw['device']!='cuda' or raw['definition']!='Gaussian_X_scaled_only_core_seed_order_v1':raise ValueError('Actual CUDA force/outer bank identity')
    if [tuple(r['case']) for r in raw['cases']]!=CASES:raise ValueError('Every small-denominator/length/seed case required')
    for record in raw['cases']:
        check_result(record['raw'])
        # Recompute the independent scalar program on CPU with the same declared
        # rounded learned contractions; compare full arrays, never producer flags.
        xs,v=operands(record['case'],torch.device('cpu'))
        with torch.autocast('cpu',dtype=torch.float16):
            f=E.scalar_force(*xs[:3],v,*xs[3:]);y=E.finite_program(*xs[:3],v,*xs[3:])
            g=torch.autograd.grad(C.weighted(y),xs)
        for key,value in (('force',f),('output',y)):Q.close(record['raw']['scalar_amp'][key].double(),value.double(),rtol=.01,atol=.001,norm=True)
        for actual,expected in zip(record['raw']['scalar_amp']['gradients'],g):Q.close(actual.double(),expected.double(),rtol=.01,atol=.001,norm=True)
