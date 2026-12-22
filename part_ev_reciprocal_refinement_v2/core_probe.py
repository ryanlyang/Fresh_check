"""User-adopted v2 core qualification; original-unit bounds remain unchanged.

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
from .policy import CORE_QUALIFICATION_POLICY as QUALIFICATION

LOSS_SCALE=QUALIFICATION['loss_scale']
POLICY=QUALIFICATION['version']
NAMES=tuple(QUALIFICATION['leaves'])


def cases():
    expected=[tuple(c) for c in QUALIFICATION['cases']]
    if expected!=FB.CASES or len(expected)!=80:raise ValueError('Exact original 80-case core inventory required')
    return expected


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


def role(case,device,*,scalar,amp):
    xs,valid=FB.operands(case,device)
    with torch.autocast(device.type,dtype=torch.float16,enabled=amp):
        f=(scalar_force if scalar else force)(*xs[:3],valid,*xs[3:])
        y=(finite_program if scalar else two_steps)(*xs[:3],valid,*xs[3:])
    # Backward is outside autocast; saved learned forward casts still govern
    # their own backwards. No learned contraction is promoted to FP32.
    gradients=torch.autograd.grad(C.weighted(y)*LOSS_SCALE,xs)
    scaled=[g.detach().cpu() for g in gradients]
    return dict(force=f.detach().cpu(),output=y.detach().cpu(),
        gradients=[g/LOSS_SCALE for g in scaled],scaled_gradients=scaled)


def run_case(case,device):
    if tuple(case) not in cases():raise ValueError('Original core case identity required')
    roles={name:role(case,device,scalar=name=='scalar_amp',amp=name!='analytic_fp32')
        for name in QUALIFICATION['roles']}
    return dict(case=list(case),policy=POLICY,loss_scale=LOSS_SCALE,roles=roles)


def comparisons(raw):
    if raw.get('policy')!=POLICY or type(raw.get('loss_scale')) is not float or raw['loss_scale']!=LOSS_SCALE:
        raise ValueError('Exact adopted v2 core scale and policy required')
    if tuple(raw.get('case',())) not in cases():raise ValueError('Original core case identity required')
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
    force_bounds=QUALIFICATION['force_amp_fp32'];scalar_bounds=QUALIFICATION['scalar_force_output_outer']
    checks['force_amp_fp32']=[compare(a,b,rtol=force_bounds['rtol'],atol=force_bounds['atol'],norm=True)
        for a,b in zip(roles['analytic_amp']['force'],roles['analytic_fp32']['force'])]
    for key in ('force','output'):
        checks[key+'_scalar']=compare(roles['analytic_amp'][key],roles['scalar_amp'][key],rtol=scalar_bounds['rtol'],atol=scalar_bounds['atol'],norm=True)
    checks['outer_gradients']={name:compare(a,b,rtol=scalar_bounds['rtol'],atol=scalar_bounds['atol'],norm=True)
        for name,a,b in zip(NAMES,roles['analytic_amp']['gradients'],roles['scalar_amp']['gradients'])}
    return checks


def require_passed(checks,context):
    def passed(row):
        if isinstance(row,dict):
            return row['passed'] is True if 'passed' in row else bool(row) and all(passed(v) for v in row.values())
        if isinstance(row,list):return bool(row) and all(passed(v) for v in row)
        return False
    if not passed(checks):raise ValueError('Adopted core qualification failed: '+context)


def reconstruct_case(raw):
    """Regenerate the scalar program, not producer flags or analytic outputs."""
    checked=comparisons(raw);require_passed(checked,str(raw['case']))
    reference=role(tuple(raw['case']),torch.device('cpu'),scalar=True,amp=True)
    bounds=QUALIFICATION['scalar_force_output_outer'];observed=raw['roles']['scalar_amp']
    replay={key:compare(observed[key],reference[key],rtol=bounds['rtol'],atol=bounds['atol'],norm=True)
        for key in ('force','output')}
    replay['outer_gradients']={name:compare(a,b,rtol=bounds['rtol'],atol=bounds['atol'],norm=True)
        for name,a,b in zip(NAMES,observed['gradients'],reference['gradients'])}
    require_passed(replay,'independent scalar reconstruction '+str(raw['case']))
    return dict(comparisons=checked,scalar_reconstruction=replay)


def reconstruct_bank(row,root,*,actual=True):
    """Full raw reconstruction for new v2 evidence consumers; CPU cannot admit CUDA."""
    from . import protocol as P
    expected=cases()
    if (row.get('policy')!=POLICY or row.get('qualification_policy')!=QUALIFICATION
        or type(row.get('loss_scale')) is not float or row['loss_scale']!=LOSS_SCALE
        or row.get('case_count')!=len(expected) or row.get('dtype')!='torch.float16'
        or row.get('device') not in ('cpu','cuda') or actual and row['device']!='cuda'
        or row.get('replaces_original_gate') is not True or row.get('authorizes_training') is not False):
        raise ValueError('Complete adopted v2 core qualification identity required')
    records=row['cases']
    if [tuple(r['case']) for r in records]!=expected:raise ValueError('Every ordered original core case required')
    checks=[]
    for record,case in zip(records,expected):
        raw=P.tensor_load(root,record['raw'])
        if tuple(raw['case'])!=case:raise ValueError('Core packet case identity changed')
        checks.append(reconstruct_case(raw))
    return dict(passed=True,case_count=len(checks),policy=POLICY,
        device=row['device'],scalar_reconstructed=True,authorizes_training=False)
