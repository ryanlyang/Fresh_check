"""Substantive independent mathematical gates executed during prepare and benchmark."""
import math
import numpy as np
import torch
from part_ev_fullscale.checkpoint import seed_everything
from .head import features,CovarianceHead
from . import matrix_root as NS,oracle as O
from .fixtures import KINDS,view_fixture,isotropic_fixture

def collision(device):
    packets=[];diagonal=[];logits=[];diagonal_logits=[]
    head=CovarianceHead(checkpointed=False).to(device)
    with torch.no_grad():
        for p in head.parameters():p.zero_()
        head.geometry_hidden.weight[0,1]=1;head.geometry_out.weight[0,0]=1
        head.fusion_hidden.weight[0,128]=1;head.output.weight[0,0]=1
    for view in O.collision_views():
        x=torch.tensor(view,device=device,dtype=torch.float64)[None]
        s=x.new_zeros(1,4);mask=torch.ones(1,4,device=device,dtype=torch.bool);context=x.new_zeros(1,128).float()
        with torch.no_grad():
            out,data=head.from_projected(x,s,context,mask)
            dout,dd=head.from_projected(x,s,context,mask,diagonal=True)
        packets.append(data);diagonal.append(dd);logits.append(float(out[0,0]));diagonal_logits.append(float(dout[0,0]))
    stat_error=max(float((p['statistics']-packets[0]['statistics']).abs().max()) for p in packets[1:])
    diag_error=max(float((p['svec']-diagonal[0]['svec']).abs().max()) for p in diagonal[1:])
    sign_difference=float((packets[0]['svec']-packets[1]['svec']).abs().max())
    magnitude_difference=float((packets[0]['svec']-packets[2]['svec']).abs().max())
    root_diagonal_leak=float((packets[0]['root'].diagonal(dim1=-2,dim2=-1)-
                             packets[2]['root'].diagonal(dim1=-2,dim2=-1)).abs().max())
    if (stat_error>1e-10 or diag_error>1e-10 or min(sign_difference,magnitude_difference)<1e-3
            or max(diagonal_logits)-min(diagonal_logits)>1e-10 or abs(logits[0]-logits[1])<1e-6
            or root_diagonal_leak<1e-4):raise ValueError('Covariance sign/magnitude collision failed')
    return dict(passed=True,identical_statistics_error=stat_error,diagonal_packet_error=diag_error,
        sign_difference=sign_difference,magnitude_difference=magnitude_difference,
        full_logits=logits,diagonal_logits=diagonal_logits,root_diagonal_leak=root_diagonal_leak,
        native_context_fixed=True,control_diagonalizes_before_shrinkage=True)

def math_checks(device,*,small=False):
    seed_everything(771);cases=[];value_error=0.;value_ratio=0.;value_path='exact';root_error=0.;spectrum_min=1.;spectrum_max=0.
    for n in ((1,3) if small else (1,2,3,32,128)):
        for kind in KINDS:
            x,s,valid=view_fixture(n,kind,device);x.requires_grad_();s.requires_grad_()
            data=features(x,s,valid,checkpointed=True)
            indices=torch.triu_indices(32,32,device=device);sv=data['root'][:,indices[0],indices[1]]
            probe=torch.sin(torch.arange(528,device=device,dtype=torch.float64)+.3)[None]
            gradients=torch.autograd.grad((sv*probe).sum()+data['statistics'].sum()+data['gate'].sum(),(x,s))
            if not all(bool(g.isfinite().all()) for g in gradients):raise ValueError('Nonfinite covariance boundary gradient')
            if kind=='constant' or n==1:
                if bool(data['gate'].any()) or bool(data['moment']['covariance'].any()):raise ValueError('Constant/singleton path not exact zero')
            ref=O.numpy_program(x[0].detach().cpu().numpy(),s[0].detach().cpu().numpy(),valid[0].cpu().numpy())
            for key,left in (('covariance',data['moment']['covariance']),('mu',data['moment']['mu']),
                             ('pi',data['moment']['pi']),('root',data['root']),('statistics',data['statistics'])):
                expected=torch.as_tensor(ref[key],device=device)[None]
                torch.testing.assert_close(left,expected,atol=1e-10,rtol=1e-9)
                error=float((left-expected).detach().abs().max())
                if error>value_error:value_error=error;value_path=f'n={n}/{kind}/{key}'
                value_ratio=max(value_ratio,float(((left-expected).detach().abs()/(1e-10+1e-9*expected.abs())).max()))
            accurate=O.converged(ref['regularized']);relative=np.linalg.norm(ref['root']-accurate)/np.linalg.norm(accurate)
            root_error=max(root_error,float(relative))
            spectrum=np.linalg.eigvalsh(ref['normalized']);spectrum_min=min(spectrum_min,float(spectrum.min()));spectrum_max=max(spectrum_max,float(spectrum.max()))
            if relative>1e-9 or spectrum.min()<(.05+.45*32/159)/32-1e-10:
                raise ValueError('Converged root/spectral regime failed')
            if n==3 and kind=='ordinary':
                traced=NS.root(data['regularized'],checkpointed=False,history=True)
                for actual,expected in zip(traced['stages'],ref['stages']):
                    for stage_name,a,b in zip(('Y','Z'),actual,expected):
                        target=torch.as_tensor(b,device=device)
                        torch.testing.assert_close(a[0],target,atol=1e-10,rtol=1e-9)
                        error=float((a[0]-target).detach().abs().max())
                        if error>value_error:value_error=error;value_path=f'n=3/ordinary/iterate_{stage_name}'
                        value_ratio=max(value_ratio,float(((a[0]-target).detach().abs()/(1e-10+1e-9*target.abs())).max()))
            cases.append(dict(n=n,kind=kind,finite_gradient=True,root_residual=float(data['root_residual'].max()),
                              coupled_residual=float(data['coupled_residual'].max())))
    x,s,mask=view_fixture(5,'ordinary',device);x.requires_grad_();s.requires_grad_()
    data=features(x,s,mask);ix=torch.triu_indices(32,32,device=device)
    scales=torch.where(ix[0]==ix[1],x.new_tensor(1.),x.new_tensor(math.sqrt(2)))
    a=torch.sin(torch.arange(528,device=device,dtype=torch.float64)+.1)
    b=torch.cos(torch.arange(70,device=device,dtype=torch.float64)+.2)
    objective=(data['root'][0,ix[0],ix[1]]*scales*a).sum()+(data['statistics'][0]*b).sum()+data['gate'][0]
    gx,gs=torch.autograd.grad(objective,(x,s))
    dx=torch.cos(torch.arange(x.numel(),device=device,dtype=torch.float64)).reshape_as(x)*.1
    ds=torch.sin(torch.arange(s.numel(),device=device,dtype=torch.float64)).reshape_as(s)*.1
    actual=float((gx*dx).sum()+(gs*ds).sum());references=[];converged_directions=[];composed_error=0.
    for step in (1e-20,1e-24):
        ref=O.numpy_program(x[0].detach().cpu().numpy()+1j*step*dx[0].cpu().numpy(),
                            s[0].detach().cpu().numpy()+1j*step*ds[0].cpu().numpy(),mask[0].cpu().numpy())
        scalar=np.dot(ref['svec'],a.cpu().numpy())+np.dot(ref['statistics'],b.cpu().numpy())+ref['gate']
        references.append(float(scalar.imag/step))
        real=O.numpy_program(x[0].detach().cpu().numpy(),s[0].detach().cpu().numpy(),mask[0].cpu().numpy())
        derivative=O.frechet(real['regularized'],ref['regularized'].imag/step)
        full_derivative=np.asarray([derivative[i,j]*(1 if i==j else math.sqrt(2)) for i in range(32) for j in range(i,32)])
        converged_direction=np.dot(full_derivative,a.cpu().numpy())+np.dot(ref['statistics'].imag/step,b.cpu().numpy())+ref['gate'].imag/step
        converged_directions.append(float(converged_direction))
        composed_error=max(composed_error,float(abs(converged_direction-actual)))
    gradient_error=max(abs(actual-r) for r in references);gradient_ratio=gradient_error/(1e-8+1e-6*abs(references[0]))
    if gradient_ratio>1 or composed_error>1e-8+1e-6*abs(actual):raise ValueError('Finite-program/composed Frechet direction failed')
    frechet_error=0.
    for xx,ss,mm in ((x.detach(),s.detach(),mask),isotropic_fixture(device),view_fixture(3,'constant',device)):
        base=features(xx,ss,mm,checkpointed=False)['regularized'].detach().requires_grad_()
        z=torch.sin(torch.arange(1024,device=device,dtype=torch.float64)).reshape(1,32,32);direction=(z+z.transpose(-1,-2))*.05
        _,actual_direction=torch.autograd.functional.jvp(lambda q:NS.root(q,checkpointed=False)['root'],
                                                        base,direction)
        exact=O.frechet(base[0].detach().cpu().numpy(),direction[0].cpu().numpy())
        error=float(np.linalg.norm(actual_direction[0].cpu().numpy()-exact));limit=1e-8+1e-6*float(np.linalg.norm(exact))
        frechet_error=max(frechet_error,error/limit)
        if error>limit:raise ValueError('Repeated-eigenvalue/noncommuting Frechet direction failed')
    def grad_program(xx,rr):
        d=features(xx,rr,mask,checkpointed=False)
        return torch.cat((d['root'].flatten(1),d['statistics'],d['gate'][:,None]),-1)
    if not torch.autograd.gradcheck(grad_program,(x,s),fast_mode=True,eps=1e-6,atol=1e-8,rtol=1e-6):
        raise ValueError('Covariance finite-program gradcheck failed')
    return dict(passed=True,cases=cases,scalar_covariance_reference=True,finite_program_reference=True,
        every_iteration_reference=True,complex_step=True,complex_steps=[1e-20,1e-24],gradcheck=True,
        repeated_eigenvalue_frechet=True,composed_frechet=True,maximum_value_error=value_error,
        worst_value_path=value_path,gradient_probe='full_svec+mean_marginal_scale_support_gate/projected_view_and_score',
        maximum_value_tolerance_ratio=value_ratio,
        maximum_gradient_error=gradient_error,maximum_gradient_tolerance_ratio=gradient_ratio,
        actual_directional_gradient=actual,complex_step_references=references,
        converged_directional_references=converged_directions,
        complex_step_stability=abs(references[0]-references[1]),converged_relative_error=root_error,
        frechet_tolerance_ratio=frechet_error,composed_frechet_error=composed_error,
        normalized_eigenvalue_min=spectrum_min,normalized_eigenvalue_max=spectrum_max,collision=collision(device))
