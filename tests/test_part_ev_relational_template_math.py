from copy import deepcopy
import math
import pytest
import torch
from part_ev_relational_template import math_verification as M,oracle,evidence as E
from part_ev_relational_template.head import RelationalTemplateHead
from part_ev_relational_template.fixtures import core
from part_ev_relational_template.matching import direction
from part_ev_relational_template.relations import make_relation_operators,template_moments
from part_ev_relational_template.objective import relation_terms

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def mathematical():return M.math_checks()

def test_independent_math_and_evidence_reconstruction(mathematical):E.validate_math(mathematical)

@pytest.mark.parametrize('fault',['algebra','finite','background','gradient','surrogate','global','mechanism','derivatives','row','target','cancellation_operand','cancellation_scale'])
def test_resealed_semantic_forgery_is_rejected(mathematical,fault):
    row=deepcopy(mathematical)
    if fault=='algebra':row['algebra'].pop()
    if fault=='finite':row['finite'].pop()
    if fault=='background':row['algebra'][0]['all_background_pairs']=False
    if fault=='gradient':row['finite'][0]['witnesses'].pop('gradient_4')
    if fault=='surrogate':row['surrogate']['finite_l1']=.01
    if fault=='global':row['global_2x2'][0]['certified']=False
    if fault=='mechanism':row['mechanism']['path_star_plan_contrast']=0
    if fault=='derivatives':row['derivatives']['directional'][0]['estimate']+=1
    if fault=='row':row['finite'][0]['outer_rows'][0]=.01
    if fault=='target':row['finite'][0]['outer_columns'][0]=.01
    if fault=='cancellation_operand':row['cancellation'][0]['p'][0][0]+=.01
    if fault=='cancellation_scale':row['cancellation'][0]['absolute_summand_scale']*=2
    with pytest.raises((ValueError,KeyError)):E.validate_math(row)

@pytest.mark.parametrize('n',[1,2,7,8,17,65,97,128])
def test_head_real_dimensions_edge_multiplicity_and_masked_gradients(n):
    torch.manual_seed(71);head=RelationalTemplateHead(checkpointed=True).double()
    with torch.no_grad():head.output.weight.normal_(std=.02)
    h,z,f,v=core(1,n);h.requires_grad_();f.requires_grad_()
    out,ok,d=head.forward_details(h,z,f,v)
    assert ok.all() and d['features'].shape==(1,10,8,42)
    (out.square().sum()).backward()
    assert not h.grad[~v].count_nonzero() and not f.grad[~v].count_nonzero()
    if n==1:
        assert not out.count_nonzero() and not d['scalars'][...,1].count_nonzero()
        assert not d['features'][...,36:41].count_nonzero()

@pytest.mark.parametrize('kind',['zeros','identical','duplicates','coincident_atoms','extreme_budgets','seam','soft_support','padding_poison'])
def test_degenerate_and_boundary_views_keep_solver_information(kind):
    torch.manual_seed(73);head=RelationalTemplateHead(checkpointed=False).double();h,z,f,v=core(2,7)
    with torch.no_grad():
        head.output.weight.normal_(std=.03)
        if kind=='zeros':head.particle_out.weight.zero_();head.particle_out.bias.zero_()
        if kind=='identical':h[:]=h[:,:1];f[:]=f[:,:1]
        if kind=='duplicates':f[...,15:17]=0;f[0,:,11]=torch.linspace(-1,1,7)
        if kind=='coincident_atoms':head.atoms[:]=head.atoms[:,:1]+1e-8*torch.randn_like(head.atoms)
        if kind=='extreme_budgets':head.target_logits.normal_(std=100);head.source_score.weight.fill_(100);head.delta_score.bias.fill_(100)
        if kind=='seam':f[...,16]=math.pi+torch.linspace(-1e-5,1e-5,7)
        if kind=='soft_support':head.target_logits[:,0]=100;head.target_logits[:,1:]=-100;head.background_score.weight.fill_(100)
        if kind=='padding_poison':h[~v]=float('nan');f[~v]=float('nan')
    out,health,d=head.forward_details(h,z,f,v)
    assert health.all() and out.isfinite().all()
    assert torch.all(d['source'][v]>=.5/v.sum(-1,keepdim=True).expand_as(v)[v]-2e-5)

def test_head_particle_atom_class_permutations_padding_and_batch_isolation():
    torch.manual_seed(79);head=RelationalTemplateHead(checkpointed=False).double()
    with torch.no_grad():head.output.weight.normal_(std=.02);head.target_logits.normal_(std=.2)
    h,z,f,v=core(2,7);expected=head(h,z,f,v)[0];order=torch.tensor([4,2,0,6,3,5,1])
    torch.testing.assert_close(head(h[:,order],z,f[:,order],v[:,order])[0],expected,rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(head(h[:1],z[:1],f[:1],v[:1])[0],expected[:1],rtol=1e-8,atol=1e-10)
    padded=[torch.cat((t,t[:,:2]),1) for t in (h,f)]
    torch.testing.assert_close(head(padded[0],z,padded[1],torch.cat((v,torch.zeros(2,2,dtype=torch.bool)),1))[0],expected,rtol=1e-8,atol=1e-10)
    # Repack both foreground edge axes under a common atom correspondence.
    alternate=deepcopy(head);perm=torch.tensor([6,1,3,0,7,5,2,4]);idx=torch.triu_indices(8,8)
    be,_=oracle.moments(head.edge_logits)
    with torch.no_grad():
        alternate.atoms.copy_(head.atoms[:,perm]);alternate.target_logits.copy_(head.target_logits[:,perm])
        alternate.edge_logits.copy_(torch.logit(be[:,:,1:,1:][:,:,perm][:,:,:,perm][:,:,idx[0],idx[1]].permute(0,2,1)))
    torch.testing.assert_close(alternate(h,z,f,v)[0],expected,rtol=1e-8,atol=1e-10)
    classes=torch.tensor([2,0,9,1,7,6,5,8,3,4]);other=deepcopy(head)
    with torch.no_grad():
        other.atoms.copy_(head.atoms[classes]);other.target_logits.copy_(head.target_logits[classes]);other.edge_logits.copy_(head.edge_logits[classes])
    torch.testing.assert_close(other(h,z,f,v)[0],expected[:,classes],rtol=1e-8,atol=1e-10)

def test_complete_background_moments_and_within_atom_dispersion():
    raw=torch.zeros(1,36,4,dtype=torch.float64,requires_grad=True);be,nu=template_moments(raw)
    rb,rn=oracle.moments(raw)
    torch.testing.assert_close(be,rb);torch.testing.assert_close(nu,rn)
    assert (be[:,:,0]==.5).all() and (nu[:,:,:,0]==1/3).all()
    assert (be[:,:,1:,1:].diagonal(dim1=-2,dim2=-1)==.5).all()

def test_direction_zero_overflow_safe_and_attached_rescaling():
    value=torch.tensor([[0.,0.],[3.,4.],[1e150,-1e150]],dtype=torch.float64,requires_grad=True)
    actual=direction(value);expected=value/(value.square().sum(-1,keepdim=True)+1e-8).sqrt()
    torch.testing.assert_close(actual,expected,rtol=1e-8,atol=1e-10)
    ga=torch.autograd.grad(actual.sum(),value,retain_graph=True)[0];gb=torch.autograd.grad(expected.sum(),value)[0]
    torch.testing.assert_close(ga,gb,rtol=1e-7,atol=1e-9)

def test_self_exclusion_is_sensitive_to_source_cloning():
    def energy(n):
        p=torch.full((1,1,n,2),1/(2*n),dtype=torch.float64);a=torch.full((1,n),1/n,dtype=torch.float64)
        v=torch.ones(1,n,dtype=torch.bool);x=torch.zeros(1,n,32,dtype=torch.float64);f=torch.zeros(1,n,17,dtype=torch.float64)
        be=torch.full((1,4,2,2),.5,dtype=torch.float64);nu=torch.full_like(be,1/3)
        return relation_terms(p,make_relation_operators(x,f,v),be,nu,a,v).energy
    assert not torch.equal(energy(1),energy(2))

@pytest.mark.parametrize('n',[1,2,7,128])
def test_fp32_symmetric_and_singleton_actual_plan_kl_is_not_false_negative(n):
    torch.manual_seed(73);head=RelationalTemplateHead(checkpointed=False)
    with torch.no_grad():
        out,health,d=head.forward_details(torch.ones(1,n,128),torch.zeros(1,128),torch.zeros(1,n,17),torch.ones(1,n,dtype=torch.bool))
    assert health.all() and d['scalars'][...,4].min()>=-1e-10

def test_correspondence_control_retains_posthoc_relational_capacity():
    from unittest.mock import patch
    from part_ev_relational_template import matching
    torch.manual_seed(32);head=RelationalTemplateHead(checkpointed=False).double()
    h,z,f,v=core(1,7);h[:]=h[:,:1]
    with torch.no_grad():head.output.weight.normal_(std=.04);joint=head.forward_details(h,z,f,v)
    original=matching.relation_terms
    def unary_allocation(*args):
        terms=original(*args);terms.gradient=torch.zeros_like(terms.gradient);return terms
    with torch.no_grad(),patch.object(matching,'relation_terms',unary_allocation):unary=head.forward_details(h,z,f,v)
    assert (joint[2]['plan'].plan-unary[2]['plan'].plan).abs().max()>1e-6
    assert (joint[0]-unary[0]).abs().max()>1e-8
    assert joint[2]['features'].shape==unary[2]['features'].shape==(1,10,8,42)

def test_tiny_foreground_pair_support_retains_background_relations_and_finite_gradients():
    from part_ev_relational_template.summaries import assemble_features
    torch.manual_seed(87);head=RelationalTemplateHead(checkpointed=False).double();h,z,f,v=core(1,2)
    x,t,_,_,proportions,_,cost,_,_=head.make_views_masses(h,z,v)
    a=torch.tensor([[.6,.4]],dtype=torch.float64);delta=torch.tensor([.4],dtype=torch.float64)
    b=torch.cat((delta[:,None,None].expand(-1,10,1),.6*proportions[None]),-1)
    tiny=1e-12
    first=torch.cat((torch.full((1,10,1),tiny,dtype=torch.float64),(.6-tiny)*proportions[None]),-1)
    second=torch.cat((torch.full((1,10,1),.4-tiny,dtype=torch.float64),tiny*proportions[None]),-1)
    p=torch.stack((first,second),2).detach().requires_grad_()
    relation=make_relation_operators(x,f,v);be,nu=template_moments(head.edge_logits)
    features,scalars,healthy=assemble_features(x,t,a,b,proportions,delta,v,cost,p,p.log(),relation,be,nu)
    rf,rs=oracle.summaries(x,t,a,b,proportions,delta,v,cost,p,p.log(),oracle.dense_relations(x,f,v),be,nu)
    torch.testing.assert_close(features,rf,rtol=1e-8,atol=1e-10);torch.testing.assert_close(scalars,rs,rtol=1e-8,atol=1e-10)
    assert healthy.all() and 0<=scalars[...,11].min()<1e-9 and scalars[...,1].min()>0
    gradient=torch.autograd.grad(features.square().sum()+scalars.square().sum(),p)[0]
    assert gradient.isfinite().all()
