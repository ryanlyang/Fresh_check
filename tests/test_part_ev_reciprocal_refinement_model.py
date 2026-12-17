from copy import deepcopy
import math
import pytest
import torch
from part_ev_reciprocal_refinement import refinement as F,energy as E,core_checks as C,verification as V,health
from part_ev_reciprocal_refinement.model import build_model,nonzero_clone
from part_ev_reciprocal_refinement.observations import collect

torch.set_num_threads(2)

def test_native_bytes_inventory_private_initialization_and_separate_anchor():
    torch.manual_seed(291);before=torch.get_rng_state().clone();m=build_model(trim=False).eval()
    assert torch.equal(before,torch.get_rng_state())
    native=build_model('control',trim=False).eval();state=native.state_dict()
    for n,p in m.state_dict().items():
        if not n.startswith('mod.macros.'):
            torch.testing.assert_close(p,state[n],rtol=0,atol=0)
    assert sum(p.numel() for p in m.parameters())==1238324 and len(list(m.parameters()))==147
    assert sum(isinstance(v,torch.nn.BatchNorm1d) for v in m.modules())==10
    assert len(m.mod.blocks)==2 and len(m.mod.cls_blocks)==2
    for k,macro in enumerate(m.mod.macros):
        w=macro.P.detach().reshape(128,128);torch.testing.assert_close(w@w.T,torch.eye(128),rtol=2e-5,atol=2e-6)
        assert macro.steps==2 and macro.checkpointed and float(macro.t_raw)==0
        assert float(.05+.95*macro.q_raw.sigmoid())==pytest.approx(.25)
    embedded={};anchor_seen={}
    h=m.mod.embed.register_forward_hook(lambda module,args,out:embedded.update(value=out.detach().transpose(0,1).clone(),pointer=out.data_ptr()))
    def inspect(module,args):
        x,a,b,v=args;anchor_seen.update(pointer=a.data_ptr(),value=a.detach().clone(),connected=a.requires_grad)
        assert x.data_ptr()!=a.data_ptr()
    hook=m.mod.macros[0].register_forward_pre_hook(inspect)
    try:m(*V.values(V.fixtures.batch(2,7,counts=[7,7]),torch.device('cpu'))).square().sum().backward()
    finally:h.remove();hook.remove()
    torch.testing.assert_close(anchor_seen['value'],embedded['value'],rtol=0,atol=0)
    assert anchor_seen['pointer']!=embedded['pointer'] and anchor_seen['connected']
    assert m.mod.pair_embed.macro_biases is None and m._state_pair_cache.stem is None

@pytest.mark.parametrize('kind',['zero','tiny','large','identical','opposite','zero_P','zero_T','huge_bias'])
def test_normalization_extremes_analytic_force_and_outer_gradients(kind):
    xs,v=C.inputs((4,1,2,5,3,1770,False));xs=list(xs)
    with torch.no_grad():
        if kind in ('zero','tiny','large'):xs[0].mul_({'zero':0,'tiny':1e-3,'large':1e3}[kind])
        elif kind=='identical':xs[0][:]=xs[0][:,:1]
        elif kind=='opposite':xs[0][:,1]=-xs[0][:,0]
        elif kind=='zero_P':xs[3].zero_()
        elif kind=='zero_T':xs[4].zero_()
        else:xs[2].mul_(1e3)
    a=F.force(*xs[:3],v,*xs[3:]);b=E.scalar_force(*xs[:3],v,*xs[3:]);torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)
    y=F.two_steps(*xs[:3],v,*xs[3:]);r=E.finite_program(*xs[:3],v,*xs[3:]);torch.testing.assert_close(y,r,rtol=1e-8,atol=1e-10)
    ga=torch.autograd.grad(C.weighted(y),xs);gb=torch.autograd.grad(C.weighted(r),xs)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)

def test_poison_holes_permutations_gradients_no_cross_jet_coupling():
    xs,v=C.inputs((4,1,2,5,7,4291,False));x,a,b,P,T,t,q=xs
    with torch.no_grad():
        x[~v]=float('nan');a[~v]=float('nan');b.masked_fill_(~(v[:,None,:,None]&v[:,None,None,:]),float('nan'))
    y=F.two_steps(x,a,b,v,P,T,t,q);gr=torch.autograd.grad(C.weighted(y),xs)
    assert y[~v].count_nonzero()==0 and gr[0][~v].count_nonzero()==0 and gr[1][~v].count_nonzero()==0
    invalid=~(v[:,None,:,None]&v[:,None,None,:]);assert gr[2].masked_select(invalid).count_nonzero()==0
    for i in range(2):
        single=F.two_steps(x[i:i+1],a[i:i+1],b[i:i+1],v[i:i+1],P,T,t,q)
        torch.testing.assert_close(single,y[i:i+1],rtol=1e-8,atol=1e-10)
        perm=torch.randperm(7,generator=torch.Generator().manual_seed(501+i));inv=perm.argsort()
        z=F.two_steps(x[i:i+1,perm],a[i:i+1,perm],b[i:i+1,:,perm][:,:,:,perm],v[i:i+1,perm],P,T,t,q)
        torch.testing.assert_close(z[:,inv],y[i:i+1],rtol=1e-8,atol=1e-10)

def test_singleton_null_anchor_and_duplicate_states():
    xs,v=C.inputs((4,1,2,5,1,101,False));g,d=F.force(*xs[:3],v,*xs[3:],details=True)
    assert d['receiver'].count_nonzero()==d['sender'].count_nonzero()==d['separating'].count_nonzero()==0
    assert d['null_mass'].eq(1).all()
    _,k=F.force(*xs[:3],v,*xs[3:],mode='unanchored',details=True)
    torch.testing.assert_close(g-k['force'],.25*(xs[0]-xs[1]),rtol=1e-8,atol=1e-10)
    x,a,b,P,T,t,q=C.inputs((4,1,2,5,3,101,True))[0];valid=torch.ones(2,3,dtype=torch.bool)
    xx=x[:,:1].expand_as(x);aa=a[:,:1].expand_as(a);bb=torch.zeros_like(b)
    out=F.two_steps(xx,aa,bb,valid,P,T,t,q)
    torch.testing.assert_close(out,out[:,:1].expand_as(out),rtol=1e-8,atol=1e-10)

def test_three_independent_two_step_programs_and_active_anchor_bias_parameters():
    xs,v=C.inputs((4,1,2,5,3,4291,True));x,a,b,P,T,t,q=xs
    extra=[tuple(z.detach().clone().requires_grad_() for z in (P,T,t,q)) for _ in range(2)]
    actual=x;reference=x
    for pars in ((P,T,t,q),*extra):
        actual=F.two_steps(actual,a,b,v,*pars);reference=E.finite_program(reference,a,b,v,*pars)
    torch.testing.assert_close(actual,reference,rtol=1e-8,atol=1e-10)
    leaves=(*xs,*extra[0],*extra[1]);ga=torch.autograd.grad(C.weighted(actual),leaves);gb=torch.autograd.grad(C.weighted(reference),leaves)
    for u,w in zip(ga,gb):
        torch.testing.assert_close(u,w,rtol=1e-7,atol=1e-9);assert u.norm()>1e-12

def test_classification_gradients_reach_observation_anchor_and_each_physical_macro_bias():
    m=nonzero_clone(build_model(trim=False),1770).eval();paths={};handles=[]
    def retain(k):
        def hook(module,args):
            for name,tensor in zip(('state','anchor','physical_bias'),args[:3]):
                tensor.retain_grad();paths[(k,name)]=tensor
        return hook
    for k,macro in enumerate(m.mod.macros):handles.append(macro.register_forward_pre_hook(retain(k)))
    try:
        out=m(*V.values(V.fixtures.batch(2,7,seed=1770),torch.device('cpu')))
        (out*torch.arange(1,11)/10).sum().backward()
    finally:
        for h in handles:h.remove()
    assert len(paths)==9
    for name,tensor in paths.items():assert tensor.grad is not None and tensor.grad.isfinite().all() and tensor.grad.norm()>1e-9,name

def test_native_trimmer_counters_crop_and_checkpoint_health_once():
    m=build_model(trim=True).train();x=V.values(V.fixtures.batch(2,17,counts=[7,12]),torch.device('cpu'))
    trimmer=m.mod.trimmer
    for k in range(6):
        with torch.no_grad():m(*x)
        assert int(trimmer._counter)==min(k+1,5)
    m.eval();seen=[];h=m.mod.macros[0].register_forward_pre_hook(lambda module,args:seen.append(args[0].shape[1]))
    try:m(*x)
    finally:h.remove()
    assert seen==[12]
    a=nonzero_clone(build_model(trim=False),618).train();b=deepcopy(a)
    for macro in b.mod.macros:macro.checkpointed=False
    rows=[]
    for target in (a,b):
        torch.manual_seed(776)
        with collect(identity=19) as observed:
            logits=target(*x);bn={n:v.clone() for n,v in target.named_buffers()};logits.square().sum().backward()
        assert set(observed['blocks'])=={'0','1','2'}
        for sample in observed['blocks'].values():assert sample['logical_forward']==19;health.validate_sample(sample)
        assert all(torch.equal(v,bn[n]) for n,v in target.named_buffers())
        assert target.mod.pair_embed.macro_biases is None
        rows.append((logits,V.gradients(target),torch.get_rng_state().clone()))
    torch.testing.assert_close(rows[0][0],rows[1][0],rtol=2e-5,atol=2e-6);assert torch.equal(rows[0][2],rows[1][2])
    for name in rows[0][1]:torch.testing.assert_close(rows[0][1][name],rows[1][1][name],rtol=2e-4,atol=2e-5)

def test_controls_fixed_synthetic_calibration_and_no_automatic_tasks():
    from part_ev_reciprocal_refinement import controls
    from part_ev_reciprocal_refinement.config import TASK
    calibration=controls.calibrate();controls.reconstruct(calibration)
    assert len(calibration['macros'])==3 and TASK['architecture']=='candidate'
    for row in calibration['macros']:
        assert row['c']>0 and row['matched_squared_norm']==pytest.approx(row['reciprocal_squared_norm'])
    for kind in ('one_sided','one_sided_unscaled','unanchored','unshared','one_step'):
        model=nonzero_clone(controls.model(kind,calibration=calibration,trim=False,checkpointed=False),618).eval()
        logits=model(*V.values(V.fixtures.batch(2,7),torch.device('cpu')));logits.square().sum().backward()
        for name,p in model.named_parameters():
            if kind=='unanchored' and name.endswith('q_raw'):continue
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0,name

def test_cpu_half_normal_fixture_dtype_and_gradients_is_not_cuda_admission():
    from part_ev_reciprocal_refinement.precision import audit_precision,backward_phase
    m=nonzero_clone(build_model(trim=False),618).train();x=V.values(V.fixtures.batch(2,7),torch.device('cpu'))
    with audit_precision(m,expected_dtype=torch.float16) as trace,collect() as observed:
        with torch.autocast('cpu',dtype=torch.float16):out=m(*x)
        with backward_phase():out.float().square().sum().backward()
    assert trace['passed'] and out.dtype==torch.float16
    for sample in observed['blocks'].values():
        assert sample['precision']=='torch.float16' and sample['input'].dtype==torch.float32
        health.validate_sample(sample)
    for macro in m.mod.macros:
        for p in macro.parameters():assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0
