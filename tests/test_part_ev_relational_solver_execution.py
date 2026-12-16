"""Finite-program/gradient/checkpoint proofs; AOT CPU is not CUDA Inductor evidence."""
from copy import deepcopy
import inspect
import pytest
import torch
from scripts import part_ev_relational_solver_execution as X
from part_ev_relational_template import matching as M
from part_ev_relational_template.head import RelationalTemplateHead
from part_ev_relational_template.fixtures import core

torch.set_num_threads(2)


def inputs(n,dtype=torch.float64):
    rng=torch.Generator().manual_seed(2721+n)
    kernel=torch.randn(2,2,n,4,dtype=dtype,generator=rng).requires_grad_()
    valid=torch.ones(2,n,dtype=torch.bool)
    if n>1:valid[0,-1]=False
    la=torch.randn(2,1,n,dtype=dtype,generator=rng).requires_grad_()
    lb=torch.randn(2,2,4,dtype=dtype,generator=rng).requires_grad_()
    b=(torch.rand(2,2,4,dtype=dtype,generator=rng)+.2).softmax(-1).requires_grad_()
    return kernel,torch.zeros_like(b),la,lb,b,valid


def original(*args):
    scope=dict(zip(('kernel','v','la','lb','b','valid'),args));scope['torch']=torch
    exec(compile(X.LOOP,'<verified_original_sweeps>','exec'),scope)
    return scope['u'],scope['v']


@pytest.mark.parametrize('n',[1,2,3,7,17,65,97,128])
def test_four_blocks_are_bit_exact_to_32_sweeps_with_all_input_gradients(n):
    args=inputs(n);e=X.Execution(backend='eager',cpu_test=True)
    expected=original(*args);actual=e.sweeps32(*args)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    sources=[args[i] for i in (0,2,3,4)]
    weights=[torch.linspace(.1,1,x.numel(),dtype=x.dtype).reshape_as(x) for x in actual]
    ga=torch.autograd.grad(sum((v*w).sum() for v,w in zip(actual,weights)),sources)
    gb=torch.autograd.grad(sum((v*w).sum() for v,w in zip(expected,weights)),sources)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert e.calls==4 and not e.graphs


def test_real_cpu_aot_forward_backward_through_32_sweeps():
    e=X.Execution(backend='aot_eager',cpu_test=True)
    for n in (1,3,7):
        args=inputs(n);actual=e.sweeps32(*args);expected=original(*args)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)
        sources=[args[i] for i in (0,2,3,4)]
        ga=torch.autograd.grad(sum(x.square().sum() for x in actual),sources)
        gb=torch.autograd.grad(sum(x.square().sum() for x in expected),sources)
        for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)
    assert e.graphs and e.calls==12 and e.evidence()['cpu_test']


@pytest.mark.parametrize('checkpointed',[False,True])
def test_actual_head_outer_states_health_and_all_gradients_with_cpu_aot(checkpointed):
    torch.manual_seed(101);head=RelationalTemplateHead(checkpointed=checkpointed).double()
    with torch.no_grad():head.output.weight.normal_(std=.03)
    initial=deepcopy(head.state_dict());h,z,f,v=core(2,3)
    h.requires_grad_();f.requires_grad_();z.requires_grad_()
    expected,health,details=head.forward_details(h,z,f,v)
    ge=torch.autograd.grad(expected.square().sum(),[h,z,f,*head.parameters()])
    head.load_state_dict(initial);e=X.Execution(backend='aot_eager',cpu_test=True);old=M._outer
    with X.overlay(M,e):
        actual,ok,other=head.forward_details(h,z,f,v)
        ga=torch.autograd.grad(actual.square().sum(),[h,z,f,*head.parameters()])
    assert M._outer is old and e.graphs
    torch.testing.assert_close(actual,expected,rtol=1e-8,atol=1e-10)
    assert torch.equal(ok,health) and ok.all()
    for a,b in zip(ga,ge):torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)
    for a,b in zip(details['plan'].history,other['plan'].history):
        for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,rtol=1e-8,atol=1e-10)


def test_overlay_restores_on_exception_and_rejects_nested_or_changed_loop():
    old=M._outer;e=X.Execution(backend='eager',cpu_test=True)
    with pytest.raises(RuntimeError,match='sentinel'):
        with X.overlay(M,e):
            with pytest.raises(ValueError,match='Nested'): 
                with X.overlay(M,e):pass
            raise RuntimeError('sentinel')
    assert M._outer is old
    # Source drift must fail instead of silently patching another finite program.
    def unrelated():return 31
    with pytest.raises(ValueError):X.replacement(unrelated,e)
    assert inspect.getsource(M._outer)==inspect.getsource(old)


def test_compiler_errors_are_fatal_and_no_cpu_or_backend_fallback_is_allowed():
    with pytest.raises(ValueError):X.Execution(backend='aot_eager')
    e=X.Execution(cpu_test=False)
    with pytest.raises(ValueError,match='CUDA'):e.sweeps32(*inputs(3))
    e=X.Execution(backend='eager',cpu_test=True)
    def fail(*a):raise RuntimeError('compiler sentinel')
    e.compiled=fail
    with pytest.raises(RuntimeError,match='compiler sentinel'):e.sweeps32(*inputs(3))
    assert e.calls==0


def test_cpu_aot_full_model_ce_and_every_parameter_gradient():
    from part_ev_relational_template import model as B,runtime as R,verification as V
    model=B.build_model(trim=False);V.activate(model);model.eval()
    values,truth=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    initial=R.parameter_digest(model);expected=model(*values)
    torch.nn.functional.cross_entropy(expected.float(),truth).backward()
    gradients={n:p.grad.clone() for n,p in model.named_parameters()}
    assert len(gradients)==309
    model.zero_grad(set_to_none=True);execution=X.Execution(backend='aot_eager',cpu_test=True)
    before=torch.get_rng_state().clone()
    with X.overlay(M,execution):
        actual=model(*values);torch.nn.functional.cross_entropy(actual.float(),truth).backward()
    torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5)
    for name,p in model.named_parameters():torch.testing.assert_close(p.grad,gradients[name],rtol=1e-3,atol=2e-4)
    assert torch.equal(before,torch.get_rng_state()) and R.parameter_digest(model)==initial
    assert execution.graphs and execution.calls>0


def test_cached_aot_is_allowed_in_timing_but_new_compilation_is_not():
    execution=X.Execution(backend='aot_eager',cpu_test=True)
    args=inputs(3);execution.sweeps32(*args)
    count=len(execution.graphs);execution.phase='measured';execution.sweeps32(*args)
    assert len(execution.graphs)==count
    with pytest.raises(Exception,match='Compiler invoked inside'):
        execution.sweeps32(*inputs(3,torch.float32))


def test_source_gate_rejects_fewer_sweeps_even_if_a_fixture_already_converged(monkeypatch):
    source=inspect.getsource(X.block8);original=inspect.getsource
    monkeypatch.setattr(inspect,'getsource',lambda f:source.replace('range(8)','range(7)') if f is X.block8 else original(f))
    with pytest.raises(ValueError,match='exactly eight'):X.Execution(backend='eager',cpu_test=True)
