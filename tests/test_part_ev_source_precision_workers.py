"""Real model backward in a fresh Python context: telemetry, values and gradients."""
from contextvars import Context
from copy import deepcopy
from importlib import import_module
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def run(method,*,fresh_context=False,active=False,forward_only=False):
    V=import_module('part_ev_'+method+'.verification');P=import_module('part_ev_'+method+'.precision')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(917)
        model=V.build_model(trim=False).train()
        if active:V.nonzero_clone(model,1770)
        xs=V.values(V.fixtures.batch(2,7,seed=1770),torch.device('cpu'))
        nodes=[]
        class ObserveNodes(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                if torch._C._current_autograd_node() is not None and P.PHASE.get()=='forward':
                    nodes.append(str(func))
                return func(*args,**(kwargs or {}))
        with P.audit_precision(model,expected_dtype=torch.float32) as row,ObserveNodes():
            logits=model(*xs)
            if not forward_only:
                def backward():logits.float().square().sum().backward()
                with P.backward_phase():
                    if fresh_context:Context().run(backward)
                    else:backward()
        return (row,logits.detach(),{n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None},
            {n:b.clone() for n,b in model.named_buffers()},torch.get_rng_state().clone(),nodes,P,model)


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
@pytest.mark.parametrize('active',(False,True))
def test_fresh_context_backward_and_recompute_are_observed_without_changing_math(method,active):
    torch.set_num_threads(2)
    normal=run(method,active=active);fresh=run(method,active=active,fresh_context=True)
    row,logits,grads,buffers,rng,nodes,P,model=fresh
    assert nodes,'An independent dispatch probe must observe real autograd work with default forward ContextVar'
    P.validate(row,'torch.float32',inventory=P.linear_inventory(model),candidate=True,backward=True)
    assert any(k.startswith('forward:') for k in row['functional'])
    assert any(k.startswith('backward:') for k in row['functional'])
    assert len(grads)==len(normal[2])==293 and grads.keys()==normal[2].keys()
    torch.testing.assert_close(logits,normal[1],rtol=0,atol=0)
    for name,g in grads.items():torch.testing.assert_close(g,normal[2][name],rtol=0,atol=0)
    for name,b in buffers.items():torch.testing.assert_close(b,normal[3][name],rtol=0,atol=0)
    assert torch.equal(rng,normal[4])
    # Re-labelling the caller's context must not be used to waive either check.
    bad=deepcopy(row);bad['functional']={k:v for k,v in row['functional'].items() if not k.startswith('backward:')}
    with pytest.raises(ValueError,match='Backward/recompute precision unobserved'):
        P.validate(bad,'torch.float32',inventory=P.linear_inventory(model),candidate=True,backward=True)
    scope='code.analysis' if method=='sparse_code' else 'cayley.core'
    bad=deepcopy(row);bad['functional']={k:v for k,v in row['functional'].items() if not k.startswith('backward:'+scope+':')}
    with pytest.raises(ValueError,match='checkpoint recomputation unobserved'):
        P.validate(bad,'torch.float32',inventory=P.linear_inventory(model),candidate=True,backward=True)


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
def test_forward_only_cannot_forge_backward_evidence(method):
    torch.set_num_threads(2);row,_,grads,_,_,nodes,P,model=run(method,forward_only=True)
    assert not nodes and not grads and not any(k.startswith('backward:') for k in row['functional'])
    with pytest.raises(ValueError,match='Backward/recompute precision unobserved'):
        P.validate(row,'torch.float32',inventory=P.linear_inventory(model),candidate=True,backward=True)
