from copy import deepcopy
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from part_ev_axial_speed import model as M,health as H,proofs as V
from part_ev_axial_speed.runtime import ExecutionContext
from part_ev_measurement_axial_sporc.context import context

@pytest.mark.parametrize('mode,outer,inner',[('nested',True,True),('stage_only',True,False),('tile_only',False,True)])
def test_checkpoint_controls_preserve_parameters_initialization_and_rng(mode,outer,inner):
    c=context();base=c.model.build_model(trim=False)
    before={n:p for n,p in base.named_parameters()};state=deepcopy(base.state_dict());rng=torch.get_rng_state().clone()
    actual=M.configure(base,mode)
    assert torch.equal(rng,torch.get_rng_state())
    assert actual.checkpointed==outer and len(list(actual.parameters()))==595
    assert list(before)==list(dict(actual.named_parameters()))
    assert all(p is before[n] for n,p in actual.named_parameters())
    assert len({id(p) for p in actual.parameters()})==595
    assert all(torch.equal(v,actual.state_dict()[n]) for n,v in state.items())
    assert all(s.particle.query_chunk==32 and (s.tile_checkpointed if mode!='nested' else True)==inner for s in actual.stages)
    if mode!='nested':
        with pytest.raises(ValueError,match='fresh model'):M.configure(actual,mode)

class ScalarReads(TorchDispatchMode):
    def __init__(self):super().__init__();self.reads=0
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        if '_local_scalar_dense' in str(func):self.reads+=1
        return func(*args,**(kwargs or {}))

@pytest.mark.parametrize('bad',[None,'tensor_nan','tensor_inf','float_nan','float_inf'])
def test_batched_predicate_retains_checks_and_reduces_scalar_reads(bad):
    old=context().source('runtime').finite_state
    raw={'parameters':[torch.ones(3) for _ in range(595)],'cache':(1,.5,None,[],{})}
    if bad=='tensor_nan':raw['parameters'][594][2]=float('nan')
    if bad=='tensor_inf':raw['parameters'][2][0]=float('-inf')
    if bad in ('float_nan','float_inf'):raw['extra']=float('nan') if bad=='float_nan' else float('inf')
    with ScalarReads() as legacy:a=old(raw)
    with ScalarReads() as batched:b=H.finite_state(raw)
    assert a==b==(bad is None)
    assert batched.reads==1 and legacy.reads>1
    assert H.finite_state({'empty':[],'other':None}) is True

@pytest.mark.parametrize('mode',['stage_only','tile_only'])
def test_active_dropout_gradients_buffers_and_rng_match_original(mode):
    c=context();torch.set_num_threads(2)
    raw=V.parity_case(c,mode,65,4291,torch.device('cpu'))
    result=V.validate_parity(raw,c)
    assert result['passed'] and result['gradient_units']>595
    assert set(raw['actual']['gradients'])==set(raw['reference']['gradients'])
    assert all(g.isfinite().all() for g in raw['actual']['gradients'].values())
    broken=deepcopy(raw);broken['actual']['buffers_backward']['pair.prefix.0.num_batches_tracked']=torch.tensor(9)
    with pytest.raises(ValueError):V.validate_parity(broken,c)

def test_new_runtime_is_isolated_and_wrong_modes_rejected():
    c=context();native=c.source('runtime').finite_state;original=c.runtime
    x=ExecutionContext(c,'tile_only','batched')
    assert x.runtime is not original and c.runtime is original
    assert x.source('runtime').finite_state is H.finite_state and c.source('runtime').finite_state is native
    assert ExecutionContext(c,'nested','legacy').source('runtime').finite_state is native
    with pytest.raises(ValueError):ExecutionContext(c,'other','batched')

def test_restart_execution_and_request_identity_are_both_required():
    c=ExecutionContext(context(),'stage_only','batched',request_sha256='a'*64)
    m=c.model.build_model(trim=False);c.restart.require(m,c.authority)
    bad=dict(c.authority,request_sha256='b'*64)
    with pytest.raises(ValueError,match='authority'):c.restart.require(m,bad)
    m.stages[0].tile_checkpointed=True
    with pytest.raises(ValueError,match='tile program'):c.restart.require(m,c.authority)
    with pytest.raises(ValueError,match='digest'):ExecutionContext(context(),'stage_only','batched',request_sha256='bad')
