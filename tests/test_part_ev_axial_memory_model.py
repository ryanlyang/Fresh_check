from copy import deepcopy
import pytest
import torch
from part_ev_axial_memory import model as M,policy as K,proofs as V
from part_ev_axial_memory.runtime import ExecutionContext,validate_precision
from part_ev_measurement_axial_sporc.context import context

@pytest.mark.parametrize('mode',list(K.MODES))
def test_fixed_masks_preserve_objects_initialization_rng_and_architecture(mode):
    c=context();m=c.model.build_model(trim=False);before={n:p for n,p in m.named_parameters()};state=deepcopy(m.state_dict());rng=torch.get_rng_state().clone()
    M.configure(m,mode)
    assert not m.checkpointed and [s.tile_checkpointed for s in m.stages]==list(K.MODES[mode])
    assert len(before)==595 and sum(p.numel() for p in m.parameters())==2539618
    assert all(p is before[n] for n,p in m.named_parameters())
    assert all(torch.equal(x,m.state_dict()[n]) for n,x in state.items()) and torch.equal(rng,torch.get_rng_state())
    assert all(s.particle.query_chunk==32 for s in m.stages) and len(m.cls_blocks)==2

@pytest.mark.parametrize('mode',list(K.MODES))
def test_real_dropout_all_gradients_bn_and_rng_match_original_nested(mode):
    torch.set_num_threads(2);c=context();raw=V.parity_case(c,mode,7,1770,torch.device('cpu'))
    assert V.validate_parity(raw,c)['passed']
    assert len(raw['actual']['gradients'])==595
    inventory=c.source('precision').inventory(ExecutionContext(c,mode).model.build_model(trim=False))
    validate_precision(c,raw['actual']['precision'],'torch.float32',inventory,mode)
    bad=deepcopy(raw['actual']['precision'])
    bad['functional']={k:v for k,v in bad['functional'].items() if not k.startswith('backward:')}
    with pytest.raises(ValueError,match='backward'):validate_precision(c,bad,'torch.float32',inventory,mode)

def test_independent_fp64_equations_all_eight_states_and_derivatives():
    torch.set_num_threads(2);c=context();raw=V.independent_math(c);result=V.validate_math(raw,c)
    assert result['comparisons']==605 and result['passed']

def test_execution_codec_binds_exact_mask_and_request():
    x=ExecutionContext(context(),'half',request_sha256='a'*64);m=x.model.build_model(trim=False)
    x.restart.require(m,x.authority)
    with pytest.raises(ValueError):x.restart.require(m,dict(x.authority,request_sha256='b'*64))
    m.stages[0].tile_checkpointed=False
    with pytest.raises(ValueError,match='mask'):x.restart.require(m,x.authority)
    assert x.source('runtime').finite_state is context().source('runtime').finite_state

def test_storage_policy_has_no_traces_cache_or_extra_training():
    K.require_policy();assert K.POLICY['raw_limit']==2**30 and K.POLICY['profile_traces'] is False
    assert K.POLICY['normalized_pair_cache'] is False and K.POLICY['full_trainings']==0
