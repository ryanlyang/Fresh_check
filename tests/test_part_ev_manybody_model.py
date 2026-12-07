from copy import deepcopy
import pytest
import torch
from part_ev_fullscale.checkpoint import seed_everything,atomic_torch_save,trusted_load
from part_ev_state_speed.model import FastStateMessage
from part_ev_manybody import verification as V,runtime as R
from part_ev_manybody.model import build_model,head_key,inventory,deployment
from part_ev_manybody.messages import ManyBodyStateMessage

torch.set_num_threads(2)

def test_exact_inventory_order_native_backbone_and_execution_policy():
    seed_everything(101);native=build_model('control',trim=False)
    seed_everything(101);candidate=build_model(trim=False)
    assert sum(p.numel() for p in candidate.parameters())==2449014
    assert [r['name'] for r in inventory(native)]==[r['name'] for r in inventory(candidate) if not head_key(r['name'])]
    old=native.state_dict();new=candidate.state_dict()
    for name,value in old.items():assert torch.equal(value,new[name])
    for i,block in enumerate(candidate.mod.blocks):
        state=block.attn.attention.state
        assert type(state) is (FastStateMessage if i<6 else ManyBodyStateMessage)
        assert state.chunk_size==(64 if i<6 else 16)
        assert state.cache is candidate._state_pair_cache
    assert candidate.architecture==native.architecture
    for i in (6,7):
        entries=[n for n,p in candidate.named_parameters() if f'.blocks.{i}.' in n and head_key(n)]
        assert [n.rsplit('many_body.',1)[1] for n in entries]==[
            'readout2','readout3','readout4','factor.weight','factor.bias','score.weight','score.bias']
    assert len([n for n in new if head_key(n)])==14


def test_active_native_zero_identity_against_both_native_execution_policies():
    result=V.identity(torch.device('cpu'))
    assert result['native_state_active'] and [r['label'] for r in result['comparisons']]==['native_tile16','candidate_zero']


def test_active_full_model_against_independent_ordered_tuple_oracle():
    result=V.active_parity(torch.device('cpu'))
    assert result['independent_ordered_enumeration'] and len(result['active_parameters'])==14
    assert len(result['native_state_parameters'])==32


def test_tile_offsets_and_checkpointed_backward_agree():
    assert V.tile_equivalence(torch.device('cpu'))['passed']
    assert V.boundaries(torch.device('cpu'))['passed']


def test_eligibility_uses_global_offsets_in_ragged_tail():
    seed_everything(101);model=build_model(trim=False).eval()
    values,_=R.tensors(R.fixed_batch(2,65),torch.device('cpu'));values[3][1,0,1::2]=False
    masks=[]
    head=model.mod.blocks[6].attn.attention.state.many_body
    handle=head.register_forward_pre_hook(lambda _m,args:masks.append(args[1].clone()))
    try:
        with torch.no_grad():model(*values)
    finally:handle.remove()
    assert len(masks)==5
    valid=values[3][:,0].bool()
    for start,mask in zip(range(0,65,16),masks):
        end=min(start+16,65)
        expected=valid[:,start:end,None]&valid[:,None,:]&(torch.arange(start,end)[:,None]!=torch.arange(65)[None,:])[None]
        assert torch.equal(mask,expected)


def test_failure_does_not_hide_behind_zero_readouts_or_advance_optimizer():
    assert V.failures(torch.device('cpu'))['rejected_before_backward']


def test_strict_whole_model_deployment_roundtrip(tmp_path):
    seed_everything(101);model=build_model(trim=False).eval();V.activate(model)
    values,_=R.tensors(R.fixed_batch(2,17),torch.device('cpu'))
    with torch.no_grad():expected=model(*values)
    atomic_torch_save(dict(model=model.state_dict(),deployment=deployment()),tmp_path/'whole.pt')
    seed_everything(999);other=build_model(trim=False).eval();row=trusted_load(tmp_path/'whole.pt')
    assert row['deployment']['science']['chunks']==[64]*6+[16,16]
    other.load_state_dict(row['model'],strict=True)
    with torch.no_grad():torch.testing.assert_close(other(*values),expected,rtol=0,atol=0)
    del row['model'][next(n for n in row['model'] if head_key(n))]
    with pytest.raises(RuntimeError,match='Missing key'):other.load_state_dict(row['model'],strict=True)


def test_scoped_observations_outside_checkpoint_do_not_repeat_on_backward():
    from part_ev_manybody.observations import collect
    model=build_model(trim=False).train();V.activate(model)
    values,y=R.tensors(R.fixed_batch(2,17),torch.device('cpu'))
    with collect() as summaries:
        output=model(*values);snapshot=deepcopy(summaries)
        output.square().sum().backward()
    assert summaries==snapshot
    assert summaries['block7']['tiles']==2 and summaries['block8']['tiles']==2
    assert all(not isinstance(v,torch.Tensor) for entry in summaries.values() for v in entry.values())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual CUDA FP16 required')
def test_cuda_active_identity_tiles_and_oracles():
    device=torch.device('cuda')
    for fn in (V.identity,V.active_parity,V.tile_equivalence,V.boundaries):assert fn(device,amp=True)['passed']
