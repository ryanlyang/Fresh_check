from copy import deepcopy
import pytest
import torch
from part_ev_scalar_vector.model import build_model,ScalarVectorTransformer,inventory
from part_ev_scalar_vector import fixtures,verification as V,runtime as R
from part_ev_scalar_vector.precision import validate

torch.set_num_threads(2)

def test_inventory_initializer_and_no_native_backbone():
    torch.manual_seed(77);rng=torch.get_rng_state().clone();m=build_model(trim=False)
    assert torch.equal(rng,torch.get_rng_state())
    assert sum(p.numel() for p in m.parameters())==2472074 and len(inventory(m))==277
    assert len(m.blocks)==12 and not hasattr(m,'mod')
    other=build_model(trim=False)
    for name,value in m.state_dict().items():assert torch.equal(value,other.state_dict()[name])
    assert all(not name.endswith('.bias') for name,_ in m.named_parameters() if any(k in name for k in ('qkv_v','out_v','a_v','b_v','c_v','vector_input')))

def test_all_full_depth_parameters_have_independent_value_gradient_evidence():
    assert V.active(torch.device('cpu'))['gradient_tensors']==277

def test_checkpoint_rng_query_chunk_and_two_outstanding_graphs():
    assert V.execution(torch.device('cpu'))['checkpoint_rng_exact']

def test_real_ranger_learning_and_observed_backward_recompute():
    model,opt,scaler,row=V.learning(torch.device('cpu'))
    assert row['successful_updates']==16 and row['final_loss_mean']<row['initial_loss_mean']
    validate(row['history'][0]['precision'],'torch.float32',candidate=True,backward=True)

def test_actual_cpu_scaler_overflow_keeps_ranger_state(tmp_path):
    assert V.overflow(torch.device('cpu'),tmp_path)['optimizer_exact']

def test_injected_bad_fixed_buffer_and_public_shapes_fail():
    model=build_model(trim=False);xs,y=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    model.observer[0]=2
    with pytest.raises(ValueError,match='buffer'):model(*xs)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='Allocated GH200 AMP/backward evidence is remote-only')
def test_actual_allocated_gh200_amp(tmp_path):
    assert 'GH200' in torch.cuda.get_device_name(0)
    from part_ev_scalar_vector import amp_policy as A,config as C
    import os
    device=torch.device('cuda')
    # Allocated numerical test only; it does not create campaign S3 authority.
    spec=dict(amp_gradient_policy=A.PROFILE,resources=C.PLATFORM,content_hash='0'*64,
        source_sha256=A.sha(__file__),science_sha256=C.science_hash(),environment=dict(torch=torch.__version__),
        initial_parameter_sha256=dict(candidate=R.parameter_digest(build_model(trim=False))))
    identity=A.binding(spec,platform='tigris',rank=0,job_id=os.environ['SLURM_JOB_ID'],gpu=dict(name=torch.cuda.get_device_name(0)))
    V.active(device,amp=True,packet_root=tmp_path,identity=identity);V.execution(device)
    _,_,_,row=V.learning(device)
    validate(row['history'][0]['precision'],'torch.float16',candidate=True,backward=True)
    from part_ev_scalar_vector import overflow_probe as O
    V.overflow(device,tmp_path/'overflow',proof_binding=O.binding(spec,os.environ['SLURM_JOB_ID'],
        dict(name=torch.cuda.get_device_name(0))))
