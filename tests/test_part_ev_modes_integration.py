import copy
import json
from pathlib import Path
from datetime import timedelta
import pytest
import torch
import torch.distributed as dist
from part_ev_modes import control as C,protocol as P,runtime as R,verification as V,engine as E
from part_ev_modes.config import SCOPED_NATIVE,PARITY,PLATFORMS
from part_ev_modes.head import MultiModeHead
from part_ev_modes.observations import collect

@pytest.fixture(autouse=True)
def threads():
    n=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)

def test_detached_true_class_usage_labels_never_change_scores_or_gradients():
    head=MultiModeHead();z=torch.randn(12,128,requires_grad=True);labels=torch.arange(12)%10
    outputs=[];gradients=[];diagnostics=[]
    for y in (labels,(labels+3)%10):
        with collect(labels=y) as row:out=head(z)
        outputs.append(out);diagnostics.append(row)
        gradients.append(torch.autograd.grad(out.sum(),(z,*head.parameters()),retain_graph=True))
    assert torch.equal(*outputs)
    assert all(torch.equal(a,b) for a,b in zip(*gradients))
    for row in diagnostics:
        stat=row['true_class_statistics'];assert sum(stat['counts'])==12
        assert all(abs(sum(r)-n)<1e-5 for r,n in zip(stat['responsibility_sum'],stat['counts']))

def test_validation_reports_bounded_true_class_entropy_not_occupancy_alone():
    base,_,_,_=R.fresh('modes',torch.device('cpu'),1,trim=False)
    row=E.validate(base,iter([R.fixed_batch(512,2)]),torch.device('cpu'),0,1,512)
    mode=row['mode_diagnostics']
    assert mode['events']==512 and sum(mode['true_class_counts'])==512
    assert len(mode['entropy_mean'])==len(mode['mean_entropy'])==len(mode['specialization'])==10
    assert 'not_full_population' in mode['sample']

def test_native_depth_control_bridge_requires_exact_old_runtime_and_common_contract():
    source=Path(__file__).resolve().parents[1]
    spec=dict(environment={'fixture':'fixed'},data_config_sha256='yaml',data_contents_sha256='data',inventory={})
    expected=C.identity(source,spec,'same_initial_native_parameters')
    donor=copy.deepcopy(expected)
    donor['scoped_source']={k.replace('part_ev_modes/','part_ev_depth_routing/'):P.sha(source/k.replace('part_ev_modes/','part_ev_depth_routing/'))
        for k in expected['scoped_source']}
    donor=P.hashed({k:v for k,v in donor.items() if k!='content_hash'})
    assert C.compatible(donor,expected)
    for key,value in [('initial_state_sha256','different'),('resources',dict(PLATFORMS['sporc'],gpus=1)),
                      ('recipe',{}),('installed_reference',{}),('execution_policy',{})]:
        changed=dict(donor,**{key:value});assert not C.compatible(changed,expected)
    changed=copy.deepcopy(donor);changed['scoped_source']['part_ev_depth_routing/runtime.py']='changed'
    assert not C.compatible(changed,expected)

def test_head_guard_before_optimizer_and_checkpoint_prevents_invalid_commit(tmp_path):
    from part_ev_fullscale.checkpoint import trusted_load
    base,model,opt,scaler=R.fresh('modes',torch.device('cpu'),1,trim=False)
    state=E.initial_state('modes');spec=dict(content_hash='fixture',runtime={});path=tmp_path/'last.pt'
    E.save(path,base,opt,scaler,state,spec,0,1);original=P.sha(path)
    values,y=R.tensors(R.fixed_batch(8,3),torch.device('cpu'))
    with torch.no_grad():base.mod.fc.prototypes[0,0].zero_()
    with pytest.raises(FloatingPointError,match='prototype'):R.step(base,model,opt,scaler,values,y,0,1,amp=False)
    with pytest.raises(ValueError,match='prototype'):E.save(path,base,opt,scaler,state,spec,0,1)
    assert P.sha(path)==original and trusted_load(path)['state']['step']==0

def cuda_worker(rank,init_path,output):
    torch.set_num_threads(2);torch.cuda.set_device(rank)
    dist.init_process_group('nccl',rank=rank,world_size=2,init_method=Path(init_path).as_uri(),timeout=timedelta(minutes=5))
    try:
        device=torch.device('cuda',rank)
        native=V.initial_identity(device,rank,2,amp=True)
        distributed=V.distributed('modes',device,rank,2)
        rejects=V.rejection('modes',device,rank,2)
        (Path(output)/f'cuda_{rank}.json').write_text(json.dumps(dict(native=native,distributed=distributed,rejection=rejects)))
    finally:dist.destroy_process_group()

@pytest.mark.skipif(torch.cuda.device_count()!=2 or not dist.is_nccl_available(),reason='Actual two-CUDA NCCL/SyncBN is mandatory in benchmark')
def test_actual_two_rank_native_features_all_mode_gradients_unequal_shapes_and_overflow(tmp_path):
    torch.multiprocessing.spawn(cuda_worker,args=(str(tmp_path/'cuda_init'),str(tmp_path)),nprocs=2,join=True)
    for rank in (0,1):
        row=json.loads((tmp_path/f'cuda_{rank}.json').read_text())
        assert row['native']['common_z_probe'] and row['distributed']['world_size']==2
        assert row['rejection']['degenerate_head'] and row['rejection']['overflow']['rank_local']
