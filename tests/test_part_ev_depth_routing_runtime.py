import copy
import json
from datetime import timedelta
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
from part_ev_depth_routing import runtime as R,verification as V,restart as S
from part_ev_depth_routing.config import recipe
from part_ev_fullscale.protocol import learning_rate
from part_ev_fullscale.optimizer import Ranger

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def test_populated_full_ranger_seven_update_repeat_disk_resume(tmp_path):
    base,model,opt,scaler,record=V.learning('routing',torch.device('cpu'),0,1)
    assert record['successful_updates']==16 and record['changes']
    result=S.probe(base,model,opt,scaler,torch.device('cpu'),0,1,tmp_path)
    assert result['full_state'] and len(result['trials'])==4
    packed=S.trusted_load(tmp_path/'initial.pt')
    assert set(packed)=={'shared','rank_states'} and len(packed['rank_states'])==1

def test_lr_native_policy_and_wrong_world_fail():
    assert learning_rate(699999,recipe())==.001
    assert learning_rate(700000,recipe())<.001
    assert learning_rate(999999,recipe())==pytest.approx(1e-5)
    with pytest.raises(ValueError):R.fresh('routing',torch.device('cpu'),3)
    with pytest.raises(ValueError):R.fresh('routing',torch.device('cpu'),1,training_world=1)

def test_bounded_state_and_invalid_input_checks():
    for a,b in (([1.001],[1.]),([float('nan')],[1.]),([1],[2])):
        with pytest.raises(ValueError):S.compare(torch.tensor(a),torch.tensor(b))
    values,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'));values[3][0]=False
    with pytest.raises(ValueError,match='empty'):R.input_health(values,torch.device('cpu'),1)
    values,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'));values[1][0,0,-1]=float('nan')
    with pytest.raises(ValueError,match='nonfinite'):R.input_health(values,torch.device('cpu'),1)

def test_active_checkpoint_boundary_and_structural_contracts():
    assert V.boundaries(torch.device('cpu'),0,1)['checkpoint_particles']==65

def test_enabled_cpu_scaler_overflow_leaves_ranger_slow_and_moments_unchanged():
    base,model,opt,_=R.fresh('routing',torch.device('cpu'),1,trim=False)
    scaler=torch.amp.GradScaler('cpu',enabled=True,init_scale=128.)
    values,y=R.tensors(R.fixed_batch(8,7),torch.device('cpu'))
    assert not R.step(base,model,opt,scaler,values,y,0,1,amp=False)['skipped']
    saved=S.snapshot(base,opt,scaler);S.load(saved,base,opt,scaler)
    h=next(base.parameters()).register_hook(lambda grad:torch.full_like(grad,torch.inf))
    try:result=R.step(base,model,opt,scaler,values,y,1,1,amp=False)
    finally:h.remove()
    assert result['skipped']==1 and scaler.get_scale()==64.
    S.compare(opt.state_dict(),saved['optimizer'],exact=True)
    for n,p in base.named_parameters():S.compare(p,saved['model'][n],exact=True)
    assert not R.step(base,model,opt,scaler,values,y,2,1,amp=False)['skipped']

def distributed_worker(rank,init_path,output):
    """Real CPU/Gloo coordinator test; NOT a substitute for A100/SyncBN admission."""
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,
        init_method=Path(init_path).as_uri(),timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(101);base=torch.nn.Linear(3,2)
        model=torch.nn.parallel.DistributedDataParallel(base)
        opt=Ranger(base.parameters());scaler=torch.amp.GradScaler('cpu',enabled=True,init_scale=128.)
        x=torch.ones(2,3)*(rank+1)
        def backward():
            opt.zero_grad(set_to_none=True);scaler.scale(model(x).square().mean()).backward();scaler.unscale_(opt)
        backward();assert R.optimizer_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==0
        before=copy.deepcopy(opt.state_dict());parameters=[p.detach().clone() for p in base.parameters()]
        backward()
        if rank==0:next(base.parameters()).grad[0,0]=torch.inf
        assert R.optimizer_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==1
        S.compare(opt.state_dict(),before,exact=True)
        for a,b in zip(base.parameters(),parameters):S.compare(a,b,exact=True)
        backward();assert R.optimizer_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==0
        result=R.root_call(lambda:dict(root='finished'),rank,2)
        assert result=={'root':'finished'}
        # Exercise the real shared-checkpoint writer with two distinct rank RNGs.
        from part_ev_depth_routing import engine as E
        R.seed_everything(301+rank)
        state=E.initial_state('routing');state.update(step=3,amp_skipped_steps=1)
        spec=dict(content_hash='gloo_fixture',runtime={})
        checkpoint=Path(output)/'last.pt'
        E.save(checkpoint,base,opt,scaler,state,spec,rank,2)
        with torch.no_grad():
            for p in base.parameters():p.zero_()
        restored,rng=E.restore(checkpoint,base,opt,scaler,spec,'routing',rank,2)
        assert restored['successful_updates']==2 and restored['train_batches_consumed']==3
        torch.rand(11+rank)
        S.restore_rank_state(base,rng)
        S.compare(S.capture_rank_state(base),rng,exact=True)
        packet=S.trusted_load(checkpoint)
        assert len(packet['rank_states'])==len(packet['rank_scalers'])==2
        assert not torch.equal(packet['rank_states'][0]['torch'],packet['rank_states'][1]['torch'])
        rejected=False
        try:R.all_call(lambda:(_ for _ in ()).throw(OSError('rank0')) if rank==0 else None,2)
        except RuntimeError:rejected=True
        assert rejected
        tokens=R.gather(R.state_digest((base.state_dict(),opt.state_dict(),scaler.state_dict())),2)
        assert len(set(tokens))==1
        (Path(output)/f'rank_{rank}.json').write_text(json.dumps(dict(passed=True,scale=scaler.get_scale(),lookahead=opt.step_counter)))
    finally:dist.destroy_process_group()

@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),reason='CPU/Gloo unavailable')
def test_real_two_process_one_rank_overflow_and_root_heartbeat(tmp_path):
    torch.multiprocessing.spawn(distributed_worker,args=(str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    a=json.loads((tmp_path/'rank_0.json').read_text());b=json.loads((tmp_path/'rank_1.json').read_text())
    assert a==b==dict(passed=True,scale=64.,lookahead=2)
