"""Real process coordination (CPU/Gloo), not CUDA/SyncBN admission."""
import copy
import json
from datetime import timedelta
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
from part_ev_fullscale.optimizer import Ranger

def distributed_worker(rank,init_path,output):
    """Real CPU/Gloo coordinator test; NOT a substitute for A100/SyncBN admission."""
    from part_ev_ideas_sporc.context import Context
    ctx=Context('transport');R,S,E=ctx.runtime,ctx.restart,ctx.engine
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
        R.seed_everything(301+rank)
        state=E.initial_state('candidate');state.update(step=3,amp_skipped_steps=1)
        spec=dict(content_hash='gloo_fixture',runtime={})
        checkpoint=Path(output)/'last.pt'
        E.save(checkpoint,base,opt,scaler,state,spec,rank,2)
        with torch.no_grad():
            for p in base.parameters():p.zero_()
        restored,rng=E.restore(checkpoint,base,opt,scaler,spec,'candidate',rank,2)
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


