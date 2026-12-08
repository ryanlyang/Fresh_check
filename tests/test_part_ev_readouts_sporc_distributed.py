"""Real two-process CPU/Gloo tests; not CUDA/SyncBatchNorm admission."""
from contextvars import ContextVar
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
from part_ev_fullscale.optimizer import Ranger
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.mod=torch.nn.Module();self.mod.use_amp=False;self.mod.blocks=torch.nn.ModuleList()
        self.mod.fc=torch.nn.Linear(17,10);self.study_architecture='tracking'
    def forward(self,points,features,vectors,mask):return self.mod.fc(features.mean(-1))


def worker(rank,init_path,output):
    from part_ev_readouts_sporc.context import Context
    ctx=Context('origin');R=ctx.runtime;S=ctx.restart;E=ctx.engine
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=Path(init_path).as_uri(),timeout=timedelta(seconds=40))
    try:
        torch.manual_seed(101);base=Toy();model=torch.nn.parallel.DistributedDataParallel(base)
        opt=Ranger(base.parameters());scaler=torch.amp.GradScaler('cpu',enabled=True,init_scale=128.)
        raw=R.fixed_batch(4,7);xs,y=R.tensors(raw,torch.device('cpu'))
        state=E.initial_state()
        def backward():
            opt.zero_grad(set_to_none=True);scaler.scale(torch.nn.functional.cross_entropy(model(*xs),y)).backward();scaler.unscale_(opt)
        backward();assert R.optimizer_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==0
        before=deepcopy(opt.state_dict());weights=deepcopy(base.state_dict());backward()
        if rank==0:next(base.parameters()).grad[0,0]=torch.inf
        assert R.optimizer_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==1
        S.compare(opt.state_dict(),before,exact=True);S.compare(base.state_dict(),weights,exact=True)
        backward();assert R.optimizer_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==0
        state.update(step=3,successful_updates=2,amp_skipped_steps=1,train_batches_consumed=3)
        R.seed_everything(301+rank);generators={s:torch.Generator().manual_seed(123+rank).get_state() for s in ('train','val')}
        saved=S.snapshot(base,opt,scaler,state,{'fixture':'real_gloo'},loader_generators=generators,world=2)
        path=Path(output)/'shared.pt';R.root_call(lambda:atomic_torch_save(saved,path),rank,2)
        disk=R.all_call(lambda:trusted_load(path),2)
        S.restore(disk,base,opt,scaler,{'fixture':'real_gloo'},rank=rank,world=2,apply_rng=True)
        S.exact_loaded(disk,base,opt,scaler,state,{'fixture':'real_gloo'},generators,2)
        assert not torch.equal(saved['rank_states'][0]['rng']['torch'],saved['rank_states'][1]['rng']['torch'])
        key=ContextVar('native_backend',default=None);token=key.set('approved' if rank==0 else 'peer')
        try:assert R.root_call(key.get,rank,2)=='approved'
        finally:key.reset(token)
        from part_ev_readouts_sporc.model import coordinate_head
        head=torch.nn.Linear(2,2);coordinate_head(ctx,head)
        cell=head.forward.__closure__[head.forward.__code__.co_freevars.index('native_forward')]
        original=cell.cell_contents
        def fail(*a,**kw):
            if rank==0:raise FloatingPointError('Rank-local fit failed')
            return original(*a,**kw)
        cell.cell_contents=fail;caught=False
        try:head(torch.ones(1,2))
        except RuntimeError:caught=True
        assert R.agree(caught,torch.device('cpu'),2)
        cell.cell_contents=original;head.eval()
        root_pred=R.root_call(lambda:head(torch.ones(1,2)).detach().tolist(),rank,2)
        assert len(root_pred)==1  # Eval must not enter the training head gather.
        for kind in ('io','input'):
            caught=False
            try:
                if kind=='io':R.all_call(lambda:(_ for _ in ()).throw(OSError('root only')) if rank==0 else None,2)
                else:
                    bad=[v.clone() for v in xs]
                    if rank==0:bad[3][0]=0
                    R.input_health(bad,torch.device('cpu'),2)
            except (RuntimeError,ValueError):caught=True
            assert R.agree(caught,torch.device('cpu'),2)
        R.STOP=rank==0;assert R.stopping(torch.device('cpu'),2)
        result=dict(passed=True,scale=scaler.get_scale(),lookahead=opt.step_counter,rank_states=len(saved['rank_states']))
        (Path(output)/f'rank_{rank}.json').write_text(json.dumps(result))
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),reason='CPU/Gloo unavailable')
def test_real_rank_local_overflow_private_state_and_backend_heartbeat(tmp_path):
    try:dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')
    except RuntimeError as exc:
        if 'unsupported gloo device' in str(exc):pytest.skip('This CPU wheel advertises Gloo but has no usable transport device')
        raise
    torch.multiprocessing.spawn(worker,args=(str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    records=[json.loads((tmp_path/f'rank_{i}.json').read_text()) for i in range(2)]
    assert records[0]==records[1]==dict(passed=True,scale=64.,lookahead=2,rank_states=2)
