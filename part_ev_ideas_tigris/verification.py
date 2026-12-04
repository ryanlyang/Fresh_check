"""Unchanged component math, native-BN integration and single-GH200 runtime proofs."""
import copy
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from part_ev_screen.precision import model_precision


def create(ctx):
    R,S,V=ctx.runtime,ctx.restart,ctx.local_verification
    from part_ev_ideas_sporc.verification import create as native_proofs
    # Read-only reuse of its fixed/restored identity primitive, not its DDP gates.
    fixed=native_proofs(ctx)
    def source_arm(arm):
        if arm not in ctx.config.COUNTS:raise ValueError('Unknown arm')
        return 'control' if arm=='control' else ctx.config.source_arm

    def initial_identity(device,rank,world,*,amp=False):
        if rank!=0 or world!=1:raise ValueError('Single-GH200 identity required')
        if ctx.config.method=='routing':return fixed.initial_identity(device,rank,world,amp=amp)
        # Different classifiers: common-z/native-feature gradients, NOT logits.
        return V.initial_identity(device,rank,world,amp=amp)

    def active_parity(arm,device,rank,world,*,amp=False,diagnostic_directory=None):
        if rank!=0 or world!=1:raise ValueError('Single-GH200 active reference required')
        if ctx.config.method=='modes':
            from .active_probe import run
            return run(ctx,arm,device,rank,world,amp=amp,directory=diagnostic_directory)
        return V.active_parity(source_arm(arm),device,rank,world,amp=amp)

    def learning(arm,device,rank,world):
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        before={n:p.detach().clone() for n,p in base.named_parameters() if ctx.model.head_key(n)}
        initial_scale=scaler.get_scale();initial_lookahead=opt.step_counter;history=[];successes=0
        for attempt in range(32):
            values,y=R.tensors(R.fixed_batch(8,7+attempt%3),device)
            result=R.step(base,model,opt,scaler,values,y,attempt,world)
            history.append(dict(attempt=attempt+1,**{k:v for k,v in result.items() if k not in ('precision','mechanism')}))
            successes+=1-result['skipped']
            if successes==16:break
        if successes!=16:raise ValueError('Sixteen successful Ranger updates not reached within 32 attempts')
        changes={n:float((p.detach()-before[n]).norm()) for n,p in base.named_parameters() if n in before}
        directions=[]
        if arm=='candidate':
            if not changes or not all(v>0 for v in changes.values()):raise ValueError('A new parameter failed to learn')
            params=dict(base.named_parameters())
            if ctx.config.method=='routing':
                for n,value in before.items():
                    change=params[n].detach()-value
                    if n.endswith(('identities','priors')) and not (change.reshape(change.shape[0],-1).norm(dim=-1)>0).all():
                        raise ValueError('Some group/head identity or prior row did not learn')
            else:
                from part_ev_modes.head import direction
                delta=direction(base.mod.fc.prototypes.detach())[0]-direction(before['mod.fc.prototypes'])[0]
                directions=delta.norm(dim=-1).cpu().tolist()
                if not (delta.norm(dim=-1)>0).all():raise ValueError('Some prototype directions failed to move')
        return base,model,opt,scaler,dict(passed=True,successful_updates=16,attempts=len(history),skips=len(history)-16,
            history=history,initial_scale=initial_scale,initial_lookahead=initial_lookahead,
            changes=changes,direction_changes=directions,lookahead_crossed=True)

    def single_device(arm,device):
        base,model,opt,scaler=R.fresh(arm,device,1,trim=False);V.activate(base)
        if model is not base or any(isinstance(m,torch.nn.SyncBatchNorm) for m in base.modules()):
            raise ValueError('Native single-GH200 BatchNorm required')
        for particles in (1,9):
            values,y=R.tensors(R.fixed_batch(8,particles),device)
            R.step(base,model,opt,scaler,values,y,0,1,amp=False)
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in base.parameters()):
                raise ValueError('Degenerate singleton/variable-length graph disconnected')
        return dict(passed=True,world_size=1,global_events=8,native_batchnorm=True,ddp=False,
            fp32=True,one_particle=True,variable_lengths=True)

    def rejection(arm,device,rank,world):
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        for invalid in ('empty','nonfinite'):
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
            if rank==0:
                if invalid=='empty':xs[-1][0]=False
                else:xs[1][0,0,0]=torch.nan
            caught=False
            try:R.step(base,model,opt,scaler,xs,y,0,world)
            except (ValueError,FloatingPointError):caught=True
            if not R.agree(caught,device,world):raise ValueError('Rank-local invalid input not rejected coherently')
        if ctx.config.method=='modes' and arm=='candidate':
            for bad in ('zero','nonfinite'):
                head,_,_,_=R.fresh(arm,device,1,trim=False)
                xs,_=R.tensors(R.fixed_batch(8,7),device)
                with torch.no_grad():head.mod.fc.prototypes[0,0].fill_(0. if bad=='zero' else float('nan'))
                try:
                    with model_precision(head,device,training=False):pred=head(*xs)
                except FloatingPointError:pass
                else:
                    if torch.isfinite(pred).all():raise ValueError('Degenerate mode head not rejected')
        xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device);settled=0
        for attempt in range(32):
            result=R.step(base,model,opt,scaler,xs,y,attempt,world);settled=settled+1 if not result['skipped'] else 0
            if settled==2:break
        if settled!=2:raise ValueError('Overflow probe failed to settle')
        saved=copy.deepcopy(opt.state_dict());parameters=[p.detach().clone() for p in base.parameters()]
        opt.zero_grad(set_to_none=True)
        with model_precision(base,device,training=True):loss=F.cross_entropy(model(*xs).float(),y)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        if rank==0:next(p for p in base.parameters() if p.grad is not None).grad.view(-1)[0]=torch.inf
        if R.optimizer_step(opt,scaler,list(base.parameters()),device,world)!=1:raise ValueError('Controlled overflow did not skip')
        S.compare(opt.state_dict(),saved,exact=True)
        for actual,expected in zip(base.parameters(),parameters):S.compare(actual,expected,exact=True)
        if R.step(base,model,opt,scaler,xs,y,3,world)['skipped']:raise ValueError('Finite update after controlled overflow failed')
        caught=False
        try:R.all_call(lambda:(_ for _ in ()).throw(OSError('rank-local fixture')) if rank==0 else None,world)
        except RuntimeError:caught=True
        if not R.agree(caught,device,world):raise ValueError('Rank-local I/O not propagated')
        previous=R.STOP
        try:
            R.STOP=rank==0
            if not R.stopping(device,world):raise ValueError('Rank-local stop not coordinated')
        finally:R.STOP=previous
        return dict(passed=True,empty_input=True,nonfinite=True,rank_local_io=True,stop=True,
            degenerate_head=ctx.config.method=='modes' and arm=='candidate',
            overflow=dict(tested=True,passed=True,successful_after=True,rank_local=True))


    def components(device):
        result={'math_oracle':V.oracle(device)}
        if ctx.config.method=='routing':result['history']=V.history(device)
        for amp,label in ((False,'fp32'),(True,'amp')):
            result['boundaries_'+label]=V.boundaries(device,0,1,amp=amp)
            if ctx.config.method=='routing':result['source_trace_'+label]=V.source_trace(device,0,1,amp=amp)
        if any(row.get('passed') is not True for row in result.values()):raise ValueError('Incomplete method proofs')
        name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'
        return dict(passed=True,device='GH200' if 'GH200' in name else name,native_batchnorm=True,checks=result)

    exports=locals()
    return SimpleNamespace(**{n:exports[n] for n in ('initial_identity','active_parity','learning','rejection','single_device','components')})

