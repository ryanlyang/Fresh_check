#!/usr/bin/env python3
"""Disposable fixed-input CE/Ranger scaling; never production admission."""
import argparse
from datetime import timedelta
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time


def policy():
    spec=importlib.util.spec_from_file_location('_gh_scaling_policy',Path(__file__).with_name('part_ev_relational_gh_scaling_policy.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def gather(value,world):
    import torch.distributed as dist
    if world==1:return [value]
    rows=[None]*world;dist.all_gather_object(rows,value);return rows


def agree(ok,device,world):
    import torch
    flag=torch.tensor(int(ok),device=device)
    if world>1:torch.distributed.all_reduce(flag,op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def state_hash(value):
    """Stable recursive hash of all model/Ranger state, not a checkpoint file."""
    import torch
    result=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy()
            result.update(str((a.shape,a.dtype)).encode());result.update(a.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda k:str(k)):result.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            result.update(str(len(x)).encode())
            for item in x:visit(item)
        else:result.update(repr(x).encode())
    visit(value);return result.hexdigest()


def coordinated_step(opt,scaler,parameters,device,world):
    """The existing SPORC joint-overflow policy, with no LR/batch scaling."""
    import torch
    grads=[p.grad for p in parameters if p.grad is not None]
    if not grads:raise ValueError('No gradients')
    healthy=agree(bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()),device,world)
    old=scaler.get_scale()
    if scaler.is_enabled():
        found=scaler._found_inf_per_device(opt)
        if not found:raise ValueError('Scaler must be unscaled before coordinated step')
        for value in found.values():value.fill_(0. if healthy else 1.)
    elif not healthy:raise FloatingPointError('Nonfinite unscaled gradients')
    scaler.step(opt);scaler.update();skipped=int(scaler.get_scale()<old)
    if skipped!=int(not healthy):raise ValueError('Joint overflow decision failed')
    records=gather((skipped,scaler.get_scale(),opt.step_counter),world)
    if len(set(records))!=1:raise ValueError('Scaler/Lookahead replicas diverged')
    return skipped


def step(base,model,opt,scaler,values,truth,index,world):
    import torch
    from part_ev_relational_template.config import recipe
    from part_ev_fullscale.protocol import learning_rate
    from part_ev_screen.precision import model_precision
    opt.zero_grad(set_to_none=True);base.train()
    for group in opt.param_groups:group['lr']=learning_rate(index,recipe())
    with model_precision(base,truth.device,training=True):
        logits=model(*values);loss=torch.nn.functional.cross_entropy(logits.float(),truth)
    if not agree(bool(loss.isfinite()),truth.device,world):raise FloatingPointError('Nonfinite CE')
    with torch.profiler.record_function('backward'):
        scaler.scale(loss).backward();scaler.unscale_(opt)
    with torch.profiler.record_function('optimizer'):
        skipped=coordinated_step(opt,scaler,list(base.parameters()),truth.device,world)
    return dict(attempt=index+1,loss=float(loss.detach()),skipped=skipped,scale=scaler.get_scale(),
        growth_tracker=scaler.state_dict().get('_growth_tracker',0),lookahead=opt.step_counter,
        learning_rate=opt.param_groups[0]['lr'])


def fresh(spec,device,world,case):
    import torch
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_fullscale.optimizer import build_optimizer
    from part_ev_relational_template import model as M,runtime as R,verification as V
    from part_ev_relational_template.config import recipe
    seed_everything(101);base=M.build_model(trim=False,checkpointed=True)
    initial=R.parameter_digest(base)
    if initial!=spec['initial_parameter_sha256']['candidate']:raise ValueError('Archived initializer changed')
    # Explicit active-route fixture: never saved or used to initialize production.
    seed_everything(101);V.activate(base)
    if case=='slack_extreme':
        with torch.no_grad():
            head=base.mod.relational_template
            head.delta_score.bias.fill_(100);head.target_logits[:,0]=100;head.target_logits[:,1:]=-100
    activated=R.parameter_digest(base)
    if world==2:
        base=torch.nn.SyncBatchNorm.convert_sync_batchnorm(base)
        if R.parameter_digest(base)!=activated:raise ValueError('SyncBN conversion changed state bytes')
        norms=[m for m in base.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
        if not norms or not all(isinstance(m,torch.nn.SyncBatchNorm) for m in norms):raise ValueError('Incomplete SyncBN conversion')
    base=base.to(device)
    model=base if world==1 else torch.nn.parallel.DistributedDataParallel(base,device_ids=[device.index],
        output_device=device.index,find_unused_parameters=False,gradient_as_bucket_view=True)
    opt=build_optimizer(base,recipe());scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda')
    return base,model,opt,scaler,dict(initial_sha256=initial,activated_sha256=activated)


def gradient_probe(spec,device,rank,world):
    """FP32 full-model DDP/global-mean check in eval mode, including active routes."""
    import torch
    from part_ev_relational_template import model as M,runtime as R,verification as V
    base,ddp,opt,scaler,identity=fresh(spec,device,world,'ordinary')
    reference=M.build_model(trim=False,checkpointed=False).to(device)
    reference.load_state_dict(base.state_dict());reference.eval();base.eval();records=[];active=set()
    for n in (3,7):
        values,truth=R.tensors(R.fixed_batch(8,n),device);reference.zero_grad(set_to_none=True)
        expected=reference(*values);torch.nn.functional.cross_entropy(expected.float(),truth).backward()
        ddp.zero_grad(set_to_none=True);local=[v.chunk(world)[rank] for v in values]
        observed=ddp(*local);torch.nn.functional.cross_entropy(observed.float(),truth.chunk(world)[rank]).backward()
        gradients={}
        for (name,p),(other,q) in zip(base.named_parameters(),reference.named_parameters()):
            if name!=other or p.grad is None or q.grad is None:raise ValueError('Disconnected/mismatched gradient: '+name)
            gradients[name]=V.comparison(p.grad,q.grad,1e-3,2e-4)
            if bool(p.grad.count_nonzero()):active.add(name)
        records.append(dict(n=n,value=V.comparison(observed,expected.chunk(world)[rank],2e-4,2e-5),gradients=gradients))
    union=set().union(*(set(x) for x in gather(sorted(active),world)))
    if union!=set(dict(base.named_parameters())):raise ValueError('Distributed active-gradient union incomplete')
    del base,ddp,opt,scaler,reference;gc.collect();torch.cuda.empty_cache()
    return dict(passed=True,identity=identity,cases=records,active_tensors=len(union),optimizer_updates=0)


def normalization_probe(device,rank,world):
    import torch
    from part_ev_relational_template.verification import comparison
    if world==1:return dict(applicable=False,normalization='native_BatchNorm')
    rng=torch.Generator().manual_seed(334)
    all_x=torch.randn(8,4,7,generator=rng).to(device).requires_grad_()
    weights=torch.randn(8,4,7,generator=rng).to(device)
    native=torch.nn.BatchNorm1d(4).to(device);sync=torch.nn.SyncBatchNorm(4).to(device)
    sync.load_state_dict(native.state_dict());expected=native(all_x);(expected*weights).sum().backward()
    start,stop=((0,3) if rank==0 else (3,8))
    local=all_x.detach()[start:stop].clone().requires_grad_();observed=sync(local)
    (observed*weights[start:stop]).sum().backward()
    for parameter in sync.parameters():torch.distributed.all_reduce(parameter.grad)
    pairs=dict(value=(observed,expected[start:stop]),input_gradient=(local.grad,all_x.grad[start:stop]),
        weight_gradient=(sync.weight.grad,native.weight.grad),bias_gradient=(sync.bias.grad,native.bias.grad),
        running_mean=(sync.running_mean,native.running_mean),running_var=(sync.running_var,native.running_var))
    return dict(passed=True,unequal_population=[3,5],witnesses={k:comparison(a,b,1e-4,1e-5) for k,(a,b) in pairs.items()})


def overflow_probe(device,rank,world):
    import torch
    from part_ev_fullscale.optimizer import Ranger
    torch.manual_seed(101);base=torch.nn.Linear(3,2).to(device)
    model=base if world==1 else torch.nn.parallel.DistributedDataParallel(base,device_ids=[device.index])
    opt=Ranger(base.parameters());scaler=torch.amp.GradScaler(device.type)
    # Establish real optimizer state before testing a rank-local overflow.
    records=[]
    for index in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.float16):
            logits=model(torch.ones(4,3,device=device))
            loss=torch.nn.functional.cross_entropy(logits.float(),torch.arange(4,device=device)%2)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        before=state_hash(dict(model=base.state_dict(),optimizer=opt.state_dict()))
        if index==1 and rank==0:next(base.parameters()).grad.fill_(float('inf'))
        skipped=coordinated_step(opt,scaler,list(base.parameters()),device,world)
        if index==0 and skipped:raise ValueError('Settled tiny overflow fixture skipped')
        if index==1 and (not skipped or before!=state_hash(dict(model=base.state_dict(),optimizer=opt.state_dict()))):
            raise ValueError('Joint overflow changed model/Ranger state')
        records.append(dict(skipped=skipped,scale=scaler.get_scale(),lookahead=opt.step_counter))
    return dict(passed=True,records=records,injected_rank=0)


def profile_summary(prof):
    """Keep all aggregate operators, bounded JSON; never add overlapping scopes."""
    rows=[]
    for event in prof.key_averages():
        rows.append(dict(name=event.key,calls=event.count,cpu_us=event.cpu_time_total,
            self_cpu_us=event.self_cpu_time_total,device_us=event.device_time_total,
            self_device_us=event.self_device_time_total,device_type=str(event.device_type)))
    return dict(operators=rows,events=len(prof.events()),
        note='Inclusive ranges overlap. CPU/self-device summaries are separate; profiling is outside timing windows.')


def summarize(rows,world):
    P=policy();declaration=P.DECLARATION
    P.require(len(rows)==world and [r['rank'] for r in rows]==list(range(world)), 'Missing/duplicate rank evidence')
    for r in rows:
        P.require(r['world']==world and r['diagnostic_complete'] is True and r['authorizes_training'] is False
            and r['declaration_sha256']==P.digest(declaration) and r['evidence_sha256']==rows[0]['evidence_sha256']
            and [c['case'] for c in r['cases']]==list(P.CASES),'Incomplete/mismatched diagnostic evidence')
    cases=[]
    for i,case in enumerate(P.CASES):
        evidence=[r['cases'][i] for r in rows];reference=evidence[0];times=[]
        for r in evidence:
            P.require(r['global_input_sha256']==reference['global_input_sha256']
                and r['identity']==reference['identity'] and r['local_events']==512//world and r['particles']==128,
                'Fixed workload/replicas changed')
            P.require([w['steps'] for w in r['windows']]==declaration['windows'],'Incomplete timing windows')
            for w in r['windows']:
                P.require(math.isfinite(w['seconds']) and w['seconds']>0,'Malformed timing')
                times.append(w['seconds']/w['steps'])
        cases.append(dict(case=case,global_input_sha256=reference['global_input_sha256'],
            activated_sha256=reference['identity']['activated_sha256'],seconds_per_attempt=max(times)))
    return dict(schema=P.SCHEMA,diagnostic_complete=True,authorizes_training=False,world=world,
        evidence_sha256=rows[0]['evidence_sha256'],declaration_sha256=rows[0]['declaration_sha256'],
        peers=rows[0]['peers'],cases=cases,
        scope='Synthetic active-model fixed 512x128 CE/Ranger compute only; no loader/validation/I/O projection')


def compare_baseline(prior,summary):
    P=policy()
    P.require(prior['diagnostic_complete'] is True and prior['world']==1 and prior['authorizes_training'] is False
        and summary['world']==2 and [c['case'] for c in prior['cases']]==list(P.CASES)
        and all(prior[k]==summary[k] for k in ('schema','evidence_sha256','declaration_sha256')),'Baseline identity mismatch')
    for base,candidate in zip(prior['cases'],summary['cases']):
        P.require(all(base[k]==candidate[k] for k in ('case','global_input_sha256','activated_sha256'))
            and math.isfinite(base['seconds_per_attempt']) and base['seconds_per_attempt']>0,'Baseline workload/timing mismatch')
        candidate['compute_speedup']=base['seconds_per_attempt']/candidate['seconds_per_attempt']


def run_case(spec,device,rank,world,case,declaration):
    import torch
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_relational_template import runtime as R,benchmark as B
    from part_ev_screen.data import batch_fingerprint
    raw=R.fixed_batch(512,128) if case=='ordinary' else B.stress_batch(case)
    full_hash=batch_fingerprint(raw);start=rank*(512//world);stop=(rank+1)*(512//world)
    local=({k:v[start:stop] for k,v in raw[0].items()},{k:v[start:stop] for k,v in raw[1].items()}, {})
    values,truth=R.tensors(local,device);R.input_health(values,truth)
    base,model,opt,scaler,identity=fresh(spec,device,world,case);seed_everything(101+rank)
    torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device);history=[];index=0
    def perform():
        nonlocal index
        row=step(base,model,opt,scaler,values,truth,index,world);index+=1;history.append(row)
    for _ in range(declaration['warmup']):perform()
    if any(r['skipped'] for r in history[-3:]):raise ValueError('Unsettled warmup; timing withheld')
    windows=[]
    for count in declaration['windows']:
        if world>1:torch.distributed.barrier()
        torch.cuda.synchronize(device);begin=time.monotonic()
        for _ in range(count):perform()
        torch.cuda.synchronize(device);seconds=time.monotonic()-begin
        windows.append(dict(steps=count,seconds=seconds))
    if any(r['skipped'] for r in history[declaration['warmup']:]):raise ValueError('Measured attempts skipped; scaling withheld')
    peaks=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
    if peaks['reserved']>.9*torch.cuda.get_device_properties(device).total_memory:raise ValueError('Diagnostic exceeds 90% GPU memory')
    profile=None
    if case in declaration['profile_cases']:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,with_stack=False,profile_memory=False) as prof:perform();torch.cuda.synchronize(device)
        profile=profile_summary(prof)
        if history[-1]['skipped']:raise ValueError('Profiled attempt skipped')
    identity.update(final_model_sha256=R.parameter_digest(base),final_optimizer_sha256=state_hash(opt.state_dict()),
        final_scaler=scaler.state_dict(),attempts=index,successful_updates=sum(not r['skipped'] for r in history))
    replicas=gather(identity,world)
    if any(r!=replicas[0] for r in replicas):raise ValueError('Model/Ranger/scaler replicas disagree')
    row=dict(case=case,identity=identity,global_input_sha256=full_hash,local_input_sha256=batch_fingerprint(local),
        local_events=len(truth),particles=128,windows=windows,history=history,peak_bytes=peaks,profile=profile)
    del base,model,opt,scaler,values,truth;gc.collect();torch.cuda.empty_cache()
    return row


def setup(world,rank,launch):
    import torch
    P=policy()
    P.require(platform.system()=='Linux' and platform.machine()=='aarch64','Linux aarch64 required')
    P.require(Path(sys.executable).resolve()==Path(launch['python']).resolve(),'Recorded interpreter required')
    P.require(int(os.environ['SLURM_NTASKS'])==world and int(os.environ['SLURM_LOCALID'])==0
        and int(os.environ['SLURM_JOB_NUM_NODES'])==world,'One task and GH200 per node required')
    P.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one visible GH200 per rank required')
    P.require(not any(k.startswith(('NCCL_','TORCH_NCCL_')) for k in os.environ),'No NCCL transport overrides')
    torch.cuda.set_device(0);device=torch.device('cuda',0);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    props=torch.cuda.get_device_properties(device)
    P.require('GH200' in props.name and torch.cuda.get_device_capability(device)==(9,0),'Actual GH200 required')
    if world>1:
        P.require(torch.distributed.is_nccl_available(),'NCCL backend unavailable')
        address=os.environ['MASTER_ADDR'];port=int(os.environ['MASTER_PORT'])
        torch.distributed.init_process_group('nccl',init_method=f'tcp://{address}:{port}',rank=rank,world_size=world,timeout=timedelta(minutes=5))
    gpu=dict(name=props.name,capability=[9,0],memory=props.total_memory,
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        nccl=list(torch.cuda.nccl.version()) if torch.distributed.is_nccl_available() else None)
    peers=gather(dict(rank=rank,hostname=socket.gethostname(),local_rank=0,gpu=gpu),world)
    P.require(len({r['hostname'] for r in peers})==world and all(r['gpu']==gpu for r in peers),'Distinct nodes with matching GPUs/runtime required')
    if world>1:
        marker=torch.tensor(rank+1.,device=device);torch.distributed.all_reduce(marker)
        P.require(marker.item()==3.,'Actual cross-node collective failed')
    return device,peers


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--world',type=int,choices=(1,2),required=True);args=parser.parse_args(argv)
    P=policy();identity=P.authenticate(args.campaign);out=args.output.resolve(strict=True)
    request=json.loads((out/'request.json').read_text());rank=int(os.environ['SLURM_PROCID']);world=args.world
    P.require(0<=rank<world and request['evidence_sha256']==identity['evidence_sha256']
        and request['declaration']==P.DECLARATION and request['output']==str(out)
        and request['campaign']==str(identity['campaign']) and request['authorizes_training'] is False
        and request['production_submission'] is False,'Diagnostic declaration/evidence changed')
    sys.path.insert(0,str(identity['source']))
    from part_ev_relational_template import protocol as original
    original.load_launch(args.campaign,worker=True)
    P.require(original.runtime_environment()==identity['spec']['environment'],'Archived runtime environment changed')
    import torch
    row=dict(schema=P.SCHEMA,world=world,rank=rank,diagnostic_complete=False,authorizes_training=False,
        independent_test_opened=False,root_data_opened=False,checkpoint_payloads_opened=False,
        evidence_sha256=identity['evidence_sha256'],declaration_sha256=P.digest(P.DECLARATION),cases=[])
    try:
        device,peers=setup(world,rank,identity['launch']);row['peers']=peers
        row['gradients']=gradient_probe(identity['spec'],device,rank,world)
        row['normalization']=normalization_probe(device,rank,world)
        row['joint_overflow']=overflow_probe(device,rank,world)
        for case in P.CASES:
            row['cases'].append(run_case(identity['spec'],device,rank,world,case,P.DECLARATION))
            print(json.dumps(dict(rank=rank,world=world,completed_case=case,authorizes_training=False)),flush=True)
        P.require(P.authenticate(args.campaign)['evidence_sha256']==identity['evidence_sha256'],'Archived evidence changed during diagnostic')
        row['diagnostic_complete']=True
    except Exception as exc:
        row['error']=type(exc).__name__+': '+str(exc)
        P.write_new(out/f'world_{world}_rank_{rank}.json',row)
        raise
    else:
        P.write_new(out/f'world_{world}_rank_{rank}.json',row)
        rows=gather(row,world)
        if rank==0:
            summary=summarize(rows,world)
            if world==2:
                prior=json.loads((out/'world_1_summary.json').read_text())
                compare_baseline(prior,summary)
            P.write_new(out/f'world_{world}_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
    return 0


if __name__=='__main__':raise SystemExit(main())
