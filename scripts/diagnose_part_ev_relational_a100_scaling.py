#!/usr/bin/env python3
"""Same-host compiled 2/4-A100 benchmark; never production admission."""
import argparse
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time


def local(name):
    spec=importlib.util.spec_from_file_location('_compiled_worker_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


P=local('part_ev_relational_a100_scaling_policy')
E=local('diagnose_part_ev_relational_solver_efficiency')
D=E.D
X=E.X
K=local('part_ev_relational_a100_compiler')


def fresh(spec,device,world,case):
    """Original seed/activation/finite solver; SyncBN on every distributed rank."""
    import torch
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_fullscale.optimizer import build_optimizer
    from part_ev_relational_template import model as M,runtime as R,verification as V
    from part_ev_relational_template.config import recipe
    P.require(world in (1,2,4),'Only local qualification or declared worlds')
    seed_everything(101);base=M.build_model(trim=False,checkpointed=True)
    initial=R.parameter_digest(base)
    P.require(initial==spec['initial_parameter_sha256']['candidate'],'Archived initializer changed')
    seed_everything(101);V.activate(base)
    if case=='slack_extreme':
        with torch.no_grad():
            head=base.mod.relational_template
            head.delta_score.bias.fill_(100);head.target_logits[:,0]=100;head.target_logits[:,1:]=-100
    activated=R.parameter_digest(base)
    if world>1:
        base=torch.nn.SyncBatchNorm.convert_sync_batchnorm(base)
        P.require(R.parameter_digest(base)==activated,'SyncBN conversion changed state bytes')
        norms=[m for m in base.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
        P.require(norms and all(isinstance(m,torch.nn.SyncBatchNorm) for m in norms),'Incomplete SyncBN conversion')
    base=base.to(device);kwargs=dict(find_unused_parameters=False,gradient_as_bucket_view=True)
    if device.type=='cuda':kwargs.update(device_ids=[device.index],output_device=device.index)
    model=base if world==1 else torch.nn.parallel.DistributedDataParallel(base,**kwargs)
    opt=build_optimizer(base,recipe());scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda')
    return base,model,opt,scaler,dict(initial_sha256=initial,activated_sha256=activated)


def normalization_probe(device,rank,world):
    import torch
    from part_ev_relational_template.verification import comparison
    populations=P.POPULATIONS[str(world)];start=sum(populations[:rank]);stop=start+populations[rank]
    rng=torch.Generator().manual_seed(334)
    all_x=torch.randn(8,4,7,generator=rng).to(device).requires_grad_()
    weights=torch.randn(8,4,7,generator=rng).to(device)
    native=torch.nn.BatchNorm1d(4).to(device);sync=torch.nn.SyncBatchNorm(4).to(device)
    sync.load_state_dict(native.state_dict());expected=native(all_x);(expected*weights).sum().backward()
    local=all_x.detach()[start:stop].clone().requires_grad_();observed=sync(local)
    (observed*weights[start:stop]).sum().backward()
    for parameter in sync.parameters():torch.distributed.all_reduce(parameter.grad)
    pairs=dict(value=(observed,expected[start:stop]),input_gradient=(local.grad,all_x.grad[start:stop]),
        weight_gradient=(sync.weight.grad,native.weight.grad),bias_gradient=(sync.bias.grad,native.bias.grad),
        running_mean=(sync.running_mean,native.running_mean),running_var=(sync.running_var,native.running_var))
    return dict(passed=True,unequal_population=populations,
        witnesses={k:comparison(a,b,1e-4,1e-5) for k,(a,b) in pairs.items()})


def validate_peers(peers,world):
    P.require(world in (2,4) and len(peers)==world and [a['rank'] for a in peers]==list(range(world)),
        'Incomplete rank topology')
    P.require(len({a['hostname'] for a in peers})==1 and [a['local_rank'] for a in peers]==list(range(world))
        and len({a['job_id'] for a in peers})==1 and str(peers[0]['job_id']).isdigit(),'Same-host allocation required')
    visible=peers[0]['visible_gpu_uuids']
    P.require(len(visible)==4 and len(set(visible))==4 and all(visible),'Four distinct visible GPU identities required')
    P.require([a['uuid'] for a in peers]==visible[:world] and all(a['visible_gpu_uuids']==visible for a in peers),
        'Rank/GPU mapping changed')
    gpu=peers[0]['gpu']
    P.require('A100' in gpu['name'] and gpu['capability']==[8,0] and P.positive(gpu['memory'])
        and all(a['gpu']==gpu for a in peers),'Actual matching A100 GPUs/runtime required')


def setup(world,rank,launch):
    from datetime import timedelta
    import platform
    import socket
    import subprocess
    import torch
    P.require(platform.system()=='Linux' and platform.machine()=='x86_64','Linux x86_64 SPORC required')
    P.require(Path(sys.executable).resolve()==Path(launch['python']).resolve(),'Recorded interpreter required')
    P.require(world in (2,4) and 0<=rank<world and int(os.environ['WORLD_SIZE'])==world
        and int(os.environ['LOCAL_WORLD_SIZE'])==world and int(os.environ['LOCAL_RANK'])==rank
        and int(os.environ['SLURM_NTASKS'])==1 and int(os.environ['SLURM_JOB_NUM_NODES'])==1,
        'One-node torchrun rank layout required')
    P.require(torch.cuda.is_available() and torch.cuda.device_count()==4,'Four visible allocated GPUs required for both arms')
    P.validate_nccl_environment(os.environ)
    torch.cuda.set_device(rank);device=torch.device('cuda',rank);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    properties=[torch.cuda.get_device_properties(i) for i in range(4)]
    P.require(all('A100' in p.name and torch.cuda.get_device_capability(i)==(8,0) for i,p in enumerate(properties)),
        'Actual four-A100 allocation required')
    uuids=[str(getattr(p,'uuid','')) for p in properties]
    P.require(all(uuids) and len(set(uuids))==4,'Actual CUDA device UUIDs required')
    P.require(torch.distributed.is_nccl_available(),'Actual NCCL backend required')
    torch.distributed.init_process_group('nccl',init_method='env://',rank=rank,world_size=world,timeout=timedelta(minutes=5))
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True)
    drivers=sorted(set(driver.split()));P.require(len(drivers)==1,'Driver identities differ')
    props=properties[rank]
    gpu=dict(name=props.name,capability=[8,0],memory=props.total_memory,driver=drivers[0],torch=torch.__version__,
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),nccl=list(torch.cuda.nccl.version()))
    peers=D.gather(dict(rank=rank,local_rank=rank,hostname=socket.gethostname(),job_id=os.environ['SLURM_JOB_ID'],
        uuid=uuids[rank],visible_gpu_uuids=uuids,gpu=gpu),world)
    validate_peers(peers,world)
    marker=torch.tensor(rank+1.,device=device);torch.distributed.all_reduce(marker)
    P.require(marker.item()==world*(world+1)/2,'Actual same-node collective failed')
    return device,peers


def publish_comparison(output,prior,current):
    compare_baseline(prior,current)
    cases=[dict(case=a['case'],two_A100_seconds_per_attempt=a['seconds_per_attempt'],
        four_A100_seconds_per_attempt=b['seconds_per_attempt'],compute_speedup=b['compute_speedup'])
        for a,b in zip(prior['cases'],current['cases'])]
    row=dict(schema=P.SCHEMA,diagnostic_complete=True,authorizes_training=False,production_submission=False,
        evidence_sha256=current['evidence_sha256'],diagnostic_sha256=current['diagnostic_sha256'],
        summary_files={str(w):dict(file=f'world_{w}_summary.json',sha256=P.sha(output/f'world_{w}_summary.json')) for w in (2,4)},
        cases=cases,conditional_projections={'2':prior['conditional_projection'],'4':current['conditional_projection']},
        cost_anchor=current['cost_anchor'],scope=current['scope'],
        note='Measured compute speedups; full-training projections reuse historical two-A100 overheads. No production admission.')
    P.write_new(output/'comparison.json',row)
    return row


def configure_caches(output,world,rank):
    P.require(world in (2,4) and 0<=rank<world,'Invalid compiled diagnostic rank')
    root=Path(output)/'compiler_cache'/f'world_{world}'/f'rank_{rank}'
    result=dict(TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'),TRITON_CACHE_DIR=str(root/'triton'))
    os.environ.update(result)
    return result


def gradient_probe(spec,device,rank,world,execution,records=None):
    """Eager global reference versus compiled checkpointed local/DDP computation."""
    import torch
    from part_ev_relational_template import model as M,runtime as R,verification as V,matching
    from part_ev_screen.precision import model_precision
    records=[] if records is None else records;active=set();execution.phase='qualification'
    for amp in (False,True):
        for n in (3,7):
            record=dict(amp=amp,n=n,passed=False);records.append(record)
            base,ddp,opt,scaler,identity=D.fresh(spec,device,world,'ordinary')
            reference=M.build_model(trim=False,checkpointed=False).to(device)
            reference.load_state_dict(base.state_dict());reference.eval();base.eval()
            values,truth=R.tensors(R.fixed_batch(8,n),device)
            with model_precision(reference,device,training=amp):
                expected=reference(*values);loss=torch.nn.functional.cross_entropy(expected.float(),truth)
            loss.backward();local_values=[v.chunk(world)[rank] for v in values]
            with X.overlay(matching,execution):
                with model_precision(base,device,training=amp):
                    actual=ddp(*local_values)
                    torch.nn.functional.cross_entropy(actual.float(),truth.chunk(world)[rank]).backward()
            vr,va=(2e-3,2e-3) if amp else (2e-4,2e-5)
            gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
            gradients={}
            for (name,a),(other,b) in zip(base.named_parameters(),reference.named_parameters()):
                P.require(name==other and a.grad is not None and b.grad is not None,'Disconnected/mismatched compiled DDP gradient')
                gradients[name]=V.comparison(a.grad,b.grad,gr,ga)
                if bool(a.grad.count_nonzero()):active.add(name)
            P.require(len(gradients)==309,'All 309 compiled DDP gradients required')
            record.update(passed=True,identity=identity,gradient_tensors=len(gradients),gradients=gradients,
                value=V.comparison(actual,expected.chunk(world)[rank],vr,va),optimizer_updates=0)
            names=set(dict(base.named_parameters()))
            del reference,base,ddp,opt,scaler,values,truth,expected,actual,loss,local_values
            gc.collect();torch.cuda.empty_cache()
    union=set().union(*(set(a) for a in D.gather(sorted(active),world)))
    P.require(union==names,'Compiled distributed active-gradient union incomplete')
    return dict(passed=True,active_tensors=len(union),cases=records,optimizer_updates=0)


def final_health(base,opt,scaler,device,world):
    """Outside timing: also reject a nonfinite state produced by the final update."""
    from part_ev_relational_template.runtime import finite_state
    row=dict(model_finite=finite_state(base.state_dict()),optimizer_finite=finite_state(opt.state_dict()),
        scaler_finite=finite_state(scaler.state_dict()))
    P.require(D.agree(all(row.values()),device,world),'Nonfinite final model/buffers/Ranger/scaler state')
    return dict(row,passed=True)


def run_case(spec,device,rank,world,case,execution,output):
    import torch
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_relational_template import runtime as R,benchmark as B,matching
    from part_ev_screen.data import batch_fingerprint
    raw=R.fixed_batch(512,128) if case=='ordinary' else B.stress_batch(case)
    full_hash=batch_fingerprint(raw);start=rank*(512//world);stop=(rank+1)*(512//world)
    batch=({k:v[start:stop] for k,v in raw[0].items()},{k:v[start:stop] for k,v in raw[1].items()}, {})
    values,truth=R.tensors(batch,device);R.input_health(values,truth)
    base,model,opt,scaler,identity=D.fresh(spec,device,world,case);seed_everything(101+rank)
    history=[];windows=[];execution.phase='warmup';torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device);begin=time.monotonic();calls_before=execution.calls
    try:
        with X.overlay(matching,execution):
            def perform():history.append(D.step(base,model,opt,scaler,values,truth,len(history),world))
            for _ in range(P.DECLARATION['warmup']):perform()
            P.require(not any(h['skipped'] for h in history[-3:]),'Unsettled compiled warmup; timing withheld')
            torch.cuda.synchronize(device);warmup=time.monotonic()-begin;E.space(output)
            graphs=len(execution.graphs);execution.phase='measured'
            for count in P.DECLARATION['windows']:
                if world>1:torch.distributed.barrier()
                torch.cuda.synchronize(device);begin=time.monotonic()
                for _ in range(count):perform()
                torch.cuda.synchronize(device);windows.append(dict(steps=count,seconds=time.monotonic()-begin))
                P.require(len(execution.graphs)==graphs,'Compilation inside a measured window')
                E.space(output)
            P.require(not any(h['skipped'] for h in history[10:]),'Measured optimizer skip; timing withheld')
            peaks=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
            P.require(peaks['reserved']<=.9*torch.cuda.get_device_properties(device).total_memory,'Original GPU memory bound exceeded')
            profile=None
            if case in P.DECLARATION['profile_cases']:
                execution.phase='profile'
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False,with_stack=False,profile_memory=False) as prof:
                    perform();torch.cuda.synchronize(device)
                P.require(len(execution.graphs)==graphs and not history[-1]['skipped'],'Profile compilation or optimizer skip')
                profile=D.profile_summary(prof)
            P.require(execution.calls>calls_before and graphs>0,'Case did not use the compiled solver')
        healthy=final_health(base,opt,scaler,device,world)
        identity.update(final_model_sha256=R.parameter_digest(base),final_optimizer_sha256=D.state_hash(opt.state_dict()),
            final_scaler=scaler.state_dict(),attempts=len(history),successful_updates=sum(not h['skipped'] for h in history))
        peers=D.gather(identity,world)
        P.require(all(peer==identity for peer in peers),'Compiled model/Ranger/scaler replicas disagree')
        return dict(case=case,identity=identity,global_input_sha256=full_hash,local_input_sha256=batch_fingerprint(batch),
            local_events=len(truth),particles=128,windows=windows,history=history,peak_bytes=peaks,profile=profile,final_numerical_health=healthy,
            warmup_and_possible_compile_seconds=warmup,compiled_blocks=execution.calls-calls_before,
            graphs_before_timing=graphs,graphs_after_profile=len(execution.graphs))
    except Exception as error:
        P.write_new(output/f'world_{world}_rank_{rank}_{case}_failure.json',dict(case=case,complete=False,
            phase=execution.phase,identity=identity,windows=windows,history=history,error=type(error).__name__+': '+str(error),
            authorizes_training=False,production_submission=False))
        raise
    finally:
        execution.phase='idle'
        del base,model,opt,scaler,values,truth;gc.collect();torch.cuda.empty_cache()


def validate_qualification(row,world):
    P.require(row['nccl_environment_validated'] is True,'Worker NCCL environment not validated')
    P.validate_nccl_environment(row['nccl_environment'])
    def comparison(a,rtol,atol):
        P.require(a['rtol']==rtol and a['atol']==atol and a['elements']>0
            and all(math.isfinite(a[k]) for k in ('actual','reference','maximum_error','maximum_tolerance_ratio'))
            and 0<=a['maximum_tolerance_ratio']<=1 and a['maximum_error']>=0,'Numerical qualification bound failed')
    host=row['host_compiler']
    P.require(host['passed'] is True and host['policy']==K.POLICY and set(host['compilers'])=={'CC','CXX'}
        and row['compiler_imports']['passed'] is True and row['compiler_imports']['backend']=='inductor',
        'Compiler identity/import qualification incomplete')
    for key,digest in (('CC',K.POLICY['cc_sha256']),('CXX',K.POLICY['cxx_sha256'])):
        a=host['compilers'][key]
        P.require(a['path']==K.paths()[key] and a['sha256']==digest and a['target']==K.POLICY['target'],
            'Pinned compiler identity mismatch')
    expected=[('torch.float64',3)]+[('torch.float32',n) for n in E.DECLARATION['sweep_lengths']]
    P.require([(a['dtype'],a['n']) for a in row['sweep_qualification']]==expected
        and all(a['passed'] is True for a in row['sweep_qualification']),'Sweep qualification incomplete')
    for a in row['sweep_qualification']:
        vr,va=(1e-8,1e-10) if a['dtype']=='torch.float64' else (2e-4,2e-5)
        gr,ga=(1e-7,1e-9) if a['dtype']=='torch.float64' else (1e-3,2e-4)
        P.require(len(a['values'])==2 and set(a['gradients'])=={'kernel','log_source','log_target','target_mass'},
            'Sweep output/input gradient evidence incomplete')
        for v in a['values']:comparison(v,vr,va)
        for v in a['gradients'].values():comparison(v,gr,ga)
    names=set(row['full_model_qualification'][0]['gradients'])
    for records in (row['full_model_qualification'],row['gradients']['cases']):
        P.require([(a['amp'],a['n']) for a in records]==[(a,n) for a in (False,True) for n in (3,7)]
            and all(a['passed'] is True and a['gradient_tensors']==309 and len(a['gradients'])==309 for a in records),
            'FP32/AMP full-gradient qualification incomplete')
        for a in records:
            vr,va=(2e-3,2e-3) if a['amp'] else (2e-4,2e-5)
            gr,ga=(1e-2,1e-3) if a['amp'] else (1e-3,2e-4)
            P.require(set(a['gradients'])==names,'Qualified parameter identities changed')
            for v in a['gradients'].values():comparison(v,gr,ga)
            if 'value' in a:comparison(a['value'],vr,va)
            else:
                comparison(a['logits'],vr,va);comparison(a['loss'],vr,va)
                P.require(a['rng_exact'] is True,'Compiled model changed RNG behavior')
    P.require(row['gradients']['passed'] is True and row['gradients']['active_tensors']==309,'Active distributed gradients incomplete')
    P.require(world in (2,4) and row['normalization']['passed'] is True
        and row['normalization']['unequal_population']==P.POPULATIONS[str(world)],
        'Normalization qualification incomplete')
    if world in (2,4):
        witnesses=row['normalization']['witnesses']
        P.require(set(witnesses)=={'value','input_gradient','weight_gradient','bias_gradient','running_mean','running_var'},
            'Normalization witnesses incomplete')
        for a in witnesses.values():comparison(a,1e-4,1e-5)
    P.require(row['joint_overflow']['passed'] is True and [a['skipped'] for a in row['joint_overflow']['records']]==[0,1],
        'Joint overflow qualification incomplete')
    compiler=row['compiler']
    P.require(compiler['profile']==X.PROFILE and compiler['backend']=='inductor' and compiler['cpu_test'] is False
        and compiler['compiled_blocks']>0 and compiler['graphs']
        and all(g['phase'] in ('qualification','warmup') for g in compiler['graphs']),'Actual qualified Inductor execution required')


def summarize(rows,world):
    P.require(world in (2,4) and len(rows)==world and [r['rank'] for r in rows]==list(range(world)),
        'Missing/duplicate rank evidence')
    peers=rows[0]['peers'];validate_peers(peers,world)
    P.require(all(a['gpu']==peers[0]['gpu'] for a in peers),'GPU/runtime peer mismatch')
    for r in rows:
        P.require(r['schema']==P.SCHEMA and r['world']==world and r['diagnostic_complete'] is True
            and r['authorizes_training'] is False and r['production_submission'] is False
            and r['declaration_sha256']==P.digest(P.DECLARATION) and r['peers']==peers
            and all(r[k]==rows[0][k] for k in ('evidence_sha256','diagnostic_sha256'))
            and [c['case'] for c in r['cases']]==list(P.CASES),'Incomplete/mismatched compiled diagnostic evidence')
        P.require(r['cost_anchor']==rows[0]['cost_anchor'] and math.isfinite(r['qualification_and_possible_compile_seconds'])
            and r['qualification_and_possible_compile_seconds']>=0,'Cost or qualification timing changed')
        validate_qualification(r,world)
        P.require(P.positive(r['qualification_peak_bytes']['reserved'])
            and r['qualification_peak_bytes']['reserved']<=.9*peers[r['rank']]['gpu']['memory'],'Qualification memory bound exceeded')
    cases=[]
    for i,case in enumerate(P.CASES):
        reference=rows[0]['cases'][i];times=[]
        for row in rows:
            c=row['cases'][i];history=c['history'];count=40+int(case in P.DECLARATION['profile_cases'])
            P.require(c['final_numerical_health']==dict(passed=True,model_finite=True,optimizer_finite=True,scaler_finite=True),
                'Final numerical state health missing/failed')
            P.require(math.isfinite(c['warmup_and_possible_compile_seconds']) and c['warmup_and_possible_compile_seconds']>=0,'Warmup timing missing')
            P.require(c['global_input_sha256']==reference['global_input_sha256'] and c['identity']==reference['identity']
                and c['local_events']==512//world and c['particles']==128,'Paired workload/replicas changed')
            P.require(c['compiled_blocks']>0 and c['graphs_before_timing']>0
                and c['graphs_before_timing']==c['graphs_after_profile'],'Missing compiled execution or measured recompilation')
            P.require(len(history)==count and [h['attempt'] for h in history]==list(range(1,count+1))
                and all(h['skipped'] in (0,1) and math.isfinite(h['loss']) for h in history)
                and not any(h['skipped'] for h in history[7:])
                and c['identity']['attempts']==count
                and c['identity']['successful_updates']==sum(not h['skipped'] for h in history),'Incomplete/unhealthy attempt history')
            clocks=('attempt','skipped','scale','growth_tracker','lookahead','learning_rate')
            P.require(all(all(a[k]==b[k] for k in clocks) for a,b in zip(history,reference['history'])),
                'Rank optimizer/scaler clocks disagree')
            P.require(P.positive(c['peak_bytes']['reserved'])
                and c['peak_bytes']['reserved']<=.9*row['peers'][row['rank']]['gpu']['memory'],'Measured memory bound exceeded')
            P.require([w['steps'] for w in c['windows']]==P.DECLARATION['windows'],'Incomplete timing windows')
            for w in c['windows']:
                P.require(math.isfinite(w['seconds']) and w['seconds']>0,'Malformed timing')
                times.append(w['seconds']/w['steps'])
        cases.append(dict(case=case,global_input_sha256=reference['global_input_sha256'],
            initial_sha256=reference['identity']['initial_sha256'],activated_sha256=reference['identity']['activated_sha256'],
            seconds_per_attempt=max(times)))
    return dict(schema=P.SCHEMA,world=world,diagnostic_complete=True,authorizes_training=False,production_submission=False,
        evidence_sha256=rows[0]['evidence_sha256'],declaration_sha256=rows[0]['declaration_sha256'],
        diagnostic_sha256=rows[0]['diagnostic_sha256'],peers=peers,cases=cases,
        cost_anchor=rows[0]['cost_anchor'],nccl_environment=rows[0]['nccl_environment'],
        qualification_and_warmup_seconds=max(r['qualification_and_possible_compile_seconds']+sum(c['warmup_and_possible_compile_seconds'] for c in r['cases']) for r in rows),
        scope='Compiled synthetic fixed 512x128 CE/Ranger; conditional historical overheads, no production admission')


def load_baseline(output):
    summary=json.loads((output/'world_2_summary.json').read_text());reports=summary['rank_reports'];raw=[]
    P.require(set(reports)=={'0','1'},'Incomplete baseline rank references')
    for rank in range(2):
        info=reports[str(rank)];path=output/f'world_2_rank_{rank}.json'
        P.require(info['file']==path.name and not path.is_symlink() and P.sha(path)==info['sha256'],'Baseline rank bytes changed')
        raw.append(json.loads(path.read_text()))
    rebuilt=summarize(raw,2);rebuilt['rank_reports']=reports
    rebuilt['conditional_projection']=P.project(max(c['seconds_per_attempt'] for c in rebuilt['cases']),rebuilt['cost_anchor'],2)
    P.require(rebuilt==summary,'Baseline summary differs from reconstructed raw evidence')
    return rebuilt


def compare_baseline(prior,summary):
    P.require(prior['world']==2 and summary['world']==4 and prior['diagnostic_complete'] is True
        and summary['diagnostic_complete'] is True and prior['authorizes_training'] is False
        and summary['authorizes_training'] is False and prior['production_submission'] is False
        and summary['production_submission'] is False
        and all(prior[k]==summary[k] for k in ('schema','evidence_sha256','declaration_sha256','diagnostic_sha256'))
        and [c['case'] for c in prior['cases']]==[c['case'] for c in summary['cases']]==list(P.CASES)
        and prior['cost_anchor']==summary['cost_anchor']
        and all(a['gpu']==prior['peers'][0]['gpu'] for a in summary['peers'])
        and prior['peers'][0]['hostname']==summary['peers'][0]['hostname']
        and prior['peers'][0]['job_id']==summary['peers'][0]['job_id']
        and prior['peers'][0]['visible_gpu_uuids']==summary['peers'][0]['visible_gpu_uuids']
        and [a['uuid'] for a in prior['peers']]==[a['uuid'] for a in summary['peers'][:2]],'Compiled baseline identity/runtime mismatch')
    for a,b in zip(prior['cases'],summary['cases']):
        P.require(all(a[k]==b[k] for k in ('case','global_input_sha256','initial_sha256','activated_sha256'))
            and math.isfinite(a['seconds_per_attempt']) and a['seconds_per_attempt']>0
            and math.isfinite(b['seconds_per_attempt']) and b['seconds_per_attempt']>0,'Compiled baseline workload/timing mismatch')
        b['compute_speedup']=a['seconds_per_attempt']/b['seconds_per_attempt']


def publish_summary(output,rows,world):
    try:
        summary=summarize(rows,world);reports={}
        for i,row in enumerate(rows):
            path=output/f'world_{world}_rank_{i}.json'
            P.require(not path.is_symlink() and json.loads(path.read_text())==row,'Published rank metadata differs from gathered evidence')
            reports[str(i)]=dict(file=path.name,sha256=P.sha(path))
        summary['rank_reports']=reports
        summary['conditional_projection']=P.project(max(c['seconds_per_attempt'] for c in summary['cases']),summary['cost_anchor'],world)
        identity=P.authenticate(json.loads((output/'request.json').read_text())['campaign'])
        P.require(summary['cost_anchor']==identity['cost_anchor'] and summary['evidence_sha256']==identity['evidence_sha256'],
            'Cost/archive anchor changed')
        P.require(summary['diagnostic_sha256']==P.verify_bundle(output,identity),'Summary diagnostic source changed')
        if world==4:compare_baseline(load_baseline(output),summary)
        E.space(output);P.write_new(output/f'world_{world}_summary.json',summary)
        if world==4:publish_comparison(output,load_baseline(output),summary)
        print(json.dumps(summary,indent=2),flush=True)
        return summary
    except Exception as error:
        P.write_new(output/f'world_{world}_summary_failure.json',dict(schema=P.SCHEMA,world=world,
            diagnostic_complete=False,authorizes_training=False,production_submission=False,
            error=type(error).__name__+': '+str(error)))
        raise


def mark(row,phase):
    row['phase']=phase
    print(json.dumps(dict(rank=row['rank'],world=row['world'],phase=phase)),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--world',required=True,type=int,choices=(2,4));args=parser.parse_args(argv)
    identity=P.authenticate(args.campaign);output=args.output.resolve(strict=True)
    P.require(Path(__file__).resolve().parent==output,'Execute frozen worker only')
    fingerprint=P.verify_bundle(output,identity);world=args.world;rank=int(os.environ['RANK']);started=time.monotonic()
    caches=configure_caches(output,world,rank)
    row=dict(schema=P.SCHEMA,world=world,rank=rank,diagnostic_complete=False,authorizes_training=False,production_submission=False,
        evidence_sha256=identity['evidence_sha256'],declaration_sha256=P.digest(P.DECLARATION),diagnostic_sha256=fingerprint,
        cases=[],cost_anchor=identity['cost_anchor'],compiler_caches=caches,
        nccl_environment=P.nccl_environment(os.environ),nccl_environment_validated=False,
        real_data_opened=False,checkpoint_payloads_opened=False,independent_test_opened=False)
    try:
        mark(row,'worker_environment')
        P.validate_nccl_environment(row['nccl_environment']);row['nccl_environment_validated']=True
        mark(row,'host_compiler')
        try:row['host_compiler']=K.probe(os.environ)
        except K.ToolchainError as error:row['host_compiler']=error.report;raise
        if world==4:
            mark(row,'baseline_authentication')
            baseline=load_baseline(output)
            P.require(baseline['diagnostic_sha256']==fingerprint and baseline['evidence_sha256']==identity['evidence_sha256'],
                'Compiled baseline source/archive mismatch')
        mark(row,'archived_runtime')
        sys.path.insert(0,str(identity['source']))
        from part_ev_relational_template_sporc import protocol as original
        original.load_launch(args.campaign,worker=True)
        P.require(original.runtime_environment()==identity['spec']['environment'],'Archived runtime changed; never install dependencies')
        mark(row,'gpu_setup')
        device,peers=D.setup(world,rank,identity['launch']);row['peers']=peers
        import torch
        torch.cuda.reset_peak_memory_stats(device);mark(row,'compiler_imports')
        row['compiler_imports']=E.compiler_imports();execution=X.Execution();begin=time.monotonic()
        mark(row,'sweep_qualification');row['sweep_qualification']=[];row['full_model_qualification']=[]
        E.sweep_qualification(execution,device,row['sweep_qualification'])
        mark(row,'full_model_qualification')
        E.full_model_qualification(identity['spec'],device,execution,row['full_model_qualification'])
        mark(row,'distributed_gradients');row['distributed_gradient_cases']=[]
        row['gradients']=gradient_probe(identity['spec'],device,rank,world,execution,row['distributed_gradient_cases'])
        row.pop('distributed_gradient_cases')
        mark(row,'normalization')
        row['normalization']=D.normalization_probe(device,rank,world)
        mark(row,'joint_overflow')
        row['joint_overflow']=D.overflow_probe(device,rank,world)
        row['qualification_and_possible_compile_seconds']=time.monotonic()-begin
        row['qualification_peak_bytes']=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
        P.require(row['qualification_peak_bytes']['reserved']<=.9*torch.cuda.get_device_properties(device).total_memory,
            'Qualification exceeds original memory bound')
        E.space(output)
        for case in P.CASES:
            mark(row,case)
            row['cases'].append(run_case(identity['spec'],device,rank,world,case,execution,output))
        row['compiler']=execution.evidence()
        P.require(P.authenticate(args.campaign)['evidence_sha256']==identity['evidence_sha256'],'Archive changed during diagnostic')
        P.require(P.verify_bundle(output,identity)==fingerprint,'Diagnostic source changed during execution')
        row.update(diagnostic_complete=True,phase='complete',bytes_used=E.space(output),wall_seconds=time.monotonic()-started)
        validate_qualification(row,world)
    except Exception as error:
        row.update(diagnostic_complete=False,error=type(error).__name__+': '+str(error),wall_seconds=time.monotonic()-started)
        if 'execution' in locals():row['compiler']=execution.evidence()
        P.write_new(output/f'world_{world}_rank_{rank}.json',row)
        raise
    else:
        P.write_new(output/f'world_{world}_rank_{rank}.json',row);rows=D.gather(row,world)
        if rank==0:publish_summary(output,rows,world)
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()
    return 0


# Bind private diagnostic helper factories only; archived production modules stay unchanged.
D.fresh=fresh
D.normalization_probe=normalization_probe
D.setup=setup
E.space=P.space

if __name__=='__main__':raise SystemExit(main())
