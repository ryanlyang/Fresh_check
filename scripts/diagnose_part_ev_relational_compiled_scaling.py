#!/usr/bin/env python3
"""Matched compiled one-/two-GH200 compute; never production admission."""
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


P=local('part_ev_relational_compiled_scaling_policy')
E=local('diagnose_part_ev_relational_solver_efficiency')
D=E.D
X=E.X
K=E.K


def configure_caches(output,world,rank):
    P.require(world in (1,2) and 0<=rank<world,'Invalid compiled diagnostic rank')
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
        identity.update(final_model_sha256=R.parameter_digest(base),final_optimizer_sha256=D.state_hash(opt.state_dict()),
            final_scaler=scaler.state_dict(),attempts=len(history),successful_updates=sum(not h['skipped'] for h in history))
        peers=D.gather(identity,world)
        P.require(all(peer==identity for peer in peers),'Compiled model/Ranger/scaler replicas disagree')
        return dict(case=case,identity=identity,global_input_sha256=full_hash,local_input_sha256=batch_fingerprint(batch),
            local_events=len(truth),particles=128,windows=windows,history=history,peak_bytes=peaks,profile=profile,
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
    P.require((world==1 and row['normalization']['applicable'] is False) or
        (world==2 and row['normalization']['passed'] is True and row['normalization']['unequal_population']==[3,5]),
        'Normalization qualification incomplete')
    if world==2:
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
    P.require(world in (1,2) and len(rows)==world and [r['rank'] for r in rows]==list(range(world)),
        'Missing/duplicate rank evidence')
    peers=rows[0]['peers'];P.require(len(peers)==world and len({a['hostname'] for a in peers})==world,'Distinct nodes required')
    P.require(all(a['gpu']==peers[0]['gpu'] for a in peers),'GPU/runtime peer mismatch')
    for r in rows:
        P.require(r['schema']==P.SCHEMA and r['world']==world and r['diagnostic_complete'] is True
            and r['authorizes_training'] is False and r['production_submission'] is False
            and r['declaration_sha256']==P.digest(P.DECLARATION) and r['peers']==peers
            and all(r[k]==rows[0][k] for k in ('evidence_sha256','diagnostic_sha256'))
            and [c['case'] for c in r['cases']]==list(P.CASES),'Incomplete/mismatched compiled diagnostic evidence')
        validate_qualification(r,world)
        P.require(r['qualification_peak_bytes']['reserved']<=.9*peers[r['rank']]['gpu']['memory'],'Qualification memory bound exceeded')
    cases=[]
    for i,case in enumerate(P.CASES):
        reference=rows[0]['cases'][i];times=[]
        for row in rows:
            c=row['cases'][i];history=c['history'];count=40+int(case in P.DECLARATION['profile_cases'])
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
            P.require(c['peak_bytes']['reserved']<=.9*row['peers'][row['rank']]['gpu']['memory'],'Measured memory bound exceeded')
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
        scope='Compiled synthetic fixed 512x128 CE/Ranger only; no full-schedule estimate or production admission')


def load_baseline(output):
    summary=json.loads((output/'world_1_summary.json').read_text())
    reports=summary['rank_reports'];P.require(set(reports)=={'0'},'Incomplete baseline rank references')
    info=reports['0'];path=output/'world_1_rank_0.json'
    P.require(info['file']==path.name and not path.is_symlink() and P.sha(path)==info['sha256'],'Baseline rank bytes changed')
    rebuilt=summarize([json.loads(path.read_text())],1);rebuilt['rank_reports']=reports
    P.require(rebuilt==summary,'Baseline summary differs from reconstructed raw evidence')
    return rebuilt


def compare_baseline(prior,summary):
    P.require(prior['world']==1 and summary['world']==2 and prior['diagnostic_complete'] is True
        and summary['diagnostic_complete'] is True and prior['authorizes_training'] is False
        and summary['authorizes_training'] is False and prior['production_submission'] is False
        and summary['production_submission'] is False
        and all(prior[k]==summary[k] for k in ('schema','evidence_sha256','declaration_sha256','diagnostic_sha256'))
        and [c['case'] for c in prior['cases']]==[c['case'] for c in summary['cases']]==list(P.CASES)
        and all(a['gpu']==prior['peers'][0]['gpu'] for a in summary['peers']),'Compiled baseline identity/runtime mismatch')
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
        if world==2:compare_baseline(load_baseline(output),summary)
        E.space(output);P.write_new(output/f'world_{world}_summary.json',summary)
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
    parser.add_argument('--world',required=True,type=int,choices=(1,2));args=parser.parse_args(argv)
    identity=P.authenticate(args.campaign);output=args.output.resolve(strict=True)
    P.require(Path(__file__).resolve().parent==output,'Execute frozen worker only')
    fingerprint=P.verify_bundle(output,identity);world=args.world;rank=int(os.environ['SLURM_PROCID']);started=time.monotonic()
    caches=configure_caches(output,world,rank)
    row=dict(schema=P.SCHEMA,world=world,rank=rank,diagnostic_complete=False,authorizes_training=False,production_submission=False,
        evidence_sha256=identity['evidence_sha256'],declaration_sha256=P.digest(P.DECLARATION),diagnostic_sha256=fingerprint,
        cases=[],compiler_caches=caches,real_data_opened=False,checkpoint_payloads_opened=False,independent_test_opened=False)
    try:
        mark(row,'host_compiler')
        try:row['host_compiler']=K.probe(os.environ)
        except K.ToolchainError as error:row['host_compiler']=error.report;raise
        if world==2:
            mark(row,'baseline_authentication')
            baseline=load_baseline(output)
            P.require(baseline['diagnostic_sha256']==fingerprint and baseline['evidence_sha256']==identity['evidence_sha256'],
                'Compiled baseline source/archive mismatch')
        sys.path.insert(0,str(identity['source']))
        from part_ev_relational_template import protocol as original
        original.load_launch(args.campaign,worker=True)
        P.require(original.runtime_environment()==identity['spec']['environment'],'Archived runtime changed; never install dependencies')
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


if __name__=='__main__':raise SystemExit(main())
