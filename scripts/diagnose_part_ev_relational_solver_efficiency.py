#!/usr/bin/env python3
"""Paired, non-admitting, one-GH200 trial of the unchanged finite sweep program."""
from contextlib import nullcontext
from copy import deepcopy
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time


def local(name):
    path=Path(__file__).with_name(name+'.py');spec=importlib.util.spec_from_file_location('_eff_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


P=local('part_ev_relational_gh_scaling_policy')
X=local('part_ev_relational_solver_execution')
D=local('diagnose_part_ev_relational_gh_scaling')
K=local('part_ev_relational_compiler_toolchain')
SCHEMA='relational_solver_execution_diagnostic_v2'
DECLARATION=dict(schema=SCHEMA,execution=X.PROFILE,world=1,global_batch=512,particles=128,
    cases=list(P.CASES),model_seed=101,warmup=10,windows=[10,10,10],
    order='alternate_by_case_eager_first_then_compiled_first',profile_cases=['ordinary','mixed_multiplicity'],
    forward_backward_qualification_lengths=[3,7],sweep_lengths=[1,2,3,7,17,65,97,128],
    sweep_seed=2721,unchanged_science=True,unchanged_archive=True,unchanged_tolerances=True,
    compile_in_timed_windows=False,compiler_cache_in_owned_budget=True,
    diagnostic_budget_bytes=512*2**20,reserve_bytes=4*2**30,
    higher_order_admission=False,authorizes_training=False,production_submission=False,
    submission_preflight='runtime_equality_and_compiler_module_metadata',
    compiler_import_gate='allocated_worker_before_numerical_qualification',
    host_compiler=K.POLICY,host_compiler_gate='before_submission_and_allocated_before_CUDA_setup',
    real_data_opened=False,checkpoint_payloads_opened=False,independent_test_opened=False)


def space(output):
    import shutil
    count=0
    for path in output.rglob('*'):
        P.require(not path.is_symlink(),'Diagnostic symlink forbidden')
        try:
            if path.is_file():count+=path.stat().st_size
        except FileNotFoundError:pass  # Compiler temporaries can finish between stat calls.
    P.require(count<=DECLARATION['diagnostic_budget_bytes'],'Diagnostic/compiler cache exceeds unchanged 512-MiB allowance')
    P.require(shutil.disk_usage(output).free>=DECLARATION['reserve_bytes'],'Four-GiB reserve must remain free')
    return count


def compiler_imports():
    """Required allocated execution check; package presence alone cannot pass it."""
    begin=time.monotonic()
    from torch._inductor.compile_fx import compile_fx
    from torch._dynamo.backends.registry import lookup_backend
    P.require(callable(compile_fx) and callable(lookup_backend('inductor')),'Actual Inductor imports/backend resolution failed')
    return dict(passed=True,backend='inductor',seconds=time.monotonic()-begin,
        scope='import_and_backend_resolution_only_actual_codegen_still_required')


def host_compiler_check():
    return K.probe(os.environ)


def sweep_qualification(execution,device,rows=None):
    import torch
    from part_ev_relational_template.verification import comparison
    rows=[] if rows is None else rows
    # Independent eager source is exactly the loop whose AST the overlay verifies.
    for dtype,lengths in ((torch.float64,(3,)),(torch.float32,DECLARATION['sweep_lengths'])):
        for n in lengths:
            record=dict(n=n,dtype=str(dtype),passed=False);rows.append(record)
            rng=torch.Generator().manual_seed(2721+n)
            valid=torch.ones(2,n,dtype=torch.bool,device=device)
            if n>1:valid[0,-1]=False
            k=torch.randn(2,10,n,9,generator=rng,dtype=dtype).to(device).requires_grad_()
            la=torch.randn(2,1,n,generator=rng,dtype=dtype).to(device).requires_grad_()
            lb=torch.randn(2,10,9,generator=rng,dtype=dtype).to(device).requires_grad_()
            b=(torch.rand(2,10,9,generator=rng,dtype=dtype)+.2).softmax(-1).to(device).requires_grad_()
            v=torch.zeros_like(b);scope=dict(torch=torch,kernel=k,v=v,la=la,lb=lb,b=b,valid=valid)
            exec(compile(X.LOOP,'<authenticated_eager_sweeps>','exec'),scope)
            expected=(scope['u'],scope['v']);actual=execution.sweeps32(k,v,la,lb,b,valid)
            ve,ae=(1e-8,1e-10) if dtype==torch.float64 else (2e-4,2e-5)
            vg,ag=(1e-7,1e-9) if dtype==torch.float64 else (1e-3,2e-4)
            values=[comparison(a,e,ve,ae) for a,e in zip(actual,expected)]
            weights=[torch.linspace(.1,1,t.numel(),device=device,dtype=dtype).reshape_as(t) for t in actual]
            actual_grad=torch.autograd.grad(sum((t*w).sum() for t,w in zip(actual,weights)),(k,la,lb,b))
            expected_grad=torch.autograd.grad(sum((t*w).sum() for t,w in zip(expected,weights)),(k,la,lb,b))
            gradients={name:comparison(a,e,vg,ag) for name,a,e in zip(('kernel','log_source','log_target','target_mass'),actual_grad,expected_grad)}
            record.update(values=values,gradients=gradients,passed=True)
    return rows


def full_model_qualification(spec,device,execution,rows=None):
    import torch
    from part_ev_relational_template import matching as M,runtime as R,verification as V
    from part_ev_screen.precision import model_precision
    from part_ev_fullscale.checkpoint import seed_everything
    rows=[] if rows is None else rows
    for amp in (False,True):
        for n in DECLARATION['forward_backward_qualification_lengths']:
            record=dict(amp=amp,n=n,passed=False);rows.append(record)
            banks=[]
            for compiled in (False,True):
                base,model,opt,scaler,identity=D.fresh(spec,device,1,'ordinary');model.eval()
                values,truth=R.tensors(R.fixed_batch(2,n),device);seed_everything(101)
                with X.overlay(M,execution) if compiled else nullcontext():
                    with model_precision(base,device,training=amp):
                        logits=model(*values);loss=torch.nn.functional.cross_entropy(logits.float(),truth)
                    loss.backward()
                grads={name:p.grad.detach().cpu().clone() for name,p in base.named_parameters() if p.grad is not None}
                P.require(len(grads)==309,'Every full-model gradient tensor is required')
                banks.append(dict(logits=logits.detach().cpu(),loss=loss.detach().cpu(),gradients=grads,
                    identity=identity,rng=torch.cuda.get_rng_state(device).cpu()))
                del base,model,opt,scaler,logits,loss,grads,values,truth;gc.collect();torch.cuda.empty_cache()
            ref,act=banks;P.require(ref['identity']==act['identity'] and torch.equal(ref['rng'],act['rng']),'Initializer/activation or RNG behavior changed')
            vr,va=(2e-3,2e-3) if amp else (2e-4,2e-5)
            gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
            record.update(identity=act['identity'],
                logits=V.comparison(act['logits'],ref['logits'],vr,va),loss=V.comparison(act['loss'],ref['loss'],vr,va),
                gradients={key:V.comparison(act['gradients'][key],ref['gradients'][key],gr,ga) for key in ref['gradients']},
                rng_exact=True,gradient_tensors=309,passed=True)
    return rows


def run_case(spec,device,execution,output,case,compiled):
    import torch
    from part_ev_relational_template import runtime as R,benchmark as B,matching as M
    from part_ev_screen.data import batch_fingerprint
    from part_ev_fullscale.checkpoint import seed_everything
    raw=R.fixed_batch(512,128) if case=='ordinary' else B.stress_batch(case)
    values,truth=R.tensors(raw,device);fingerprint=batch_fingerprint(raw)
    base,model,opt,scaler,identity=D.fresh(spec,device,1,case);seed_everything(101)
    history=[];windows=[];execution.phase='warmup'
    torch.cuda.reset_peak_memory_stats(device);start=time.monotonic()
    try:
        with X.overlay(M,execution) if compiled else nullcontext():
            def perform():
                record=D.step(base,model,opt,scaler,values,truth,len(history),1);history.append(record)
            for _ in range(10):perform()
            P.require(not any(r['skipped'] for r in history[-3:]),'Unsettled warmup; timings withheld')
            torch.cuda.synchronize(device);warmup=time.monotonic()-start
            space(output)
            graphs=len(execution.graphs);execution.phase='measured'
            for count in DECLARATION['windows']:
                torch.cuda.synchronize(device);begin=time.monotonic()
                for _ in range(count):perform()
                torch.cuda.synchronize(device);windows.append(dict(steps=count,seconds=time.monotonic()-begin))
                P.require(len(execution.graphs)==graphs,'Compilation occurred in a timed window')
                space(output)
            P.require(not any(r['skipped'] for r in history[10:]),'Timed optimizer skip; timings withheld')
            peaks=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
            P.require(peaks['reserved']<=.9*torch.cuda.get_device_properties(device).total_memory,'Original 90% device memory limit exceeded')
            profile=None
            if case in DECLARATION['profile_cases']:
                execution.phase='profile'
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False,with_stack=False,profile_memory=False) as prof:
                    perform();torch.cuda.synchronize(device)
                P.require(len(execution.graphs)==graphs and not history[-1]['skipped'],'Compilation or optimizer skip during profiling')
                profile=D.profile_summary(prof)
            identity.update(attempts=len(history),successful_updates=sum(not h['skipped'] for h in history),
                final_model_sha256=R.parameter_digest(base),final_optimizer_sha256=D.state_hash(opt.state_dict()),final_scaler=scaler.state_dict())
            return dict(schema=SCHEMA,authorizes_training=False,production_submission=False,
                case=case,compiled=compiled,identity=identity,global_input_sha256=fingerprint,
                windows=windows,history=history,peak_bytes=peaks,warmup_and_possible_compile_seconds=warmup,
                profile=profile,seconds_per_attempt=max(w['seconds']/w['steps'] for w in windows))
    except Exception as error:
        failed=dict(schema=SCHEMA,authorizes_training=False,production_submission=False,complete=False,
            case=case,compiled=compiled,phase=execution.phase,identity=identity,
            global_input_sha256=fingerprint,windows=windows,history=history,error=type(error).__name__+': '+str(error))
        P.write_new(output/f'{case}_{"compiled" if compiled else "eager"}_failure.json',failed)
        raise
    finally:
        execution.phase='idle'
        del base,model,opt,scaler,values,truth;gc.collect();torch.cuda.empty_cache()


def compare_pair(eager,candidate):
    import torch
    from part_ev_relational_template.verification import comparison
    P.require(eager['case']==candidate['case'] and eager['global_input_sha256']==candidate['global_input_sha256'],'Paired inputs/cases changed')
    for key in ('initial_sha256','activated_sha256','attempts','successful_updates'):
        P.require(eager['identity'][key]==candidate['identity'][key],'Paired initialization or attempt accounting changed: '+key)
    P.require(len(eager['history'])==len(candidate['history']),'Paired history incomplete')
    for a,b in zip(eager['history'],candidate['history']):
        for key in ('attempt','skipped','scale','growth_tracker','lookahead','learning_rate'):
            P.require(a[key]==b[key],'Paired discrete trajectory changed: '+key)
    losses=comparison(torch.tensor([h['loss'] for h in candidate['history']],dtype=torch.float64),
        torch.tensor([h['loss'] for h in eager['history']],dtype=torch.float64),1e-5,1e-4)
    error=max(abs(a['loss']-b['loss']) for a,b in zip(eager['history'],candidate['history']))
    P.require(error<=2e-4,'Original absolute CE trajectory bound exceeded')
    return dict(case=eager['case'],eager_seconds_per_attempt=eager['seconds_per_attempt'],
        compiled_seconds_per_attempt=candidate['seconds_per_attempt'],
        compute_speedup=eager['seconds_per_attempt']/candidate['seconds_per_attempt'],losses=losses,
        absolute_loss_error=error,passed=True)


def main(argv=None):
    parser=__import__('argparse').ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--world',type=int,choices=(1,),default=1);args=parser.parse_args(argv)
    started=time.monotonic();identity=P.authenticate(args.campaign);output=args.output.resolve(strict=True)
    request=json.loads((output/'request.json').read_text())
    P.require(Path(__file__).resolve().parent==output and request['output']==str(output) and request['schema']==SCHEMA
        and request['declaration']==DECLARATION and request['campaign']==str(identity['campaign'])
        and request['evidence_sha256']==identity['evidence_sha256'] and request['authorizes_training'] is False
        and request['production_submission'] is False,
        'Frozen diagnostic source/declaration/archive binding changed')
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        digest,name=line.split('  ',1);path=output/name
        P.require(Path(name).name==name and not path.is_symlink() and P.sha(path)==digest,'Frozen diagnostic bytes changed')
    sys.path.insert(0,str(identity['source']))
    print(json.dumps(dict(phase='archived_runtime_import',authorizes_training=False)),flush=True)
    from part_ev_relational_template import protocol as original
    original.load_launch(args.campaign,worker=True)
    print(json.dumps(dict(phase='archived_runtime_environment',authorizes_training=False)),flush=True)
    P.require(original.runtime_environment()==identity['spec']['environment'],'Archived environment changed; never install dependencies')
    row=dict(schema=SCHEMA,diagnostic_complete=False,authorizes_training=False,production_submission=False,
        evidence_sha256=identity['evidence_sha256'],declaration_sha256=P.digest(DECLARATION),
        diagnostic_sha256=P.sha(output/'diagnostic.sha256'),cases=[],real_data_opened=False,
        checkpoint_payloads_opened=False,independent_test_opened=False)
    try:
        row['phase']='host_compiler'
        print(json.dumps(dict(phase=row['phase'],authorizes_training=False)),flush=True)
        try:row['host_compiler']=host_compiler_check()
        except K.ToolchainError as error:
            row['host_compiler']=error.report;raise
        device,peers=D.setup(1,0,identity['launch']);row['peers']=peers
        import torch
        torch.cuda.reset_peak_memory_stats(device)
        row['phase']='compiler_imports'
        print(json.dumps(dict(phase=row['phase'],authorizes_training=False)),flush=True)
        row['compiler_imports']=compiler_imports()
        execution=X.Execution();execution.phase='qualification'
        row['phase']='qualification'
        print(json.dumps(dict(phase=row['phase'],authorizes_training=False)),flush=True)
        begin=time.monotonic();row['sweep_qualification']=[]
        sweep_qualification(execution,device,row['sweep_qualification'])
        row['full_model_qualification']=[]
        full_model_qualification(identity['spec'],device,execution,row['full_model_qualification'])
        row['qualification_and_possible_compile_seconds']=time.monotonic()-begin;space(output)
        row['qualification_peak_bytes']=dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))
        P.require(row['qualification_peak_bytes']['reserved']<=.9*torch.cuda.get_device_properties(device).total_memory,'Qualification exceeds original memory limit')
        for index,case in enumerate(P.CASES):
            arms={};files={}
            for compiled in ((False,True) if index%2==0 else (True,False)):
                label='compiled' if compiled else 'eager'
                row['phase']=case+'.'+label
                arms[label]=run_case(identity['spec'],device,execution,output,case,compiled)
                arms[label].update(evidence_sha256=identity['evidence_sha256'],declaration_sha256=P.digest(DECLARATION),
                    diagnostic_sha256=row['diagnostic_sha256'])
                path=output/f'{case}_{label}.json';P.write_new(path,arms[label]);files[label]=dict(file=path.name,sha256=P.sha(path))
            pair=compare_pair(arms['eager'],arms['compiled']);pair['reports']=files;row['cases'].append(pair)
            print(json.dumps(dict(completed_case=case,result=row['cases'][-1],authorizes_training=False)),flush=True)
        P.require(execution.graphs and execution.calls>0,'No compiled execution evidence')
        row['compiler']=execution.evidence()
        P.require(P.authenticate(args.campaign)['evidence_sha256']==identity['evidence_sha256'],'Archive changed during diagnostic')
        row.update(diagnostic_complete=True,phase='complete',bytes_used=space(output),wall_seconds=time.monotonic()-started,
            scope='Paired fixed-shape synthetic execution only; no production admission or full-schedule recommendation')
    except Exception as error:
        row['error']=type(error).__name__+': '+str(error)
        if 'execution' in locals():row['compiler']=execution.evidence()
        row['wall_seconds']=time.monotonic()-started;P.write_new(output/'solver_efficiency.json',row);raise
    else:P.write_new(output/'solver_efficiency.json',row);print(json.dumps(row,indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
