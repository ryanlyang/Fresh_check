"""One-GPU v2 numerical qualification only, with every original bound retained."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from . import protocol as P
from .policy import REPORT_SCHEMA,VARIANT,ETA_INIT,CORE_QUALIFICATION_POLICY

def log(stage,**row):print(json.dumps(dict(stage=stage,authorizes_training=False,**row),allow_nan=False),flush=True)

def all_checks(row):
    if isinstance(row,dict):
        if 'passed' in row:return row['passed'] is True
        return bool(row) and all(all_checks(v) for v in row.values())
    if isinstance(row,list):return bool(row) and all(all_checks(v) for v in row)
    raise ValueError('Only explicit nonempty comparison collections may qualify')

def run(output,device_name):
    output=P.plain(output);request,launch,prepared=P.load(output);source=output/'source'
    if P.plain(Path(__file__).parents[1])!=source:raise ValueError('Run the frozen worker from this diagnostic source snapshot')
    def isolated():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None) and not P.plain(module.__file__).is_relative_to(source):raise ValueError('Project dependency escaped diagnostic snapshot: '+name)
    isolated()
    import torch
    from . import model as M,verification as V,config as C
    from part_ev_reciprocal_refinement import model as B,packets as Q,force_bank as FB
    torch.set_num_threads(2);device=torch.device(device_name)
    gpu=None
    try:
        if device.type=='cuda':
            if platform.system()!='Linux' or platform.machine()!='x86_64' or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('One visible A100 on SPORC Linux x86_64 required')
            torch.cuda.set_device(0)
            if 'A100' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability()!=(8,0):raise ValueError('Actual A100 required')
            if not P.same_interpreter(sys.executable,launch['python']):raise ValueError('Use original existing interpreter')
            if os.environ.get('SLURM_JOB_PARTITION')!='tier3' or not os.environ.get('SLURM_JOB_ID','').isdigit():raise ValueError('Owned tier3 diagnostic allocation required')
            from part_ev_reciprocal_refinement_sporc.protocol import runtime_environment
            if runtime_environment()!=prepared['environment']:raise ValueError('Original installed environment changed')
            drivers=set(subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().splitlines())
            if len(drivers)!=1:raise ValueError('One driver identity required')
            gpu=dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                total_memory=torch.cuda.get_device_properties(0).total_memory,driver=next(iter(drivers)))
    except Exception as error:
        # Source/request authentication has already passed. Record only in the
        # owned diagnostic root, before results exist; never overwrite a prior
        # attempt or credit this record as numerical or production admission.
        path=output/'preflight_error.json'
        if not (output/'results').exists() and not path.exists():
            P.write(path,dict(schema=REPORT_SCHEMA,stage='remote_preflight',complete=False,diagnostic_passed=False,
                authorizes_training=False,source_sha256=request['source_sha256'],request_sha256=request['content_hash'],
                job_id=os.environ.get('SLURM_JOB_ID'),error=type(error).__name__+': '+str(error)))
        raise
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction:raise ValueError('Original FP16 reduction policy required')
    results=output/'results';results.mkdir(exist_ok=False)
    meta=dict(schema=REPORT_SCHEMA,authorizes_training=False,variant=VARIANT,request_sha256=request['content_hash'],
        source_sha256=request['source_sha256'],science_sha256=C.science_hash(),gpu=gpu,job_id=os.environ.get('SLURM_JOB_ID'),
        device='actual_rank_local_A100' if device.type=='cuda' else 'CPU_FP16_EMULATION_NOT_GPU_ADMISSION',
        torch=torch.__version__,real_data_opened=False,production_enabled=False,
        core_qualification_policy=CORE_QUALIFICATION_POLICY)
    report=dict(meta,complete=False,diagnostic_passed=False,checks={},investigations={});start=time.monotonic();stage='initialization'
    def publish(name,raw,summary):
        ref=P.save(results,name+'.pt',raw)
        # Authenticate every readback before counting its comparisons.
        restored=P.tensor_load(results,ref)
        return ref,restored,summary
    def alive():
        if device.type=='cuda' and 'SLURM_JOB_END_TIME' in os.environ and time.time()>=float(os.environ['SLURM_JOB_END_TIME'])-60:raise TimeoutError('Diagnostic incomplete before allocation end')
    try:
        log(stage)
        base=B.build_model(trim=False,checkpointed=False);candidate=M.build_model(trim=False,checkpointed=False)
        before=V.weights(base);after=V.weights(candidate)
        changed=[n for n in before if not torch.equal(before[n],after[n])]
        expected=[f'mod.macros.{i}.t_raw' for i in range(3)]
        if set(changed)!=set(expected) or before.keys()!=after.keys():raise ValueError('Only three approved scalar initializations may change')
        if len(list(candidate.parameters()))!=147 or sum(p.numel() for p in candidate.parameters())!=1238324:raise ValueError('V2 capacity changed')
        if any(abs(float(.5*m.t_raw.sigmoid())-ETA_INIT)>1e-7 for m in candidate.mod.macros):raise ValueError('Approved eta initialization missing')
        names=set(dict(candidate.named_parameters()));units={u for n,p in candidate.named_parameters() for u in Q.gradient_units(n,p)}
        ref,_,_=publish('initialization',dict(base=before,v2=after),{})
        report['checks'][stage]=dict(passed=True,raw=ref,changed=changed,parameters=1238324,tensors=147,
            effective_eta=[float(.5*m.t_raw.detach().sigmoid()) for m in candidate.mod.macros])
        del base,candidate,before,after
        stage='independent_math';alive();log(stage)
        raw,summary=V.math_check();ref,loaded,_=publish('independent_math',raw,summary)
        # Reconstruct statistics from serialized witnesses, not a saved green flag.
        checks=dict(logits=V.compare(loaded['actual'],loaded['reference'],rtol=1e-8,atol=1e-10),
            input_gradient=V.compare(loaded['input_gradient'],loaded['reference_input_gradient'],rtol=1e-7,atol=1e-9),
            gradients={n:V.compare(g,loaded['reference_gradients'][n],rtol=1e-7,atol=1e-9) for n,g in loaded['actual_gradients'].items()},
            geometry=summary['checks']['geometry'])
        report['checks'][stage]=dict(passed=all_checks(checks) and summary['active_tensors']==147,raw=ref,checks=checks,active_tensors=summary['active_tensors'],core_completed=summary['core_completed'])
        stage='gradients';log(stage);cases=[];active={k:set() for k in ('fp16','fp32','fp64')}
        for n,seed in C.AMP_GRADIENT_POLICY['gradient_cases']:
            alive();raw,stats=V.gradient_case(n,seed,device);ref,loaded,_=publish(f'gradient_n{n}_s{seed}',raw,stats);stats=V.gradient_checks(loaded['roles'])
            for role,data in loaded['roles'].items():
                if set(data['gradients'])!=names:raise ValueError('Gradient inventory changed')
                for name,g in data['gradients'].items():
                    for unit,value in Q.gradient_units(name,g).items():
                        if bool(value.isfinite().all()) and float(value.double().norm())>0:active[role].add(unit)
            passed=all_checks(stats);cases.append(dict(n=n,seed=seed,raw=ref,passed=passed,comparisons=stats))
            log('gradient_case',n=n,seed=seed,passed=passed,unscale_passed=stats['fp16_unscale']['passed'],
                failed_units={k:sum(not v['passed'] for v in r['gradients'].values()) for k,r in stats.items() if 'gradients' in r})
        active_ok=all(value==units for value in active.values())
        report['checks'][stage]=dict(passed=all(c['passed'] for c in cases) and active_ok,cases=cases,active_units={k:len(v) for k,v in active.items()},required_units=len(units),active_complete=active_ok)
        stage='full_forward_bank';log(stage);cases=[]
        for seed in C.AMP_GRADIENT_POLICY['forward_seeds']:
            for n in C.AMP_GRADIENT_POLICY['forward_lengths']:
                alive();raw,stats=V.forward_case(n,seed,device);ref,loaded,_=publish(f'forward_n{n}_s{seed}',raw,stats);stats=V.forward_checks(loaded)
                failed={kind:sum(not r['comparison']['passed'] for r in stats if r['kind']==kind) for kind in ('force','logits','CE')}
                passed=all(v==0 for v in failed.values());cases.append(dict(n=n,seed=seed,raw=ref,passed=passed,failed=failed,comparisons=stats))
                ratios=[r['comparison']['maximum_tolerance_ratio'] for r in stats if r['kind']=='force' and r['context']['pair'].startswith('fp16') and 'maximum_tolerance_ratio' in r['comparison']]
                log('forward_case',n=n,seed=seed,passed=passed,failed=failed,worst_force_ratio=max(ratios) if ratios else None)
        if len(cases)!=16:raise ValueError('All sixteen forward fixtures required')
        report['checks'][stage]=dict(passed=all(c['passed'] for c in cases),cases=cases)
        stage='legacy_unscaled_core_force_outer_bank';log(stage);cases=[]
        expected_cases=[(n,s,scale) for s in C.AMP_GRADIENT_POLICY['forward_seeds'] for n in C.AMP_GRADIENT_POLICY['forward_lengths'] for scale in C.AMP_GRADIENT_POLICY['core_scales']]
        if FB.CASES!=expected_cases or len(expected_cases)!=80:raise ValueError('Every original explicit-operand force/outer-gradient case required')
        for i,case in enumerate(expected_cases):
            alive();failure=None
            try:raw=FB.run_case(case,device)
            except ValueError as error:
                if not hasattr(error,'raw'):raise
                raw=error.raw['roles'];failure=str(error)
            ref,loaded,_=publish(f'core_{i:02d}',dict(case=list(case),roles=raw),{})
            try:FB.check_result(loaded['roles'])
            except ValueError as error:failure=str(error)
            passed=failure is None;cases.append(dict(case=list(case),raw=ref,passed=passed,failure=failure))
            if not passed:log('core_case_failed',case=list(case),failure=failure)
        report['investigations'][stage]=dict(passed=all(c['passed'] for c in cases),cases=cases,
            required_for_new_v2_qualification=False,authorizes_training=False,
            note='Retained original unscaled/autocast-backward bank. Its failures are preserved; the user adopted the corrected v2 qualification policy on 2026-12-21.')
        log('legacy_core_bank_result',case_count=len(cases),failed=sum(not c['passed'] for c in cases))
        stage='core_force_outer_bank';alive();log(stage)
        from . import core_probe as CP
        if CP.cases()!=expected_cases:raise ValueError('Adopted qualification must retain every original case')
        cases=[]
        for i,case in enumerate(expected_cases):
            alive();raw=CP.run_case(case,device);ref,loaded,_=publish(f'qualified_core_{i:02d}',raw,{})
            checks=CP.comparisons(loaded);cases.append(dict(case=list(case),raw=ref,passed=all_checks(checks),comparisons=checks))
        core=dict(policy=CP.POLICY,qualification_policy=CORE_QUALIFICATION_POLICY,loss_scale=CP.LOSS_SCALE,
            case_count=len(cases),cases=cases,dtype='torch.float16',device=device.type,
            passed=all(c['passed'] for c in cases),replaces_original_gate=True,authorizes_training=False,
            scope='Adopted qualification for new v2 snapshots only; original cases and original-unit error bounds retained.')
        try:
            alive();core['independent_reconstruction']=CP.reconstruct_bank(core,results,actual=device.type=='cuda')
        except ValueError as error:
            core.update(passed=False,independent_reconstruction=dict(passed=False,error=str(error)))
        report['checks'][stage]=core
        log('qualified_core_result',case_count=len(cases),failed=sum(not c['passed'] for c in cases),
            reconstruction_passed=core['independent_reconstruction']['passed'],replaces_original_gate=True)
        stage='structural';alive();log(stage);raw,summary=V.structural(device);ref,_,_=publish('structural',raw,summary)
        report['checks'][stage]=dict(passed=set(summary['rejected'])=={'empty','mask','nonfinite'} and summary['permutation']['passed'],raw=ref,**summary)
        stage='checkpoint_recomputation';alive();log(stage);raw,summary=V.execution(device);ref,_,_=publish('checkpoint_recomputation',raw,summary)
        report['checks'][stage]=dict(passed=all_checks(summary['checks']),raw=ref,**summary)
        stage='short_learning';alive();log(stage);raw,summary=V.learning(device);ref,_,_=publish('short_learning',raw,summary)
        report['checks'][stage]=dict(raw=ref,**summary);log('learning_result',**summary)
        isolated();P.load(output)
        report.update(complete=True,diagnostic_passed=all(r['passed'] for r in report['checks'].values()),seconds=time.monotonic()-start,
            scope='One-GPU numerical diagnostic only; not two-GPU memory/runtime/restart or production admission')
        P.write(results/'report.json',report)
        log('diagnostic_complete',complete=True,diagnostic_passed=report['diagnostic_passed'],failed_sections=[k for k,v in report['checks'].items() if not v['passed']])
        return report
    except BaseException as error:
        if hasattr(error,'precision_evidence'):
            report['failed_precision_raw']=P.save(results,'failed_precision.pt',error.precision_evidence)
        report.update(complete=False,diagnostic_passed=False,stage=stage,error=type(error).__name__+': '+str(error),seconds=time.monotonic()-start)
        if not (results/'error.json').exists():P.write(results/'error.json',report)
        raise

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args(argv);run(args.output,args.device);return 0
