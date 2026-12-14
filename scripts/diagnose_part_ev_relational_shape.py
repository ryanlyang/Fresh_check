#!/usr/bin/env python3
"""Original failure plus a fresh updated-observer attempt; never admission."""
from contextlib import contextmanager
from functools import partial
import argparse
import importlib
import json
from pathlib import Path
import sys


def inspect_trace(trace,validator):
    invalid=[]
    for group in ('largest','native_largest','whole_model_largest'):
        for phase,witness in (trace or {}).get(group,{}).items():
            if not validator.valid_tensor(witness):invalid.append(dict(group=group,phase=phase,witness=witness))
    return invalid


def audit_attempt(ctx,runtime_module,device,rank,world,*,audit=None,recomputation=None):
    """One fresh synthetic attempt; observer substitutions are diagnostic-only."""
    import torch
    from part_ev_screen.data import batch_fingerprint
    captured={};R=ctx.runtime
    base,model,opt,scaler=R.fresh('candidate',device,world,trim=False)
    initial=R.parameter_digest(base)
    raw=R.split_batch(ctx.source('fixtures').learning_batch(),rank,world)
    input_sha=batch_fingerprint(raw);xs,y=R.tensors(raw,device)
    R.seed_everything(101+rank)
    original=runtime_module.audit_precision;bindings=[]
    if recomputation is not None:
        for name in ('head','matching'):
            module=ctx.source(name);bindings.append((module,module.recomputation))
    @contextmanager
    def observe(*args,**kwargs):
        with (original if audit is None else audit)(*args,**kwargs) as trace:
            captured['trace']=trace
            yield trace
    error=None;result=None
    try:
        for module,_ in bindings:module.recomputation=recomputation
        runtime_module.audit_precision=observe
        result=R.step(base,model,opt,scaler,xs,y,0,world,audit=True)
    except Exception as exc:error=type(exc).__name__+': '+str(exc)
    finally:
        runtime_module.audit_precision=original
        for module,saved in bindings:module.recomputation=saved
    inventory=[n for n,m in base.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))]
    updates=max((v.get('step',0) for v in opt.inner.state.values()),default=0)
    ctx.model.assert_clear(base)
    return dict(trace=captured.get('trace'),error=error,optimizer_updates=int(updates),inventory=inventory,
        initial_parameters_sha256=initial,input_sha256=input_sha,
        result=None if result is None else {k:result[k] for k in ('attempt','skipped','scale','growth_tracker','lookahead')})


def run_case(ctx,runtime_module,updated_precision,device,rank,world,*,updated_observations=None):
    """Preserve the old failure; execute updated observers on a fresh model."""
    import torch
    original=audit_attempt(ctx,runtime_module,device,rank,world)
    trace=original['trace']
    old_precision=ctx.precision
    invalid=inspect_trace(trace,old_precision.shape_audit)
    offline_error=None
    if trace is None:offline_error='No complete audit trace was captured'
    else:
        try:
            updated_precision.validate(trace,str(torch.float16 if device.type=='cuda' else torch.float32),
                candidate=True,inventory=original['inventory'],backward=True)
        except Exception as exc:offline_error=type(exc).__name__+': '+str(exc)
    observations=ctx.source('observations')
    observer=observations if updated_observations is None else updated_observations
    replay=partial(observer.recomputation,precision=observations.PRECISION,phase=observations.PHASE)
    updated=audit_attempt(ctx,runtime_module,device,rank,world,audit=updated_precision.audit_precision,recomputation=replay)
    candidate_error=updated['error'];updated_trace=updated['trace']
    same_initialization=updated['initial_parameters_sha256']==original['initial_parameters_sha256']
    same_inputs=updated['input_sha256']==original['input_sha256']
    if candidate_error is None:
        try:
            if not same_initialization or not same_inputs:raise ValueError('Updated diagnostic initializer or synthetic inputs changed')
            updated_precision.validate(updated_trace,str(torch.float16 if device.type=='cuda' else torch.float32),
                candidate=True,inventory=updated['inventory'],backward=True)
        except Exception as exc:candidate_error=type(exc).__name__+': '+str(exc)
    return dict(schema='relational_shape_diagnostic_v2',diagnostic_only=True,authorizes_training=False,
        rank=rank,world_size=world,device=str(device),attempts=2,optimizer_updates=original['optimizer_updates'],
        updated_optimizer_updates=updated['optimizer_updates'],same_fresh_initialization=same_initialization,same_inputs=same_inputs,
        original_initial_parameters_sha256=original['initial_parameters_sha256'],updated_initial_parameters_sha256=updated['initial_parameters_sha256'],
        original_input_sha256=original['input_sha256'],updated_input_sha256=updated['input_sha256'],
        root_data_opened=False,checkpoint_payloads_opened=False,tensor_payloads_saved=False,
        stage='original_and_fresh_updated_first_learning_attempt_precision_audits',original_error=original['error'],original_invalid_records=invalid,
        updated_validation_of_original_trace_error=offline_error,
        updated_precision_audit_error=candidate_error,updated_precision_audit_passed=updated_trace is not None and candidate_error is None,
        trace=trace,updated_trace=updated_trace,result=original['result'],updated_result=updated['result'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv);campaign=args.campaign.resolve(strict=True);output=args.output.resolve(strict=True)
    source=campaign/'source';sys.path.insert(0,str(source))
    package='part_ev_relational_template_sporc'
    P=importlib.import_module(package+'.protocol')
    launch=P.load_launch(campaign,worker=True)
    environment=P.runtime_environment()
    if environment!=launch['environment']:
        raise ValueError('Diagnostic interpreter/environment differs from the failed frozen campaign')
    # Only the three frozen updated observer files beside this worker are used.
    candidate=importlib.import_module('updated_audit.precision')
    candidate_observations=importlib.import_module('updated_audit.observations')
    if (not Path(candidate.__file__).resolve().is_relative_to(output/'updated_audit')
            or not Path(candidate.shape_audit.__file__).resolve().is_relative_to(output/'updated_audit')
            or not Path(candidate_observations.__file__).resolve().is_relative_to(output/'updated_audit')):
        raise ValueError('Updated diagnostic audit escaped its frozen bundle')
    ctx=importlib.import_module(package+'.context').Context()
    RM=importlib.import_module(package+'.runtime')
    R=ctx.runtime;rank,world,device,gpu=R.setup(launch,training=True)
    try:
        if world!=2:raise ValueError('Two actual A100/NCCL ranks required')
        row=run_case(ctx,RM,candidate,device,rank,world,updated_observations=candidate_observations)
        failed=P.checked(campaign/'benchmark.json')
        row.update(source_sha256=P.verify_snapshot(campaign),gpu=gpu,
            environment_sha256=P.digest(environment),matches_failed_gpu=gpu==failed.get('runtime',{}).get('gpu'),
            updated_audit_sha256=P.digest({name:P.sha(output/'updated_audit'/name) for name in ('precision.py','shape_audit.py','observations.py')}))
        path=output/f'rank_{rank}.json'
        with path.open('x',encoding='utf-8') as stream:json.dump(row,stream,indent=2,allow_nan=False)
        rows=R.gather(row,world)
        if rank==0:
            brief=dict(schema=row['schema'],diagnostic_complete=True,authorizes_training=False,
                source_sha256=row['source_sha256'],environment_sha256=row['environment_sha256'],
                updated_audit_sha256=row['updated_audit_sha256'],
                matches_failed_gpu=row['matches_failed_gpu'],
                ranks=[{k:r[k] for k in ('rank','attempts','original_error','original_invalid_records','updated_validation_of_original_trace_error',
                    'updated_precision_audit_error','updated_precision_audit_passed','optimizer_updates','updated_optimizer_updates','same_fresh_initialization','same_inputs')} for r in rows])
            with (output/'report.json').open('x',encoding='utf-8') as stream:json.dump(brief,stream,indent=2,allow_nan=False)
            print(json.dumps(brief,indent=2),flush=True)
            print('Diagnostic collection completed; this is not production admission.',flush=True)
        return 0
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':raise SystemExit(main())
