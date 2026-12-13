#!/usr/bin/env python3
"""One frozen-snapshot AMP/DDP audit attempt; metadata only, never admission."""
from contextlib import contextmanager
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


def run_case(ctx,runtime_module,updated_precision,device,rank,world):
    """No loader, checkpoint payload, weight output or production controller."""
    import torch
    captured={};R=ctx.runtime
    base,model,opt,scaler=R.fresh('candidate',device,world,trim=False)
    xs,y=R.tensors(R.split_batch(ctx.source('fixtures').learning_batch(),rank,world),device)
    R.seed_everything(101+rank)
    original=runtime_module.audit_precision
    @contextmanager
    def observe(*args,**kwargs):
        with original(*args,**kwargs) as trace:
            captured['trace']=trace
            yield trace
    runtime_module.audit_precision=observe
    error=None;result=None
    try:
        result=R.step(base,model,opt,scaler,xs,y,0,world,audit=True)
    except Exception as exc:error=type(exc).__name__+': '+str(exc)
    finally:runtime_module.audit_precision=original
    trace=captured.get('trace')
    old_precision=ctx.precision
    invalid=inspect_trace(trace,old_precision.shape_audit)
    candidate_error=None
    if trace is None:candidate_error='No complete audit trace was captured'
    else:
        try:
            inventory=[n for n,m in base.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))]
            updated_precision.validate(trace,str(torch.float16 if device.type=='cuda' else torch.float32),
                candidate=True,inventory=inventory,backward=True)
        except Exception as exc:candidate_error=type(exc).__name__+': '+str(exc)
    updates=max((v.get('step',0) for v in opt.inner.state.values()),default=0)
    ctx.model.assert_clear(base)
    return dict(schema='relational_shape_diagnostic_v1',diagnostic_only=True,authorizes_training=False,
        rank=rank,world_size=world,device=str(device),attempts=1,optimizer_updates=int(updates),
        root_data_opened=False,checkpoint_payloads_opened=False,tensor_payloads_saved=False,
        stage='first_learning_attempt_precision_audit',original_error=error,original_invalid_records=invalid,
        updated_precision_audit_error=candidate_error,updated_precision_audit_passed=trace is not None and candidate_error is None,
        trace=trace,result=None if result is None else {k:result[k] for k in ('attempt','skipped','scale','growth_tracker','lookahead')})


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
    # This package contains only the two frozen updated audit files beside this worker.
    candidate=importlib.import_module('updated_audit.precision')
    if (not Path(candidate.__file__).resolve().is_relative_to(output/'updated_audit')
            or not Path(candidate.shape_audit.__file__).resolve().is_relative_to(output/'updated_audit')):
        raise ValueError('Updated diagnostic audit escaped its frozen bundle')
    ctx=importlib.import_module(package+'.context').Context()
    RM=importlib.import_module(package+'.runtime')
    R=ctx.runtime;rank,world,device,gpu=R.setup(launch,training=True)
    try:
        if world!=2:raise ValueError('Two actual A100/NCCL ranks required')
        row=run_case(ctx,RM,candidate,device,rank,world)
        failed=P.checked(campaign/'benchmark.json')
        row.update(source_sha256=P.verify_snapshot(campaign),gpu=gpu,
            environment_sha256=P.digest(environment),matches_failed_gpu=gpu==failed.get('runtime',{}).get('gpu'))
        path=output/f'rank_{rank}.json'
        with path.open('x',encoding='utf-8') as stream:json.dump(row,stream,indent=2,allow_nan=False)
        rows=R.gather(row,world)
        if rank==0:
            brief=dict(schema=row['schema'],diagnostic_complete=True,authorizes_training=False,
                source_sha256=row['source_sha256'],environment_sha256=row['environment_sha256'],
                matches_failed_gpu=row['matches_failed_gpu'],
                ranks=[{k:r[k] for k in ('rank','original_error','original_invalid_records','updated_precision_audit_error','updated_precision_audit_passed','optimizer_updates')} for r in rows])
            with (output/'report.json').open('x',encoding='utf-8') as stream:json.dump(brief,stream,indent=2,allow_nan=False)
            print(json.dumps(brief,indent=2),flush=True)
            print('Diagnostic collection completed; this is not production admission.',flush=True)
        return 0
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':raise SystemExit(main())
