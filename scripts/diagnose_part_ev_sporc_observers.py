#!/usr/bin/env python3
"""Old/fresh-updated scalar/vector or field observers; no production authority."""
from contextlib import contextmanager
from functools import partial
import argparse
import importlib
import json
from pathlib import Path
import sys

FAMILIES=('scalar_vector','particle_field')


def attempt(ctx,runtime_module,arm,device,rank,world,*,precision=None,observations=None):
    import torch
    from part_ev_screen.data import batch_fingerprint
    R=ctx.runtime;captured={}
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    initial=R.parameter_digest(base)
    raw=R.split_batch(ctx.source('fixtures').learning_batch(),rank,world)
    values,truth=R.tensors(raw,device);input_sha=batch_fingerprint(raw)
    inventory=[n for n,m in base.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))]
    R.seed_everything(101+rank)
    original_audit=runtime_module.audit_precision;model_module=ctx.source('model')
    original_recompute=model_module.recomputation;original_observations=ctx.source('observations')
    @contextmanager
    def observe(*args,**kwargs):
        with (original_audit if precision is None else precision.audit_precision)(*args,**kwargs) as trace:
            captured['trace']=trace;yield trace
        if precision is not None:
            precision.validate(trace,str(torch.float16 if device.type=='cuda' else torch.float32),
                candidate=arm=='candidate',inventory=inventory,backward=True)
    result=None;error=None
    try:
        runtime_module.audit_precision=observe
        if observations is not None:
            model_module.recomputation=partial(observations.recomputation,
                precision=original_observations.PRECISION,phase=original_observations.PHASE)
        result=R.step(base,model,opt,scaler,values,truth,0,world,audit=True)
    except Exception as exc:error=type(exc).__name__+': '+str(exc)
    finally:
        runtime_module.audit_precision=original_audit;model_module.recomputation=original_recompute
    ctx.model.assert_clear(base)
    updates=max((v.get('step',0) for v in opt.inner.state.values()),default=0)
    return dict(error=error,trace=captured.get('trace'),inventory=inventory,optimizer_updates=int(updates),
        initial_parameters_sha256=initial,input_sha256=input_sha,local_synthetic_events=len(truth),
        result=None if result is None else {k:result[k] for k in ('attempt','skipped','scale','growth_tracker','lookahead')})


def validation_error(precision,row,arm,device):
    try:
        import torch
        precision.validate(row['trace'],str(torch.float16 if device.type=='cuda' else torch.float32),
            candidate=arm=='candidate',inventory=row['inventory'],backward=True)
    except Exception as exc:return type(exc).__name__+': '+str(exc)
    return None


def run_case(ctx,runtime_module,updated_precision,updated_observations,arm,device,rank,world):
    if arm not in ('control','candidate'):raise ValueError('Only the two existing disposable timing arms')
    original=attempt(ctx,runtime_module,arm,device,rank,world)
    old_error=validation_error(ctx.precision,original,arm,device)
    updated=attempt(ctx,runtime_module,arm,device,rank,world,precision=updated_precision,observations=updated_observations)
    error=updated['error'] or validation_error(updated_precision,updated,arm,device)
    same_initialization=original['initial_parameters_sha256']==updated['initial_parameters_sha256']
    same_inputs=original['input_sha256']==updated['input_sha256']
    if error is None and not (same_initialization and same_inputs):error='Fresh initialization or synthetic inputs changed'
    return dict(arm=arm,attempts=2,diagnostic_only=True,authorizes_training=False,
        original_step_error=original['error'],original_validation_error=old_error,
        updated_precision_audit_error=error,updated_precision_audit_passed=error is None,
        same_fresh_initialization=same_initialization,same_inputs=same_inputs,
        original=original,updated=updated)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=FAMILIES,required=True)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv);campaign=args.campaign.resolve(strict=True);output=args.output.resolve(strict=True)
    sys.path.insert(0,str(campaign/'source'));package='part_ev_'+args.family+'_sporc'
    P=importlib.import_module(package+'.protocol');launch=P.load_launch(campaign,worker=True)
    environment=P.runtime_environment()
    if environment!=launch['environment']:raise ValueError('Diagnostic environment differs from the frozen campaign')
    updated_precision=importlib.import_module('updated_audit.precision')
    updated_observations=importlib.import_module('updated_audit.observations')
    if any(not Path(m.__file__).resolve().is_relative_to(output/'updated_audit') for m in (updated_precision,updated_observations)):
        raise ValueError('Updated observers escaped their frozen bundle')
    ctx=importlib.import_module(package+'.context').Context();RM=importlib.import_module(package+'.runtime')
    R=ctx.runtime;rank,world,device,gpu=R.setup(launch,training=True)
    try:
        if world!=2:raise ValueError('Two actual A100/NCCL ranks required')
        cases=[run_case(ctx,RM,updated_precision,updated_observations,arm,device,rank,world) for arm in ('control','candidate')]
        failed=P.checked(campaign/'benchmark.json')
        row=dict(schema='sporc_autograd_observer_diagnostic_v1',family=args.family,rank=rank,world_size=world,
            diagnostic_only=True,authorizes_training=False,attempts=4,cases=cases,gpu=gpu,
            source_sha256=P.verify_snapshot(campaign),environment_sha256=P.digest(environment),
            updated_audit_sha256=P.digest({n:P.sha(output/'updated_audit'/n) for n in ('precision.py','observations.py')}),
            matches_failed_gpu=gpu==failed.get('runtime',{}).get('gpu'),
            root_data_opened=False,checkpoint_payloads_opened=False,tensor_payloads_saved=False)
        with (output/f'rank_{rank}.json').open('x',encoding='utf-8') as stream:json.dump(row,stream,indent=2,allow_nan=False)
        rows=R.gather(row,world)
        if rank==0:
            brief={k:row[k] for k in ('schema','family','authorizes_training','source_sha256','environment_sha256','updated_audit_sha256')}
            brief.update(diagnostic_complete=True,matches_failed_gpu=all(r['matches_failed_gpu'] for r in rows),
                ranks=[dict(rank=r['rank'],cases=[dict(arm=c['arm'],original_step_error=c['original_step_error'],
                    original_validation_error=c['original_validation_error'],updated_precision_audit_error=c['updated_precision_audit_error'],
                    updated_precision_audit_passed=c['updated_precision_audit_passed'],same_fresh_initialization=c['same_fresh_initialization'],
                    same_inputs=c['same_inputs'],original_optimizer_updates=c['original']['optimizer_updates'],
                    updated_optimizer_updates=c['updated']['optimizer_updates']) for c in r['cases']]) for r in rows])
            with (output/'report.json').open('x',encoding='utf-8') as stream:json.dump(brief,stream,indent=2,allow_nan=False)
            print(json.dumps(brief,indent=2),flush=True)
            print('Diagnostic collection only; no production is admitted or submitted.',flush=True)
        return 0
    finally:
        import torch.distributed as dist
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':raise SystemExit(main())
