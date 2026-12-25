#!/usr/bin/env python3
"""CPU-only fixed-scale investigation, never an admission or policy revision.

All 80 original cases are evaluated at seven preset scales. Forward programs,
operands and original error bounds are unchanged; no alternative is adopted.
Outer FP16 matrix products are observed on a fixed six-case trace subset.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import review_part_ev_reciprocal_v2_core_replay as R

SCHEMA='reciprocal_v2_cpu_scale_investigation_v1'
POWERS=(-20,-19,-18,-17,-16,-15,-14)
TRACE_CASES=((7,4291,0.),(65,2409,0.),(128,2409,0.),(65,4291,0.),(97,4291,0.),(128,4291,0.))


def same_bits(a,b):
    import torch
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(
        a.detach().contiguous().reshape(-1).view(torch.uint8),b.detach().contiguous().reshape(-1).view(torch.uint8))


def trace_mode():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    class Trace(TorchDispatchMode):
        def __init__(self):super().__init__();self.rows=[]
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            out=func(*args,**(kwargs or {}))
            if func in (torch.ops.aten.mm.default,torch.ops.aten.bmm.default) and all(x.dtype==torch.float16 for x in args[:2]):
                a,b=args[:2]
                with torch.no_grad():
                    wide=a.double()@b.double();rounded=wide.half();tiny=torch.finfo(torch.float16).tiny
                    finite=bool(out.isfinite().all()&wide.isfinite().all())
                    self.rows.append(dict(op=str(func),shapes=[list(a.shape),list(b.shape)],
                        input_subnormals=[int(((x.abs()>0)&(x.abs()<tiny)).sum()) for x in (a,b)],
                        output_elements=out.numel(),finite=finite,
                        nonzero_wide_to_zero_output=int(((wide!=0)&(out==0)).sum()) if finite else None,
                        differs_from_fp64_then_half=int((out!=rounded).sum()) if finite else None,
                        max_abs_wide_error=float((out.double()-wide).abs().max()) if finite else None))
            return out
    return Trace()


def role(core,case,scale,*,scalar,trace=False):
    import torch
    xs,valid=core.FB.operands(case,torch.device('cpu'))
    with torch.autocast('cpu',dtype=torch.float16):
        f=(core.scalar_force if scalar else core.force)(*xs[:3],valid,*xs[3:])
        y=(core.finite_program if scalar else core.two_steps)(*xs[:3],valid,*xs[3:])
    if trace:
        observer=trace_mode()
        with observer:gradients=torch.autograd.grad(core.C.weighted(y)*scale,xs)
        observations=observer.rows
    else:
        gradients=torch.autograd.grad(core.C.weighted(y)*scale,xs);observations=[]
    scaled=[g.detach().cpu() for g in gradients]
    return dict(force=f.detach().cpu(),output=y.detach().cpu(),scaled_gradients=scaled,
        gradients=[g/scale for g in scaled],outer_half_matmuls=observations)


def diagnostics(core,analytic,scalar):
    import torch
    b=core.QUALIFICATION['scalar_force_output_outer']
    pairs=[(k,analytic[k],scalar[k]) for k in ('force','output')]
    pairs+=list(zip(core.NAMES,analytic['gradients'],scalar['gradients']))
    comparisons={k:core.compare(a,e,rtol=b['rtol'],atol=b['atol'],norm=True) for k,a,e in pairs}
    roles={}
    for name,row in (('analytic_amp',analytic),('scalar_amp',scalar)):
        roles[name]=dict(nonfinite_leaves=[k for k,g in zip(core.NAMES,row['gradients']) if not bool(g.isfinite().all())],
            gradient_l2={k:float(g.double().norm()) if bool(g.isfinite().all()) else None for k,g in zip(core.NAMES,row['gradients'])},
            t_raw=float(row['gradients'][5]) if bool(row['gradients'][5].isfinite()) else None)
    return dict(comparisons=comparisons,failed=R.failures(comparisons),roles=roles)


def study(core,*,progress=None,powers=POWERS,cases=None):
    import torch
    expected=core.cases() if cases is None else cases
    baseline=deepcopy(core.QUALIFICATION);original_scale=core.LOSS_SCALE;rows=[]
    for index,case in enumerate(expected,1):
        forwards={};controls=[]
        for power in powers:
            scale=2.**power
            a=role(core,case,scale,scalar=False);s=role(core,case,scale,scalar=True)
            for name,execution in (('analytic_amp',a),('scalar_amp',s)):
                for key in ('force','output'):
                    identity=(name,key)
                    if identity not in forwards:forwards[identity]=execution[key].clone()
                    elif not same_bits(forwards[identity],execution[key]):raise ValueError('Scale investigation changed a forward value')
            controls.append(dict(power=power,loss_scale=scale,**diagnostics(core,a,s)))
        rows.append(dict(case=list(case),forward_identical_across_scales=True,controls=controls))
        if progress:progress(index,len(expected))
    if core.QUALIFICATION!=baseline or core.LOSS_SCALE!=original_scale:raise ValueError('Adopted policy was mutated')
    return rows


def summarize_cases(rows,powers=POWERS):
    result=[]
    for power in powers:
        controls=[dict(case=r['case'],**next(c for c in r['controls'] if c['power']==power)) for r in rows]
        nonfinite=[r for r in controls if any(v['nonfinite_leaves'] for v in r['roles'].values())]
        failed=[r for r in controls if r['failed']]
        result.append(dict(power=power,loss_scale=2.**power,cases=len(controls),nonfinite_cases=len(nonfinite),
            comparison_failed_cases=len(failed),failures=[dict(case=r['case'],failed=r['failed']) for r in failed]))
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv);sys.dont_write_bytecode=True;os.environ['CUDA_VISIBLE_DEVICES']=''
    run=args.run.absolute();out=args.output.absolute()
    if run.resolve(strict=True)!=run or out.parent.resolve(strict=True)!=out.parent or out.is_symlink():raise ValueError('Canonical paths required')
    out.relative_to(run.parents[2]/'diagnostics')
    if out.exists():raise FileExistsError('Use a new report; existing evidence remains unchanged')
    print('[core scaling] Importing/authenticating frozen source; cold imports may take time.',file=sys.stderr,flush=True)
    torch,ctx,core,launch,spec,b,proofs,before=R.bind(run);torch.set_num_threads(2);start=time.monotonic()
    banks=[p['checks']['active_amp']['force_bank'] for p in proofs]
    for bank in banks:R.bank_identity(core,bank)
    def progress(n,total):
        if n%10==0 or n==total:print(f'[core scaling] {n}/{total} cases, {time.monotonic()-start:.1f}s',file=sys.stderr,flush=True)
    rows=study(core,progress=progress);traces=[]
    for case in TRACE_CASES:
        baseline=role(core,case,core.LOSS_SCALE,scalar=True);observed=role(core,case,core.LOSS_SCALE,scalar=True,trace=True)
        if not observed['outer_half_matmuls']:raise ValueError('Outer FP16 matrix operations were not observed')
        if any(not same_bits(baseline[key],observed[key]) for key in ('force','output')) or any(
            not same_bits(a,e) for key in ('gradients','scaled_gradients') for a,e in zip(baseline[key],observed[key])):
            raise ValueError('Trace instrumentation changed original values/gradients')
        saved=[]
        for rank,bank in enumerate(banks):
            item=next(r for r in bank['cases'] if tuple(r['case'])==case)
            raw=ctx.source('packets').load(run/proofs[rank]['root'],item['raw'])
            if tuple(raw['case'])!=case:raise ValueError('Original trace-case packet identity changed')
            replay=R.compare_case(core,raw,baseline)
            value=raw['roles']['scalar_amp']['gradients'][5]
            saved.append(dict(rank=rank,packet=item['raw'],scalar_amp_t_raw=float(value) if bool(value.isfinite()) else None,
                cpu_scalar_t_raw=float(baseline['gradients'][5]),cpu_replay=replay['cpu_replay'],
                same_device_failures=replay['same_device_failures']))
        traces.append(dict(case=list(case),loss_scale=core.LOSS_SCALE,trace_values_gradients_identical=True,
            saved_default_scale=saved,outer_half_matmuls=observed['outer_half_matmuls']))
    if before!={n:hashlib.sha256((run/n).read_bytes()).hexdigest() for n in before} or ctx.protocol.verify_snapshot(run)!=launch['source_sha256']:
        raise ValueError('Original source/evidence changed during investigation')
    report=dict(schema=SCHEMA,complete=True,authorizes_training=False,changes_admission=False,adopts_alternative=False,
        run=str(run),job_id=b['job_id'],source_sha256=launch['source_sha256'],torch=torch.__version__,powers=list(POWERS),
        original_qualification=core.QUALIFICATION,metadata_sha256=before,case_count=len(rows),cases=rows,traces=traces,
        summary=summarize_cases(rows),seconds=time.monotonic()-start,
        note='CPU-only synthetic investigation. No GPU result or numerical fix established. '
             'Alternative-scale arrays are not qualification packets and are not retained as admission proof. '
             'No classifier, optimizer, JetClass event, Slurm operation or adopted-policy modification.')
    report['trace_summary']=[dict(case=t['case'],half_matmuls=len(t['outer_half_matmuls']),
        nonzero_wide_to_zero_output=sum(r['nonzero_wide_to_zero_output'] or 0 for r in t['outer_half_matmuls']),
        cpu_scalar_t_raw=t['saved_default_scale'][0]['cpu_scalar_t_raw'],
        saved_scalar_t_raw=[r['scalar_amp_t_raw'] for r in t['saved_default_scale']],
        cpu_replay_failed=[R.failures(r['cpu_replay']) for r in t['saved_default_scale']]) for t in traces]
    text=json.dumps(report,sort_keys=True,indent=2,allow_nan=False)
    if len(text.encode())>8*2**20:raise ValueError('Eight-MiB sidecar ceiling exceeded')
    with out.open('x',encoding='utf-8') as stream:stream.write(text+'\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps({k:report[k] for k in ('schema','complete','authorizes_training','changes_admission','adopts_alternative',
        'job_id','torch','case_count','summary','trace_summary','seconds')}|dict(report=str(out)),indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
