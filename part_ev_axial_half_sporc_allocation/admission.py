"""Reconstruct every original raw gate; change only full-cost/per-job feasibility."""
from pathlib import Path
from types import FunctionType
from . import policy as K,source

def full_summary(ctx,evidence,spec,launch,output):
    E=ctx.port('evidence');original=ctx.port('continuation').recommend
    def project(timing,validation,io,cold,replay,metric_seconds,finite,launch,*,audit_seconds):
        # Full work is priced without treating its sum as one requested job.
        # Explicit aggregate/evaluation ceilings are still enforced.
        result=original(timing,validation,io,cold,replay,metric_seconds,finite,
            dict(launch,allocation_limit_hours=None),audit_seconds=audit_seconds)
        live=launch.get('allocation_limit_hours')
        if live is not None and result['evaluate_minutes']>60*live:
            raise ValueError('Measured evaluation exceeds live single-allocation limit')
        result['note']='Full scientific-work cost; each manual allocation has separate seven/twenty-day authority.'
        return result
    body=E.summarize
    run=FunctionType(body.__code__,dict(body.__globals__,recommend=project),
        name=body.__name__,argdefs=body.__defaults__,closure=body.__closure__)
    run.__kwdefaults__=dict(body.__kwdefaults__ or {})
    # This is the complete original summarize body, including its full raw
    # validator. Its passed flag is not copied from the historical summary.
    return run(evidence,spec,launch,packet_root=output)

def construct(output,ctx):
    K.require_policy();output=Path(output);P=ctx.protocol;C=ctx.C
    launch=P.load_launch(output,worker=True);spec=P.load(output,worker=True)
    snapshot=source.verify(output)
    summary_path=output/'summary.json';summary_sha=P.sha(summary_path)
    recorded=P.checked(summary_path);benchmark_sha=P.sha(output/'benchmark.json')
    evidence=P.checked(output/'benchmark.json')
    fresh=full_summary(ctx,evidence,spec,launch,output)
    if fresh.get('complete') is not True or fresh.get('passed') is not True:
        raise ValueError('Original raw admission failed: '+str(fresh.get('failures')))
    rec=fresh['recommendation'];minutes=rec['requested_train_seconds']//60
    live=launch.get('allocation_limit_hours')
    if live is None or minutes<=60*live:
        raise ValueError('This axial adapter requires the reviewed full-cost/single-job-limit failure')
    expected=f'ValueError: Measured production requires {minutes} minutes in one allocation; live limit {live*60:g}; no clamping or automatic splitting'
    if (recorded.get('complete') is not True or recorded.get('passed') is not False
        or recorded.get('authorizes_training') is not False or recorded.get('failures')!=[expected]):
        raise ValueError('Historical summary must contain only the matching single-allocation feasibility rejection')
    jobs=ctx.port('submission').authenticate_benchmark(output,evidence,launch)
    if P.sha(summary_path)!=summary_sha or P.sha(output/'benchmark.json')!=benchmark_sha:
        raise ValueError('Summary/benchmark changed during independent admission')
    row=dict(schema=C.SCHEMA,authorizes_training=True,authorization_scope='explicit_manual_bounded_allocations_only',
        tasks=[C.TASK],parameters=C.COUNTS,science=C.SCIENCE,science_sha256=C.science_hash(),
        launch_sha256=launch['content_hash'],campaign_sha256=spec['content_hash'],
        benchmark_sha256=benchmark_sha,source_sha256=spec['source_sha256'],
        environment=spec['environment'],inventory=spec['inventory'],data_contents_sha256=spec['data_contents_sha256'],
        data_config_sha256=spec['data_config_sha256'],model_inventories=spec['model_inventories'],
        initial_parameter_sha256=spec['initial_parameter_sha256'],recipes=spec['recipes'],
        resources=C.PLATFORM,platform='sporc',runtime=evidence['runtime'],amp_gradient_policy=C.AMP_GRADIENT_POLICY,
        amp_gradient_fixtures=spec['amp_gradient_fixtures'],recommendation=rec,benchmark_jobs=jobs,
        input_quality_sha256=spec['input_quality_sha256'],allocation_policy=K.POLICY,
        allocation_policy_sha256=K.POLICY_SHA256,allocation_source_sha256=snapshot['content_hash'],
        historical_summary_sha256=summary_sha,historical_summary_passed=False)
    return P.hashed(row)
