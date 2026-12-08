"""Read-only manybody memory inspection; never a replacement admission gate."""
from pathlib import Path
from . import artifacts as A
from .memory_policy import POLICY
from .memory_evidence import validate as validate_trace


COUNTS=dict(control=2327462,candidate=2449014)


def require(condition,message):
    if not condition:raise ValueError(message)


def inspect(output):
    """Authenticate old metadata/source without importing its code or opening data."""
    output=Path(output).resolve(strict=True)
    launch=A.checked(output/'launch.json');spec=A.checked(output/'campaign.json');raw=A.checked(output/'benchmark.json')
    identity=dict(schema='part_ev_frontier_sporc_v1',method='manybody')
    require(all(all(row.get(k)==v for k,v in identity.items()) for row in (launch,spec,raw)),
            'Memory recovery inspection requires a SPORC frontier manybody campaign')
    source=A.verify_snapshot(output)
    require(launch.get('output')==str(output) and launch.get('platform')=='sporc'
        and all(row.get('source_sha256')==source for row in (launch,spec,raw))
        and spec.get('launch_sha256')==launch['content_hash'] and raw.get('launch_sha256')==launch['content_hash']
        and raw.get('campaign_sha256')==spec['content_hash']
        and spec.get('authorizes_training') is False and spec.get('environment')==launch.get('environment')
        and raw.get('environment_sha256')==A.digest(spec.get('environment'))
        and isinstance(spec.get('data_contents_sha256'),str) and len(spec['data_contents_sha256'])==64
        and raw.get('data_contents_sha256')==spec['data_contents_sha256']
        and all(row.get('science_sha256')==launch.get('science_sha256') for row in (spec,raw))
        and isinstance(launch.get('science_sha256'),str) and len(launch['science_sha256'])==64
        and spec.get('parameters')==raw.get('parameters')==COUNTS,'Manybody source/campaign/benchmark identity changed')
    resources=launch.get('resources',{});runtime=raw.get('runtime',{})
    require(isinstance(resources,dict) and isinstance(runtime,dict),'Malformed execution metadata')
    gpu=runtime.get('gpu',{});require(isinstance(gpu,dict),'Malformed GPU metadata')
    require(runtime.get('platform')=='sporc' and runtime.get('resources')==resources
        and runtime.get('world_size')==2 and runtime.get('global_batch')==512
        and all(resources.get(k)==v for k,v in dict(machine='x86_64',gpu='a100',gpus=2,
            local_batch=256,batchnorm='SyncBatchNorm').items())
        and 'A100' in gpu.get('name','') and gpu.get('capability')==[8,0]
        and type(gpu.get('total_memory')) is int and gpu['total_memory']>0,
        'Actual two-A100 manybody execution metadata required')
    summary=None
    if (output/'summary.json').exists():
        summary=A.checked(output/'summary.json')
        require(all(summary.get(k)==v for k,v in identity.items()),'Saved summary method/schema changed')
    return describe(raw,output=str(output),campaign_sha256=spec['content_hash'],source_sha256=source,
        saved_summary=summary,artifact_sha256={name:A.sha(output/name) for name in
            ('launch.json','campaign.json','source_manifest.json','benchmark.json')+ (('summary.json',) if summary is not None else ())})


def describe(raw,**provenance):
    """Summaries describe raw peaks, not a proved allocator cause or OOM absence."""
    gpu=raw['runtime']['gpu'];capacity=gpu['total_memory'];limit=POLICY['gpu_fraction']*capacity
    rows=[];problems=[];traces={};sample_rows=[]
    def peak(record,stage,rank,arm=None):
        if not isinstance(record,dict):problems.append(f'{stage}/{arm}/{rank}: missing peak record');return
        a,r=record.get('allocated'),record.get('reserved')
        if (type(a) is not int or type(r) is not int or not 0<a<=r<=capacity):
            problems.append(f'{stage}/{arm}/{rank}: invalid allocated/reserved peak fields');return
        rows.append(dict(stage=stage,arm=arm,rank=rank,allocated_bytes=a,reserved_bytes=r,
            allocated_gib=a/2**30,reserved_gib=r/2**30,allocated_over_ceiling=a>limit,
            reserved_over_ceiling=r>limit,reserved_excess_bytes=max(0,r-limit)))
    def ranks(records,name):
        if not isinstance(records,list) or len(records)!=2 or any(not isinstance(r,dict) for r in records) or [r.get('rank') for r in records]!=[0,1]:
            problems.append(name+': both ordered rank records required');return []
        return records
    for record in ranks(raw.get('verification_memory'),'verification_memory'):
        peak(record,'verification',record['rank'])
    models=raw.get('models',{})
    if not isinstance(models,dict) or set(models)!={'control','candidate'}:
        problems.append('Both disposable control and candidate timed arms required');models={}
    for arm,model in models.items():
        if not isinstance(model,dict):problems.append(arm+': missing model record');continue
        peaks=ranks(model.get('memory'),arm+'.memory')
        for record in peaks:peak(record,'whole_arm',record['rank'],arm)
        for phase in ('training','stress'):
            for record in ranks(model.get(phase),arm+'.'+phase):
                windows=record.get('windows')
                if not isinstance(windows,list) or not windows:problems.append(arm+'.'+phase+': missing sampled windows');continue
                values=[]
                for i,window in enumerate(windows):
                    if not isinstance(window,dict):problems.append(f'{arm}/{phase}: malformed window');continue
                    a,r=window.get('allocated_after'),window.get('reserved_after')
                    if type(a) is not int or type(r) is not int or not 0<a<=r<=capacity:
                        problems.append(f'{arm}/{phase}/{record["rank"]}/window{i}: invalid current samples');continue
                    values.append((a,r))
                    whole=next((p for p in peaks if p['rank']==record['rank']),{})
                    wa,wr=whole.get('allocated'),whole.get('reserved')
                    if type(wa) is int and type(wr) is int and (a>wa or r>wr):
                        problems.append(f'{arm}/{phase}/{record["rank"]}/window{i}: sample exceeds whole-arm high water')
                if values:sample_rows.append(dict(arm=arm,phase=phase,rank=record['rank'],windows=len(values),
                    max_sampled_allocated_bytes=max(a for a,r in values),max_sampled_reserved_bytes=max(r for a,r in values),
                    max_sampled_allocated_gib=max(a for a,r in values)/2**30,max_sampled_reserved_gib=max(r for a,r in values)/2**30,
                    any_allocated_over_ceiling=any(a>limit for a,r in values),any_reserved_over_ceiling=any(r>limit for a,r in values)))
        if 'memory_trace' not in model:
            traces[arm]=dict(available=False,status='legacy_no_phase_trace')
            if raw['runtime'].get('memory_lifecycle') is not None:problems.append(arm+': declared memory policy without executed phase traces')
        else:
            try:validate_trace(model,'manybody',arm,capacity)
            except (KeyError,ValueError,TypeError,OverflowError,AttributeError) as exc:traces[arm]=dict(available=True,valid=False,error=f'{type(exc).__name__}: {exc}')
            else:traces[arm]=dict(available=True,valid=True)
    complete=raw.get('complete') is True
    live=any(r['allocated_over_ceiling'] for r in rows)
    reserved=any(r['reserved_over_ceiling'] for r in rows)
    verification_pressure=any(r['stage']=='verification' and (r['allocated_over_ceiling'] or r['reserved_over_ceiling']) for r in rows)
    sampled_pressure=any(r['any_allocated_over_ceiling'] or r['any_reserved_over_ceiling'] for r in sample_rows)
    bad_trace=any(t.get('valid') is False for t in traces.values())
    if problems:status='incomplete_or_inconsistent_memory_records'
    elif not complete:status='incomplete_benchmark'
    elif live:status='live_allocation_headroom_violation'
    elif reserved:status='reserved_peak_only_headroom_violation'
    elif bad_trace:status='phase_trace_violation'
    else:status='memory_numbers_within_ceiling_not_admission'
    recorded_policy=raw['runtime'].get('memory_lifecycle')
    rationale=bool(complete and not problems and not live and reserved and not verification_pressure and not sampled_pressure and not bad_trace and recorded_policy is None)
    if rationale:next_action='Review a fresh full manybody pipeline using the existing boundary correction; old evidence is not promoted.'
    elif live or sampled_pressure or verification_pressure:next_action='Investigate live/sustained-window/verification pressure before assuming boundary cleanup is sufficient.'
    elif recorded_policy is not None:next_action='A memory policy was already recorded; inspect its executed phase traces before repeating the same retry.'
    else:next_action='Inspect incomplete records, trace failures or other admission failures; memory inspection grants no authorization.'
    return dict(schema='manybody_sporc_memory_review_v1',method='manybody',status=status,**provenance,
        benchmark_complete=complete,gpu=gpu,capacity_gib=capacity/2**30,ceiling_fraction=POLICY['gpu_fraction'],ceiling_gib=limit/2**30,
        peaks=rows,sampled_windows=sample_rows,phase_traces=traces,record_problems=problems,recorded_memory_policy=recorded_policy,
        fresh_boundary_retry_has_plausible_rationale=rationale,next_action=next_action,
        authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,
        requires_fresh_benchmark=True,fragmentation_proven=False,oom_diagnosis='Not established by a headroom rejection or by missing legacy OOM counters.',
        note='Read-only authenticated metadata/source inspection. No checkpoints/datasets, Slurm changes or output writes. '
             'Allocated and reserved high waters may occur at different times: their difference is not measured idle-cache size. '
             'Sampled post-step values can miss transients; old pooled peaks cannot localize the offending phase. '
             'The saved summary is historical, not a re-run of all correctness/restart/runtime admission gates.')
