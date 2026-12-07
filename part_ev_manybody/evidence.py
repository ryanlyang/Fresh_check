"""Torch-free, independent admission arithmetic over authenticated raw evidence."""
import math
from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,IDENTITY_POLICY
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import validate_post_forward_state

from .precision_contract import SENSITIVE
FP32_OUTPUTS=set()

def require(value,message):
    if not value:raise ValueError(message)

def finite(value):
    return type(value) in (int,float) and math.isfinite(value)

def positive(value):
    return finite(value) and value>0

def hash_string(value):
    return isinstance(value,str) and len(value)==64 and all(x in '0123456789abcdef' for x in value)

def precision(row,dtype,arm,spec):
    require(row.get('passed') is True and row.get('expected_activation_dtype')==dtype
            and row.get('parameter_dtypes')==['torch.float32'],'Observed precision policy')
    observed=row.get('observed_activations',{})
    require(set(observed)==set(spec['linear_inventories'][arm]),'Complete native/new linear precision coverage')
    require(all(v==('torch.float32' if n in FP32_OUTPUTS else dtype) for n,v in observed.items()),
            'FP32 output exceptions / actual AMP execution')
    if arm=='manybody':
        require(row.get('sensitive')=={k:['torch.float32'] for k in SENSITIVE},'Sensitive fit precision coverage')

def history(rows,count,lookahead,scale,*,first=1):
    require(type(lookahead) is int and 0<=lookahead<6 and positive(scale),'Initial optimizer/scaler state')
    require(len(rows)==count and [r['attempt'] for r in rows]==list(range(first,first+count)),
            'Exact attempted-update coverage')
    skipped=0
    for row in rows:
        require(finite(row['loss']) and type(row['skipped']) is int and row['skipped'] in (0,1)
                and positive(row['scale']) and row['learning_rate']==.001,'Finite timing loss/LR/scale')
        require((row['gradient_norm'] is None and row['skipped']==1) or positive(row['gradient_norm']),
                'Finite gradient or accounted scaler overflow')
        lookahead=(lookahead+1-row['skipped'])%6
        require(row['lookahead']==lookahead,'Lookahead successful-step schedule')
        require(row['scale']==scale/2 if row['skipped'] else row['scale'] in (scale,scale*2),
                'GradScaler progression')
        scale=row['scale'];skipped+=row['skipped']
    return skipped,lookahead,scale

def timed(row,*,warmup,steps,windows,arm,spec):
    require(row['warmup']==warmup and row['measured_steps']==steps and row['global_batch']==512,
            'Complete timing/stress recipe')
    skips,counter,scale=history(row['warmup_history'],warmup,row['initial_lookahead'],row['initial_scale'])
    require(row['measured_initial_lookahead']==counter and row['measured_initial_scale']==scale,
            'Warmup->measurement handoff')
    skips,counter,scale=history(row['attempts'],steps,counter,scale,first=warmup+1)
    require(skips==row['skips'] and row['final_lookahead']==counter and row['final_scale']==scale,
            'Timed attempt accounting')
    require(skips/steps<POLICY['max_skip_fraction'],'Measured scaler skip ceiling')
    require([w['steps'] for w in row['windows']]==windows and all(positive(w['seconds']) for w in row['windows']),
            'Measured windows')
    seconds=sum(w['seconds'] for w in row['windows'])
    require(positive(row['seconds']) and math.isclose(row['seconds'],seconds,rel_tol=1e-8,abs_tol=1e-6)
            and finite(row['elapsed_seconds']) and row['elapsed_seconds']>=seconds-1e-6,
            'Timing totals/elapsed decomposition')
    require(hash_string(row['first_batch_sha256']) and finite(row['first_fetch_seconds']) and row['first_fetch_seconds']>=0,
            'Initial real batch/fetch evidence')
    precision(row['precision'],'torch.float16',arm,spec)

def host_peak(records):
    peak=0
    for row in records:
        require(type(row.get('process_tree_hwm_sum')) is int and row['process_tree_hwm_sum']>0,
                'Observed process-tree host high water')
        peak=max(peak,row['process_tree_hwm_sum'],row['process_tree_rss'])
        # Only use a real finite cgroup allocation, not a user-wide unlimited group.
        if type(row.get('memory.max')) is int:
            require(row['memory.max']>0,'Invalid cgroup allocation')
            if type(row.get('memory.peak')) is int:peak=max(peak,row['memory.peak'])
        require(row.get('memory.events',{}).get('oom_kill',0)==0 and row.get('memory.events',{}).get('oom',0)==0,
                'Host cgroup OOM event')
    return peak

def validate_checks(checks,spec):
    expected={'math','identity_fp32','identity_amp','active_fp32','active_amp','tiles_fp32','tiles_amp',
              'boundaries_fp32','boundaries_amp','failure_detection','learning','overflow',
              'restart','stream_replay','retention','profile','metrics'}
    require(set(checks)==expected and all(r.get('passed') is True for r in checks.values()),
            'Complete mandatory correctness/restart/health coverage')
    row=checks['math']
    require({(r['n'],r['kind']) for r in row['cases']}==
            {(n,k) for n in (1,2,3,4,6) for k in ('random','constant','zero','tiny','saturated')},
            'Independent direct-enumeration case coverage')
    require(row['body_orders']==[2,3,4] and all(row[k] is True for k in
            ('independent_ordered_enumeration','gradcheck','receiver_exclusion','unsupported_exact_zero')),
            'Direct tuple semantics and gradients')
    require(set(row['semantic'])=={'signed_distinct_not_product_of_means','ordered_factorial',
            'unsupported_gradients_zero','masked_source_gradient_zero','padding_nan_ignored',
            'valid_source_overflow_rejected','actual_head_gradient_oracle','weight_scale_invariance'}
            and all(v is True for v in row['semantic'].values()),'Executable actual-head semantic witnesses')
    for key in ('maximum_raw_tolerance_ratio','maximum_double_tolerance_ratio',
                'maximum_normalized_tolerance_ratio','maximum_gradient_tolerance_ratio'):
        require(finite(row[key]) and 0<=row[key]<=1,'Independent math/oracle bound')
    native_count=len(spec['model_inventories']['control'])
    names={r['name'] for r in spec['model_inventories']['manybody']}
    heads={n for n in names if '.many_body.' in n}
    native_states={n for n in names if '.state.' in n and '.many_body.' not in n}
    biases={n for n in names if '.pair_embed.reference.embed.heads.' in n}
    require(len(heads)==14 and len(native_states)==32,'Prepared native/new gradient inventory')
    for suffix,amp in (('fp32',False),('amp',True)):
        identity=checks['identity_'+suffix]
        require(identity['initial_exact'] is True and identity['native_rng_exact'] is True
                and identity['native_state_active'] is True and identity['amp']==amp
                and identity['shared_gradient_tensors']==native_count
                and [r['label'] for r in identity['comparisons']]==['native_tile16','candidate_zero'],
                'Active native 64/16 and zero-extension identities')
        for comparison in identity['comparisons']:
            require(all(finite(comparison[k]) and 0<=comparison[k]<=1 for k in ('output_ratio','gradient_ratio')),
                    'Native identity bounds')
            validate_post_forward_state(comparison['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
        active=checks['active_'+suffix]
        require(active['amp']==amp and active['independent_ordered_enumeration'] is True
                and set(active['active_parameters'])==heads and set(active['native_state_parameters'])==native_states
                and active['gradient_tensors']==len(names)
                and set(active['layerwise_bias_parameters'])<=biases
                and all(any(f'.heads.{i}.' in n for n in active['layerwise_bias_parameters']) for i in range(8))
                and all(finite(active[k]) and 0<=active[k]<=1 for k in
                        ('maximum_gradient_tolerance_ratio','maximum_output_tolerance_ratio')),
                'Independent active native/new/bias gradient coverage')
        tiles=checks['tiles_'+suffix]
        require(tiles['amp']==amp and tiles['production_tile']==16 and tiles['oracle_tile']==64
                and tiles['checkpoint_vs_uncheckpointed'] is True
                and [r['particles'] for r in tiles['cases']]==[17,65,97]
                and all(all(finite(r[k]) and 0<=r[k]<=1 for k in ('output_ratio','gradient_ratio'))
                        for r in tiles['cases']),'Chunk offsets/tails/checkpoint equivalence')
        boundary=checks['boundaries_'+suffix]
        expected_calls={'trimmer':1,'embed':1,'pairs':1,'fc':1}
        expected_calls.update({f'block{i}':1 for i in range(8)})
        expected_calls.update({f'mha{i}':1 for i in range(8)})
        expected_calls.update({f'class{i}':1 for i in range(2)})
        require(boundary['amp']==amp and boundary['multiplicities']==[1,2,3,4,16,17,63,64,65,97,128]
                and boundary['native_calls']==expected_calls
                and boundary['tile_calls_at_17']=={str(i):1 if i<6 else 2 for i in range(8)}
                and all(boundary[k] is True for k in ('two_forwards','checkpoint_backward','permutation',
                                                     'batch_isolation_eval','exception_cleanup','global_eligibility_verified')),
                'Native call/tile lifecycle and masking boundaries')
    require(all(checks['failure_detection'][k] is True for k in
            ('pre_tanh_overflow_rejected','invalid_supported_mass_rejected','zero_readouts_no_bypass',
             'rejected_before_backward','optimizer_not_advanced')),'Fatal forward health rejection')
    learning=checks['learning']
    require(learning['successful_updates']==16 and 16<=learning['attempts']<=64
            and len(learning['history'])==learning['attempts']
            and sum(1-r['skipped'] for r in learning['history'])==16,'Settled actual learning updates')
    params=learning['parameters']
    require({p['name'] for p in params}==heads and len(params)==14
            and all(positive(p['gradient_max']) and finite(p['maximum_update']) and p['maximum_update']>=0 for p in params)
            and all(p['maximum_update']>0 for p in params if '.readout' in p['name']),
            'All new tensors learn / all six zero readouts move')
    overflow=checks['overflow']
    require(overflow['cuda_amp'] is True and overflow['skipped']==1 and overflow['attempts']==2
            and overflow['consumed_batches']==2 and all(overflow[k] is True for k in
            ('optimizer_unchanged_on_skip','next_successful','different_inputs')),'Actual CUDA scaler skip continuation')
    restart=checks['restart']
    require(restart['updates']==7 and restart['full_state'] is True and restart['validation_boundaries']==1
            and restart['actual_stream_replay_required'] is True
            and [r['trial'] for r in restart['trials']]==['uninterrupted','repeat','disk','resumed'],
            'Complete restart trajectories')
    reference=restart['trials'][0]['updates']
    for trial in restart['trials']:
        require(trial['exact_restore'] is True and len(trial['updates'])==7
                and finite(trial.get('max_error',0)) and trial.get('max_error',0)<=PARITY['restart_absolute']
                and finite(trial.get('max_tolerance_ratio',0)) and trial.get('max_tolerance_ratio',0)<=1,
                'Exact restoration / bounded rolling state')
        for actual,target in zip(trial['updates'],reference):
            require(all(actual[k]==target[k] for k in ('attempt','skipped','lookahead','scale','lr','input_sha256'))
                    and actual['skipped']==0 and hash_string(actual['input_sha256']),'Restart exact update/input identity')
            limit=min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(target['loss']))
            require(finite(actual['loss']) and abs(actual['loss']-target['loss'])<=limit,'Restart loss bound')
    replay=checks['stream_replay']
    require(replay['real_root_stream'] is True and set(replay['splits'])=={'train','val'},'Actual train/val replay')
    for row in replay['splits'].values():
        require(row['passed'] is True and row['replayed']==2 and row['workers']==2 and row['batch']==512
                and row['private_generator_exact'] is True and hash_string(row['next_input_sha256'])
                and row['next_input_sha256']==row['reference_input_sha256'],'Actual next-batch continuation')
    require(all(checks['retention'][k] is True for k in ('two_generations','atomic_pointer','orphan_reconciled')),
            'Bounded transactional retention')
    scopes={'native_model_forward','manybody.native_state_features','manybody.role_projection',
            'manybody.weight_normalization','manybody.moments','manybody.distinct_correction',
            'manybody.order_normalization','manybody.readouts','backward','optimizer'}
    profile=checks['profile']
    require(set(profile['stages'])==scopes and profile['checkpoint_recomputation_included'] is True
            and profile['analytical_full128_added_forward_subtotal']==364904448
            and all(r['calls']>0 and finite(r['cpu_us']) and finite(r['device_us']) for r in profile['stages'].values())
            and type(profile['visible_forward_backward_flops']) is int,'Active stage and recomputation profile')
    metric=checks['metrics'];host=metric['host']
    require(metric['events']==5000000 and positive(metric['seconds']) and metric['isolated_cpu_process'] is True
            and host['process_tree_hwm_sum']<=.9*8*2**30 and host['process_tree_rss']<=.9*8*2**30,
            'Isolated full-size metric/report memory/time fixture')
    host_peak([host])

def validate(row,spec,launch):
    require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw evidence checksum')
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'Incomplete benchmark')
    require(row.get('campaign_sha256')==spec['content_hash'] and row.get('launch_sha256')==launch['content_hash']
            and row.get('science_sha256')==spec['science_sha256'] and row.get('source_sha256')==spec['source_sha256']
            and row.get('data_contents_sha256')==spec['data_contents_sha256']
            and row.get('environment_sha256')==digest(spec['environment']) and row.get('parameters')==COUNTS,
            'Scientific/source/data/runtime evidence authority')
    require(positive(row['seconds']) and row['seconds']<=POLICY['max_seconds'],'Benchmark internal deadline')
    require(0<row['storage']['probe_bytes']<=POLICY['benchmark_bytes']
            and 0<row['storage']['source_bytes']<=POLICY['source_bytes']
            and row['storage']['output_bytes']>=row['storage']['probe_bytes']+row['storage']['source_bytes'],
            'Observed owned benchmark/source storage ceiling')
    runtime=row['runtime'];gpu=runtime['gpu']
    require(runtime['platform']=='tigris' and runtime['resources']==PLATFORM and runtime['global_batch']==512
            and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False
            and 'GH200' in gpu['name'] and type(gpu['cuda_rng_state_bytes']) is int
            and gpu['cuda_rng_state_bytes']>0 and positive(gpu['total_memory']), 'One-GH200 observed execution identity')
    validate_checks(row['checks'],spec)
    require(set(row['models'])==set(COUNTS),'Both disposable timed models required')
    for arm,m in row['models'].items():
        require(m['arm']==arm and m['parameters']==COUNTS[arm]
                and m['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
                and positive(m['cold_start_seconds']),'Fresh seeded capacity/timing model')
        timed(m['training'],warmup=20,steps=4200,windows=POLICY['windows'],arm=arm,spec=spec)
        timed(m['stress'],warmup=10,steps=40,windows=[40],arm=arm,spec=spec)
        v=m['validation'];require(v['events']==128000 and positive(v['seconds'])
            and finite(v['metric_seconds']) and 0<=v['metric_seconds']<v['seconds'],'Real streaming validation timing')
        precision(v['precision'],'torch.float32',arm,spec)
        for name,batch,warm,steps in (('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)):
            inf=m['inference'][name]
            require((inf['batch'],inf['particles'],inf['warmup'],inf['steps'])==(batch,128,warm,steps)
                    and positive(inf['seconds']),'Full-128 FP32 inference coverage')
            precision(inf['precision'],'torch.float32',arm,spec)
        memory=m['memory'];require(0<memory['allocated']<=memory['reserved']<=.90*gpu['total_memory'],
                                    'Observed GPU allocated/reserved memory ceiling')
        host=host_peak([memory['host']]+[w['host'] for key in ('training','stress') for w in m[key]['windows']])
        require(host<=POLICY['host_memory_fraction']*PLATFORM['memory_gib']*2**30,'Observed host memory ceiling')
    require(row['models']['control']['training']['first_batch_sha256']==
            row['models']['manybody']['training']['first_batch_sha256'],'Comparable initial real-stream input')
    candidate=row['models']['manybody'];io=candidate['io'];file=candidate['finite_file']
    require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True
            and all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds',
                                           'restart_bytes','weights_bytes')),'Actual checkpoint write/read/restore')
    p=COUNTS['manybody']
    require(io['restart_bytes']<=24*p+16*2**20 and io['weights_bytes']<=8*p+2**20,
            'Measured serialization exceeds owned storage allowance; revise budget')
    require(file['passed'] is True and file['events']==100000 and file['file']['num_entries']==100000
            and file['reader']=='native_finite_file_workers0'
            and all(positive(file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),
            'Actual finite-file prediction/I/O path')
    return candidate

def summarize(row,spec,launch):
    result=dict(schema=SCHEMA,passed=False,complete=row.get('complete',False),authorizes_training=False,
                failures=[],recommendation=None)
    try:
        m=validate(row,spec,launch);io=m['io'];v=m['validation'];f=m['finite_file']
        seconds_per_attempt=max(w['seconds']/w['steps'] for w in m['training']['windows'])
        train_compute=1000000*seconds_per_attempt;validation=500*v['seconds']
        writes=1102*io['restart_seconds']+51*io['weights_seconds'];cold=m['cold_start_seconds']
        train_hours=math.ceil(1.30*(train_compute+validation+writes+cold)/3600)
        evaluation=max(5000000/128000*(v['seconds']-v['metric_seconds']),50*f['processing_seconds'])
        evaluation+=50*(f['write_seconds']+f['read_seconds'])+io['weights_load_seconds']+row['checks']['metrics']['seconds']
        evaluate_hours=math.ceil(1.30*evaluation/3600)
        require(train_hours<=launch['max_train_hours'] and evaluate_hours<=launch['max_evaluate_hours'],
                'Measured recommendation exceeds reviewed ceiling; never clamp walltime')
        result.update(passed=True,recommendation=dict(arm='manybody',parameters=COUNTS['manybody'],
            train_hours=train_hours,evaluate_hours=evaluate_hours,seconds_per_attempt=seconds_per_attempt,
            train_compute_seconds=train_compute,validation_seconds=validation,write_seconds=writes,
            cold_start_seconds=cold,evaluation_seconds=evaluation,margin=1.30,
            note='One GPU; excludes queue, future replay and unmeasured stalls. No accuracy claim.'))
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:
        result['failures'].append(f'{type(exc).__name__}: {exc}')
    return result
