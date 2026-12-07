"""Torch-free, independent admission arithmetic over authenticated raw evidence."""
import math
from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,IDENTITY_POLICY
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import validate_post_forward_state

from .config import SENSITIVE,PROFILE_SCOPES,FP32_OUTPUTS,COUNT_KEYS
from .observations import empty_counts,add_counts,supported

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
    if arm=='frames':
        require(row.get('sensitive')=={k:[v] for k,v in SENSITIVE.items()},'Sensitive fit precision coverage')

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
        physical_counts(row['physical_counts'],512)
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
    require(skips/steps<=POLICY['max_skip_fraction'],'Measured scaler skip ceiling')
    require([w['steps'] for w in row['windows']]==windows and all(positive(w['seconds']) for w in row['windows']),
            'Measured windows')
    seconds=sum(w['seconds'] for w in row['windows'])
    require(positive(row['seconds']) and math.isclose(row['seconds'],seconds,rel_tol=1e-8,abs_tol=1e-6)
            and finite(row['elapsed_seconds']) and row['elapsed_seconds']>=seconds-1e-6,
            'Timing totals/elapsed decomposition')
    require(hash_string(row['first_batch_sha256']) and finite(row['first_fetch_seconds']) and row['first_fetch_seconds']>=0,
            'Initial real batch/fetch evidence')
    precision(row['precision'],'torch.float16',arm,spec)
    if arm=='frames':
        require(row.get('health_samples'),'Missing sampled physical diagnostics')
        for sample in row['health_samples']:physical_health(sample['diagnostics'])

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

def physical_counts(row,events):
    result=add_counts(empty_counts(),row)
    require(result['jets']==events,'Physical event/cursor accounting')
    return result


def physical_health(row):
    require(set(row)>={'proxy','after4','after6','block4','block5','block6','block7'},'Complete observed physical stage diagnostics')
    proxy=row['proxy']
    require(type(proxy['jets']) is int and proxy['jets']>0 and 0<=proxy['unsupported']<=proxy['jets']
            and finite(proxy['maximum_relative_deficit']) and proxy['maximum_relative_deficit']>=0,'Observed proxy diagnostics')
    for stage in ('after4','after6'):
        s=row[stage]
        require(s['healthy'] is True and positive(s['gamma_max']) and s['gamma_max']<=1024.001
            and finite(s['rho_min']) and s['rho_min']>=1/1024**2-1e-12
            and .05<=s['coefficient_min']<=s['coefficient_max']<=.95
            and 0<=s['support_mean']<=1+1e-6 and 0<=s['fallback_fraction']<=1
            and 0<=s['transition_fraction']<=1 and finite(s['observer_separation_mean'])
            and s['observer_separation_min']>=-1e-6 and s['h_min']>=-1e-6 and s['h_max']<=1+1e-6
            and 0<=s['z_sum_max_error']<=1e-10,'Finite bounded physical observer/support/features')
    for i in range(4,8):
        s=row[f'block{i}']
        require(all(finite(s[k]) and s[k]>=0 for k in ('bias_rms','frame_value_rms','native_value_rms'))
            and 0<=s['bias_saturation']<=1,'Observed finite frame bias/value diagnostics')


def validate_checks(checks,spec):
    expected={'math','identity_fp32','identity_amp','active_fp32','active_amp','chunks_fp32','chunks_amp',
              'attention_fp32','attention_amp','boundaries_fp32','boundaries_amp','failure_detection',
              'learning','overflow','restart','stream_replay','retention','profile','metrics'}
    require(set(checks)==expected and all(r.get('passed') is True for r in checks.values()),'Complete mandatory executed frame gates')
    row=checks['math']
    require(set(row['cases'])=={'ordinary','rest','zero','tiny','collinear','proxy_roundoff','unsupported','highboost','transition'}
            and all(row.get(k) is True for k in ('independent_boost_matrix','independent_minkowski_pairs',
                'complementary_conservation','gradcheck','interior_fallback_gradients','causal_proxy_policy','independent_derived_features')),
            'Independent physical/fallback/gradient coverage')
    require(all(finite(row[k]) and 0<=row[k]<=1 for k in ('maximum_value_ratio','maximum_mass_ratio','maximum_gradient_ratio')),
            'Physical independent oracle bounds')
    require(row['highboost_feature_boundary']=='fp32_18_channel_v1' and finite(row['maximum_highboost_feature_ratio'])
        and 0<=row['maximum_highboost_feature_ratio']<=1,'Independent high-boost actual network feature boundary')
    fd=row['scorer_finite_difference']
    require(fd['passed'] is True and fd['indices']==[0,7,31] and fd['epsilon']==1e-5
            and finite(fd['maximum_ratio']) and 0<=fd['maximum_ratio']<=1,'Actual scorer finite differences')
    names={r['name'] for r in spec['model_inventories']['frames']}
    heads={n for n in names if n.startswith('mod.reference_frames.') or '.frame_bias.' in n or n.endswith('.frame_output')}
    states={n for n in names if '.state.' in n}
    biases={n for n in names if '.pair_embed.reference.embed.heads.' in n}
    require(len(heads)==28 and len(states)==32,'Full native/new parameter inventory')
    for suffix,amp in (('fp32',False),('amp',True)):
        row=checks['identity_'+suffix]
        require(row['amp']==amp and all(row[k] is True for k in ('initial_exact','native_rng_exact','native_state_active'))
            and row['shared_gradient_tensors']==len(spec['model_inventories']['control'])
            and all(finite(row[k]) and 0<=row[k]<=1 for k in ('output_ratio','gradient_ratio')),'Native identity and RNG')
        validate_post_forward_state(row['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
        row=checks['active_'+suffix]
        require(row['amp']==amp and row['independent_dense_pair_encoding'] is True and set(row['active_parameters'])==heads
            and set(row['native_state_parameters'])==states and row['gradient_tensors']==len(names)
            and set(row['layerwise_bias_parameters'])<=biases
            and all(any(f'.heads.{i}.' in n for n in row['layerwise_bias_parameters']) for i in range(8))
            and all(finite(row[k]) and 0<=row[k]<=1 for k in ('maximum_output_ratio','maximum_gradient_ratio')),
            'All active native/frame gradients and independent dense encoding')
        row=checks['chunks_'+suffix]
        require(row['amp']==amp and row['production_chunk']==64 and row['reference_chunk']==128
            and row['checkpoint_vs_dense'] is True and [r['particles'] for r in row['cases']]==[17,67,128]
            and all(all(finite(r[k]) and 0<=r[k]<=1 for k in ('output_ratio','gradient_ratio')) for r in row['cases']),
            'Chunk tails/boundaries and explicit checkpoint arguments')
        row=checks['attention_'+suffix]
        require(row['amp']==amp and row['native_calls']==1 and row['dropout_calls']==1
            and all(row[k] is True for k in ('post_dropout_exact','rng_exact','nonunit_dropout_rows','no_double_output_bias'))
            and all(finite(row[k]) and 0<=row[k]<=1 for k in ('maximum_output_ratio','maximum_gradient_ratio')),
            'One native attention/dropout and shared literal post-dropout messages')
        row=checks['boundaries_'+suffix]
        calls={'trimmer':1,'embed':1,'pairs':1,'fc':1}
        calls.update({f'block{i}':1 for i in range(8)});calls.update({f'mha{i}':1 for i in range(8)});calls.update({f'class{i}':1 for i in range(2)})
        require(row['amp']==amp and row['multiplicities']==[1,2,3,4,16,17,63,64,67,97,128] and row['native_calls']==calls
            and all(row[k] is True for k in ('two_forwards','backward_lifetimes','permutation','batch_isolation','exception_cleanup','stage_B_through_A')),
            'Mask/lifetime/source-stage and refreshed H6-to-A feedback')
    require(all(checks['failure_detection'][k] is True for k in ('nonfinite_scorer_rejected','zero_outputs_no_bypass','rejected_before_backward','optimizer_not_advanced')),
            'Forward nonfinite cannot be hidden by zero-initialized outputs')
    row=checks['learning']
    require(row['successful_updates']==16 and 16<=row['attempts']<=64 and len(row['history'])==row['attempts']
        and sum(1-r['skipped'] for r in row['history'])==16 and {p['name'] for p in row['parameters']}==heads
        and all(positive(p['gradient_max']) and finite(p['maximum_update']) and p['maximum_update']>=0 for p in row['parameters'])
        and all(p['maximum_update']>0 for p in row['parameters'] if '.frame_bias.' in p['name'] or p['name'].endswith('.frame_output')),
        'Settled learning of all 28 tensors and activation of all output heads')
    row=checks['overflow']
    require(row['cuda_amp'] is True and row['skipped']==1 and row['attempts']==2 and row['consumed_batches']==2
        and all(row[k] is True for k in ('optimizer_unchanged_on_skip','next_successful','different_inputs')),'Actual CUDA scaler overflow continuation')
    row=checks['restart']
    require(row['updates']==7 and row['full_state'] is True and row['validation_boundaries']==1 and row['validation_transaction'] is True
        and row['actual_stream_replay_required'] is True
        and [r['trial'] for r in row['trials']]==['uninterrupted','repeat','disk','resumed'],'Complete populated Ranger/cursor restart')
    reference=row['trials'][0]['updates']
    for trial in row['trials']:
        require(trial['exact_restore'] is True and trial['validation_transaction'] is True and trial['committed_checks']==1
            and len(trial['updates'])==7 and finite(trial.get('max_error',0)) and trial.get('max_error',0)<=PARITY['restart_absolute']
            and finite(trial.get('max_tolerance_ratio',0)) and trial.get('max_tolerance_ratio',0)<=1,
            'Exact immediate restoration and separately bounded later trajectories')
        for actual,target in zip(trial['updates'],reference):
            require(all(actual[k]==target[k] for k in ('attempt','skipped','lookahead','scale','lr','input_sha256','physical_counts','probe_validated_checks'))
                and actual['skipped']==0 and hash_string(actual['input_sha256']),'Exact input/update/counter restart schedule')
            physical_counts(actual['physical_counts'],10)
            limit=min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(target['loss']))
            require(finite(actual['loss']) and abs(actual['loss']-target['loss'])<=limit,'Restart loss bound')
        require([r['probe_validated_checks'] for r in trial['updates']]==[0,0,0,1,1,1,1],'Pre/post-validation commit continuation')
    replay=checks['stream_replay']
    require(replay['real_root_stream'] is True and set(replay['splits'])=={'train','val'},'Actual continuous stream replay')
    for row in replay['splits'].values():
        require(row['passed'] is True and row['replayed']==2 and row['workers']==2 and row['batch']==512
            and row['private_generator_exact'] is True and hash_string(row['next_input_sha256'])
            and row['next_input_sha256']==row['reference_input_sha256'],'Real next-input/cursor/private-generator identity')
    require(all(checks['retention'][k] is True for k in ('two_generations','atomic_pointer','orphan_reconciled')),'Transactional bounded retention')
    profile=checks['profile']
    require(profile['backward_and_recomputation'] is True and profile['no_bound_views'] is True
        and set(profile['cases'])=={'real','highboost','transition','collinear_low','mixed'}
        and set(profile['stages'])==PROFILE_SCOPES and type(profile['visible_forward_backward_flops']) is int
        and profile['analytic_full128_partial_forward_macs_per_jet']==146817024
        and isinstance(profile['excluded_operations'],list),'Observed physical/encoding/recompute/full-backward profile')
    for s in profile['stages'].values():
        require(type(s['calls']) is int and s['calls']>0 and finite(s['cpu_us']) and s['cpu_us']>=0
            and finite(s['device_us']) and s['device_us']>=0,'Observed stage timings')
    for c in profile['cases'].values():
        require(positive(c['seconds']) and c['caches_clear'] is True,'Profile lifetime accounting')
        physical_health(c['health'])
    metric=checks['metrics'];host=metric['host']
    require(metric['events']==5000000 and positive(metric['seconds']) and metric['isolated_cpu_process'] is True
        and host['process_tree_hwm_sum']<=.9*8*2**30 and host['process_tree_rss']<=.9*8*2**30,
        'Isolated full-5M metric time/memory fixture')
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
        live=[w['allocated_after'] for w in m['training']['windows']]
        require(all(type(v) is int and v>0 for v in live) and live[-1]-live[0]<=POLICY['allocation_growth_bytes'],
                'Post-backward live allocation growth')
        require(all(type(w['reserved_after']) is int and w['allocated_after']<=w['reserved_after']<=.9*gpu['total_memory'] for w in m['training']['windows']),
                'Observed per-window allocator bounds')
        timed(m['stress'],warmup=10,steps=40,windows=[40],arm=arm,spec=spec)
        v=m['validation'];require(v['events']==128000 and positive(v['seconds'])
            and finite(v['metric_seconds']) and 0<=v['metric_seconds']<v['seconds'],'Real streaming validation timing')
        precision(v['precision'],'torch.float32',arm,spec)
        for name,batch,warm,steps in (('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)):
            inf=m['inference'][name]
            require((inf['batch'],inf['particles'],inf['warmup'],inf['steps'])==(batch,128,warm,steps)
                    and positive(inf['seconds']),'Full-128 FP32 inference coverage')
            precision(inf['precision'],'torch.float32',arm,spec)
            require(positive(inf['cuda_event_seconds']) and inf['device_scope']=='device_resident_inputs_includes_all_frame_math_and_python_launch_gaps'
                    and inf['input_transfer_excluded'] is True,'Resident-input CUDA timing includes all frame math')
            require(positive(inf['host_standard_inputs_seconds']) and inf['host_standard_inputs_include_transfer'] is True,
                    'Separate transfer-inclusive whole-model inference walltime')
        memory=m['memory'];require(0<memory['allocated']<=memory['reserved']<=.90*gpu['total_memory'],
                                    'Observed GPU allocated/reserved memory ceiling')
        host=host_peak([memory['host']]+[w['host'] for key in ('training','stress') for w in m[key]['windows']])
        require(host<=POLICY['host_memory_fraction']*PLATFORM['memory_gib']*2**30,'Observed host memory ceiling')
    require(row['models']['control']['training']['first_batch_sha256']==
            row['models']['frames']['training']['first_batch_sha256'],'Comparable initial real-stream input')
    candidate=row['models']['frames'];io=candidate['io'];file=candidate['finite_file']
    total=empty_counts()
    for attempt in candidate['training']['attempts']:total=add_counts(total,physical_counts(attempt['physical_counts'],512))
    require(supported(total),'Sampled real training unsupported noncausal ceiling')
    require(supported(physical_counts(candidate['validation']['physical_counts'],128000)),'Sampled real validation unsupported ceiling')
    physical_counts(file['physical_counts'],100000)
    require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True
            and all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds',
                                           'restart_bytes','weights_bytes')),'Actual checkpoint write/read/restore')
    require(len(io['restart_write_samples'])==3 and len(io['weight_write_samples'])==3
            and all(positive(x) for x in io['restart_write_samples']+io['weight_write_samples'])
            and io['restart_seconds']==max(io['restart_write_samples']) and io['weights_seconds']==max(io['weight_write_samples']),
            'Worst of three actual full-state and selected-weight writes')
    p=COUNTS['frames']
    require(io['restart_bytes']<=24*p+16*2**20 and io['weights_bytes']<=8*p+2**20,
            'Measured serialization exceeds owned storage allowance; revise budget')
    require(file['passed'] is True and file['events']==100000 and file['file']['num_entries']==100000
            and file['reader']=='native_finite_file_workers0'
            and file['sidecar_authenticated'] is True and hash_string(file['sidecar_sha256'])
            and all(positive(file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),
            'Actual finite-file prediction/I/O path')
    require(set(candidate['pathological'])=={'highboost','transition','collinear_low','mixed'},'Full-batch pathological coverage')
    for stress in candidate['pathological'].values():
        timed(stress,warmup=10,steps=40,windows=[40],arm='frames',spec=spec)
        require(host_peak([w['host'] for w in stress['windows']])<=POLICY['host_memory_fraction']*PLATFORM['memory_gib']*2**30,
                'Pathological backward host memory')
        v=stress['fp32_validation']
        require((v['batch'],v['particles'],v['warmup'],v['steps'])==(512,128,1,3) and positive(v['seconds']),
                'Full-batch FP32 pathological validation stress')
        precision(v['precision'],'torch.float32','frames',spec)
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
        result.update(passed=True,recommendation=dict(arm='frames',parameters=COUNTS['frames'],
            train_hours=train_hours,evaluate_hours=evaluate_hours,seconds_per_attempt=seconds_per_attempt,
            train_compute_seconds=train_compute,validation_seconds=validation,write_seconds=writes,
            cold_start_seconds=cold,evaluation_seconds=evaluation,margin=1.30,
            note='One GPU; excludes queue, future replay and unmeasured stalls. No accuracy claim.'))
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:
        result['failures'].append(f'{type(exc).__name__}: {exc}')
    return result
