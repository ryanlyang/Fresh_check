"""Torch-free, independent admission arithmetic over authenticated raw evidence."""
import math
from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,IDENTITY_POLICY
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import validate_post_forward_state

from .precision_contract import SENSITIVE
from .config import PROFILE_SCOPES
FP32_OUTPUTS={'mod.shower_grammar.output'}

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
    if arm=='grammar':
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
    expected={'math','geometry','overlap','identity_fp32','identity_amp','active_fp32','active_amp',
              'boundaries_fp32','boundaries_amp','failure_detection','learning','overflow',
              'restart','stream_replay','retention','profile','metrics'}
    require(set(checks)==expected and all(r.get('passed') is True for r in checks.values()),
            'Complete executed correctness/restart/geometry coverage')
    row=checks['math']
    require({(r['n'],r['kind']) for r in row['cases']}==
            {(n,k) for n in (1,2,3,7,17,128) for k in ('random','tie','zero','comb')},
            'Independent tree-shape / support coverage')
    require(all(row.get(k) is True for k in ('inside_outside','brute_force','gradcheck',
            'partition_gradient_marginals','alternate_contraction_order')), 'Exact latent semantics/gradients')
    require(all(finite(row[k]) and 0<=row[k]<=1 for k in ('maximum_value_ratio','maximum_gradient_ratio')),
            'Independent value/gradient oracle bounds')
    readout=row['independent_readout']
    require(all(readout[k] is True for k in ('passed','explicit_node_edge_pools','brute_marginal_readout','inside_outside_readout'))
            and all(finite(readout[k]) and 0<=readout[k]<=1 for k in ('maximum_output_ratio','maximum_gradient_ratio')),
            'Independent end-to-end contextual pooling and marginal readout gradients')
    geometry=checks['geometry']
    require(geometry['backend_sha256']==spec['backend_sha256'] and geometry['native']['passed'] is True
            and geometry['native']['cases']>=27 and all(geometry[k] is True for k in
            ('permutation','child_exchange','near_ties','duplicates','holes','immutable_outputs')),
            'Compiled scaffold semantic/lifetime evidence')
    native=geometry['native']
    require(native['abi_bytes']==53000 and 0<native['max_distance_calls']<=2*128**2
            and all(native[k] is True for k in ('heap_oracle_parity','thread_repeatability','capacity_errors')),
            'Native ABI/capacity/thread and heap operation witnesses')
    from .native_packing_contract import PACKING_VERSION
    require(native.get('native_validation') is True and type(native.get('corruption_cases')) is int
            and native['corruption_cases']>=12,'Compiled structural validation/corruption rejection')
    packing=geometry['packing']
    require(packing['version']==PACKING_VERSION and packing['cases']==[1,2,3,17,63,64,65,97,128]
            and packing['full_batch']==512 and all(packing[k] is True for k in
                ('passed','exact_metadata','legacy_decoder_oracle','stable_reduction_order','unique_owners',
                 'three_bulk_banks','lazy_diagnostics')),'Exact native-array/legacy packing semantics and lifetimes')
    require((packing['full_batch_timing']['events'],packing['full_batch_timing']['particles'])==(512,128)
            and all(finite(packing['full_batch_timing'][k]) and packing['full_batch_timing'][k]>=0 for k in
                ('native_call_seconds','native_validation_seconds','vectorized_packing_seconds','legacy_decode_seconds','legacy_packing_seconds')),
            'Actual full-capacity CPU packing diagnostic timings')
    overlap=checks['overlap']
    require(all(overlap[k] is True for k in ('same_compiled_backend','two_forward_backward','scaffold_exact'))
            and overlap['backend_sha256']==spec['backend_sha256']
            and all(finite(overlap[k]) and 0<=overlap[k]<=1 for k in ('output_ratio','gradient_ratio')),
            'Same-binary synchronous/overlap identity and buffer lifetimes')
    names={r['name'] for r in spec['model_inventories']['grammar']}
    heads={n for n in names if n.startswith('mod.shower_grammar.')}
    require(len(heads)==19,'Prepared full grammar parameter inventory')
    for suffix,amp in (('fp32',False),('amp',True)):
        row=checks['identity_'+suffix]
        require(row['amp']==amp and all(row[k] is True for k in
                ('initial_exact','native_rng_exact','native_state_active'))
                and row['shared_gradient_tensors']==len(spec['model_inventories']['control'])
                and all(finite(row[k]) and 0<=row[k]<=1 for k in ('output_ratio','gradient_ratio')),
                'Zero-head native state/RNG/gradient identity')
        require(row.get('output_dtypes')==dict(control='torch.float16' if amp else 'torch.float32',
                grammar='torch.float32',comparison='torch.float32'),
                'Zero-head native/grammar output precision contract')
        validate_post_forward_state(row['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
        row=checks['active_'+suffix]
        require(row['amp']==amp and row['independent_geometry_and_inside_outside'] is True
                and set(row['active_parameters'])==heads and row['gradient_tensors']==len(names)
                and all(finite(row[k]) and 0<=row[k]<=1 for k in ('maximum_output_ratio','maximum_gradient_ratio')),
                'Active full-model independent geometry/inference/gradient proof')
        row=checks['boundaries_'+suffix]
        calls={'trimmer':1,'embed':1,'pairs':1,'fc':1}
        calls.update({f'block{i}':1 for i in range(8)});calls.update({f'class{i}':1 for i in range(2)})
        require(row['amp']==amp and row['multiplicities']==[1,2,3,4,16,17,63,64,65,97,128]
                and row['native_calls']==calls and all(row[k] is True for k in
                    ('two_forwards','backward_lifetimes','permutation','batch_isolation','exception_cleanup')),
                'Native call count, immutable buffers and padding/forward lifetimes')
    require(all(checks['failure_detection'][k] is True for k in
            ('pre_tanh_overflow_rejected','zero_output_no_bypass','rejected_before_backward','optimizer_not_advanced')),
            'Nonfinite forward rejection before backward/optimizer')
    row=checks['learning']
    require(row['successful_updates']==16 and 16<=row['attempts']<=64 and len(row['history'])==row['attempts']
            and sum(1-r['skipped'] for r in row['history'])==16 and {p['name'] for p in row['parameters']}==heads
            and all(positive(p['gradient_max']) and finite(p['maximum_update']) and p['maximum_update']>=0 for p in row['parameters'])
            and all(p['maximum_update']>0 for p in row['parameters'] if p['name'].endswith('output.weight')),
            'Settled actual learning of all 19 new tensors')
    row=checks['overflow']
    require(row['cuda_amp'] is True and row['skipped']==1 and row['attempts']==2 and row['consumed_batches']==2
            and all(row[k] is True for k in ('optimizer_unchanged_on_skip','next_successful','different_inputs')),
            'Actual CUDA overflow / consumed-input continuation')
    row=checks['restart']
    require(row['updates']==7 and row['full_state'] is True and row['validation_boundaries']==1 and row['validation_transaction'] is True
            and row['actual_stream_replay_required'] is True
            and [r['trial'] for r in row['trials']]==['uninterrupted','repeat','disk','resumed'],
            'Complete populated Ranger/restart trajectories')
    reference=row['trials'][0]['updates']
    for trial in row['trials']:
        require(trial['exact_restore'] is True and trial['validation_transaction'] is True and trial['committed_checks']==1 and len(trial['updates'])==7
                and finite(trial.get('max_error',0)) and trial.get('max_error',0)<=PARITY['restart_absolute']
                and finite(trial.get('max_tolerance_ratio',0)) and trial.get('max_tolerance_ratio',0)<=1,
                'Exact immediate state restore / separately bounded later floating trajectory')
        for actual,target in zip(trial['updates'],reference):
            require(all(actual[k]==target[k] for k in
                    ('attempt','skipped','lookahead','scale','lr','input_sha256','scaffold_sha256','probe_validated_checks'))
                    and actual['skipped']==0 and hash_string(actual['input_sha256']) and hash_string(actual['scaffold_sha256']),
                    'Exact restart inputs/scaffold/discrete schedule')
            limit=min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(target['loss']))
            require(finite(actual['loss']) and abs(actual['loss']-target['loss'])<=limit,'Restart loss bound')
        require([r['probe_validated_checks'] for r in trial['updates']]==[0,0,0,1,1,1,1],
                'Restart crosses the isolated pre/post-validation transaction')
    replay=checks['stream_replay']
    require(replay['real_root_stream'] is True and set(replay['splits'])=={'train','val'},'Actual train/val ROOT stream replay')
    for row in replay['splits'].values():
        require(row['passed'] is True and row['replayed']==2 and row['workers']==2 and row['batch']==512
                and row['private_generator_exact'] is True and hash_string(row['next_input_sha256'])
                and row['next_input_sha256']==row['reference_input_sha256'],'Next-batch/cursor continuation')
    require(all(checks['retention'][k] is True for k in ('two_generations','atomic_pointer','orphan_reconciled')),
            'Bounded transactional generations')
    profile=checks['profile']
    require(all(profile[k] is True for k in ('actual_native_backend','backward_included','finite_profiles','no_unbounded_handles'))
            and set(profile['cases'])=={'real','tie','comb','mixed'}
            and type(profile['visible_forward_backward_flops']) is int,
            'Actual C++/irregular-execution and backward profiling')
    require(set(profile['stages'])==PROFILE_SCOPES and all(type(s['calls']) is int and s['calls']>0
            and finite(s['cpu_us']) and s['cpu_us']>=0 and finite(s['device_us']) and s['device_us']>=0
            for s in profile['stages'].values()),'Executed rake/compress/reverse/transfer profile coverage')
    for row in profile['cases'].values():
        require(positive(row['seconds']) and row['started']==row['completed'] and row['inflight']==0
                and positive(row['cpu_geometry_seconds']) and finite(row['wait_seconds']) and row['wait_seconds']>=0,
                'Tree construction/overlap/memory/handle accounting')
    metric=checks['metrics'];host=metric['host']
    require(metric['events']==5000000 and positive(metric['seconds']) and metric['isolated_cpu_process'] is True
            and host['process_tree_hwm_sum']<=.9*8*2**30 and host['process_tree_rss']<=.9*8*2**30,
            'Isolated 5M-logit metric time/memory evidence')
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
            resident=inf['device_resident']
            require(resident['kind']=='fixed_resident_scaffold_cuda_events_not_end_to_end'
                and resident['warmup']==warm and resident['steps']==steps
                and positive(resident['seconds']) and positive(resident['wall_seconds'])
                and resident['includes_python_launch_gaps'] is True and resident['excludes_geometry_and_metadata_copies'] is True,
                'Separately labeled actual CUDA resident-scaffold timing')
        memory=m['memory'];require(0<memory['allocated']<=memory['reserved']<=.90*gpu['total_memory'],
                                    'Observed GPU allocated/reserved memory ceiling')
        host=host_peak([memory['host']]+[w['host'] for key in ('training','stress') for w in m[key]['windows']])
        require(host<=POLICY['host_memory_fraction']*PLATFORM['memory_gib']*2**30,'Observed host memory ceiling')
    require(row['models']['control']['training']['first_batch_sha256']==
            row['models']['grammar']['training']['first_batch_sha256'],'Comparable initial real-stream input')
    candidate=row['models']['grammar'];io=candidate['io'];file=candidate['finite_file']
    require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True
            and all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds',
                                           'restart_bytes','weights_bytes')),'Actual checkpoint write/read/restore')
    require(len(io['restart_write_samples'])==3 and len(io['weight_write_samples'])==3
            and all(positive(x) for x in io['restart_write_samples']+io['weight_write_samples'])
            and io['restart_seconds']==max(io['restart_write_samples']) and io['weights_seconds']==max(io['weight_write_samples']),
            'Worst of three actual full-state and selected-weight writes')
    p=COUNTS['grammar']
    require(io['restart_bytes']<=24*p+16*2**20 and io['weights_bytes']<=8*p+2**20,
            'Measured serialization exceeds owned storage allowance; revise budget')
    require(file['passed'] is True and file['events']==100000 and file['file']['num_entries']==100000
            and file['reader']=='native_finite_file_workers0'
            and file['sidecar_authenticated'] is True and hash_string(file['sidecar_sha256'])
            and all(positive(file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),
            'Actual finite-file prediction/I/O path')
    require(set(candidate['pathological'])=={'tie','comb','mixed'},'Full-batch pathological coverage')
    for stress in candidate['pathological'].values():
        timed(stress,warmup=10,steps=40,windows=[40],arm='grammar',spec=spec)
        require(host_peak([w['host'] for w in stress['windows']])<=POLICY['host_memory_fraction']*PLATFORM['memory_gib']*2**30,
                'Pathological backward host memory')
        v=stress['fp32_validation']
        require((v['batch'],v['particles'],v['warmup'],v['steps'])==(512,128,1,3) and positive(v['seconds']),
                'Full-batch FP32 pathological validation stress')
        precision(v['precision'],'torch.float32','grammar',spec)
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
        result.update(passed=True,recommendation=dict(arm='grammar',parameters=COUNTS['grammar'],
            train_hours=train_hours,evaluate_hours=evaluate_hours,seconds_per_attempt=seconds_per_attempt,
            train_compute_seconds=train_compute,validation_seconds=validation,write_seconds=writes,
            cold_start_seconds=cold,evaluation_seconds=evaluation,margin=1.30,
            note='One GPU; excludes queue, future replay and unmeasured stalls. No accuracy claim.'))
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:
        result['failures'].append(f'{type(exc).__name__}: {exc}')
    return result
