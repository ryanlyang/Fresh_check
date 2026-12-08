"""Torch-free, independent admission arithmetic over authenticated raw evidence."""
import math
from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,IDENTITY_POLICY
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import validate_post_forward_state

from .config import HEAD_LINEARS
SENSITIVE={k:['torch.float32' if k in {'projection','score_linear','neural','correction'} else 'torch.float64']
           for k in ('projection','score_linear','masses','moments','matrix','iterations','statistics','svec','neural','correction')}
FP32_OUTPUTS={'mod.covariance.'+name for name in HEAD_LINEARS}
CHECKS={'math','identity_fp32','identity_amp','active_fp32','active_amp','boundaries_fp32',
        'boundaries_amp','failure_detection','learning','restart','stream_replay','retention','profile','metrics','adversarial_stress'}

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
    if arm=='covariance':
        require(row.get('sensitive')==SENSITIVE,'Observed FP64 matrix/FP32 neural coverage')



def covariance_health(row,events,*,supported=False):
    from .observations import HEALTH_KEYS,COUNTERS
    require(set(row)==HEALTH_KEYS,'Complete matrix/support/collapse health record')
    require(all(type(row[k]) is int and row[k]>=0 for k in COUNTERS) and row['events']==events,
            'Covariance health event/counter coverage')
    require(all(finite(v) for k,v in row.items() if k not in COUNTERS),'Finite covariance diagnostics')
    require(all(row[k]<=events for k in ('low_support','singletons','zero_covariance','floor_dominated','active','offdiagonal'))
            and row['diagonal_repairs']<=32*events and row['projection_saturated']<=128*32*events
            and row['score_saturated']<=128*events,'Bounded covariance strata')
    require(0<=row['mass_error_max']<=1e-12 and 0<=row['skew_max']<=1e-12
            and 0<=row['root_residual_max']<=1e-9 and 0<=row['coupled_residual_max']<=1e-9
            and 0<=row['trace_min']<=row['trace_max']<=32+1e-9
            and 1-1e-10<=row['neff_min']<=row['neff_max']<=128+1e-10
            and .05+.45*32/159-1e-10<=row['alpha_min']<=row['alpha_max']<=.5+1e-10
            and 0<=row['offdiagonal_fraction_max']<=1+1e-10
            and -1e-10<=row['entropy_min']<=row['entropy_max']<=1+1e-10
            and row['floor_slack_min']>=-1e-10 and row['correction_max']>=0,
            'Observed normalization/spectrum/support/root health bounds')
    if supported:require(row['active']>0 and row['offdiagonal']>0,'Inactive/diagonal path cannot admit full-covariance stress')

def validate_math(row,*,small=False):
    kinds=('ordinary','constant','near_constant','rank_one','masked','extreme_scores','floor_dominated','maximal_trace')
    expected={(n,k) for n in ((1,3) if small else (1,2,3,32,128)) for k in kinds}
    cases=row.get('cases',[])
    require(row.get('passed') is True and len(cases)==len(expected)
            and {(r['n'],r['kind']) for r in cases}==expected
            and all(r['finite_gradient'] is True and finite(r['root_residual']) and 0<=r['root_residual']<=1e-9
                    and finite(r['coupled_residual']) and 0<=r['coupled_residual']<=1e-9 for r in cases),
            'Complete independent moment/matrix boundary evidence')
    require(all(row[k] is True for k in ('scalar_covariance_reference','finite_program_reference',
            'every_iteration_reference','complex_step','gradcheck','repeated_eigenvalue_frechet','composed_frechet'))
            and row['complex_steps']==[1e-20,1e-24],'Independent finite program/complex-step/Frechet coverage')
    require(all(finite(row[k]) and row[k]>=0 for k in ('maximum_value_error','maximum_value_tolerance_ratio',
            'maximum_gradient_error','maximum_gradient_tolerance_ratio','complex_step_stability',
            'converged_relative_error','frechet_tolerance_ratio','composed_frechet_error'))
            and row['maximum_value_tolerance_ratio']<=1 and row['maximum_gradient_tolerance_ratio']<=1
            and row['maximum_value_error']<=2e-8
            and row['complex_step_stability']<=1e-8 and row['converged_relative_error']<=1e-9
            and row['frechet_tolerance_ratio']<=1,'Measured finite versus converged value/gradient bounds')
    actual=row['actual_directional_gradient'];references=row['complex_step_references']
    converged=row['converged_directional_references']
    require(finite(actual) and len(references)==len(converged)==2
            and all(finite(v) for v in references+converged),'Complete raw directional reference values')
    gradient_error=max(abs(actual-v) for v in references)
    require(row['maximum_gradient_error']==gradient_error
            and row['maximum_gradient_tolerance_ratio']==gradient_error/(1e-8+1e-6*abs(references[0]))
            and row['complex_step_stability']==abs(references[0]-references[1])
            and row['composed_frechet_error']==max(abs(actual-v) for v in converged)
            and row['composed_frechet_error']<=1e-8+1e-6*abs(actual),
            'Independently reconstructed finite/composed Frechet directional errors')
    require(finite(row['normalized_eigenvalue_min']) and finite(row['normalized_eigenvalue_max'])
            and row['normalized_eigenvalue_min']>=(.05+.45*32/159)/32-1e-10
            and row['normalized_eigenvalue_min']<=row['normalized_eigenvalue_max']<=1-31*(.05+.45*32/159)/32+1e-10,
            'Observed normalized spectral regime')
    c=row['collision']
    require(c['passed'] is True and c['native_context_fixed'] is True
            and c['control_diagonalizes_before_shrinkage'] is True
            and finite(c['identical_statistics_error']) and 0<=c['identical_statistics_error']<=1e-10
            and finite(c['diagonal_packet_error']) and 0<=c['diagonal_packet_error']<=1e-10
            and all(finite(c[k]) and c[k]>1e-3 for k in ('sign_difference','magnitude_difference'))
            and finite(c['root_diagonal_leak']) and c['root_diagonal_leak']>1e-4
            and len(c['full_logits'])==len(c['diagonal_logits'])==3
            and all(finite(v) for v in c['full_logits']+c['diagonal_logits'])
            and abs(c['full_logits'][0]-c['full_logits'][1])>1e-6
            and max(c['diagonal_logits'])-min(c['diagonal_logits'])<=1e-10,
            'Signed/magnitude correlation collision and nonleaking diagonal control')

def validate_cpu_math(row):validate_math(row,small=True)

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
    if arm=='covariance':
        for record in row['warmup_history']+row['attempts']:
            covariance_health(record['covariance_health'],512,supported=steps==40)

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
    require(set(checks)==CHECKS and all(r.get('passed') is True for r in checks.values()),
            'Complete mandatory correctness/restart/health coverage')
    validate_math(checks['math'])
    native_count=len(spec['model_inventories']['control'])
    candidate_names={r['name'] for r in spec['model_inventories']['covariance']}
    heads={n for n in candidate_names if n.startswith('mod.covariance.')}
    native_states={n for n in candidate_names if '.state.' in n}
    require(len(heads)==20 and len(native_states)==32,'Prepared native/new gradient inventory')
    for suffix,amp in (('fp32',False),('amp',True)):
        identity=checks['identity_'+suffix]
        require(identity['initial_exact'] is True and identity['native_rng_exact'] is True
                and identity['amp']==amp and identity['shared_gradient_tensors']==native_count,
                'Native identity/RNG/gradient proof')
        validate_post_forward_state(identity['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
        active=checks['active_'+suffix]
        require(active['amp']==amp and active['independent_finite_program'] is True
                and set(active['active_parameters'])==heads and set(active['native_state_parameters'])==native_states
                and set(active['native_bias_parameters'])=={n for n in candidate_names if '.embed.heads.' in n}
                and active['gradient_tensors']==len(candidate_names)
                and finite(active['maximum_gradient_tolerance_ratio']) and 0<=active['maximum_gradient_tolerance_ratio']<=1,
                'Active independent full-model/gradient coverage')
        boundary=checks['boundaries_'+suffix]
        expected={'trimmer':1,'embed':1,'pairs':1,'fc':1}
        expected.update({f'block{i}':1 for i in range(8)});expected.update({f'class{i}':1 for i in range(2)})
        expected.update({f'mha{i}':1 for i in range(8)})
        require(boundary['amp']==amp and boundary['multiplicities']==[1,2,16,17,65,97,128]
                and boundary['native_calls']==expected and all(boundary[k] is True for k in
                ('two_forwards','checkpoint_backward','permutation','batch_isolation_eval','exception_cleanup')),
                'Native call counts, boundaries, symmetry or cleanup')
    failure=checks['failure_detection']
    require(all(failure[k] is True for k in ('invalid_neural','invalid_score','invalid_matrix','invalid_spd',
            'amp_skip_schedule','forward_failure_rejected_before_backward','optimizer_not_advanced')),
            'Forward matrix/domain failures are not ordinary AMP skips')
    stress=checks['adversarial_stress']
    require(stress['events']==512 and stress['particles']==128
            and [r['kind'] for r in stress['cases']]==['rank_one','isotropic','constant','floor_dominated','maximal_trace'],
            'Full-capacity adversarial matrix stress coverage')
    for case in stress['cases']:
        covariance_health(case['covariance_health'],512,supported=case['kind'] in ('rank_one','maximal_trace'))
        require(case['skipped']==0 and finite(case['loss']) and
            case['scope']=='full_native_model_declared_projected_pattern_not_projection_gradient_evidence',
            'Adversarial health/scope and non-skipped backward')
        if case['kind']=='constant':
            require(case['covariance_health']['zero_covariance']==512 and case['covariance_health']['active']==0
                    and case['covariance_health']['correction_max']==0,'Constant covariance did not gate the whole adapter')
    learning=checks['learning'];require(learning['successful_updates']==16 and 16<=learning['attempts']<=64,
                                     'Settled learning probe')
    require(len(learning['history'])==learning['attempts'] and
            sum(1-r['skipped'] for r in learning['history'])==16,'Learning update accounting')
    params=learning['parameters']
    require({p['name'] for p in params}==heads and len(params)==20
            and all(finite(p['gradient_max']) and p['gradient_max']>=0 and finite(p['maximum_update']) and p['maximum_update']>=0 for p in params)
            and all(p['gradient_max']>0 for p in params if not p['name'].endswith('.bias'))
            and all(p['maximum_update']>0 for p in params if p['name'].endswith('output.weight')),
            'Learning parameter gradients/zero-output movement')
    restart=checks['restart']
    require(restart['updates']==7 and restart['full_state'] is True and restart['validation_boundaries']==1
            and restart['actual_stream_replay_required'] is True
            and [r['trial'] for r in restart['trials']]==['uninterrupted','repeat','disk','resumed'],
            'Complete restart trajectories')
    reference=restart['trials'][0]['updates']
    for trial in restart['trials']:
        require(trial['exact_restore'] is True and len(trial['updates'])==7
                and trial.get('max_error',0)<=PARITY['restart_absolute']
                and trial.get('max_tolerance_ratio',0)<=1,'Exact restore / bounded rolling state')
        for i,(actual,target) in enumerate(zip(trial['updates'],reference)):
            require(all(actual[k]==target[k] for k in ('attempt','skipped','lookahead','scale','lr','input_sha256'))
                    and actual['skipped']==0 and hash_string(actual['input_sha256']),'Restart update/input/skip identity')
            limit=min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(target['loss']))
            require(finite(actual['loss']) and abs(actual['loss']-target['loss'])<=limit,'Restart loss bound')
    replay=checks['stream_replay']
    require(replay['real_root_stream'] is True and set(replay['splits'])=={'train','val'},'Actual raw streams required')
    for row in replay['splits'].values():
        require(row['passed'] is True and row['replayed']==2 and row['workers']==2 and row['batch']==512
                and row['private_generator_exact'] is True and hash_string(row['next_input_sha256'])
                and row['next_input_sha256']==row['reference_input_sha256'],'Actual next-batch/cursor continuation')
    continuation=replay['model_continuation']
    require(continuation['passed'] is True and continuation['updates']==3 and continuation['replayed']==3
            and continuation['full_state'] is True and continuation['exact_restore'] is True
            and continuation['private_generator_exact'] is True and hash_string(continuation['first_input_sha256'])
            and continuation['first_input_sha256']==continuation['reference_input_sha256']
            and continuation.get('max_error',0)<=PARITY['restart_absolute']
            and continuation.get('max_tolerance_ratio',0)<=1,'Actual ROOT model/optimizer continuation')
    require(all(checks['retention'][k] is True for k in ('two_generations','atomic_pointer','orphan_reconciled')),
            'Bounded transactional retention')
    require(checks['retention']['validation_selection_transaction'] is True
            and checks['retention']['completion_idempotent'] is True
            and checks['retention']['validation_crash_points']==[
                'before_payload','after_payload','before_pointer','after_pointer','after_reclaim'],
            'Validation selection crash transactions and post-budget publication')
    scopes={'native','covariance.view','covariance.scorer','covariance.masses','covariance.centering_gram',
        'covariance.shrink_normalize','covariance.root_segment_0','covariance.root_segment_1',
        'covariance.root_segment_2','covariance.root_segment_3','covariance.matrix_health',
        'covariance.svec_encode','covariance.fusion','backward','optimizer'}
    profile=checks['profile']
    require(set(profile['stages'])==scopes and all(r['calls']>0 and finite(r['cpu_us']) and finite(r['device_us'])
            for r in profile['stages'].values()) and type(profile['visible_forward_backward_flops']) is int,
            'Active scoped matrix and native forward/backward profile')
    accounting=dict(fp64_row_bank_bytes=512*128*32*8,fp64_matrix_bytes=512*32*32*8,
        naive_iteration_triples_bytes=512*32*32*8*3*12,checkpoint_boundary_bytes=512*32*32*8*2*4,
        root_forward_macs=512*32**3*36,gram_forward_macs=512*128*32**2,residual_forward_macs=512*32**3*2)
    require(all(profile.get(k)==v for k,v in accounting.items()),
            'FP64 matrix/Gram/residual/recomputation accounting, not parameter-count estimates')
    require(checks['metrics']['events']==5000000 and positive(checks['metrics']['seconds']),
            'Full-size CPU metric timing fixture')
    # Report has 8 GiB, not the GPU worker's 128 GiB. A fresh CPU child
    # separates reducer high water from the earlier finite ROOT reader.
    metric_host=checks['metrics']['host']
    require(checks['metrics'].get('isolated_cpu_process') is True
            and metric_host['process_tree_hwm_sum']<=.90*8*2**30
            and metric_host['process_tree_rss']<=.90*8*2**30,
            'Isolated full-size metric reducer/report host memory ceiling')
    host_peak([metric_host])  # Validate measured records and OOM counters too.

def validate(row,spec,launch):
    from .quality import validate as validate_quality
    validate_quality(spec['input_quality'],spec['inventory'],spec['data_contents'],spec['data_config_sha256'])
    validate_cpu_math(spec['cpu_math'])
    require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw evidence checksum')
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'Incomplete benchmark')
    require(row.get('campaign_sha256')==spec['content_hash'] and row.get('launch_sha256')==launch['content_hash']
            and row.get('science_sha256')==spec['science_sha256'] and row.get('source_sha256')==spec['source_sha256']
            and row.get('data_contents_sha256')==spec['data_contents_sha256']
            and row.get('environment_sha256')==digest(spec['environment']) and row.get('parameters')==COUNTS,
            'Scientific/source/data/runtime evidence authority')
    require(hash_string(row.get('input_quality_sha256'))
            and row['input_quality_sha256']==spec['input_quality_sha256'],
            'Prepared native-vector audit benchmark binding')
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
    for case in row['checks']['adversarial_stress']['cases']:
        memory=case['memory']
        require(0<memory['allocated']<=memory['reserved']<=POLICY['memory_fraction']*gpu['total_memory'],
                'Adversarial observed GPU allocated/reserved memory ceiling')
        require(host_peak([memory['host']])<=POLICY['host_memory_fraction']*PLATFORM['memory_gib']*2**30,
                'Adversarial observed host memory ceiling')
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
        if arm=='covariance':covariance_health(v['covariance_health'],128000)
        for name,batch,warm,steps in (('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)):
            inf=m['inference'][name]
            require((inf['batch'],inf['particles'],inf['warmup'],inf['steps'])==(batch,128,warm,steps)
                    and positive(inf['seconds']),'Full-128 FP32 inference coverage')
            precision(inf['precision'],'torch.float32',arm,spec)
        memory=m['memory'];require(0<memory['allocated']<=memory['reserved']<=.90*gpu['total_memory'],
                                    'Observed GPU allocated/reserved memory ceiling')
        live=memory['settled_live_allocated']
        require(len(live)==4 and all(type(v) is int and v>0 for v in live)
                and max(live)-min(live)<=64*2**20,'Fixed-shape live graph growth ceiling')
        host=host_peak([memory['host']]+[w['host'] for key in ('training','stress') for w in m[key]['windows']])
        require(host<=POLICY['host_memory_fraction']*PLATFORM['memory_gib']*2**30,'Observed host memory ceiling')
    require(row['models']['control']['training']['first_batch_sha256']==
            row['models']['covariance']['training']['first_batch_sha256'],'Comparable initial real-stream input')
    candidate=row['models']['covariance'];io=candidate['io'];file=candidate['finite_file']
    require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True
            and all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds',
                                           'restart_bytes','weights_bytes')),'Actual checkpoint write/read/restore')
    p=COUNTS['covariance']
    require(io['restart_bytes']<=24*p+16*2**20 and io['weights_bytes']<=8*p+2*2**20,
            'Measured serialization exceeds owned storage allowance; revise budget')
    for name,seconds in (('restart_write_samples','restart_seconds'),('weights_write_samples','weights_seconds')):
        require(len(io[name])==3 and all(positive(v) for v in io[name]) and io[seconds]==max(io[name]),
                'Use the largest of three complete populated-state/weight write measurements')
    require(file['passed'] is True and file['events']==100000 and file['file']['num_entries']==100000
            and file['reader']=='native_finite_file_workers0'
            and all(positive(file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),
            'Actual finite-file prediction/I/O path')
    covariance_health(file['covariance_health'],100000)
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
        evaluation+=50*(f['write_seconds']+f['read_seconds'])+io['weights_load_seconds']+row['checks']['metrics']['seconds']+cold
        evaluate_hours=math.ceil(1.30*evaluation/3600)
        require(train_hours<=launch['max_train_hours'] and evaluate_hours<=launch['max_evaluate_hours'],
                'Measured recommendation exceeds reviewed ceiling; never clamp walltime')
        result.update(passed=True,recommendation=dict(arm='covariance',parameters=COUNTS['covariance'],
            train_hours=train_hours,evaluate_hours=evaluate_hours,seconds_per_attempt=seconds_per_attempt,
            train_compute_seconds=train_compute,validation_seconds=validation,write_seconds=writes,
            cold_start_seconds=cold,evaluation_seconds=evaluation,margin=1.30,
            note='One GPU; excludes queue, future replay and unmeasured stalls. No accuracy claim.'))
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:
        result['failures'].append(f'{type(exc).__name__}: {exc}')
    return result
