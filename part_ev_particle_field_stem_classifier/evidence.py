"""Pure-CPU reconstruction of substantive particle-field S3 evidence."""

import math

from part_ev_fullscale.protocol import digest

from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,PROFILE_SCOPES

from .continuation import recommend
from . import amp_policy as A,forward_policy as F

CHECKS={'forward_qualification','math','active_fp32','active_amp','execution','failure_detection','learning','restart','stream_replay','retention','profile','metrics','overflow','submission'}

KINDS=('ordinary','zero_energy','concentrated','seam','tails','cancellation','extreme','duplicates','boundary')

def numeric(row,rtol=1e-8,atol=1e-10):
    witness(row);require((row['rtol'],row['atol'])==(rtol,atol),'Frozen field comparison tolerance')

def validate_whole(row):
    numeric(row['value']);require(row['explicit_dropout'] is True and set(row['intermediates'])=={'states','measures','statistics'},'Independent nonlinear whole-model/dropout coverage')
    for r in row['intermediates'].values():numeric(r)
    require(len(row['gradients'])==49 and {'ordinary','momentum'}<=set(row['gradients']),'All 47 tiny-model tensors and both core input gradients')
    for r in row['gradients'].values():numeric(r,1e-7,1e-9)

def validate_math(row,*,small=False):
    lengths=(1,3) if small else (1,2,17,65,97,128)
    require(row.get('passed') is True and row.get('execution')=='cpu_fp64_independent','Actual independent CPU/FP64 field mathematics required')
    require(len(row['cases'])==len(lengths)*len(KINDS) and {(r['n'],r['kind']) for r in row['cases']}=={(n,k) for n in lengths for k in KINDS},'Complete mathematical field case inventory')
    for case in row['cases']:
        numeric(case['value']);require(set(case['intermediates'])=={'coefficients','filtered','local','measures','statistics'},'All intermediate field/measures/local values')
        for r in case['intermediates'].values():numeric(r)
        require(set(case['gradients'])=={'points','values','energy','score','U','D','theta_R','theta_I'},'Attached measures/amplitude/phase/factor derivative inventory')
        for r in case['gradients'].values():numeric(r,1e-7,1e-9)
    require([r['kind'] for r in row['kernel']]==['identity','real','imaginary','mixed'],'Full eta-mixed real/imaginary/zero-mode kernel coverage')
    for case in row['kernel']:
        numeric(case['value']);require(set(case['gradients'])=={'points','values','mass','U','D','theta_R','theta_I'},'Dense channel/kernel derivative inventory')
        for r in case['gradients'].values():numeric(r,1e-7,1e-9)
    validate_whole(row['whole']);d=row['derivatives']
    require(d['complete_core_gradcheck'] is True and d['field_factor_phase_gradcheck'] is True,'Actual complete-core and field-factor gradchecks')
    require([r['step'] for r in d['directional']]==[1e-4,1e-5,1e-6],'Directional finite-program step inventory')
    for r in d['directional']:
        require(all(finite(v) for v in r.values()) and math.isclose(r['error'],abs(r['analytic']-r['estimate']),rel_tol=1e-10,abs_tol=1e-14)
            and r['error']<=1e-5+1e-3*abs(r['analytic']),'Independent directional convergence/error')
    sets=row['sets'];require(sets['masked_gradient_zero'] is True and sets['duplicate_count_increment']==1/128,'Padding gradients and count-sensitive duplication')
    for key in ('permutation','equivariance','padding','batch_independence'):numeric(sets[key])
    phase=row['phases'];require([r['shift'] for r in phase['conditional_shifts']]==[-2*math.pi,-.73,.51,2*math.pi]
        and phase['imaginary_sign_flip_difference']>1e-8,'Conditional periodicity and odd response')
    for r in phase['conditional_shifts']:numeric(r['value'])
    require(set(row['coupling'])=={'source_pid_to_other_field','source_displacement_to_other_field','positional_return_derivative','early_field_to_later_coefficients'}
        and all(positive(v) and v>1e-10 for v in row['coupling'].values()),'Actual cross-particle and refreshed contextual field routes')
    require([(r['kind'],r['length']) for r in row['cancellation']]==[('analysis',128),('rank_projection',32),('eta_mixing',8),('field_return',264)],'Every rounded-operand contraction family')
    for r in row['cancellation']:
        a,b=r['rounded_a'],r['rounded_b'];n=r['length'];require(len(a)==len(b)==n and all(finite(v) for v in a+b),'Actual rounded FP32 operands')
        ref=math.fsum(x*y for x,y in zip(a,b));scale=math.fsum(abs(x*y) for x,y in zip(a,b));limit=4*(n*2**-23/(1-n*2**-23))*scale
        require(math.isclose(ref,r['reference'],rel_tol=1e-12,abs_tol=1e-14) and math.isclose(scale,r['absolute_product_sum'],rel_tol=1e-12,abs_tol=1e-14)
            and math.isclose(limit,r['limit'],rel_tol=1e-12,abs_tol=1e-14) and finite(r['actual']) and abs(r['actual']-ref)<=limit
            and 0<=r['ratio']<=1,'Independent absolute cancellation envelope')

def validate_active_numerics(case,names,*,amp):
    """Numerical reconstruction only; hardware authority is checked separately."""
    require(not amp,'AMP v3 requires authenticated raw packet reconstruction')
    fwd=(2e-5,2e-6)
    grad=(2e-4,2e-5)
    numeric(case['value'],*fwd)
    require(set(case['gradients'])==names,'Every full-depth case parameter derivative')
    for r in case['gradients'].values():numeric(r,*grad)
    ce=case['cross_entropy'];require(ce['targets']==[0,9] and set(ce['gradients'])==names,'Actual CE full-parameter derivative inventory')
    numeric(ce['loss'],*fwd)
    for r in ce['gradients'].values():numeric(r,*grad)

def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    require(set(checks)==CHECKS and all(r.get('passed') is True for r in checks.values()),'Complete substantive particle-field correctness evidence')
    validate_math(checks['math']);names={r['name'] for r in spec['model_inventories']['candidate']}
    require(len(names)==227,'Exact independent replacement tensor inventory')
    identity=F.binding(spec,platform='tigris',rank=0,job_id=job_id,gpu=gpu)
    F.validate_qualification(checks['forward_qualification'],packet_root,identity,spec['forward_qualification_fixtures'],spec['linear_inventories']['candidate'],'gh200')
    for suffix in ('fp32','amp'):
        row=checks['active_'+suffix];amp=suffix=='amp'
        if amp:
            identity=A.binding(spec,platform='tigris',rank=0,job_id=job_id,gpu=gpu)
            A.validate_active(row,packet_root,identity,spec['model_inventories']['candidate'],spec['amp_gradient_fixtures'],'gh200')
            continue
        require(row['execution']=='gh200' and row['gradient_tensors']==227 and row['parameters']==2458763 and row['amp'] is amp
            and set(row['gradients'])==set(row['active_parameters'])==names and [r['n'] for r in row['cases']]==[3,7],'Actual allocated-GH200 full-depth value/gradient fixture union')
        numeric(row['value'],2e-5,2e-6)
        for r in row['gradients'].values():numeric(r,2e-4,2e-5)
        for case in row['cases']:validate_active_numerics(case,names,amp=amp)
    learned=checks['learning'];require(learned['execution']=='gh200' and learned['successful_updates']==16 and 16<=learned['attempts']<=64
        and set(learned['active_parameters'])==set(learned['changed_parameters'])==names,'Actual full Ranger field learning')
    skipped,_,_=history(learned['history'],learned['attempts'],learned['initial_lookahead'],learned['initial_scale'])
    require(learned['attempts']-skipped==16,'Actual attempted/successful learning accounting')
    losses=[r['loss'] for r in learned['history'] if not r['skipped']]
    require(len(losses)==16 and learned['initial_loss_mean']==sum(losses[:4])/4 and learned['final_loss_mean']==sum(losses[-4:])/4
        and learned['final_loss_mean']<learned['initial_loss_mean'],'Raw decreasing CE means')
    from .health import validate as health,compare_observations,verify_recorded_pair
    def health_inventory(row):
        health(row);require(set(row['gradients'])==names and all(row['gradients'][r['name']]['elements']==r['parameters'] for r in spec['model_inventories']['candidate']),'Prepared full health gradient inventory')
    health_inventory(learned['history'][0]['diagnostics']);precision(learned['history'][0]['precision'],'torch.float16','candidate',spec,backward=True)
    fresh=learned['fresh_repeat'];require(fresh['passed'] is True and fresh['fresh_initializer'] is True and fresh['successful_updates']==16
        and fresh['attempts']==learned['attempts'] and fresh['initial_parameter_sha256']==learned['initial_parameter_sha256']==spec['initial_parameter_sha256']['candidate']
        and 0<=fresh.get('max_error',0)<=1e-4 and 0<=fresh.get('max_tolerance_ratio',0)<=1,'Separate actual fresh-from-seed repeat verdict')
    health_inventory(fresh['actual_health']);health_inventory(fresh['reference_health']);verify_recorded_pair(fresh['actual_health'],fresh['reference_health'],fresh)
    execution=checks['execution'];require(execution['execution']=='gh200' and all(execution[k] is True for k in
        ('checkpoint_rng_exact','two_graphs','native_trimmer_exact','recompute_exception_cleanup','diagnostics_not_double_counted'))
        and execution['trimmer_calls']==8 and set(execution['gradients'])==names and set(execution['input_gradients'])=={'ordinary','momentum'},'Actual pure complete-block checkpoint and native input execution')
    for r in execution['values']:numeric(r,2e-3,2e-3)
    for r in [*execution['gradients'].values(),*execution['input_gradients'].values()]:numeric(r,1e-2,1e-3)
    numeric(execution['cleanup'],2e-5,2e-6);validate_whole(execution['independent_dense'])
    restart=checks['restart'];require(restart['updates']==12 and restart['full_state'] is True and restart['health_compared'] is True
        and restart['initial_attempt']==learned['attempts'] and restart['initial_successful_updates']==16
        and restart['initial_skipped']==learned['attempts']-16,'Actual populated twelve-update continuation origin')
    require([t['trial'] for t in restart['trials']]==['uninterrupted','repeat','disk','resumed'],'Independent repeat/disk/rolling restore verdicts')
    reference=restart['trials'][0];start=learned['attempts']
    for trial in restart['trials']:
        require(trial['exact_restore'] is True and len(trial['updates'])==12 and 0<=trial.get('max_error',0)<=1e-4
            and 0<=trial.get('max_tolerance_ratio',0)<=1,'Exact immediate restore and original subsequent tensor bounds')
        health_inventory(trial['health']);verify_recorded_pair(trial['health'],reference['health'],trial)
        require([r['attempt'] for r in trial['updates']]==list(range(start+1,start+13)),'Full twelve-attempt positions')
        for i,(a,b) in enumerate(zip(trial['updates'],reference['updates']),1):
            require(all(a[k]==b[k] for k in ('attempt','skipped','lookahead','scale','lr','input_sha256')) and a['skipped']==0
                and a['lookahead']==(16+i)%6 and a['scale']==learned['history'][-1]['scale'] and a['lr']==.001
                and hash_string(a['input_sha256']) and finite(a['loss']) and abs(a['loss']-b['loss'])<=min(2e-4,1e-4+1e-5*abs(b['loss'])),'Exact input/clock state and bounded CE')
    replay=checks['stream_replay'];require(replay['real_root_stream'] is True and set(replay['splits'])=={'train','val'},'Both actual ROOT/private streams')
    for r in replay['splits'].values():require(r['private_generator_exact'] is True and r['batch']==512 and r['workers']==2
        and r['next_input_sha256']==r['reference_input_sha256'] and hash_string(r['next_input_sha256']),'Actual raw-stream replay')
    r=replay['model_continuation'];require(r['full_state'] is True and r['exact_restore'] is True and r['health_compared'] is True
        and r['first_input_sha256']==r['reference_input_sha256'] and r['validation_boundary'] is True and r['validation_batches']==1
        and r['validation_input_sha256']==r['reference_validation_input_sha256'] and 0<=r.get('max_tolerance_ratio',0)<=1,'Actual train/validation-boundary model continuation')
    health_inventory(r['actual_health']);health_inventory(r['reference_health']);verify_recorded_pair(r['actual_health'],r['reference_health'],r)
    overflow=checks['overflow'];require(overflow['execution']=='gh200' and overflow['skipped']==1 and overflow['optimizer_exact'] is True
        and overflow['attempt_advanced'] is True and overflow['successful_before']==1 and overflow['attempt']==overflow['initial_skipped']+2
        and 0<=overflow['initial_skipped']<64 and overflow['lookahead']==1 and positive(overflow['initial_scale'])
        and overflow['final_scale']==overflow['initial_scale']/2,'Actual scaler overflow preserves successful clocks/state')
    failure=checks['failure_detection'];require(failure['rejected_cases']==6 and set(failure['cases'])=={'empty','nan','inf','shape','negative_energy','basis_buffer'},'Numerical/input/buffer failure coverage')
    retain=checks['retention'];require(all(retain[k] is True for k in ('two_generations','atomic_pointer','orphan_reconciled','validation_selection_transaction','completion_idempotent'))
        and set(retain['validation_crash_points'])=={'before_payload','after_payload','before_pointer','after_pointer','after_reclaim'}
        and set(retain['completion_rejections'])=={'step','validated_checks','validation_batches_consumed','successful_updates','best_check','phase'}
        and set(retain['evaluation_rejections'])=={'incomplete_population','wrong_checkpoint','changed_prediction_chunk'},'Substantive transaction/S4/S5 rejection tests')
    submit=checks['submission'];require(submit['source_sha256']==spec['source_sha256'] and set(submit['cases'])=={'initial_dispatch_dependency','duplicate_rejected','unknown_intent_no_retry'}
        and submit['fixture']=='fake_slurm_controller_only_not_hardware_or_scheduler_proof','Bound source/controller proof')
    profile=checks['profile'];require(set(profile['stages'])==PROFILE_SCOPES and profile['events']==2,'Complete field-stage profile including recomputation')
    for r in profile['stages'].values():require(type(r['calls']) is int and r['calls']>0 and finite(r['cpu_us']) and r['cpu_us']>=0 and finite(r['device_us']) and r['device_us']>=0,'Actual profile observations')
    metrics=checks['metrics'];require(metrics['events']==5000000 and metrics['isolated_cpu_process'] is True and positive(metrics['seconds'])
        and process_peak(metrics['host'])<=8*2**30,'Actual isolated full-size CPU metrics and high water')

def require(value,message):
    if not value:raise ValueError(message)

def finite(value):return type(value) in (float,int) and math.isfinite(value)

def positive(value):return finite(value) and value>0

def hash_string(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

def witness(row):
    require(set(row)=={'actual','reference','maximum_error','maximum_tolerance_ratio','rtol','atol','elements'},'Complete numeric comparison witness')
    require(all(finite(row[k]) for k in row if k!='elements') and type(row['elements']) is int and row['elements']>0,'Finite comparison operands')
    require(positive(row['atol']) and finite(row['rtol']) and row['rtol']>=0,'Declared comparison tolerance')
    error=abs(row['actual']-row['reference']);ratio=error/(row['atol']+row['rtol']*abs(row['reference']))
    require(math.isclose(ratio,row['maximum_tolerance_ratio'],rel_tol=1e-10,abs_tol=1e-12)
            and 0<=ratio<=1 and row['maximum_error']>=error-1e-14,'Reconstructed comparison limit')

def precision(row,dtype,arm,spec,*,backward=False):
    from .precision import validate as check
    check(row,dtype,candidate=arm=='candidate',inventory=spec['linear_inventories'][arm],backward=backward)


def validate_inference(row,*,batch,warmup,steps,arm,spec):
    """Each measured forward retains its own strict, complete precision proof."""
    from .precision import INFERENCE_PROOF_SCHEMA
    require((row['batch'],row['particles'],row['warmup'],row['steps'])==(batch,128,warmup,steps)
        and positive(row['seconds']),'Complete full-length inference')
    require(row.get('precision_schema')==INFERENCE_PROOF_SCHEMA,'Missing per-forward inference precision schema')
    trials=row.get('precision_trials')
    require(isinstance(trials,list) and len(trials)==steps,'Complete measured-forward precision trials required')
    for index,trial in enumerate(trials,1):
        require(set(trial)=={'step','precision'} and type(trial['step']) is int and trial['step']==index,
            'Exact ordered inference precision trial inventory required')
        precision(trial['precision'],'torch.float32',arm,spec)
    require(row['precision']==trials[0]['precision'],'Inference representative precision differs from first trial')

def history(rows,count,lookahead,scale,*,first=1,growth_tracker=0,enabled=True):
    require(type(lookahead) is int and 0<=lookahead<6 and positive(scale),'Initial optimizer/scaler state')
    require(type(growth_tracker) is int and 0<=growth_tracker<2000,'Initial native scaler growth position')
    require(len(rows)==count and [r['attempt'] for r in rows]==list(range(first,first+count)),'Complete attempted-update history')
    skipped=0
    for row in rows:
        require(finite(row['loss']) and row['skipped'] in (0,1) and positive(row['scale']) and row['learning_rate']==.001,'Finite native learning recipe')
        require((row['gradient_norm'] is None and row['skipped']==1) or positive(row['gradient_norm']),'Unscaled gradient health')
        lookahead=(lookahead+1-row['skipped'])%6
        require(row['lookahead']==lookahead,'Lookahead successful-step schedule')
        if enabled:
            growth_tracker=0 if row['skipped'] else growth_tracker+1
            expected_scale=scale/2 if row['skipped'] else scale*2 if growth_tracker==2000 else scale
            if growth_tracker==2000:growth_tracker=0
        else:expected_scale=1.;growth_tracker=0;require(row['skipped']==0,'Disabled scaler cannot skip')
        require(row['scale']==expected_scale and row['growth_tracker']==growth_tracker,'Native scaler progression')
        scale=row['scale'];skipped+=row['skipped']
    return skipped,lookahead,scale

def timed(row,*,warmup,steps,windows,arm,spec):
    require((row['warmup'],row['measured_steps'],row['global_batch'])==(warmup,steps,512),'Complete full-batch timing')
    _,counter,scale=history(row['warmup_history'],warmup,row['initial_lookahead'],row['initial_scale'],growth_tracker=row['initial_growth_tracker'])
    require(row['measured_initial_lookahead']==counter and row['measured_initial_scale']==scale,'Settling handoff')
    growth=row['warmup_history'][-1]['growth_tracker'] if warmup else row['initial_growth_tracker']
    require(row['measured_initial_growth_tracker']==growth,'Settled scaler growth position')
    skipped,counter,scale=history(row['attempts'],steps,counter,scale,first=warmup+1,growth_tracker=growth)
    require(skipped==row['skips'] and counter==row['final_lookahead'] and scale==row['final_scale'],'Complete skip/update history')
    require(skipped/steps<.05,'Excessive AMP skips')
    require([w['steps'] for w in row['windows']]==windows and all(positive(w['seconds']) for w in row['windows']),'Complete timing windows')
    require(math.isclose(sum(w['seconds'] for w in row['windows']),row['seconds'],rel_tol=1e-8,abs_tol=1e-6),'Timing total')
    require(hash_string(row['first_batch_sha256']) and row['first_fetch_seconds']>=0,'Actual first real input')
    precision(row['precision'],'torch.float16',arm,spec,backward=True)

def process_peak(row):
    require(type(row.get('process_tree_hwm_sum')) is int and row['process_tree_hwm_sum']>0,'Observed host high water')
    return max(row['process_tree_hwm_sum'],row['process_tree_rss'],row.get('sampled_process_tree_peak',0))

def host_peak(rows):
    peak=0
    for row in rows:
        peak=max(peak,process_peak(row))
        if type(row.get('memory.max')) is int and type(row.get('memory.peak')) is int:peak=max(peak,row['memory.peak'])
        require(all(row.get('memory.events',{}).get(k,0)==0 for k in ('oom','oom_kill')),'Host OOM')
    return peak

def validate(row,spec,launch,*,packet_root=None):
    require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw proof checksum')
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'Incomplete benchmark')
    for key,expected in [('campaign_sha256',spec['content_hash']),('launch_sha256',launch['content_hash']),
        ('source_sha256',spec['source_sha256']),('science_sha256',spec['science_sha256']),
        ('data_contents_sha256',spec['data_contents_sha256']),('environment_sha256',digest(spec['environment']))]:
        require(row.get(key)==expected,'Evidence identity: '+key)
    require(row['parameters']==COUNTS and positive(row['seconds']) and row['seconds']<=POLICY['max_seconds'],'Complete benchmark duration/capacity')
    runtime=row['runtime'];gpu=runtime['gpu']
    require(runtime['platform']=='tigris' and runtime['resources']==PLATFORM and runtime['global_batch']==512 and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False and 'GH200' in gpu['name'] and positive(gpu['total_memory']) and type(gpu['cuda_rng_state_bytes']) is int and gpu['cuda_rng_state_bytes']>0,'Observed one-GH200 runtime')
    memory=row['memory'];require(0<memory['allocated']<=memory['reserved']<.90*gpu['total_memory']
        and memory['host'].get('samples',0)>0 and host_peak([memory['host']])<.90*128*2**30,'Complete benchmark transient memory')
    validate_checks(row['checks'],spec,packet_root=packet_root,job_id=row['job_id'],gpu=gpu);require(set(row['models'])==set(COUNTS),'Both disposable timing arms')
    for arm,model in row['models'].items():
        require(model['arm']==arm and model['parameters']==COUNTS[arm] and model['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm] and positive(model['cold_start_seconds']),'Fresh timing initialization')
        cold=model['cold_probe'];require(cold['from_process_entry'] is True and cold['events']==512
            and positive(cold['seconds']) and cold['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
            and cold['first_batch_sha256']==model['training']['first_batch_sha256'] and model['cold_start_seconds']>=cold['seconds'],
            'Actual cold process startup and first fetch')
        timed(model['training'],warmup=20,steps=4200,windows=POLICY['windows'],arm=arm,spec=spec)
        timed(model['stress'],warmup=10,steps=40,windows=[40],arm=arm,spec=spec)
        v=model['validation'];require(v['events']==128000 and positive(v['seconds']) and 0<=v['metric_seconds']<v['seconds'],'Actual validation timing')
        precision(v['precision'],'torch.float32',arm,spec)
        for key,batch,warm,steps in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
            validate_inference(model['inference'][key],batch=batch,warmup=warm,steps=steps,arm=arm,spec=spec)
        memory=model['memory'];require(0<memory['allocated']<=memory['reserved']<.90*gpu['total_memory'],'Transient GPU allocated/reserved peak')
        require(memory['host'].get('samples',0)>0 and host_peak([memory['host']]+[w['host'] for k in ('training','stress') for w in model[k]['windows']])<.90*128*2**30,'Transient host peak')
        require(len(model['freed_live_bytes'])==4 and max(model['freed_live_bytes'])-min(model['freed_live_bytes'])<=64*2**20,'Settled graph lifetime')
    require(row['models']['control']['training']['first_batch_sha256']==row['models']['candidate']['training']['first_batch_sha256'],'Comparable real stream inputs')
    candidate=row['models']['candidate'];io=candidate['io'];file=candidate['finite_file']
    require(set(candidate['adversarial'])=={'seam_tails','mixed_multiplicity'},'Actual adversarial maximum-shape cases')
    for stress in candidate['adversarial'].values():timed(stress,warmup=10,steps=40,windows=[40],arm='candidate',spec=spec)
    require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True and len(io['samples'])==3,'Three complete checkpoint I/O trials')
    for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds','restart_bytes','weights_bytes'):
        require(all(positive(r[k]) for r in io['samples']) and io[k]==max(r[k] for r in io['samples']),'Worst-of-three measured I/O '+k)
    p=COUNTS['candidate'];require(io['restart_bytes']<=24*p+16*2**20 and io['weights_bytes']<=8*p+2*2**20,'Populated storage allowance')
    require(file['passed'] is True and file['events']==100000 and file['file']['num_entries']==100000 and file['reader']=='native_finite_file_workers0' and all(positive(file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),'Complete finite-file evaluation I/O')
    for split in ('train','val'):
        replay=candidate['replay_timing'];windows=replay[split+'_windows']
        require([r['batches'] for r in windows]==[64,128,64] and all(positive(r['seconds']) for r in windows),'Complete future replay timing windows')
        require(replay[split+'_seconds_per_batch']==max(r['seconds']/r['batches'] for r in windows),'Reconstructed worst replay cost')
    require(0<row['storage']['probe_bytes']<=POLICY['benchmark_bytes'] and 0<row['storage']['source_bytes']<=POLICY['source_bytes'],'Owned storage ceilings')
    return candidate

def summarize(row,spec,launch,*,packet_root=None):
    result=dict(schema=SCHEMA,passed=False,complete=row.get('complete',False),authorizes_training=False,failures=[],recommendation=None)
    try:
        m=validate(row,spec,launch,packet_root=packet_root)
        audit=row['admission_audit']
        require(positive(audit['seconds']) and set(audit['operations'])=={'prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads'},'Measured complete admission startup audit')
        result['recommendation']=recommend(m,m['validation'],m['io'],m['cold_start_seconds'],m['replay_timing'],row['checks']['metrics']['seconds'],m['finite_file'],launch,audit_seconds=audit['seconds'])
        result['passed']=True
    except (KeyError,TypeError,ValueError,OSError,OverflowError,ZeroDivisionError,IndexError,AttributeError) as error:result['failures'].append(type(error).__name__+': '+str(error))
    return result
