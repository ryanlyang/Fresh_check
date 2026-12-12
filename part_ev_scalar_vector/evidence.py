"""Independent S3 arithmetic over authenticated raw cases, never green flags alone."""
import math
from part_ev_fullscale.protocol import digest
from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,PROFILE_SCOPES
from .continuation import recommend

CHECKS={'math','active_fp32','active_amp','execution','failure_detection','learning',
        'restart','stream_replay','retention','profile','metrics','overflow','submission'}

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

def validate_math(row,*,small=False):
    kinds=('ordinary','zero','null','spacelike','near_null','extreme');lengths=(1,3) if small else (1,2,17,65,97,128)
    require(row.get('passed') is True and row.get('execution')=='cpu_fp64_independent','Independent FP64 math execution')
    cases=row['cases'];require(len(cases)==len(kinds)*len(lengths) and {(r['n'],r['kind']) for r in cases}=={(n,k) for n in lengths for k in kinds},'Complete mathematical case inventory')
    for case in cases:
        witness(case['value']);require((case['value']['rtol'],case['value']['atol'])==(1e-8,1e-10),'Original FP64 value tolerance')
        require(len(case['gradients'])==57,'Complete independent two-block gradient inventory')
        for entry in case['gradients'].values():
            witness(entry);require((entry['rtol'],entry['atol'])==(1e-7,1e-9),'Original FP64 derivative tolerance')
        require(len(case['intermediates'])==2 and set(case['input_gradients'])=={'ordinary','momentum'},'Independent intermediate/input derivative coverage')
        for stage in case['intermediates']:
            require(set(stage)=={'scalar','vector'},'Both block banks compared')
            for entry in stage.values():
                witness(entry);require((entry['rtol'],entry['atol'])==(1e-8,1e-10),'Frozen intermediate tolerance')
        for entry in case['input_gradients'].values():
            witness(entry);require((entry['rtol'],entry['atol'])==(1e-7,1e-9),'Frozen input derivative tolerance')
        actual=case['actual_logits'][0];reference=case['reference_logits'][0]
        require(len(actual)==len(reference)==10 and all(abs(a-b)<=1e-10+1e-8*abs(b) for a,b in zip(actual,reference)),'Raw independent logits')
    transform=row['transformations'];require([r['rapidity'] for r in transform['cases']]==[-2.,-.4,0.,1.1,2.],'Formal joint-action cases')
    for entry in transform['cases']:
        for key in ('metric','logits','scalar','vector','scale'):
            witness(entry[key]);require((entry[key]['rtol'],entry[key]['atol'])==(1e-8,1e-10),'Frozen transformation tolerance')
    require(positive(transform['fixed_reference_boost_difference']) and transform['fixed_reference_boost_difference']>1e-5,'No false fixed-reference invariance')
    derivative=row['derivatives'];require(derivative['primitive_gradchecks']==4 and derivative['complete_core_gradcheck'] is True,'Executed independent gradcheck')
    require([r['step'] for r in derivative['directional']]==[1e-4,1e-5,1e-6],'Directional step inventory')
    for item in derivative['directional']:require(abs(item['actual']-item['reference'])<=1e-5+1e-3*abs(item['actual']),'Raw directional derivative')
    for key in ('permutation','padding','batch_independence','particle_scalar','particle_vector','duplicate_mean','duplicate_scale','duplicate_permutation'):witness(row['sets'][key])
    require(row['sets']['masked_gradient_zero'] is True,'Masked gradients')
    require(set(row['coupling'])=={'scalar_to_vector_jacobian_norm','vector_to_scalar_jacobian_norm',
        'direct_scalar_to_vector_difference','direct_vector_to_scalar_difference','final_vector_tail_gradient','tail_without_vector_readout'},'Complete coupling interventions')
    require(all(positive(value) and value>1e-9 for key,value in row['coupling'].items() if key!='tail_without_vector_readout')
            and row['coupling']['tail_without_vector_readout']==0,'Actual direct coupling and live final vector tail')
    require(len(row['cancellation'])==3,'Both-sign rounded-operand cancellation cases')
    for case in row['cancellation']:
        a,b=case['rounded_a'][0],case['rounded_b'][0]
        require(len(a)==len(b)==4 and all(finite(v) for v in a+b),'Exact evaluated FP32 operands')
        products=[x*y for x,y in zip(a,b)];reference=products[0]-products[1]-products[2]-products[3];scale=sum(abs(x) for x in products)
        require(case['reference']==reference and case['absolute_product_sum']==scale and case['limit']==8*2**-23*scale
            and finite(case['actual']) and abs(case['actual']-reference)<=case['limit'],'Independent cancellation envelope')

def precision(row,dtype,arm,spec,*,backward=False):
    from .precision import validate as check
    check(row,dtype,candidate=arm=='candidate',inventory=spec['linear_inventories'][arm],backward=backward)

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

def validate_checks(checks,spec):
    require(set(checks)==CHECKS and all(r.get('passed') is True for r in checks.values()),'Complete substantive correctness evidence')
    validate_math(checks['math'])
    names={p['name'] for p in spec['model_inventories']['candidate']}
    require(len(names)==277,'Replacement inventory, not native names')
    for suffix in ('fp32','amp'):
        row=checks['active_'+suffix]
        require(row['execution']=='gh200' and row['gradient_tensors']==277 and row['parameters']==2472074 and set(row['gradients'])==names,'Actual active complete replacement')
        require(row['amp']==(suffix=='amp'),'Correct active precision case')
        require(set(row['active_parameters'])==names and [c['n'] for c in row['cases']]==[3,7], 'Frozen active-fixture union')
        witness(row['value'])
        require((row['value']['rtol'],row['value']['atol'])==((2e-3,2e-3) if suffix=='amp' else (2e-5,2e-6)),'Frozen active forward tolerance')
        for entry in row['gradients'].values():
            witness(entry);require((entry['rtol'],entry['atol'])==((1e-2,1e-3) if suffix=='amp' else (2e-4,2e-5)),'Frozen active gradient tolerance')
        if suffix=='amp':
            for case in row['cases']:
                paired=case['amp_to_fp32'];require(paired['reference']=='actual_fp32_execution' and set(paired['gradients'])==names,'Actual AMP versus FP32 pairing')
                witness(paired['value']);require((paired['value']['rtol'],paired['value']['atol'])==(2e-3,2e-3),'Frozen paired value tolerance')
                for entry in paired['gradients'].values():
                    witness(entry);require((entry['rtol'],entry['atol'])==(1e-2,1e-3),'Frozen paired derivative tolerance')
    learned=checks['learning'];require(learned['execution']=='gh200' and learned['successful_updates']==16 and 16<=learned['attempts']<=64,'Actual GPU Ranger learning')
    from .health import validate as health_check
    health_check(learned['history'][0]['diagnostics'])
    require(set(learned['history'][0]['diagnostics']['gradients'])==names,'Prepared gradient-health inventory')
    require(all(learned['history'][0]['diagnostics']['gradients'][p['name']]['elements']==p['parameters']
        for p in spec['model_inventories']['candidate']),'Prepared gradient-health tensor sizes')
    require(set(learned['active_parameters'])==set(learned['changed_parameters'])==names and learned['final_loss_mean']<learned['initial_loss_mean'],'All parameter routes learn')
    losses=[r['loss'] for r in learned['history'] if not r['skipped']]
    skipped,_,_=history(learned['history'],learned['attempts'],learned['initial_lookahead'],learned['initial_scale'])
    require(learned['attempts']-skipped==16,'Actual attempted/successful learning accounting')
    require(len(losses)==16 and learned['initial_loss_mean']==sum(losses[:4])/4 and learned['final_loss_mean']==sum(losses[-4:])/4,'Raw learning losses')
    precision(learned['history'][0]['precision'],'torch.float16','candidate',spec,backward=True)
    restart=checks['restart'];require(restart['updates']==12 and restart['full_state'] is True and len(restart['trials'])==4,'Populated twelve-update continuation')
    require(restart['health_compared'] is True,'Actual restart health comparison')
    start=learned['attempts'];require((restart['initial_attempt'],restart['initial_successful_updates'],restart['initial_skipped'])==(start,16,start-16),'Actual populated attempt/skip history')
    require({r['trial'] for r in restart['trials']}=={'uninterrupted','repeat','disk','resumed'},'Separate repeat/resume verdicts')
    for trial in restart['trials']:
        require(trial['exact_restore'] is True and len(trial['updates'])==12,'Complete immediate restore')
        health_check(trial['health'])
        require(trial.get('max_tolerance_ratio',0)<=1 and trial.get('max_error',0)<=1e-4,'Original rolling state bounds')
        require([r['attempt'] for r in trial['updates']]==list(range(start+1,start+13)),'Twelve post-learning attempted positions')
        for update in trial['updates']:
            require(finite(update['loss']) and update['skipped']==0 and update['lookahead']==(16+update['attempt']-start)%6
                    and update['lr']==.001 and update['scale']==learned['history'][-1]['scale'] and hash_string(update['input_sha256']),
                    'Raw continuation bookkeeping/health')
    reference=next(t for t in restart['trials'] if t['trial']=='uninterrupted')['updates']
    from .health import compare_observations
    reference_health=next(t for t in restart['trials'] if t['trial']=='uninterrupted')['health']
    for trial in restart['trials']:
        compare_observations(trial['health'],reference_health)
        for actual,expected in zip(trial['updates'],reference):
            require(all(actual[k]==expected[k] for k in ('attempt','skipped','lookahead','scale','lr','input_sha256')),'Exact recomputed discrete state')
            require(abs(actual['loss']-expected['loss'])<=min(2e-4,1e-4+1e-5*abs(expected['loss'])),'Original continuation CE bounds')
    replay=checks['stream_replay'];require(replay['real_root_stream'] is True and set(replay['splits'])=={'train','val'},'Both actual continuous ROOT streams')
    for item in replay['splits'].values():require(item['next_input_sha256']==item['reference_input_sha256'] and item['private_generator_exact'] is True and item['batch']==512 and item['workers']==2,'Actual private-stream replay')
    cont=replay['model_continuation'];require(cont['full_state'] is True and cont['exact_restore'] is True and cont['first_input_sha256']==cont['reference_input_sha256'] and cont.get('max_tolerance_ratio',0)<=1,'Actual ROOT model continuation')
    require(cont['validation_boundary'] is True and cont['validation_batches']==1 and cont['validation_input_sha256']==cont['reference_validation_input_sha256'], 'Actual two-loader validation boundary')
    require(cont['health_compared'] is True,'Actual ROOT continuation health comparison')
    compare_observations(cont['actual_health'],cont['reference_health'])
    require(checks['execution']['checkpoint_rng_exact'] is True and checks['execution']['two_graphs'] is True and checks['execution']['native_trimmer_exact'] is True,'Real checkpoint and native input execution')
    execution=checks['execution'];require(execution['execution']=='gh200' and execution['trimmer_calls']==8
        and execution['recompute_exception_cleanup'] is True and set(execution['gradients'])==names and len(execution['chunk_gradients'])==57,'Actual whole-model checkpoint/call coverage')
    for entry in [*execution['values'],*execution['gradients'].values(),execution['chunking'],*execution['chunk_gradients'].values(),execution['cleanup']]:witness(entry)
    require(all((r['rtol'],r['atol'])==(2e-3,2e-3) for r in execution['values'])
        and all((r['rtol'],r['atol'])==(1e-2,1e-3) for r in execution['gradients'].values())
        and (execution['chunking']['rtol'],execution['chunking']['atol'])==(1e-8,1e-10)
        and all((r['rtol'],r['atol'])==(1e-7,1e-9) for r in execution['chunk_gradients'].values()),'Frozen checkpoint/chunk tolerances')
    require(checks['overflow']['skipped']==1 and checks['overflow']['optimizer_exact'] is True and checks['overflow']['attempt_advanced'] is True,'Actual scaler overflow accounting')
    overflow=checks['overflow'];require(overflow['execution']=='gh200' and overflow['attempt']==2 and overflow['lookahead']==1
        and positive(overflow['initial_scale']) and overflow['final_scale']==overflow['initial_scale']/2,'Raw allocated-GPU overflow progression')
    require(checks['failure_detection']['rejected_cases']==6 and set(checks['failure_detection']['cases'])=={'empty','nan','inf','shape','observer','metric'},'Negative numerical/model tests')
    retention=checks['retention'];require(retention['validation_selection_transaction'] is True and retention['completion_idempotent'] is True,'Validation/full-completion transactions')
    require(retention['two_generations'] is True and retention['atomic_pointer'] is True and retention['orphan_reconciled'] is True
        and set(retention['validation_crash_points'])=={'before_payload','after_payload','before_pointer','after_pointer','after_reclaim'},'Complete transaction fault coverage')
    require(set(retention['completion_rejections'])=={'step','validated_checks','validation_batches_consumed','successful_updates','best_check','phase'}
        and set(retention['evaluation_rejections'])=={'incomplete_population','wrong_checkpoint','changed_prediction_chunk'},'Substantive S4/S5 gate rejection tests')
    submission=checks['submission'];require(submission['source_sha256']==spec['source_sha256']
        and set(submission['cases'])=={'initial_dispatch_dependency','duplicate_rejected','unknown_intent_no_retry'}
        and submission['fixture']=='fake_slurm_controller_only_not_hardware_or_scheduler_proof','Authenticated controller/source verification')
    profile=checks['profile'];require(set(profile['stages'])==PROFILE_SCOPES and profile['events']==2,'Complete actual profiled stages')
    require(all(type(r['calls']) is int and r['calls']>0 and finite(r['cpu_us']) and r['cpu_us']>=0
        and finite(r['device_us']) and r['device_us']>=0 for r in profile['stages'].values()),'Raw profiled operation coverage')
    metric=checks['metrics'];require(metric['events']==5000000 and metric['isolated_cpu_process'] is True and positive(metric['seconds']),'Isolated full-size metric stress')
    # The child shares the benchmark cgroup. Its parent's earlier high-water
    # mark is still recorded, but is not this isolated reducer's memory usage.
    require(process_peak(metric['host'])<=8*2**30,'Metric CPU peak exceeds report allowance')

def validate(row,spec,launch):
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
    validate_checks(row['checks'],spec);require(set(row['models'])==set(COUNTS),'Both disposable timing arms')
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
            inf=model['inference'][key];require((inf['batch'],inf['particles'],inf['warmup'],inf['steps'])==(batch,128,warm,steps) and positive(inf['seconds']),'Complete full-length inference')
            precision(inf['precision'],'torch.float32',arm,spec)
        memory=model['memory'];require(0<memory['allocated']<=memory['reserved']<.90*gpu['total_memory'],'Transient GPU allocated/reserved peak')
        require(memory['host'].get('samples',0)>0 and host_peak([memory['host']]+[w['host'] for k in ('training','stress') for w in model[k]['windows']])<.90*128*2**30,'Transient host peak')
        require(len(model['freed_live_bytes'])==4 and max(model['freed_live_bytes'])-min(model['freed_live_bytes'])<=64*2**20,'Settled graph lifetime')
    require(row['models']['control']['training']['first_batch_sha256']==row['models']['candidate']['training']['first_batch_sha256'],'Comparable real stream inputs')
    candidate=row['models']['candidate'];io=candidate['io'];file=candidate['finite_file']
    require(set(candidate['adversarial'])=={'near_collinear','mixed_multiplicity'},'Actual adversarial maximum-shape cases')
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

def summarize(row,spec,launch):
    result=dict(schema=SCHEMA,passed=False,complete=row.get('complete',False),authorizes_training=False,failures=[],recommendation=None)
    try:
        m=validate(row,spec,launch)
        audit=row['admission_audit']
        require(positive(audit['seconds']) and set(audit['operations'])=={'prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads'},'Measured complete admission startup audit')
        result['recommendation']=recommend(m,m['validation'],m['io'],m['cold_start_seconds'],m['replay_timing'],row['checks']['metrics']['seconds'],m['finite_file'],launch,audit_seconds=audit['seconds'])
        result['passed']=True
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError,IndexError,AttributeError) as error:result['failures'].append(type(error).__name__+': '+str(error))
    return result
