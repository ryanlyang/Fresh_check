"""Reconstruct actual two-rank admission; full native identity and unchanged numerical bounds."""
import math
from part_ev_latent_forest import evidence as M
from part_ev_latent_forest.config import PROFILE_SCOPES
from .config import SCHEMA,PLATFORM,COUNTS,POLICY
from .continuation import recommend
from .memory_evidence import validate as memory_trace

CHECKS={'independent','normalization','gradients','failures','learning','restart','stream_replay','actual_model_continuation','profile','metrics','software'}
require=M.require
positive=M.positive
finite=M.finite


def health(row):
    from part_ev_latent_forest.health import validate
    return validate(row)


def verify_recorded_pair(*args,**kwargs):
    from part_ev_latent_forest.health import verify_recorded_pair as verify
    return verify(*args,**kwargs)

def ranks(rows):
    require(isinstance(rows,list) and len(rows)==2 and [r['rank'] for r in rows]==[0,1],'Both actual rank records required')

def numeric(row,rtol,atol):
    M.witness(row);require((row['rtol'],row['atol'])==(rtol,atol),'Frozen numerical tolerance')

def health_inventory(row,spec):
    health(row);expected={p['name']:p['parameters'] for p in spec['model_inventories']['candidate']}
    require(set(row['gradients'])==set(expected) and all(row['gradients'][n]['elements']==v for n,v in expected.items()),'Complete prepared rank health inventory')

def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    require(set(checks)==CHECKS,'Complete SPORC correctness/continuation/software gate inventory')
    names={p['name'] for p in spec['model_inventories']['candidate']}
    require(len(names)==308,'Full retained-native and added-head parameter inventory')
    ranks(checks['independent'])
    from part_ev_state_compare.identity import validate_post_forward_state
    from .config import IDENTITY_POLICY
    native={p['name'] for p in spec['model_inventories']['control']}
    for proof in checks['independent']:
        require('A100' in proof['device'],'Actual local A100 proofs required')
        row=proof['checks'];require(set(row)=={'math','identity_fp32','identity_amp','active_fp32','active_amp','execution','failures'},'Complete independent forest model proofs')
        M.validate_math(row['math']);require(row['math']['execution']=='cuda','Actual CUDA forest math required')
        for suffix,amp in [('fp32',False),('amp',True)]:
            identity=row['identity_'+suffix]
            require(identity['passed'] is identity['initial_exact'] is identity['native_rng_exact'] is True
                and identity['shared_gradient_tensors']==285 and identity['amp'] is amp,'Actual native identity')
            validate_post_forward_state(identity['post_forward_state'],spec['native_identity_inventory'],IDENTITY_POLICY)
            numeric(identity['value'],1e-5,1e-6)
            require(set(identity['gradients'])==native,'Complete native identity gradients')
            for w in identity['gradients'].values():numeric(w,1e-4,1e-5)
            a=row['active_'+suffix]
            require(a['passed'] is True and a['execution']=='actual_A100_local' and a['amp'] is amp
                and a['parameters']==2383690 and a['gradient_tensors']==308 and set(a['active_parameters'])==names
                and [c['n'] for c in a['cases']]==[3,7],'Complete independent active native and head')
            for case in a['cases']:
                numeric(case['value'],*((2e-3,2e-3) if amp else (2e-4,2e-5)))
                numeric(case['loss'],*((2e-3,2e-3) if amp else (2e-4,2e-5)))
                require(set(case['gradients'])==names,'Every native/head independent derivative')
                for w in case['gradients'].values():numeric(w,*((1e-2,1e-3) if amp else (1e-3,2e-4)))
        ex=row['execution'];require(ex['passed'] is True and ex['execution']=='actual_A100_local'
            and all(ex[k] is True for k in ('checkpoint_rng_exact','two_forwards','checkpoint_backward','permutation','batch_isolation_eval','exception_cleanup','diagnostics_not_double_counted'))
            and ex['multiplicities']==[1,2,3,7,17,63,64,65,97,128] and set(ex['gradients'])==names
            and len(ex['native_calls'])==22 and all(v==1 for v in ex['native_calls'].values()),'Full pure checkpoint/native-route execution')
        for w in ex['values']:numeric(w,2e-3,2e-3)
        for w in ex['gradients'].values():numeric(w,1e-2,1e-3)
        f=row['failures'];require(f['passed'] is f['before_backward'] is True and f['rejected_cases']==16
            and set(f['cases'])=={'negative_weights','nan_weights','invalid_roots','asymmetry','factor_failure','non_spd',
                'fixed_buffer','wrong_joint','double_entropy','dummy_roots','bad_mask','empty_jet','tracking','nonfinite','dimensions','labels'},
            'Full fatal forest failure coverage')
    ranks(checks['normalization'])
    for proof in checks['normalization']:
        require(proof['passed'] is True and proof['world_size']==2 and proof['unequal_population']==[3,5]
            and proof['native_rng_exact'] is True and proof['sync_modules']
            and proof['sync_modules']==spec['environment']['constructor_compatibility']['candidate']['normalization']
            and set(proof['native_gradients'])==native,'Actual SyncBatchNorm and converted native identity')
        validate_post_forward_state(proof['post_forward_state'],spec['native_identity_inventory'],IDENTITY_POLICY)
        numeric(proof['value'],1e-5,1e-6)
        for w in proof['native_gradients'].values():numeric(w,1e-4,1e-5)
        amp=proof['amp_identity']
        require(amp['passed'] is amp['amp'] is amp['native_rng_exact'] is True
            and amp['sync_modules']==proof['sync_modules'] and set(amp['native_gradients'])==native,'Actual converted AMP native identity')
        validate_post_forward_state(amp['post_forward_state'],spec['native_identity_inventory'],IDENTITY_POLICY)
        numeric(amp['value'],1e-5,1e-6)
        for w in amp['native_gradients'].values():numeric(w,1e-4,1e-5)
        require(set(proof['population_witnesses'])=={'value','input_gradient','weight_gradient','bias_gradient','running_mean','running_var'},'Complete unequal SyncBN population witnesses')
        for w in proof['population_witnesses'].values():numeric(w,1e-4,1e-5)
    ranks(checks['gradients'])
    for rank,proof in enumerate(checks['gradients']):
        require(proof['passed'] is True and proof['world_size']==2 and proof['parameters']==2383690 and proof['gradient_tensors']==308
            and set(proof['active_parameters'])==names and proof['rank_multiplicities']==([1,1,17] if rank==0 else [1,9,17]),'Actual DDP gradient/unequal-length/singleton coverage')
        require([r['n'] for r in proof['cases']]==[3,7],'Fixed DDP gradient fixture union')
        for case in proof['cases']:
            numeric(case['value'],2e-4,2e-5);require(set(case['gradients'])==names,'Every DDP gradient compared')
            for w in case['gradients'].values():numeric(w,1e-3,2e-4)
    ranks(checks['failures'])
    for proof in checks['failures']:
        require(proof['passed'] is True and proof['world_size']==2 and set(proof['rejected'])=={'empty','nonfinite','head_health'}
            and all(proof[k] is True for k in ('coordinated_stop','coordinated_overflow','optimizer_exact','weights_exact','success_after','rank_local_io'))
            and positive(proof['initial_scale']) and proof['final_scale']==proof['initial_scale']/2
            and proof['lookahead_before']==proof['lookahead_after'],'Actual joint overflow/input/stop coordination')
    ranks(checks['learning'])
    for proof in checks['learning']:
        require(proof['passed'] is True and proof['world_size']==2 and proof['successful_updates']==16 and 16<=proof['attempts']<=64
            and set(proof['active_parameters'])==names and set(proof['changed_parameters'])<=names
            and {n for n in names if n.startswith('mod.latent_forest.') or '.state.' in n}<=set(proof['changed_parameters']),'Actual full-model DDP Ranger learning')
        skipped,_,_=M.history(proof['history'],proof['attempts'],proof['initial_lookahead'],proof['initial_scale'],growth_tracker=proof['initial_growth_tracker'])
        require(proof['attempts']-skipped==16,'Actual attempt/success history')
        losses=[r['global_loss'] for r in proof['history'] if not r['skipped']]
        require(proof['initial_loss_mean']==sum(losses[:4])/4 and proof['final_loss_mean']==sum(losses[-4:])/4
            and proof['final_loss_mean']<proof['initial_loss_mean'],'Actual decreasing global CE')
        health_inventory(proof['history'][0]['diagnostics'],spec)
        precision(proof['history'][0]['precision'],'torch.float16','candidate',spec,backward=True)
        require(all(r['exposure_counts']=={'jets':20} for r in proof['history']),'Declared learnable diagnostic population')
        require(proof['initial_parameter_sha256']==spec['initial_parameter_sha256']['candidate'],'Fresh DDP initializer identity')
        fresh=proof['fresh_repeat'];require(fresh['passed'] is True and fresh['fresh_initializer'] is True
            and fresh['attempts']==proof['attempts'] and fresh['successful_updates']==16
            and fresh['initial_parameter_sha256']==proof['initial_parameter_sha256']
            and 0<=fresh.get('max_error',0)<=1e-4 and 0<=fresh.get('max_tolerance_ratio',0)<=1,'Separate fresh-from-seed DDP repeat')
        health_inventory(fresh['actual_health'],spec);health_inventory(fresh['reference_health'],spec)
        verify_recorded_pair(fresh['actual_health'],fresh['reference_health'],fresh)

    require(checks['learning'][0]['attempts']==checks['learning'][1]['attempts']
        and [r['global_loss'] for r in checks['learning'][0]['history']]==[r['global_loss'] for r in checks['learning'][1]['history']], 'Shared global learning clock/loss')
    ranks(checks['restart'])
    for proof,learned in zip(checks['restart'],checks['learning']):
        start=learned['attempts'];require(proof['passed'] is True and proof['world_size']==2 and proof['updates']==7
            and proof['initial_attempt']==start and proof['initial_successful_updates']==16 and proof['full_state'] is True
            and proof['root_validation_boundary'] is True,'Populated actual DDP continuation')
        require([t['trial'] for t in proof['trials']]==['uninterrupted','repeat','disk','resumed'],'Independent repeat/disk/rolling trials')
        reference=proof['trials'][0]
        for trial in proof['trials']:
            require(trial['exact_restore'] is True and [r['attempt'] for r in trial['updates']]==list(range(start+1,start+8))
                and 0<=trial.get('max_error',0)<=1e-4 and 0<=trial.get('max_tolerance_ratio',0)<=1,'Exact restore and original trajectory bounds')
            health_inventory(trial['health'],spec);verify_recorded_pair(trial['health'],reference['health'],trial)
            for index,(a,b) in enumerate(zip(trial['updates'],reference['updates']),1):
                require(a['skipped']==0 and a['lookahead']==(16+index)%6 and a['scale']==learned['history'][-1]['scale']
                    and all(a[k]==b[k] for k in ('attempt','skipped','lookahead','scale','growth_tracker','input_sha256'))
                    and abs(a['loss']-b['loss'])<=min(2e-4,1e-4+1e-5*abs(b['loss'])),'Exact rank continuation clocks/RNG inputs and bounded CE')
    ranks(checks['stream_replay'])
    for proof in checks['stream_replay']:
        require(proof['passed'] is True and proof['world_size']==2 and proof['real_root_stream'] is True and set(proof['splits'])=={'train','val'},'Both actual ROOT streams')
        for split,row in proof['splits'].items():
            require(row['passed'] is True and row['private_generator_exact'] is True and row['replayed']==2
                and row['batch']==(256 if split=='train' else 512) and row['workers']==(1 if split=='train' else 2)
                and M.hash_string(row['next_input_sha256']) and row['next_input_sha256']==row['reference_input_sha256'],'Actual rank/private generator replay')
    ranks(checks['actual_model_continuation'])
    for p in checks['actual_model_continuation']:
        require(p['passed'] is True and p['world_size']==2 and p['updates']==3 and p['full_state'] is True and p['exact_restore'] is True
            and p['validation_boundary'] is True and p['validation_batches']==1 and p['health_compared'] is True
            and p['validation_input_sha256']==p['reference_validation_input_sha256'] and p['first_input_sha256']==p['reference_input_sha256']
            and p.get('max_error',0)<=1e-4 and p.get('max_tolerance_ratio',0)<=1,'Actual two-loader DDP model continuation')
        health_inventory(p['actual_health'],spec);health_inventory(p['reference_health'],spec);verify_recorded_pair(p['actual_health'],p['reference_health'],p)
    ranks(checks['profile'])
    for p in checks['profile']:
        require(p['passed'] is True and p['world_size']==2 and p['backward'] is True and set(p['stages'])==PROFILE_SCOPES
            and all(r['calls']>0 and finite(r['cpu_us']) and finite(r['device_us']) for r in p['stages'].values()),'Actual complete two-rank profile')
    p=checks['metrics'];require(p['passed'] is True and p['events']==5000000 and p['isolated_cpu_process'] is True
        and positive(p['seconds']) and M.process_peak(p['host'])<=8*2**30,'Isolated full-size CPU metric reduction')
    p=checks['software'];require(p['passed'] is True and set(p['transaction_points'])=={'before_payload','after_payload','before_pointer','after_pointer','after_reclaim'}
        and set(p['completion_rejections'])=={'step','validated_checks','successful_updates','validation_batches_consumed','phase','best_check'}
        and set(p['evaluation_rejections'])=={'incomplete_population','wrong_checkpoint','changed_chunk'}
        and all(p[k] is True for k in ('validation_selection_transaction','completion_idempotent','duplicate_rejected'))
        and p['prediction_intent_recovery'] is True
        and set(p['prediction_crash_points'])=={'before_prediction_intent','after_prediction_intent','after_prediction_replace','after_prediction_commit'}
        and p['initial_phases']==['prepare','benchmark','summary','dispatch'] and p['unknown_no_retry'] is True,'Substantive transaction/S4/S5/controller rejection tests')

def host(records):
    peak=sum(M.process_peak(r) for r in records)
    for r in records:
        require(not any(r.get('memory.events',{}).get(k,0) for k in ('oom','oom_kill')),'Host OOM')
        if type(r.get('memory.max')) is int and type(r.get('memory.peak')) is int:peak=max(peak,r['memory.peak'])
    require(peak<.90*128*2**30,'Complete joint host high-water bound')

def validate(row,spec,launch,*,packet_root=None):
    from part_ev_fullscale.protocol import digest
    require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw proof checksum')
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'Incomplete actual SPORC benchmark')
    for key,expected in [('campaign_sha256',spec['content_hash']),('launch_sha256',launch['content_hash']),
        ('source_sha256',spec['source_sha256']),('science_sha256',spec['science_sha256']),
        ('data_contents_sha256',spec['data_contents_sha256']),('environment_sha256',digest(spec['environment']))]:require(row.get(key)==expected,'Evidence identity '+key)
    require(row['parameters']==COUNTS and positive(row['seconds']) and row['seconds']<=POLICY['max_seconds'],'Benchmark completeness/cap')
    runtime=row['runtime'];gpu=runtime['gpu']
    require(runtime['platform']=='sporc' and runtime['resources']==PLATFORM and runtime['world_size']==2
        and runtime['global_batch']==512 and runtime['local_batch']==256 and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False
        and 'A100' in gpu['name'] and gpu['capability']==[8,0] and positive(gpu['total_memory']) and gpu['cuda_rng_state_bytes']>0,'Actual two-A100 execution')
    validate_checks(row['checks'],spec,packet_root=packet_root,job_id=row['job_id'],gpu=gpu)
    require(set(row['models'])=={'control','candidate'},'Both disposable timing arms')
    ranks(row['memory']);require(all(r['host'].get('samples',0)>0 for r in row['memory']),'Continuous host sampling required')
    host([r['host'] for r in row['memory']])
    require(len(row['verification_memory'])==2,'Both verification memory peaks')
    for r in row['verification_memory']:require(0<r['allocated']<=r['reserved']<.90*gpu['total_memory'],'Verification transient GPU peak')
    for arm,m in row['models'].items():
        require(m['arm']==arm and m['parameters']==COUNTS[arm] and m['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
            and positive(m['cold_start_seconds']) and m['cold_start_seconds']>=row['process_entry_seconds'],'Actual fresh initialization/startup timing')
        memory_trace(m,'latent_forest',arm,gpu['total_memory'])
        for name,warm,count,windows in [('training',20,4200,POLICY['windows']),('stress',10,40,[40])]:
            ranks(m[name])
            for timing in m[name]:
                require(timing['local_batch']==256,'Local batch 256')
                timed(timing,warmup=warm,steps=count,windows=windows,arm=arm,spec=spec)
                require(all(r['exposure_counts']=={'jets':512} for r in timing['warmup_history']+timing['attempts']),'Global batch-512 attempted exposure')
                for w in timing['windows']:
                    require(0<w['allocated_after']<=w['reserved_after']<.90*gpu['total_memory'],'Measured post-backward memory capacity')
                if name=='training':require(timing['windows'][-1]['allocated_after']-timing['windows'][0]['allocated_after']<=64*2**20,'Post-backward allocation growth')
                if arm=='candidate':
                    require([r['attempt'] for r in timing['health_samples']]==[1]+[i for i in range(1000,warm+count+1,1000)],'Periodic typed training health coverage')
                    for r in timing['health_samples']:health_inventory(r['diagnostics'],spec)
                    if name=='stress':stress_population(timing)
            for key in ('warmup_history','attempts'):
                for a,b in zip(m[name][0][key],m[name][1][key]):
                    require(all(a[k]==b[k] for k in ('skipped','scale','growth_tracker','lookahead','exposure_counts')),'Shared rank optimizer/scaler/attempt clocks')
            for i in range(len(windows)):host([r['windows'][i]['host'] for r in m[name]])
        v=m['validation'];require(v['events']==128000 and 0<=v['metric_seconds']<v['seconds'],'128k global validation timing')
        precision(v['precision'],'torch.float32',arm,spec)
        for key,batch,warm,steps in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
            p=m['inference'][key];require((p['batch'],p['particles'],p['warmup'],p['steps'])==(batch,128,warm,steps) and positive(p['seconds']),'Complete FP32 inference timing')
            require(p['cpu_wall_seconds']==p['seconds'] and positive(p['resident_cuda_event_seconds'])
                and math.isclose(p['events_per_second'],batch*steps/p['seconds'],rel_tol=1e-10)
                and math.isclose(p['resident_cuda_event_mean_ms'],1000*p['resident_cuda_event_seconds']/steps,rel_tol=1e-10),
                'Separate resident CUDA-event and CPU-wall inference timing')
            precision(p['precision'],'torch.float32',arm,spec)
        ranks(m['memory']);host([r['host'] for r in m['memory']])
        for p in m['memory']:require(0<p['allocated']<=p['reserved']<.90*gpu['total_memory'],'Full-arm transient device peak')
        require(len(m['freed_live_bytes'])==2 and all(len(p)==4 and max(p)-min(p)<=64*2**20 for p in m['freed_live_bytes']),'Settled allocation lifetime')
    for rank in range(2):
        require(row['models']['candidate']['training'][rank]['first_batch_sha256']==row['models']['control']['training'][rank]['first_batch_sha256'],
            'Timing arms must begin with identical rank input streams')
    m=row['models']['candidate'];require(isinstance(m['pathological'],list) and len(m['pathological'])==2,'Both rank adversarial records')
    for rank,cases in enumerate(m['pathological']):
        # Gathered mapping is rank-ordered by the surrounding list.
        require(set(cases)=={'duplicate_geometry','mixed_multiplicity','root_alpha_low','root_alpha_high'},'Maximum-shape adversarial capacity')
        for kind,p in cases.items():
            require(p['full_state_restored'] is True and p['root_alpha_override'] is kind.startswith('root_alpha_'),'Exact restoration of disposable stress overrides')
            require(p['rank']==rank and p['local_batch']==256,'Actual rank adversarial batch')
            timed(p,warmup=10,steps=40,windows=[40],arm='candidate',spec=spec)
            stress_population(p,mixed=kind=='mixed_multiplicity')
            require(all(r['exposure_counts']=={'jets':512} for r in p['warmup_history']+p['attempts']),'Global adversarial batch')
    io=m['io'];require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True,
        'Actual populated complete I/O')
    for key,samples in [('restart_seconds','restart_write_samples'),('load_seconds','restart_load_samples'),
            ('weights_seconds','weight_write_samples'),('weights_load_seconds','weight_load_samples'),
            ('restart_bytes','restart_byte_samples'),('weights_bytes','weight_byte_samples')]:
        require(len(io[samples])==3 and all(positive(v) for v in io[samples]) and io[key]==max(io[samples]),'Actual worst-of-three I/O '+key)
    require(all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds','weights_load_seconds','restart_bytes','weights_bytes'))
        and io['restart_bytes']<=24*COUNTS['candidate']+16*2**20 and io['weights_bytes']<=8*COUNTS['candidate']+2*2**20,'Populated bounded checkpoint storage')
    finite_file=m['finite_file'];require(finite_file['passed'] is True and finite_file['events']==100000
        and finite_file['file']['num_entries']==100000 and finite_file['sidecar_authenticated'] is True
        and all(positive(finite_file[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),'Actual complete finite-file evaluation I/O')
    for split in ('train','val'):
        replay=m['replay_timing'];windows=replay[split+'_windows']
        require([p['batches'] for p in windows]==[64,128,64] and all(positive(p['seconds']) for p in windows)
            and replay[split+'_seconds_per_batch']==max(p['seconds']/p['batches'] for p in windows),'Actual replay work and conservative rate')
    require(0<row['storage']['probe_bytes']<=POLICY['benchmark_bytes'] and 0<row['storage']['source_bytes']<=POLICY['source_bytes'],'Owned storage ceiling')
    remaining=row['storage']['remaining']
    from part_ev_latent_forest.storage import validate as validate_quota
    validate_quota(remaining['quota'])
    require(type(remaining['required_bytes']) is int and remaining['required_bytes']>=POLICY['reserve_bytes']
        and type(remaining['available_bytes']) is int and remaining['available_bytes']>=remaining['required_bytes']
        and (remaining['quota']['available_bytes'] is None or remaining['available_bytes']<=remaining['quota']['available_bytes']),
        'Actual quota and owned remaining storage headroom')
    require(positive(row['admission_audit_seconds']) and positive(row['process_entry_seconds'])
        and set(row['admission_audit_operations'])=={'prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads'},
        'Measured complete startup/source/accounting audit')
    return m

def summarize(row,spec,launch,*,packet_root=None):
    result=dict(schema=SCHEMA,complete=row.get('complete',False),passed=False,authorizes_training=False,failures=[],recommendation=None)
    try:
        m=validate(row,spec,launch,packet_root=packet_root)
        def slowest(rows):
            row=dict(rows[0]);row['windows']=[dict(steps=a['steps'],seconds=max(b['windows'][i]['seconds'] for b in rows)) for i,a in enumerate(rows[0]['windows'])]
            row['seconds']=sum(w['seconds'] for w in row['windows']);return row
        stresses=m['stress']+[case for rank in m['pathological'] for case in rank.values()]
        worst=max(stresses,key=lambda p:p['seconds']/p['measured_steps'])
        timing=dict(training=slowest(m['training']),stress=worst)
        report_seconds=1.30*(row['checks']['metrics']['seconds']+50*m['finite_file']['read_seconds']+m['io']['load_seconds']+m['io']['weights_load_seconds']+m['cold_start_seconds']+row['admission_audit_seconds'])
        require(report_seconds<=3600,'Measured full report exceeds fixed 60-minute request')
        result['recommendation']=recommend(timing,m['validation'],m['io'],m['cold_start_seconds'],m['replay_timing'],
            row['checks']['metrics']['seconds'],m['finite_file'],launch,audit_seconds=row['admission_audit_seconds'])
        result['passed']=True
    except (ValueError,KeyError,TypeError,OSError,IndexError,AttributeError,OverflowError,ZeroDivisionError) as error:
        result['failures'].append(type(error).__name__+': '+str(error))
    return result


def precision(row,dtype,arm,spec,*,backward=False):
    from .precision import validate
    validate(row,dtype,candidate=arm=='candidate',inventory=spec['linear_inventories'][arm],backward=backward)
    if backward and arm=='candidate':
        require(sum(row.get('gradient_buckets',[]))==2383690,'Actual full DDP gradient-bucket inventory required')

def timed(row,*,warmup,steps,windows,arm,spec):
    require((row['warmup'],row['measured_steps'],row['global_batch'])==(warmup,steps,512),'Complete full-batch timing')
    _,counter,scale=M.history(row['warmup_history'],warmup,row['initial_lookahead'],row['initial_scale'],growth_tracker=row['initial_growth_tracker'])
    require(row['measured_initial_lookahead']==counter and row['measured_initial_scale']==scale,'Settling handoff')
    growth=row['warmup_history'][-1]['growth_tracker'] if warmup else row['initial_growth_tracker']
    require(row['measured_initial_growth_tracker']==growth,'Settled scaler growth position')
    skipped,counter,scale=M.history(row['attempts'],steps,counter,scale,first=warmup+1,growth_tracker=growth)
    require(skipped==row['skips'] and counter==row['final_lookahead'] and scale==row['final_scale'],'Complete skip/update history')
    require(skipped/steps<.05,'Excessive AMP skips')
    require([w['steps'] for w in row['windows']]==windows and all(positive(w['seconds']) for w in row['windows']),'Complete timing windows')
    require(math.isclose(sum(w['seconds'] for w in row['windows']),row['seconds'],rel_tol=1e-8,abs_tol=1e-6),'Timing total')
    require(M.hash_string(row['first_batch_sha256']) and row['first_fetch_seconds']>=0,'Actual first real input')
    precision(row['precision'],'torch.float16',arm,spec,backward=True)
    require(row['local_batch']==256,'Fixed local batch 256')
    if arm=='candidate':
        initial=row['health_samples'][0]['diagnostics'];health_inventory(initial,spec)
        require(initial['population']['events']==256,'Actual rank-local numerical health population')
        banks=row['precision']['shapes']['forward']['matrix']
        require(all(shape[0]==256 for shape in banks),'Actual local-256 one-forest execution')
        if steps==40:require([256,128,128] in banks,'Actual length-128 forest matrix')


def stress_population(row,*,mixed=False):
    start=256*row['rank']
    counts=[(1,2,17,65,97,128)[i%6] if mixed else 128 for i in range(start,start+256)]
    expected=dict(events=256,valid_nodes=sum(counts),singletons=counts.count(1),valid_pairs=sum(n*(n-1) for n in counts))
    initial=row['health_samples'][0]['diagnostics']
    require(initial['population']==expected,'Actual rank maximum-capacity/mixed-multiplicity population')
    if not mixed:
        require(all(abs(initial['summary']['multiplicity'][k]-1)<=1e-12 for k in ('minimum','maximum')),
            'No padding shortcut in full-valid forest stress')
