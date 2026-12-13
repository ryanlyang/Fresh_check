"""Pure-CPU reconstruction of substantive relational-template S3 evidence."""

import math

from part_ev_fullscale.protocol import digest

from .config import SCHEMA,COUNTS,POLICY,PARITY,PLATFORM,PROFILE_SCOPES

from .continuation import recommend

CHECKS={'math','active_fp32','active_amp','execution','failure_detection','learning','restart','stream_replay','retention','profile','metrics','overflow','submission','identity_fp32','identity_amp'}

def numeric(row,rtol=1e-8,atol=1e-10):
    witness(row);require((row['rtol'],row['atol'])==(rtol,atol),'Frozen relational comparison tolerance')

def validate_math(row,*,small=False):
    require(row['version']=='relational_math_v1','Relational math schema')
    require(row['execution'] in ('cpu','cuda') and (not small or row['execution']=='cpu'),'Actual math execution identity')
    view_parameters={'atoms','target_logits','hidden','native_context'}|{n+'.'+p for n in ('norm','particle_hidden','particle_out','source_score','background_score','delta_score','context') for p in ('weight','bias')}
    views=row['views'];require(set(views['values'])=={'x','atoms','source','target','proportions','delta','cost','context','probability'} and set(views['gradients'])==view_parameters,'Independent normalization/node/mass/context input and 16-parameter derivatives')
    for proof in views['values'].values():numeric(proof)
    for proof in views['gradients'].values():numeric(proof,1e-7,1e-9)
    require(len(row['cancellation'])==2,'High/low relation cancellation fixtures')
    for case in row['cancellation']:
        p,a,r,beta,nu=(case[k] for k in ('p','a','relations','beta','nu'))
        require(len(p)==len(a)==2 and all(len(v)==2 for v in p) and len(r)==len(beta)==len(nu)==4,'Raw rounded cancellation operand inventory')
        require(all(x>0 for v in p for x in v) and all(x>0 for x in a)
            and all(beta[c][0][k]==beta[c][k][0]==.5 and nu[c][0][k]==nu[c][k][0]==1/3 for c in range(4) for k in range(2)),
            'Complete positive plans and fixed background moments in cancellation proof')
        u=[math.fsum(v) for v in p];v=[math.fsum(p[i][k] for i in range(2)) for k in range(2)]
        h=math.fsum(a)**2-math.fsum(x*x for x in a)+1/16
        direct=[];terms=[]
        for c in range(4):
            direct.extend(p[i][k]*p[j][l]*math.fsum([r[c][i][j]**2,-2*r[c][i][j]*beta[c][k][l],nu[c][k][l]]) for i in range(2) for j in range(2) if i!=j for k in range(2) for l in range(2))
            terms.extend([math.fsum(u[i]*r[c][i][j]**2*u[j] for i in range(2) for j in range(2)),
                -2*math.fsum(p[i][k]*r[c][i][j]*p[j][l]*beta[c][k][l] for i in range(2) for j in range(2) for k in range(2) for l in range(2)),
                math.fsum(v[k]*nu[c][k][l]*v[l] for k in range(2) for l in range(2)),
                -math.fsum(p[i][k]*nu[c][k][l]*p[i][l] for i in range(2) for k in range(2) for l in range(2))])
        ref=math.fsum(direct)/(4*h);scale=math.fsum(abs(x) for x in terms)/(4*h)
        require(all(finite(case[k]) for k in ('actual','reference','maximum_error','absolute_summand_scale')) and abs(ref-case['reference'])<=1e-14
            and math.isclose(scale,case['absolute_summand_scale'],rel_tol=1e-12,abs_tol=1e-14) and abs(case['actual']-ref)<=1e-10 and 0<=case['maximum_error']<=1e-10,'Absolute cancellation reconstructed from rounded summands')
        numeric(case['gradient'],1e-7,1e-9)
    lengths=[1,2,7] if small else [1,2,7,8,17,65,97,128]
    require([r['n'] for r in row['algebra']]==lengths,'Complete distinct-pair polynomial/dense length inventory')
    required={'energy','channels'}|{'W'+str(i) for i in range(4)}|{'operator'+str(i) for i in range(4)}|{'gradient_'+n for n in ('P','x','features','source_logits','edges')}
    for case in row['algebra']:
        require(set(case['witnesses'])==required and all(case[k] is True for k in ('self_exclusion','all_background_pairs','within_atom')),'Complete quadratic term inventory')
        for k,v in case['witnesses'].items():numeric(v,*((1e-7,1e-9) if k.startswith('gradient_') else (1e-8,1e-10)))
    require([(r['n'],r['dtype']) for r in row['finite']]==[(n,d) for d in ('torch.float64','torch.float32') for n in (2,7)],'Independent same finite program, both dtypes')
    for case in row['finite']:
        require(set(case['witnesses'])=={'plan','features','scalars','gap_identity'}|{'gradient_'+str(i) for i in range(7)}|{'outer_'+str(i) for i in range(8)},'Complete allocation/summary/marginal derivative inventory')
        for k,v in case['witnesses'].items():
            tol=(1e-8,1e-10) if k=='gap_identity' else ((1e-7,1e-9) if k.startswith('gradient_') else (1e-8,1e-10)) if case['dtype']=='torch.float64' else ((1e-3,2e-4) if k.startswith('gradient_') else (2e-4,2e-5))
            numeric(v,*tol)
        require(len(case['outer_rows'])==len(case['outer_columns'])==8 and all(finite(v) and 0<=v<=1e-3 for v in case['outer_rows']) and all(finite(v) and 0<=v<=2e-5 for v in case['outer_columns']),'Every outer feasibility boundary')
        promoted=case['promoted_reference']
        if case['dtype']=='torch.float32':
            require(set(promoted)=={'plan','features','scalars'}|{'gradient_'+str(i) for i in range(7)},'FP32 versus FP64 with identical rounded projected inputs')
            for k,proof in promoted.items():numeric(proof,*((1e-3,2e-4) if k.startswith('gradient_') else (2e-4,2e-5)))
        else:require(promoted is None,'Unexpected alternate FP64 operator')
    surrogate=row['surrogate'];numeric(surrogate['witness'])
    require(surrogate['unequal_mass_rejected'] is True and 0<=surrogate['finite_l1']<=2e-3 and 0<=surrogate['finite_objective_error']<=2e-3 and 0<=surrogate['objective_error']<=1e-9 and 0<=surrogate['health']['residual']<=1e-12 and 0<=surrogate['health']['stationarity']<=1e-9,'Independent convex/primal KKT and finite convergence')
    require(len(row['global_2x2'])==4,'Tiny continuous global fixtures')
    for case in row['global_2x2']:require(case['certified'] is True and all(finite(case[k]) for k in ('lower','upper','t')) and 0<=case['upper']-case['lower']<=1e-9 and 0<case['intervals']<=1000000,'Continuous nonconvex bracket')
    require(row['global_2x2'][-1]['curvature_at_midpoint']<0 and row['global_2x2'][-1]['stationary_gap']>1e-6,'Actual nonconvex stationary/global distinction')
    local=row['local_diagnostic'];require(local['global_optimum_claim'] is False and local['production_iterations_unchanged'] is True and [r['outer'] for r in local['history']]==list(range(1,33)),'Separate longer local diagnostic')
    for r in local['history']:require(all(finite(v) for v in r.values()) and 0<=r['residual']<=1e-12 and 0<=r['stationarity']<=1e-9,'Converged diagnostic surrogates')
    mechanism=row['mechanism'];require(mechanism['equal_unary'] is mechanism['equal_edge_histogram'] is True and mechanism['path_star_plan_contrast']>1e-5 and all(v>0 for v in mechanism['relation_gradient']) and mechanism['symmetric_uniform_error']<1e-10,'Shared relational correspondence and ambiguity')
    require(len(mechanism['production'])==2,'Production path/star correspondence and isomorphism cases')
    for proof in mechanism['production']:
        numeric(proof['plan']);numeric(proof['observed_gradient'],1e-7,1e-9);numeric(proof['isomorphism'])
    derivatives=row['derivatives'];require(derivatives['gradcheck'] is True and [r['step'] for r in derivatives['directional']]==[1e-4,1e-5,1e-6],'Actual finite-program gradcheck and directional steps')
    for r in derivatives['directional']:
        require(all(finite(v) for v in r.values()) and math.isclose(r['error'],abs(r['analytic']-r['estimate']),rel_tol=1e-10,abs_tol=1e-14) and r['error']<=1e-5+1e-3*abs(r['analytic']),'Independent directional derivative reconstruction')

def validate_checks(checks,spec):
    require(set(checks)==CHECKS and all(r.get('passed') is True for r in checks.values()),'Complete substantive relational correctness evidence')
    validate_math(checks['math']);names={r['name'] for r in spec['model_inventories']['candidate']}
    require(checks['math']['execution']=='cuda','Actual GH200 mathematical execution, not preparation-only CPU proof')
    require(len(names)==309 and len([n for n in names if n.startswith('mod.relational_template.')])==24,'Native plus 24 new tensor inventory')
    from .config import IDENTITY_POLICY
    from part_ev_state_compare.identity import validate_post_forward_state
    for suffix in ('fp32','amp'):
        identity=checks['identity_'+suffix]
        require(identity['initial_exact'] is identity['native_rng_exact'] is True and identity['amp'] is (suffix=='amp') and identity['shared_gradient_tensors']==285,'Actual typed native identity')
        validate_post_forward_state(identity['post_forward_state'],spec['native_identity_inventory'],IDENTITY_POLICY)
        numeric(identity['value'],1e-5,1e-6)
        require(set(identity['gradients'])=={r['name'] for r in spec['model_inventories']['control']},'Complete native identity gradient witness inventory')
        for proof in identity['gradients'].values():numeric(proof,1e-4,1e-5)
        row=checks['active_'+suffix];amp=suffix=='amp'
        require(row['execution']=='gh200' and row['gradient_tensors']==309 and row['parameters']==2358233 and row['amp'] is amp and set(row['active_parameters'])==names and [r['n'] for r in row['cases']]==[3,7],'Actual allocated-GH200 full native/head fixture union')
        for case in row['cases']:
            numeric(case['value'],*((2e-3,2e-3) if amp else (2e-4,2e-5)));numeric(case['loss'],*((2e-3,2e-3) if amp else (2e-4,2e-5)))
            require(set(case['gradients'])==names,'Every active retained/new gradient')
            for r in case['gradients'].values():numeric(r,*((1e-2,1e-3) if amp else (1e-3,2e-4)))
    learned=checks['learning'];require(learned['execution']=='gh200' and learned['successful_updates']==16 and 16<=learned['attempts']<=64
        and set(learned['active_parameters'])==names and set(learned['changed_parameters'])<=names and {n for n in names if n.startswith('mod.relational_template.') or '.state.' in n}<=set(learned['changed_parameters']),'Actual full Ranger field learning')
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
    execution=checks['execution'];require(execution['execution']=='gh200' and all(execution[k] is True for k in ('checkpoint_rng_exact','two_forwards','checkpoint_backward','permutation','batch_isolation_eval','exception_cleanup','diagnostics_not_double_counted')) and execution['multiplicities']==[1,2,7,8,17,65,97,128] and set(execution['gradients'])==names,'Actual pure outer/readout checkpoint execution')
    require(len(execution['native_calls'])==22 and all(v==1 for v in execution['native_calls'].values()),'One execution of all native routes')
    for r in execution['values']:numeric(r,2e-3,2e-3)
    for r in execution['gradients'].values():numeric(r,1e-2,1e-3)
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
    failure=checks['failure_detection'];require(failure['rejected_cases']==10 and failure['before_backward'] is True and set(failure['cases'])=={'empty','nan','inf','shape','processed_tracking','atom_norm','marginal','moments','polynomial','self_exclusion'},'Numerical/input/buffer failure coverage')
    retain=checks['retention'];require(all(retain[k] is True for k in ('two_generations','atomic_pointer','orphan_reconciled','validation_selection_transaction','completion_idempotent'))
        and set(retain['validation_crash_points'])=={'before_payload','after_payload','before_pointer','after_pointer','after_reclaim'}
        and set(retain['completion_rejections'])=={'step','validated_checks','validation_batches_consumed','successful_updates','best_check','phase'}
        and set(retain['evaluation_rejections'])=={'incomplete_population','wrong_checkpoint','changed_prediction_chunk'},'Substantive transaction/S4/S5 rejection tests')
    require(retain['prediction_intent_recovery'] is True and set(retain['prediction_crash_points'])=={'before_prediction_intent','after_prediction_intent','after_prediction_replace','after_prediction_commit'},'Authenticated bounded prediction-intent crash recovery')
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
    if arm=='candidate':
        from .health import validate as validate_health
        validate_health(row['initial_health'])
        require(row['initial_health']['population']['jets']==512,'Actual batch-512 numerical-health population')
        banks=row['precision']['shapes']['forward']['relations']
        require(all(s[0]==512 for s in banks),'Actual batch-512 relation execution')
        if steps==40:require(any(s==[512,2,128,128] for s in banks),'Actual length-128 relation execution')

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
            if arm=='candidate':require(inf['precision']['shapes']['forward']['relations']==[[batch,2,128,128]],'Actual full-length inference relation shape')
        memory=model['memory'];require(0<memory['allocated']<=memory['reserved']<.90*gpu['total_memory'],'Transient GPU allocated/reserved peak')
        require(memory['host'].get('samples',0)>0 and host_peak([memory['host']]+[w['host'] for k in ('training','stress') for w in model[k]['windows']])<.90*128*2**30,'Transient host peak')
        require(len(model['freed_live_bytes'])==4 and max(model['freed_live_bytes'])-min(model['freed_live_bytes'])<=64*2**20,'Settled graph lifetime')
    require(row['models']['control']['training']['first_batch_sha256']==row['models']['candidate']['training']['first_batch_sha256'],'Comparable real stream inputs')
    candidate=row['models']['candidate'];io=candidate['io'];file=candidate['finite_file']
    require(positive(candidate['active_output_max']),'Active nonzero-head full-shape capacity')
    require(set(candidate['adversarial'])=={'seam_tails','mixed_multiplicity','slack_extreme','near_symmetric'},'Actual adversarial maximum-shape cases')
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
        report_seconds=1.30*(row['checks']['metrics']['seconds']+50*m['finite_file']['read_seconds']+m['io']['load_seconds']+m['io']['weights_load_seconds']+m['cold_start_seconds']+audit['seconds'])
        require(report_seconds<=3600,'Measured full report reduction/startup/I/O exceeds fixed 60-minute report request')
        result['recommendation']=recommend(m,m['validation'],m['io'],m['cold_start_seconds'],m['replay_timing'],row['checks']['metrics']['seconds'],m['finite_file'],launch,audit_seconds=audit['seconds'])
        result['passed']=True
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError,IndexError,AttributeError) as error:result['failures'].append(type(error).__name__+': '+str(error))
    return result
