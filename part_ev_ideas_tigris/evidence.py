"""Raw single-GH200 admission; no SPORC timings or two-rank evidence are reused."""
import math
from types import SimpleNamespace
from part_ev_state_compare.identity import validate_post_forward_state
from .identity_probe import validate_probe


def create(ctx):
    cfg=ctx.config
    SCHEMA,COUNTS,POLICY,PARITY,CLASSES,PLATFORMS=cfg.SCHEMA,cfg.COUNTS,cfg.POLICY,cfg.PARITY,cfg.CLASSES,cfg.PLATFORMS
    IDENTITY_POLICY=cfg.IDENTITY_POLICY
    precision_ok=ctx.precision.precision_ok
    def positive(x):return type(x) in (int,float) and math.isfinite(x) and x>0
    def require(value,message):
        if not value:raise ValueError('Tigris ideas admission: '+message)

    def attempts(rows,count,*,initial_lookahead,initial_scale):
        require(len(rows)==count and [r['attempt'] for r in rows]==list(range(1,count+1)),'attempt coverage')
        counter,scale=initial_lookahead,initial_scale
        require(type(counter) is int and 0<=counter<6 and positive(scale),'initial counters')
        for r in rows:
            require(type(r['skipped']) is int and r['skipped'] in (0,1) and math.isfinite(r['loss'])
                and positive(r['scale']) and r['learning_rate']==.001,'finite attempt / frozen LR')
            counter=(counter+1-r['skipped'])%6
            require(r['lookahead']==counter,'successful-update Lookahead schedule')
            require(r['scale']==scale/2 if r['skipped'] else r['scale'] in (scale,2*scale),'GradScaler schedule')
            scale=r['scale']
        return sum(r['skipped'] for r in rows)

    def precision(row,dtype,arm):
        require(precision_ok(row,dtype,candidate=arm=='candidate'),'observed native and new-head precision')

    def components(row,spec):
        require(row['passed'] is True and row['device']=='GH200' and row['native_batchnorm'] is True,'actual GH200 component provenance')
        raw=row['checks'];arm='candidate'
        names={'math_oracle','boundaries_fp32','boundaries_amp'}
        if cfg.method=='routing':names|={'history','source_trace_fp32','source_trace_amp'}
        require(set(raw)==names and all(c['passed'] is True for c in raw.values()),'complete method proof coverage')
        checks=dict(math_oracle=raw['math_oracle'],boundaries={label:raw['boundaries_'+label] for label in ('fp32','amp')})
        if cfg.method=='routing':
            checks.update(history=raw['history'],source_trace={label:raw['source_trace_'+label] for label in ('fp32','amp')})
        if ctx.config.method=='routing':
            oracle=checks['math_oracle'];history=checks['history']
            require(oracle['precision']=='fp64' and oracle['groups']==[1,2,3]
                and all(oracle[k] is True for k in ('independent_loops','source_and_consumer','gradients','zero_sources')),
                'independent FP64 router oracle')
            require(history['groups']==3 and history['consumers']==6
                and history['dtypes']==['torch.float64','torch.float16']
                and all(history[k] is True for k in ('actual_cast_input','endpoint_gradients','direct_copy_excluded')),
                'actual-input history / no direct route echo')
            for label,amp in (('fp32',False),('amp',True)):
                trace=checks['source_trace'][label]
                require(trace['passed'] is True and trace['amp']==amp and trace['groups']==3 and trace['consumers']==6
                    and trace['source_calls']==3 and trace['actual_endpoint_storage_unchanged'] is True
                    and trace['direct_copy_excluded'] is True and positive(trace['boundary_difference']),
                    'observed active native input/output history / no direct echo')
                b=checks['boundaries'][label]
                require(b['passed'] is True and b['amp']==amp and b['shapes']==[1,2,3,17,65,97,128]
                    and b['checkpoint_particles']==65 and b['gradients']==len(spec['model_inventories'][arm])
                    and b['particle_permutation'] is True and b['event_isolation'] is True,
                    'native 64-receiver checkpoint boundary / shapes / symmetries')
        if ctx.config.method=='modes':
            oracle=checks['math_oracle']
            require(oracle['precision']=='fp64' and all(oracle[k] is True for k in
                ('independent_loops','gradients','single_mode','duplicates','responsibility_gradients','finite_zero_backward')),
                'independent FP64 head oracle and limits')
            for label,amp in (('fp32',False),('amp',True)):
                b=checks['boundaries'][label]
                require(b['passed'] is True and b['amp']==amp and b['shapes']==[1,2,3,17,65,97,128]
                    and b['checkpoint_particles']==65 and b['gradients']==len(spec['model_inventories'][arm])
                    and b['particle_permutation'] is True and b['event_isolation'] is True,'boundaries and checkpoint backward')

    def correctness(record,spec,arm):
        checks=record['checks'];required={'initial_identity','initial_amp_identity','active_fp32','active_amp','single_device','learning','rejection'}
        if arm=='candidate':required.add('components')
        require(set(checks)==required and all(c['passed'] is True for c in checks.values()),'correctness coverage')
        native={'trimmer','embedding','pairs','classifier','class_0','class_1',*{f'particle_{i}' for i in range(8)}}
        for name,amp in (('initial_identity',False),('initial_amp_identity',True)):
            proof=checks[name]
            require(proof['amp']==amp and proof['native_pipeline']=={n:1 for n in native},'unchanged native path')
            if cfg.method=='routing':
                require(proof['policy']==cfg.PROBE_POLICY
                    and all(proof[k] is True for k in ('initial_exact','full_restores_exact','gradients_cleared'))
                    and proof['optimizer_steps']==proof['retries']==0 and proof['warmups_per_model']==1
                    and proof['measured_trials']==cfg.PROBE_POLICY['measured_trials'],'fixed restored identity / no steps or retries')
                require(set(proof['comparisons'])=={'native_repeat','candidate_repeat','native_vs_candidate','native_vs_candidate_repeat'},'native/candidate repeat coverage')
                for c in proof['comparisons'].values():
                    require(c['passed'] is True and c['rng_exact'] is True
                        and c['original_gradients']==len(spec['model_inventories']['control']),'shared original gradients / RNG')
                    validate_post_forward_state(c['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
            else:
                require(all(proof[k] is True for k in ('initial_state_exact','copied_state_exact','rng_exact','nonzero_state','native_gradients','common_z_probe'))
                    and proof['feature_points']==['H8','class_0','class_1','z'] and proof['compares_logits'] is False,
                    'common-z gradients / not parity of different classifier logits')
                require(spec['identity_policy']==IDENTITY_POLICY,'identity contract')
                validate_post_forward_state(proof['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
                validate_probe(proof['identity_probe'],spec,amp=amp)
                require(proof['post_forward_state']==proof['identity_probe']['comparisons']['native_vs_modes']['post_forward_state']
                    and proof['native_pipeline']==proof['identity_probe']['trials'][1]['native_pipeline'],'primary proof provenance')
        for name,amp in (('active_fp32',False),('active_amp',True)):
            c=checks[name]
            require(c['amp']==amp and c['gradients']==len(spec['model_inventories'][arm])
                and all(c[k] is True for k in ('checkpoint_backward','source_gradients','dense_active_reference')),'active dense reference / all gradients')
            if cfg.method=='modes':
                if arm=='candidate' and amp:
                    from .component_probe import KIND
                    require(c.get('verification_kind')==KIND and c.get('full_amp_oracle_gradient_admission') is False,
                        'explicit Tigris orthogonal AMP roles; old cross-head gradients are diagnostic, not passed')
                from .active_probe import validate as validate_active
                validate_active(ctx,c['active_repeat'],spec,arm,amp=amp)
        d=checks['single_device']
        require(d['world_size']==1 and d['global_events']==8 and d['native_batchnorm'] is True and d['ddp'] is False
            and d['fp32'] is True and d['one_particle'] is True and d['variable_lengths'] is True,'single-device native BN graph')
        if arm=='candidate':components(checks['components'],spec)
        c=checks['learning'];skipped=attempts(c['history'],c['attempts'],initial_lookahead=c['initial_lookahead'],initial_scale=c['initial_scale'])
        require(16<=c['attempts']<=32 and c['attempts']-skipped==c['successful_updates']==16
            and c['skips']==skipped and c['lookahead_crossed'] is True,'sixteen actual Ranger updates')
        if arm=='candidate':
            prefix='mod.depth_routing.' if cfg.method=='routing' else 'mod.fc.'
            expected={n for n in spec['model_inventories'][arm] if n.startswith(prefix)}
            require(expected and set(c['changes'])==expected and all(positive(v) for v in c['changes'].values()),'all new parameters learn')
            if cfg.method=='modes':
                directions=c['direction_changes']
                require(len(directions)==10 and all(len(v)==4 and all(positive(x) for x in v) for v in directions),'all forty prototype directions learn')
        c=checks['rejection']
        require(all(c[k] is True for k in ('empty_input','nonfinite','rank_local_io','stop'))
            and all(c['overflow'][k] is True for k in ('tested','passed','successful_after','rank_local')),'single-worker failures / controlled overflow')
        if cfg.method=='modes' and arm=='candidate':require(c['degenerate_head'] is True,'invalid prototype bank rejected')
        restart=record['restart']
        require(restart['rank']==record['rank'] and restart['passed'] is True and restart['updates']==7
            and restart['full_state'] is True and restart['validation_boundaries']==1 and restart['policy']==PARITY,
            'full-state rank-specific restart')
        require([t['trial'] for t in restart['trials']]==['reference','repeat','disk','resumed'],'restart trials')
        ref=restart['trials'][0]['updates']
        for trial in restart['trials']:
            require(trial['exact_initial_restore'] is True and len(trial['updates'])==7
                and 0<=trial['max_state_error']<=PARITY['restart_absolute'],'exact restoration / floating state bound')
            for i,(a,b) in enumerate(zip(trial['updates'],ref),1):
                require(a['update']==i and a['skipped']==0 and positive(a['scale']) and a['scale']==b['scale']
                    and a['lookahead']==b['lookahead'] and len(a['input_sha256'])==64
                    and a['input_sha256']==b['input_sha256'] and a['learning_rate']==b['learning_rate'],
                    'restart exact inputs / counters / LR / scaler')
                require(math.isfinite(a['loss']) and abs(a['loss']-b['loss'])<=min(PARITY['loss_absolute'],
                    PARITY['loss_atol']+PARITY['loss_rtol']*abs(b['loss'])),'restart floating loss')

    def validate(spec,row,launch):
        require(row.get('schema')==SCHEMA and row.get('method')==ctx.config.method and row.get('complete') is True,'incomplete benchmark')
        require(row.get('campaign_sha256')==spec['content_hash'] and row['policy']==POLICY and row['parity']==PARITY,
            'wrong campaign / policy / tolerances')
        runtime=row['runtime'];gpu=runtime['gpu']
        require(runtime['platform']==launch['platform']=='tigris' and runtime['resources']==PLATFORMS['tigris']
            and runtime['resources']==launch['resources'] and runtime['global_batch']==512
            and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False
            and runtime['nccl_environment']=={},'one-GH200 native BatchNorm runtime')
        require('GH200' in gpu['name'] and positive(gpu['total_memory']) and gpu['capability']==[9,0] and gpu['total_memory']>=80*2**30
            and isinstance(gpu['driver'],str) and gpu['driver'] and type(gpu.get('cuda_rng_state_bytes')) is int
            and gpu['cuda_rng_state_bytes']>0,'GH200 / memory / driver / RNG identity')
        require(len(row['stream_replay'])==1 and {r['rank'] for r in row['stream_replay']}=={0},'ROOT replay ranks')
        for r in row['stream_replay']:
            require(r['passed'] is True and r['real_stream'] is True and r['rng_restored'] is True
                and r['model_updates']==0 and set(r['streams'])=={'train','val'},'real ROOT / RNG continuation')
            for stream in r['streams'].values():
                require(stream['passed'] is True and stream['consumed_batches']==2 and len(stream['next_sha256'])==64,'cursor proof')
        require([m['arm'] for m in row['models']]==list(COUNTS) and row['arm_order']==list(COUNTS),'paired architecture order')
        require(row['models'][0]['first_batch_sha256']==row['models'][1]['first_batch_sha256'],'unmatched real rank batches')
        recommendations=[]
        for m in row['models']:
            arm=m['arm'];require(m['parameters']==COUNTS[arm] and m['finite_state'] is True,'capacity / finite complete state')
            require(len(m['first_batch_sha256'])==1 and all(len(h)==64 for h in m['first_batch_sha256']),'rank fingerprints')
            for part,count,windows in (('stream',4200,POLICY['windows']),('fixed',40,[40])):
                data=m[part]
                require(data['measured_steps']==count and data['global_batch']==512 and len(data['ranks'])==1
                    and {r['rank'] for r in data['ranks']}=={0},'timing / stress / rank coverage')
                require(positive(data['seconds']) and math.isclose(data['seconds'],max(r['seconds'] for r in data['ranks']),rel_tol=1e-10)
                    and math.isclose(data['jets_per_second'],512*count/data['seconds'],rel_tol=1e-10),'slowest-rank throughput arithmetic')
                identities=set();timelines=[]
                for rank in data['ranks']:
                    previous=next(r for r in m['stream']['ranks'] if r['rank']==rank['rank'])
                    require(rank['warmup_initial_lookahead']==(0 if part=='stream' else previous['lookahead'])
                        and rank['warmup_initial_parameters_sha256']==(spec['initial_parameter_sha256'][arm]
                            if part=='stream' else previous['parameters_sha256']),'fresh init / fixed-stress handoff')
                    if part=='fixed':require(rank['warmup_initial_scale']==previous['scale'],'stress scaler handoff')
                    require(positive(rank['seconds']) and [w['steps'] for w in rank['windows']]==windows
                        and all(positive(w['seconds']) and w['host'] for w in rank['windows'])
                        and sum(w['seconds'] for w in rank['windows'])<=rank['seconds']*1.001,'windows / host / time arithmetic')
                    precision(rank['precision'],'torch.float16',arm)
                    warmup=POLICY['warmup'] if part=='stream' else POLICY['fixed_warmup']
                    attempts(rank['warmup_history'],warmup,initial_lookahead=rank['warmup_initial_lookahead'],initial_scale=rank['warmup_initial_scale'])
                    require(rank['initial_lookahead']==rank['warmup_history'][-1]['lookahead']
                        and rank['initial_scale']==rank['warmup_history'][-1]['scale'],'warmup handoff')
                    skipped=attempts(rank['attempts'],count,initial_lookahead=rank['initial_lookahead'],initial_scale=rank['initial_scale'])
                    require(skipped==rank['skips']==data['skips'] and skipped<.05*count,'AMP skip fraction')
                    require(len(rank['parameters_sha256'])==64 and rank['parameters_sha256']!=rank['initial_parameters_sha256']
                        and rank['scale']==rank['attempts'][-1]['scale'] and rank['lookahead']==rank['attempts'][-1]['lookahead'],
                        'real parameter updates / final counters')
                    identities.add((rank['parameters_sha256'],rank['skips'],rank['scale'],rank['lookahead']))
                    timelines.append([(r['skipped'],r['scale'],r['lookahead'],r['learning_rate']) for r in rank['attempts']])
                require(len(identities)==1 and len(timelines)==1,'replica parameters / skip / scaler / Lookahead agree')
            require(len(m['correctness'])==1 and {r['rank'] for r in m['correctness']}=={0},'correctness ranks')
            for r in m['correctness']:correctness(r,spec,arm)
            require(len(m['gpus'])==1 and {r['rank'] for r in m['gpus']}=={0},'peak memory ranks')
            for r in m['gpus']:
                require(0<r['peak_allocated']<.9*gpu['total_memory'] and r['peak_reserved']>=r['peak_allocated']
                    and r['host'],'10% per-device headroom / host high-water memory')
            val=m['validation']
            require(val['events']==128000 and positive(val['seconds']) and 0<=val['metric_seconds']<=val['seconds'],'128k validation')
            precision(val['precision'],'torch.float32',arm)
            if ctx.config.method=='modes' and arm=='candidate':require(val['mode_diagnostics']['events']==8192,'sixteen real validation mode-diagnostic batches')
            for name,batch,count in (('throughput',256,20),('latency',1,100),('full_validation',512,3)):
                inf=m['inference'][name]
                require(inf['batch']==batch and inf['particles']==128 and inf['steps']==count and positive(inf['seconds']),'inference coverage')
                precision(inf['precision'],'torch.float32',arm)
            require(len(m['profiles'])==1 and {r['rank'] for r in m['profiles']}=={0},'profile ranks')
            for r in m['profiles']:
                require(len(r['profiles'])==2 and {p['training'] for p in r['profiles']}=={True,False},'profile train/eval')
                for p in r['profiles']:
                    expected=ctx.diagnostics.expected_scopes(arm,p['training'])
                    require(p['events']==2 and p['particles']==17 and set(p['stages'])==expected,'bounded profile stages')
                    for v in p['stages'].values():
                        require(v['calls']>0 and v['cpu_us']>=0 and v['device_us']>=0 and positive(v['cpu_us']+v['device_us']),
                            'CPU and/or device profile attribution')
            d=m['diagnostics'];require(d['events']==8 and d['particles']==17,'bounded diagnostics')
            require(d['finite'] is True,'finite method diagnostic')
            io=m['checkpoint']
            require(all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds'))
                and io['exact_complete_roundtrip'] is True and io['strict_whole_candidate_reload'] is True,'complete checkpoint / whole model reload')
            pred=m['prediction_io']
            require(pred['events']==100000 and pred['verified'] is True and positive(pred['write_seconds']) and positive(pred['read_seconds'])
                and pred['reader']==POLICY['full_validation_reader'] and positive(pred['first_fetch_seconds'])
                and positive(pred['processing_seconds']) and pred['first_fetch_seconds']<=pred['processing_seconds']
                and pred['model_precision']=='torch.float32','100k finite-file evaluator / I/O')
            require(pred['file']==sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])[0],'finite-reader validation file')
            metric=m['metric_5m']
            require(metric['events']==5000000 and metric['class_counts']==[500000]*10 and metric['rejection_signals']==sorted(CLASSES[1:])
                and positive(metric['merge_seconds']) and positive(metric['metric_seconds']),'5M CPU merge / actual metrics')
            require(positive(m['cold_fetch_seconds']),'startup / fetch overhead')
            compute=1e6*max(w['seconds']/w['steps'] for r in m['stream']['ranks'] for w in r['windows'])
            validation=500*val['seconds'];writes=1102*io['restart_seconds']+51*io['weights_seconds']
            train_seconds=compute+validation+writes+m['cold_fetch_seconds']
            evaluation=max(5e6/128000*max(0,val['seconds']-val['metric_seconds']),50*pred['processing_seconds'])
            evaluation+=50*(pred['write_seconds']+pred['read_seconds'])+metric['merge_seconds']+metric['metric_seconds']+io['load_seconds']
            recommendations.append(dict(arm=arm,parameters=COUNTS[arm],train_hours=max(1,math.ceil(1.3*train_seconds/3600)),
                evaluate_hours=max(1,math.ceil(1.3*evaluation/3600)),compute_hours=compute/3600,
                validation_hours=validation/3600,write_hours=writes/3600,evaluation_seconds=evaluation,
                train_jets_per_second=m['stream']['jets_per_second'],peak_gib=max(p['peak_allocated'] for p in m['gpus'])/2**30))
            if cfg.method=='modes' and arm=='candidate':
                probes=[r['checks']['active_amp']['active_repeat'] for r in m['correctness']]
                recommendations[-1]['amp_verification']=dict(policy_version=cfg.SCIENCE['active_probe']['version'],
                    native_batchnorm=True,causal_backward_bridge_verified=True,full_amp_oracle_gradient_admission=False,
                    legacy_gradients_within_old_bounds=all(p['legacy_gradients_within_old_bounds'] for p in probes),
                    legacy_gradient_max_tolerance_ratio=max(p['legacy_gradient_max_tolerance_ratio'] for p in probes))
        require(all(m['train_hours']<=launch.get('max_train_hours',480)
            and m['evaluate_hours']<=launch.get('max_evaluate_hours',24) for m in recommendations if m['arm']=='candidate'),
            'measured recommendation exceeds reviewed walltime ceiling; never clamp or shorten the schedule')
        result=dict(passed=True,complete=True,authorizes_training=False,models=recommendations,runtime=runtime,
            note='One-GH200 raw-evidence admission only; 30% margin excludes queue/replay. Never clamp measured ceilings.')
        if cfg.method=='modes':
            legacy=next(m['amp_verification'] for m in recommendations if m['arm']=='candidate')
            result['warnings']=[] if legacy['legacy_gradients_within_old_bounds'] else [
                'Legacy full-model cross-head AMP gradients exceed their old bounds. They remain diagnostic, not passed. '
                'Admission uses Tigris v2 orthogonal checks and a verified dual-signal backward/residual bridge; numeric tolerances are unchanged.']
            result['note']+=' Explicit Tigris v2 AMP verification policy; model, schedule and numerical bounds unchanged.'
        return result


    return SimpleNamespace(validate=validate,correctness=correctness,components=components,attempts=attempts)

