"""Independent two-rank admission from raw coverage, trajectories and arithmetic."""
import math
from types import SimpleNamespace
from part_ev_state_compare.identity import validate_post_forward_state


def create(ctx):
    cfg=ctx.config
    SCHEMA,COUNTS,POLICY,PARITY,CLASSES,PLATFORMS=cfg.SCHEMA,cfg.COUNTS,cfg.POLICY,cfg.PARITY,cfg.CLASSES,cfg.PLATFORMS
    precision_ok=ctx.precision.precision_ok

    def positive(x):return type(x) in (int,float) and math.isfinite(x) and x>0
    def require(value,message):
        if not value:raise ValueError('SPORC ideas admission: '+message)

    def attempts(rows,count,*,initial_lookahead,initial_scale):
        require(len(rows)==count and [r['attempt'] for r in rows]==list(range(1,count+1)),'attempt coverage')
        require(type(initial_lookahead) is int and 0<=initial_lookahead<6 and positive(initial_scale),'initial counters')
        counter,scale=initial_lookahead,initial_scale
        for r in rows:
            require(type(r['skipped']) is int and r['skipped'] in (0,1) and math.isfinite(r['loss'])
                and positive(r['scale']) and r['learning_rate']==.001,'finite attempt / frozen LR')
            counter=(counter+1-r['skipped'])%6
            require(r['lookahead']==counter,'successful-update Lookahead schedule')
            require(r['scale']==scale/2 if r['skipped'] else r['scale'] in (scale,2*scale),'GradScaler schedule')
            scale=r['scale']
        return sum(r['skipped'] for r in rows)

    def precision(row,dtype,arm):
        require(precision_ok(row,dtype,candidate=arm=='candidate'),'observed precision / FP32 output exceptions')

    def components(row,spec):
        require(row['passed'] is True and row['device']=='A100' and row['local_native_bn'] is True,'local method proof provenance')
        raw=row['checks']
        names={'math_oracle','boundaries_fp32','boundaries_amp','active_local_fp32','active_local_amp','local_learning','local_rejection'}
        names|={'primitive_fp32','primitive_amp'} if ctx.config.method=='transport' else {'source_fp32','source_amp'}
        if ctx.config.method=='decay':names|={'call_audit','physical_contract'}
        require(set(raw)==names and all(v['passed'] is True for v in raw.values()),'full original-method proof coverage')
        arm=ctx.config.source_arm
        checks=dict(math_oracle=raw['math_oracle'],boundaries={label:raw['boundaries_'+label] for label in ('fp32','amp')})
        if ctx.config.method=='transport':checks['primitive']={label:raw['primitive_'+label] for label in ('fp32','amp')}
        else:checks['source_identity']={label:raw['source_'+label] for label in ('fp32','amp')}
        if ctx.config.method=='decay':checks.update(call_audit=raw['call_audit'],physical_contract=raw['physical_contract'])
        spec=dict(spec,model_inventories={arm:spec['model_inventories']['candidate']})
        if arm=='hypothesis':
            for amp,label in ((False,'fp32'),(True,'amp')):
                s=checks['source_identity'][label]
                require(s['passed'] is True and s['amp']==amp and s['independent_native_observation'] is True
                    and s['fields']==['context','hidden','pairs','receiver','sender']
                    and s['source']=='entering_last_particle_attention_not_H8','independent native source time/shape')
                boundary=checks['boundaries'][label]
                require(boundary['passed'] is True and boundary['amp']==amp and boundary['checkpoint_particles']==65
                    and boundary['gradients']==len(spec['model_inventories'][arm])
                    and boundary['shapes']==[1,2,3,17,65,97,128]
                    and all(boundary[k] is True for k in ('particle_permutation','class_permutation','event_isolation')),
                    'active checkpoint boundary / structural proofs on actual device')
            c=checks['math_oracle']
            require(c['precision']=='fp64' and all(c[k] is True for k in ('decoder','pair_pool','gradients','independent_head_loop'))
                and c['chunks']==[1,3,64] and c['head_groups']==[1,2,8],'FP64 independent math')

        if arm=='transport':
            for amp,label in ((False,'fp32'),(True,'amp')):
                p=checks['primitive'][label]
                require(p['passed'] is True and p['amp']==amp
                    and all(p[k]==1 for k in ('packed_projections','score_evaluations','dropouts'))
                    and all(p[k] is True for k in ('shared_weight_object','out_bias_once','native_gradients','rng_exact','nonzero_state'))
                    and p['native_dtype']==p['mixed_dtype']
                    and p['native_dtype'] in (('torch.float16','torch.float32') if amp else ('torch.float32',)),
                    'native packed arithmetic and shared-dropout primitive proof')
                boundary=checks['boundaries'][label]
                require(boundary['passed'] is True and boundary['amp']==amp and boundary['checkpoint_particles']==65
                    and boundary['gradients']==len(spec['model_inventories'][arm])
                    and boundary['shapes']==[1,2,3,17,65,97,128]
                    and all(boundary[k] is True for k in ('particle_permutation','event_isolation','two_forwards')),
                    'active checkpoint boundary / structural proofs on actual device')
            c=checks['math_oracle']
            require(c['precision']=='fp64' and all(c[k] is True for k in ('independent_positive','gradients','budget_formula','budget_gradients'))
                and c['sizes']==[1,2,3,7] and c['head_groups']==[1,2,8]
                and abs(c['cross_row_jacobian'])>1e-7 and math.isclose(c['cross_row_jacobian'],c['finite_difference'],rel_tol=1e-7,abs_tol=1e-9),'FP64 independent math')

        if arm=='decay':
            for amp,label in ((False,'fp32'),(True,'amp')):
                source=checks['source_identity'][label]
                require(source['passed'] is True and source['amp']==amp and all(source[k] is True
                    for k in ('retained_vectors','one_trim','hidden_H8','native_context')),'native retained source provenance')
                boundary=checks['boundaries'][label]
                require(boundary['passed'] is True and boundary['amp']==amp and boundary['checkpoint_particles']==65
                    and boundary['gradients']==len(spec['model_inventories'][arm])
                    and boundary['shapes']==[1,2,3,4,7,17,65,97,128]
                    and all(boundary[k] is True for k in ('particle_permutation','foreground_permutation','event_isolation','two_forwards')),
                    'active checkpoint boundary / structural proofs on actual device')
            audit=checks['call_audit']
            require(audit['forward_calls']==dict(core=1,key=1,value=1,query=3,gru=3,pair=1,nested=4,twopair=4,fusion=1)
                and audit['unsupported_arity_still_executes'] is True and audit['pair_reused'] is True and audit['candidates']==231,
                'full fixed-shape combinations and one shared pair encoding')
            physical=checks['physical_contract']
            require(physical['negative_m2_relative']==2e-6 and physical['conservation_relative']==1e-10
                and all(physical[k] is True for k in ('zero_lightlike_gradients','small_roundoff_accepted','material_spacelike_rejected','full_zero_correction_failure_rejected')),
                'physical bounds/finite zero gradients')
            c=checks['math_oracle']
            require(c['precision']=='fp64' and all(c[k] is True for k in
                ('slot_gru','attached_locality_gradients','combination_gradients','conservation','null_pooling'))
                and c['counts']==[21,105,105] and c['chunks']==[1,21,32,105],'independent FP64 slot/combination physics')

        for label,amp in (('fp32',False),('amp',True)):
            active=raw['active_local_'+label]
            require(active['amp']==amp and active['gradients']==len(spec['model_inventories'][arm])
                and all(active[k] is True for k in ('checkpoint_backward','dense_active_reference','source_gradients')),'local active gradients')
        learned=raw['local_learning']
        skipped=attempts(learned['history'],learned['attempts'],initial_lookahead=learned['initial_lookahead'],initial_scale=learned['initial_scale'])
        require(16<=learned['attempts']<=32 and learned['attempts']-skipped==learned['successful_updates']==16
            and learned['skips']==skipped and learned['changes'] and all(positive(v) for v in learned['changes'].values()),'original per-component learning')
        rejected=raw['local_rejection']
        require(rejected['empty_input'] is True and rejected['nonfinite'] is True
            and all(rejected['overflow'][k] is True for k in ('tested','passed','successful_after')),'local overflow/failure proofs')


    def correctness(record,spec,arm):
        checks=record['checks'];names={'initial_identity','initial_amp_identity','active_fp32','active_amp','distributed','learning','rejection'}
        if arm=='candidate':names.add('components')
        require(set(checks)==names and all(v['passed'] is True for v in checks.values()),'correctness rank coverage')
        expected={'trimmer','embedding','pairs','classifier','class_0','class_1'}
        expected|={f'particle_{i}' for i in range(7 if ctx.config.method=='hypothesis' else 8)}
        if ctx.config.method=='hypothesis':expected|={f'mha_{i}' for i in range(8)}
        for name,amp in (('initial_identity',False),('initial_amp_identity',True)):
            proof=checks[name]
            require(proof['amp']==amp and proof['policy']==ctx.config.PROBE_POLICY
                and all(proof[k] is True for k in ('initial_exact','full_restores_exact','gradients_cleared'))
                and proof['optimizer_steps']==proof['retries']==0 and proof['warmups_per_model']==1
                and proof['measured_trials']==ctx.config.PROBE_POLICY['measured_trials']
                and proof['native_pipeline']=={n:1 for n in expected},'fixed restored native identity')
            require(set(proof['comparisons'])=={'native_repeat','candidate_repeat','native_vs_candidate','native_vs_candidate_repeat'},'repeat comparisons')
            for label,comparison in proof['comparisons'].items():
                require(comparison['passed'] is True and comparison['rng_exact'] is True
                    and comparison['original_gradients']==len(spec['model_inventories']['control']),'original gradients / RNG')
                validate_post_forward_state(comparison['post_forward_state'],spec['identity_inventory'],ctx.config.IDENTITY_POLICY)
                if ctx.config.method in ('hypothesis','decay'):
                    from .logit_identity import validate as validate_logits
                    pair={'native_repeat':(False,False),'candidate_repeat':(True,True),
                        'native_vs_candidate':(True,False),'native_vs_candidate_repeat':(True,False)}[label]
                    validate_logits(comparison.get('logit_identity'),amp=amp,pair=pair,method=ctx.config.method)
        for name,amp in (('active_fp32',False),('active_amp',True)):
            r=checks[name]
            require(r['amp']==amp and r['gradients']==len(spec['model_inventories'][arm])
                and r['syncbn_world']==2 and all(r[k] is True for k in ('dense_active_reference','checkpoint_backward','source_gradients')),'actual SyncBN active reference')
        d=checks['distributed']
        require(d['world_size']==2 and d['global_events']==8 and d['fp32'] is True
            and d['dropout'] is False and d['find_unused_parameters'] is False
            and d['one_particle'] is True and d['unequal_lengths'] is True,'global-batch DDP equivalence and graph')
        if arm=='candidate':components(checks['components'],spec)
        r=checks['learning'];skipped=attempts(r['history'],r['attempts'],initial_lookahead=r['initial_lookahead'],initial_scale=r['initial_scale'])
        require(16<=r['attempts']<=32 and r['attempts']-skipped==r['successful_updates']==16
            and r['skips']==skipped and r['lookahead_crossed'] is True,'16 successful DDP Ranger updates')
        if arm=='candidate':require(r['changes'] and all(positive(v) for v in r['changes'].values()),'new DDP component activity')
        r=checks['rejection']
        require(all(r[k] is True for k in ('empty_input','nonfinite','rank_local_io','stop'))
            and all(r['overflow'][k] is True for k in ('tested','passed','successful_after','rank_local')),'coordinated failure / overflow')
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
        require(runtime['platform']==launch['platform']=='sporc' and runtime['resources']==PLATFORMS['sporc']
            and runtime['resources']==launch['resources'] and runtime['global_batch']==512
            and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False
            and runtime['nccl_environment']=={'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1'},'SPORC DDP/SyncBN runtime')
        require('A100' in gpu['name'] and positive(gpu['total_memory']) and gpu['capability']==[8,0]
            and isinstance(gpu['driver'],str) and gpu['driver'] and type(gpu.get('cuda_rng_state_bytes')) is int
            and gpu['cuda_rng_state_bytes']>0,'A100 / memory / driver / RNG identity')
        require(len(row['stream_replay'])==2 and {r['rank'] for r in row['stream_replay']}=={0,1},'ROOT replay ranks')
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
            require(len(m['first_batch_sha256'])==2 and all(len(h)==64 for h in m['first_batch_sha256']),'rank fingerprints')
            for part,count,windows in (('stream',4200,POLICY['windows']),('fixed',40,[40])):
                data=m[part]
                require(data['measured_steps']==count and data['global_batch']==512 and len(data['ranks'])==2
                    and {r['rank'] for r in data['ranks']}=={0,1},'timing / stress / rank coverage')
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
                require(len(identities)==1 and timelines[0]==timelines[1],'replica parameters / skip / scaler / Lookahead agree')
            require(len(m['correctness'])==2 and {r['rank'] for r in m['correctness']}=={0,1},'correctness ranks')
            for r in m['correctness']:correctness(r,spec,arm)
            require(len(m['gpus'])==2 and {r['rank'] for r in m['gpus']}=={0,1},'peak memory ranks')
            for r in m['gpus']:
                require(0<r['peak_allocated']<.9*gpu['total_memory'] and r['peak_reserved']>=r['peak_allocated']
                    and r['host'],'10% per-device headroom / host high-water memory')
            val=m['validation']
            require(val['events']==128000 and positive(val['seconds']) and 0<=val['metric_seconds']<=val['seconds'],'128k validation')
            precision(val['precision'],'torch.float32',arm)
            for name,batch,count in (('throughput',256,20),('latency',1,100),('full_validation',512,3)):
                inf=m['inference'][name]
                require(inf['batch']==batch and inf['particles']==128 and inf['steps']==count and positive(inf['seconds']),'inference coverage')
                precision(inf['precision'],'torch.float32',arm)
            require(len(m['profiles'])==2 and {r['rank'] for r in m['profiles']}=={0,1},'profile ranks')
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
        require(all(m['train_hours']<=launch.get('max_train_hours',480)
            and m['evaluate_hours']<=launch.get('max_evaluate_hours',24) for m in recommendations if m['arm']=='candidate'),
            'measured recommendation exceeds reviewed walltime ceiling; never clamp or shorten the schedule')
        return dict(passed=True,complete=True,authorizes_training=False,models=recommendations,runtime=runtime,
            note='Two-A100 raw-evidence admission only; 30% margin excludes queue/replay. Never clamp measured ceilings.')

    return SimpleNamespace(validate=validate,correctness=correctness,components=components,attempts=attempts)

