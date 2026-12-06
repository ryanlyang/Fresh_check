"""Independent two-rank admission from raw coverage, trajectories and arithmetic."""
import math
from .config import SCHEMA,COUNTS,POLICY,PARITY,IDENTITY_POLICY,CLASSES,PLATFORMS
from part_ev_state_compare.identity import validate_post_forward_state
from .precision import precision_ok
from .diagnostics import expected_scopes
from .identity_probe import validate_probe
from .active_probe import validate as validate_active

def positive(x):return type(x) in (int,float) and math.isfinite(x) and x>0
def require(value,message):
    if not value:raise ValueError('Multiple modes admission: '+message)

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
    require(precision_ok(row,dtype,candidate=arm=='modes'),'observed native precision / complete FP32 replacement head')

def correctness(record,spec,arm):
    checks=record['checks']
    required={'initial_identity','initial_amp_identity','active_fp32','active_amp','distributed','learning','rejection'}
    if arm=='modes':required|={'math_oracle','boundaries'}
    require(set(checks)==required and all(r['passed'] is True for r in checks.values()),'correctness coverage')
    native={'trimmer','embedding','pairs','classifier',*{f'particle_{i}' for i in range(8)},'class_0','class_1'}
    for name,amp in (('initial_identity',False),('initial_amp_identity',True)):
        r=checks[name]
        require(r['amp']==amp and r['native_pipeline']=={n:1 for n in native}
            and all(r[k] is True for k in ('initial_state_exact','copied_state_exact','rng_exact','nonzero_state','native_gradients','common_z_probe'))
            and r['feature_points']==['H8','class_0','class_1','z'] and r['compares_logits'] is False,
            'unchanged feature path / common probe gradients / RNG / BN; not different-head logit parity')
        require(spec['identity_policy']==IDENTITY_POLICY,'identity numerical contract')
        validate_post_forward_state(r['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
        validate_probe(r['identity_probe'],spec,amp=amp)
        require(r['post_forward_state']==r['identity_probe']['comparisons']['native_vs_modes']['post_forward_state']
            and r['native_pipeline']==r['identity_probe']['trials'][1]['native_pipeline'],
            'primary identity evidence must match measured native/modes comparison')
    for name,amp in (('active_fp32',False),('active_amp',True)):
        r=checks[name]
        require(r['amp']==amp and r['gradients']==len(spec['model_inventories'][arm])
            and r['checkpoint_backward'] is True and r['source_gradients'] is True
            and r['dense_active_reference'] is True,'active independent integration and all gradients')
        if arm=='modes' and amp:
            from .component_probe import KIND
            require(r.get('verification_kind')==KIND and r.get('full_amp_oracle_gradient_admission') is False,
                'explicit orthogonal AMP policy; legacy cross-head gradients are diagnostic, not a passed gate')
        validate_active(r['active_repeat'],spec,arm,amp=amp,rank=record['rank'],world=2)
    ddp=checks['distributed']
    require(ddp['world_size']==2 and ddp['global_events']==8 and ddp['fp32'] is True
        and ddp['dropout'] is False and ddp['one_particle'] is True and ddp['unequal_lengths'] is True
        and ddp['find_unused_parameters'] is False,'actual two-rank graph / global-batch CE')
    if arm=='modes':
        oracle=checks['math_oracle']
        require(oracle['precision']=='fp64' and all(oracle[k] is True for k in
            ('independent_loops','gradients','single_mode','duplicates','responsibility_gradients','finite_zero_backward')),
            'independent FP64 head oracle and limits')
        for label,amp in (('fp32',False),('amp',True)):
            b=checks['boundaries'][label]
            require(b['passed'] is True and b['amp']==amp and b['shapes']==[1,2,3,17,65,97,128]
                and b['checkpoint_particles']==65 and b['gradients']==len(spec['model_inventories'][arm])
                and b['particle_permutation'] is True and b['event_isolation'] is True,'boundaries and checkpoint backward')
    r=checks['learning']
    skipped=attempts(r['history'],r['attempts'],initial_lookahead=r['initial_lookahead'],initial_scale=r['initial_scale'])
    require(16<=r['attempts']<=32 and r['attempts']-skipped==r['successful_updates']==16
        and skipped==r['skips'] and r['lookahead_crossed'] is True,'16 successful Ranger updates')
    if arm=='modes':
        expected={n for n in spec['model_inventories'][arm] if n.startswith('mod.fc.')}
        require(set(r['changes'])==expected and all(positive(v) for v in r['changes'].values()),'all new parameters learn')
        directions=r['direction_changes']
        require(len(directions)==10 and all(len(v)==4 and all(positive(x) for x in v) for v in directions),
            'all forty raw prototype directions learn')
    r=checks['rejection']
    if arm=='modes':require(r['degenerate_head'] is True,'rank-local degenerate prototype rejected')
    require(all(r[k] is True for k in ('empty_input','nonfinite','rank_local_io','stop'))
        and all(r['overflow'][k] is True for k in ('tested','passed','successful_after','rank_local')),
        'coordinated failures / one-rank overflow / next successful update')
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
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'incomplete benchmark')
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
                if arm=='modes':
                    direction=rank['head_direction_changes']
                    require(rank['prototype_health'] is True and len(direction)==10
                        and all(len(v)==4 and all(positive(x) for x in v) for v in direction),
                        'timed all-forty direction learning and prototype health')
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
                require(all(a['local_batch']==256 and type(a['actual_particles']) is int
                    and 1<=a['actual_particles']<=128 for a in rank['warmup_history']+rank['attempts']),
                    'actual local-batch / trimmed-length coverage')
                if part=='fixed':require(all(a['actual_particles']==128 for a in rank['warmup_history']+rank['attempts']),
                    'fixed full-length stress was actually untrimmed')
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
                expected=expected_scopes(arm)-({'modes.backward','modes.optimizer'} if not p['training'] else set())
                require(p['events']==2 and p['particles']==17 and set(p['stages'])==expected,'bounded profile stages')
                for v in p['stages'].values():
                    require(v['calls']>0 and v['cpu_us']>=0 and v['device_us']>=0 and positive(v['cpu_us']+v['device_us']),
                        'CPU and/or device profile attribution')
        d=m['diagnostics'];require(d['events']==8 and d['particles']==17,'bounded diagnostics')
        if arm=='modes':
            require(set(d['interventions'])=={'collapse_first','mean_direction','half_scale'}
                and d['summary']['label_conditioning'] is False and d['summary']['events']==8
                and len(d['summary']['mean_responsibility'])==10
                and 1<=d['summary']['scale']<=64,'bounded multi-mode diagnostics')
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
        if arm=='modes':
            # Disclose the deliberately revised admission roles, even when the
            # orthogonal gates and causal bridge pass. Never relabel v1 failure.
            probes=[r['checks']['active_amp']['active_repeat'] for r in m['correctness']]
            recommendations[-1]['amp_verification']=dict(policy_version=spec['active_probe_policy']['version'],
                causal_backward_bridge_verified=True,full_amp_oracle_gradient_admission=False,
                legacy_gradients_within_old_bounds=all(p['legacy_gradients_within_old_bounds'] for p in probes),
                legacy_gradient_max_tolerance_ratio=max(p['legacy_gradient_max_tolerance_ratio'] for p in probes))
    require(all(m['train_hours']<=launch.get('max_train_hours',480)
        and m['evaluate_hours']<=launch.get('max_evaluate_hours',24) for m in recommendations),
        'measured recommendation exceeds reviewed walltime ceiling; never clamp or shorten the schedule')
    legacy=next(m['amp_verification'] for m in recommendations if m['arm']=='modes')
    warnings=[] if legacy['legacy_gradients_within_old_bounds'] else [
        'Legacy full-model cross-head AMP gradients exceed their old bounds. They remain diagnostic, not passed. '
        'Admission uses the explicit v2 orthogonal checks and verified dual-signal backward/residual bridge; numerical tolerances are unchanged.']
    return dict(passed=True,complete=True,authorizes_training=False,models=recommendations,runtime=runtime,warnings=warnings,
        note='Two-A100 raw-evidence admission only; explicit v2 AMP verification policy, unchanged model/tolerances. '
            '30% margin excludes queue/replay. Never clamp measured ceilings.')
