"""Independent admission arithmetic and coverage checks over hashed raw records."""
import math
from .config import SCHEMA,COUNTS,POLICY,PARITY,CLASSES,IDENTITY_POLICY
from .precision import precision_ok
from .diagnostics import expected_scopes
from part_ev_state_compare.identity import validate_post_forward_state

def positive(x):return type(x) in (int,float) and math.isfinite(x) and x>0
def require(ok,message):
    if not ok:raise ValueError('Transport admission: '+message)

def precision(row,dtype,arm):
    require(precision_ok(row,dtype,candidate=arm=='transport'),'observed native precision / four FP32 budget-output exceptions')

def attempts(rows,count,*,initial_lookahead,initial_scale):
    require(len(rows)==count and [r['attempt'] for r in rows]==list(range(1,count+1)),'attempt coverage')
    require(type(initial_lookahead) is int and 0<=initial_lookahead<6 and positive(initial_scale),'initial optimizer/scaler state')
    counter,scale=initial_lookahead,initial_scale
    for r in rows:
        require(math.isfinite(r['loss']) and r['skipped'] in (0,1) and positive(r['scale'])
            and type(r['lookahead']) is int and 0<=r['lookahead']<6
            and r['learning_rate']==.001,'attempt scalar/scaler/LR/Lookahead identity')
        require((r['gradient_norm'] is None and r['skipped']==1)
            or positive(r['gradient_norm']),'finite gradient norm / accounted overflow')
        counter=(counter+1-r['skipped'])%6
        require(r['lookahead']==counter,'successful-step Lookahead schedule')
        require(r['scale']==scale/2 if r['skipped'] else r['scale'] in (scale,2*scale),'GradScaler update schedule')
        scale=r['scale']
    return sum(r['skipped'] for r in rows)

def validate(spec,row,launch):
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'incomplete benchmark')
    require(row.get('campaign_sha256')==spec['content_hash'] and row['policy']==POLICY
        and row['parity']==PARITY,'wrong source/campaign/science/policy')
    runtime=row['runtime'];gpu=runtime['gpu']
    require(runtime['platform']=='tigris' and runtime['resources']==launch['resources']
        and runtime['global_batch']==512 and runtime['tf32'] is False
        and runtime['cudnn_benchmark'] is False and runtime['nccl_environment']=={},'runtime/normalization')
    require('GH200' in gpu['name'] and gpu['total_memory']>=80*2**30 and gpu['capability']==[9,0]
        and isinstance(gpu['driver'],str) and gpu['driver']
        and type(gpu.get('cuda_rng_state_bytes')) is int and gpu['cuda_rng_state_bytes']>0,'one GH200 / RNG identity')
    require(len(row['stream_replay'])==1,'real replay rank coverage')
    replay=row['stream_replay'][0]
    require(replay['rank']==0 and replay['passed'] is True and replay['real_stream'] is True
        and replay['rng_restored'] is True and replay['model_updates']==0,'real ROOT continuation')
    require(set(replay['streams'])=={'train','val'},'train and validation replay required')
    for stream in replay['streams'].values():
        require(stream['passed'] is True and stream['consumed_batches']==2 and len(stream['next_sha256'])==64,'raw cursor identity')
    require([m['arm'] for m in row['models']]==list(COUNTS),'two disposable timed architectures')
    require(row['models'][0]['first_batch_sha256']==row['models'][1]['first_batch_sha256'],'paired input ordering')
    recommendations=[]
    for m in row['models']:
        arm=m['arm']
        require(m['parameters']==COUNTS[arm] and m['finite_state'] is True,'capacity/finite complete state')
        require(len(m['first_batch_sha256'])==1 and len(m['first_batch_sha256'][0])==64,'input fingerprints')
        for part,count,windows in [('stream',4200,POLICY['windows']),('fixed',40,[40])]:
            data=m[part]
            require(data['measured_steps']==count and data['global_batch']==512 and len(data['ranks'])==1,'timing/stress coverage')
            rank=data['ranks'][0]
            samples=rank['multiplicity']
            warm=POLICY['warmup'] if part=='stream' else POLICY['fixed_warmup']
            expected_samples=[i+1 for i in range(warm+count) if i in (0,warm) or (i>=warm and (i-warm)%1000==0)]
            require([s['attempt'] for s in samples]==expected_samples,'actual multiplicity sample coverage')
            for sample in samples:
                require(sample['events']==512 and 1<=sample['minimum']<=sample['mean']<=sample['maximum']<=sample['input_particles']<=128,
                    'actual timed input dimensions/multiplicity')
                if part=='fixed':require(sample['minimum']==sample['maximum']==sample['input_particles']==128,'full length stress coverage')
            previous=m['stream']['ranks'][0]
            require(rank['warmup_initial_lookahead']==(0 if part=='stream' else previous['lookahead'])
                and rank['warmup_initial_parameters_sha256']==(spec['initial_parameter_sha256'][arm]
                    if part=='stream' else previous['parameters_sha256']), 'fresh initialization / stress handoff')
            if part=='fixed':require(rank['warmup_initial_scale']==previous['scale'],'stress scaler handoff')
            require(rank['rank']==0 and positive(rank['seconds']) and rank['seconds']==data['seconds'],'timed rank')
            require([w['steps'] for w in rank['windows']]==windows
                and all(positive(w['seconds']) for w in rank['windows'])
                and sum(w['seconds'] for w in rank['windows'])<=rank['seconds']*1.001,'window coverage/arithmetic')
            require(math.isclose(data['jets_per_second'],512*count/data['seconds'],rel_tol=1e-10),'throughput arithmetic')
            precision(rank['precision'],'torch.float16',arm)
            warmup=POLICY['warmup'] if part=='stream' else POLICY['fixed_warmup']
            attempts(rank['warmup_history'],warmup,initial_lookahead=rank['warmup_initial_lookahead'],
                initial_scale=rank['warmup_initial_scale'])
            require(rank['warmup_history'][-1]['lookahead']==rank['initial_lookahead']
                and rank['warmup_history'][-1]['scale']==rank['initial_scale'],'warmup/calibration handoff')
            skips=attempts(rank['attempts'],count,initial_lookahead=rank['initial_lookahead'],initial_scale=rank['initial_scale'])
            require(skips==rank['skips']==data['skips'] and skips<.05*count,'measured AMP skip rate')
            require(len(rank['parameters_sha256'])==64 and positive(rank['scale']),'settled model/scaler')
            require(rank['parameters_sha256']!=rank['initial_parameters_sha256']
                and rank['attempts'][-1]['lookahead']==rank['lookahead']
                and rank['attempts'][-1]['scale']==rank['scale'],'actual parameter updates / final counters')
        require(len(m['correctness'])==1 and m['correctness'][0]['rank']==0,'correctness rank')
        checks=m['correctness'][0]['checks']
        names={'initial_identity','initial_amp_identity','active_fp32','active_amp','learning','rejection'}
        if arm=='transport':names|={'math_oracle','boundaries','primitive'}
        require(set(checks)==names and all(c['passed'] is True for c in checks.values()),'correctness gates')
        expected={'trimmer','embedding','pairs','classifier',*{f'particle_{i}' for i in range(8)},
            'class_0','class_1'}
        for name,amp in [('initial_identity',False),('initial_amp_identity',True)]:
            native=checks[name]
            require(native['native_pipeline']=={n:1 for n in expected}
                and native['rng_exact'] is True and native['base_state_initial_exact'] is True
                and native['nonzero_state'] is True and native['amp']==amp
                and native['block_outputs']==list(range(8)),'native call/source/RNG identity')
            require(native.get('forced_native_only') is True,'identity is only a forced-native proof')
            from .identity_probe import validate as validate_native_repeat
            validate_native_repeat(spec,native['native_repeat'],amp=amp)
        for name,amp in [('active_fp32',False),('active_amp',True)]:
            c=checks[name]
            require(c['amp']==amp and c['gradients']==len(spec['model_inventories'][arm])
                and c['checkpoint_backward'] is True and c['source_gradients'] is True,'active gradient coverage')
            if arm=='transport':require(c['dense_active_reference'] is True,'independent active transport')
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
        learned=checks['learning'];history=learned['history']
        skipped=attempts(history,learned['attempts'],initial_lookahead=learned['initial_lookahead'],initial_scale=learned['initial_scale'])
        require(16<=len(history)<=32 and learned['successful_updates']==len(history)-skipped==16
            and learned['skips']==skipped and learned['lookahead_crossed'] is True,'16-update actual Ranger learning')
        if arm=='transport':require(learned['changes'] and all(positive(v) for v in learned['changes'].values()),'new component changes')
        failed=checks['rejection']
        require(failed['empty_input'] is True and failed['nonfinite'] is True
            and failed['overflow']['tested'] is True and failed['overflow']['passed'] is True
            and failed['overflow']['successful_after'] is True,'controlled GradScaler overflow / failure gates')
        restart=m['correctness'][0]['restart']
        require(restart['passed'] is True and restart['updates']==7 and restart['full_state'] is True
            and restart['validation_boundaries']==1 and restart['policy']==PARITY,'complete-state restart policy')
        require([t['trial'] for t in restart['trials']]==['reference','repeat','disk','resumed'],'restart trials')
        reference=restart['trials'][0]['updates']
        for t in restart['trials']:
            require(t['exact_initial_restore'] is True and 0<=t['max_state_error']<=PARITY['restart_absolute']
                and len(t['updates'])==7,'restart exact restore/state bounds')
            for i,(a,b) in enumerate(zip(t['updates'],reference)):
                require(a['update']==i+1 and a['skipped']==0 and positive(a['scale'])
                    and a['scale']==b['scale'] and a['lookahead']==b['lookahead']
                    and len(a['input_sha256'])==64 and a['input_sha256']==b['input_sha256']
                    and a['learning_rate']==b['learning_rate'],'restart exact inputs/LR/schedule')
                require(math.isfinite(a['loss']) and abs(a['loss']-b['loss'])<=min(PARITY['loss_absolute'],
                    PARITY['loss_atol']+PARITY['loss_rtol']*abs(b['loss'])),'restart rolling loss bounds')
        require(len(m['gpus'])==1,'memory rank coverage')
        peak=m['gpus'][0]
        require(peak['rank']==0 and 0<peak['peak_allocated']<.9*gpu['total_memory']
            and peak['peak_reserved']>=peak['peak_allocated'] and peak['host'],'memory headroom/host RSS')
        val=m['validation'];require(val['events']==128000 and positive(val['seconds']),'128k validation coverage')
        precision(val['precision'],'torch.float32',arm)
        for name,batch,count in [('throughput',256,20),('latency',1,100),('full_validation',512,3)]:
            inf=m['inference'][name]
            require(inf['batch']==batch and inf['particles']==128 and inf['steps']==count and positive(inf['seconds']),'inference coverage')
            precision(inf['precision'],'torch.float32',arm)
        require(len(m['profiles'])==1 and m['profiles'][0]['rank']==0,'profile rank')
        profiles=m['profiles'][0]['profiles']
        require(len(profiles)==2 and {p['training'] for p in profiles}=={True,False},'profile train/eval coverage')
        for p in profiles:
            require(p['events']==2 and p['particles']==17 and expected_scopes(arm,p['training'])<=p['stages'].keys(),'profile stage coverage')
            for v in p['stages'].values():
                require(v['calls']>0 and v['cpu_us']>=0 and v['device_us']>=0
                    and positive(v['cpu_us']+v['device_us']),'CPU and/or device attribution')
        d=m['diagnostics'];require(d['events']==8 and d['particles']==17 and d['finite'] is True,'bounded diagnostics')
        io=m['checkpoint'];require(all(positive(io[k]) for k in ('restart_seconds','load_seconds','weights_seconds'))
            and io['exact_complete_roundtrip'] is True and io['strict_whole_candidate_reload'] is True,'complete checkpoint/reload')
        pred=m['prediction_io'];require(pred['events']==100000 and pred['verified'] is True
            and positive(pred['write_seconds']) and positive(pred['read_seconds'])
            and pred['reader']==POLICY['full_validation_reader'] and positive(pred['first_fetch_seconds'])
            and positive(pred['processing_seconds']) and pred['first_fetch_seconds']<=pred['processing_seconds']
            and pred['model_precision']=='torch.float32','exact finite-reader prediction cost')
        require(pred['file']==sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])[0],
            'finite-reader timing must use the declared validation file')
        metric=m['metric_5m'];require(metric['events']==5000000 and metric['class_counts']==[500000]*10
            and metric['rejection_signals']==sorted(CLASSES[1:])
            and positive(metric['merge_seconds']) and positive(metric['metric_seconds']),'5M merge/metric/rejection cost')
        require(positive(m['cold_fetch_seconds']),'startup/fetch overhead')
        compute=1e6*max(w['seconds']/w['steps'] for w in m['stream']['ranks'][0]['windows'])
        validation=500*val['seconds'];writes=1102*io['restart_seconds']+51*io['weights_seconds']
        train_seconds=compute+validation+writes+m['cold_fetch_seconds']
        # The 128k validation timing includes its metric pass; remove that work
        # before adding measured whole-population CPU metrics exactly once.
        forward_seconds=max(0,val['seconds']-val['metric_seconds'])
        evaluation=max(5e6/128000*forward_seconds,50*pred['processing_seconds'])
        evaluation+=50*(pred['write_seconds']+pred['read_seconds'])
        evaluation+=metric['merge_seconds']+metric['metric_seconds']+io['load_seconds']
        recommendations.append(dict(arm=arm,parameters=COUNTS[arm],train_hours=max(1,math.ceil(1.3*train_seconds/3600)),
            evaluate_hours=max(1,math.ceil(1.3*evaluation/3600)),compute_hours=compute/3600,
            validation_hours=validation/3600,write_hours=writes/3600,evaluation_seconds=evaluation,
            train_jets_per_second=m['stream']['jets_per_second'],peak_gib=peak['peak_allocated']/2**30))
    for recommendation in recommendations:
        require(recommendation['train_hours']<=launch['max_train_hours']
            and recommendation['evaluate_hours']<=launch['max_evaluate_hours'],'measured recommendation exceeds reviewed ceiling; never clamp')
    return dict(passed=True,complete=True,authorizes_training=False,models=recommendations,runtime=runtime,
        note='Raw-evidence admission only. 30% margin excludes queue/replay. Measured ceilings are never clamped.')

