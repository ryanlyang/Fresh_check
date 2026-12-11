"""CPU-only reconstruction of native and actual-DDP admission evidence."""
import math
from types import SimpleNamespace
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import validate_post_forward_state
from .population import empty_counts,add_counts,supported
from .config import SCHEMA,head_key
from part_ev_frontier_sporc.memory_policy import POLICY as MEMORY_POLICY
from part_ev_frontier_sporc.memory_evidence import validate as validate_memory


def require(value,message):
    if not value:raise ValueError(message)
def finite(value):return type(value) in (int,float) and math.isfinite(value)
def positive(value):return finite(value) and value>0
def hash_string(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def create(ctx):
    ALLOCATION=ctx.config.ALLOCATION
    cfg=ctx.config;native=ctx.native_evidence
    def population(row,events):
        value=add_counts(empty_counts(),row)
        require(value['jets']==events,'Complete global physical population/cursor accounting')
        return value
    def ranks(rows):require(isinstance(rows,list) and len(rows)==2 and [r['rank'] for r in rows]==[0,1],'Both actual rank records required')

    def host(records):
        # Per-rank process trees are disjoint; cgroup peak may cover the whole
        # allocation and must not be added twice. Reject OOM events regardless.
        total=0;group=0
        for row in records:
            require(type(row.get('process_tree_hwm_sum')) is int and row['process_tree_hwm_sum']>0
                and type(row.get('process_tree_rss')) is int and row['process_tree_rss']>0,'Observed rank process memory')
            total+=max(row['process_tree_hwm_sum'],row['process_tree_rss'])
            require(row.get('memory.events',{}).get('oom',0)==0 and row.get('memory.events',{}).get('oom_kill',0)==0,'Host allocation OOM')
            if type(row.get('memory.max')) is int and type(row.get('memory.peak')) is int:group=max(group,row['memory.peak'])
        require(max(total,group)<=.8*128*2**30,'Two-rank host memory ceiling')

    def checks(row,spec):
        expected={'native','stream_replay','actual_model_continuation','identity_fp32','identity_amp','distributed','failures','learning','restart','profile'}
        if cfg.method=='radiation':expected.add('proxy_preflight')
        require(set(row)==expected,'Complete native plus distributed gate inventory')
        names={p['name'] for p in spec['model_inventories']['candidate']}
        heads={n for n in names if head_key(cfg.method,n)}
        ranks(row['native'])
        for proof in row['native']:
            require('A100' in proof['device'] and proof['normalization']=='local_native_BatchNorm' and positive(proof['seconds']),
                'Native proofs are local A100/BN checks, not substitute distributed evidence')
            native.validate_checks(proof['checks'],spec['native_proof_spec'])
        for suffix,amp in (('fp32',False),('amp',True)):
            ranks(row['identity_'+suffix])
            for proof in row['identity_'+suffix]:
                require(proof['passed'] is True and proof['amp']==amp and proof['world_size']==2
                    and proof['normalization']=='SyncBatchNorm' and proof['fixed_restored_trials'] is True
                    and proof['optimizer_steps']==0 and proof['retries']==0 and proof['native_rng_exact'] is True
                    and finite(proof['maximum_ratio']) and 0<=proof['maximum_ratio']<=1
                    and proof['shared_gradients']==len(spec['model_inventories']['control']),'Fixed exact-restored SyncBN identity and native gradients')
                native_dtype='torch.float16' if amp else 'torch.float32'
                require(proof['control_dtype']==native_dtype and proof['candidate_dtype']==(
                    'torch.float32' if cfg.method in ('origin','radiation','covariance') else native_dtype),'Explicit AMP logit producer types')
                require(len(proof['post_forward_states'])==4,'All repeat/cross-model post-forward states required')
                for state in proof['post_forward_states']:validate_post_forward_state(state,spec['identity_inventory'],cfg.source.IDENTITY_POLICY)
        ranks(row['distributed'])
        for rank,proof in enumerate(row['distributed']):
            require(proof['passed'] is True and proof['world_size']==2 and proof['normalization']=='SyncBatchNorm'
                and proof['manual_gradient_average'] is True and proof['find_unused_parameters'] is False
                and finite(proof['maximum_ratio']) and 0<=proof['maximum_ratio']<=1 and set(proof['active_parameters'])==heads
                and proof['rank_multiplicities']==([1,1,17] if rank==0 else [1,9,17]),'Active DDP/manual gradient parity and unequal/singleton graphs')
        ranks(row['failures'])
        for proof in row['failures']:
            require(proof['world_size']==2 and all(proof[k] is True for k in ('passed','invalid_inputs','rank_local_io',
                'coordinated_overflow','parameters_and_optimizer_unchanged_on_skip','success_after','coordinated_stop','rank_local_head')),'Rank-local failure/overflow/stop coordination')
        ranks(row['learning'])
        for proof in row['learning']:
            require(proof['passed'] is True and proof['world_size']==2 and proof['successful_updates']==16
                and 16<=proof['attempts']<=64 and len(proof['history'])==proof['attempts']
                and sum(1-r['skipped'] for r in proof['history'])==16,'Actual-DDP populated learning/update schedule')
            params=proof['parameters'];require({p['name'] for p in params}==heads and len(params)==len(heads),'All new learning tensors')
            require(all(finite(p['gradient_max']) and p['gradient_max']>=0 and finite(p['maximum_update']) and p['maximum_update']>=0 for p in params)
                and all(p['gradient_max']>0 for p in params if not p['name'].endswith('.bias')),'Actual-DDP finite learning gradients')
            require(any(p['maximum_update']>0 for p in params),'No learned update in distributed candidate')
        ranks(row['restart'])
        for proof in row['restart']:
            require(proof['passed'] is True and proof['world_size']==2 and proof['updates']==7 and proof['full_state'] is True
                and proof['validation_transaction'] is True and proof['diagnostic_validation_interval']==4
                and proof['production_interval_unchanged']==20000 and proof.get('memory_lifecycle')==MEMORY_POLICY,
                'Complete DDP state and isolated validation commit with production memory lifecycle')
            trials=proof['trials'];require([r['trial'] for r in trials]==['uninterrupted','repeat','disk','resumed'],'All immediate/disk/rolling trials')
            reference=trials[0]['updates']
            for trial in trials:
                require(trial['exact_restore'] is True and trial['validation_transaction'] is True and len(trial['updates'])==7
                    and finite(trial.get('max_error',0)) and 0<=trial.get('max_error',0)<=cfg.PARITY['restart_absolute']
                    and finite(trial.get('max_tolerance_ratio',0)) and 0<=trial.get('max_tolerance_ratio',0)<=1,'Exact immediate restore and bounded floating continuation')
                for a,b in zip(trial['updates'],reference):
                    require(all(a[k]==b[k] for k in ('attempt','skipped','lookahead','scale','input_sha256','validated_checks'))
                        and a['skipped']==0 and hash_string(a['input_sha256']),'Exact rank input/update/skip/validation sequence')
                    require(finite(a['loss']) and abs(a['loss']-b['loss'])<=min(cfg.PARITY['loss_absolute'],
                        cfg.PARITY['loss_atol']+cfg.PARITY['loss_rtol']*abs(b['loss'])),'DDP continuation loss bound')
                require([r['validated_checks'] for r in trial['updates']]==[0,0,0,1,1,1,1],'Mid-probe validation commit placement')
        ranks(row['stream_replay'])
        for proof in row['stream_replay']:
            require(proof['passed'] is True and proof['world_size']==2 and proof['real_root_stream'] is True
                and set(proof['splits'])=={'train','val'},'Both actual distributed streams')
            for split,p in proof['splits'].items():
                require(p['passed'] is True and p['replayed']==2 and p['private_generator_exact'] is True
                    and hash_string(p['next_input_sha256']) and p['next_input_sha256']==p['reference_input_sha256']
                    and p['batch']==(256 if split=='train' else 512) and p['workers']==(1 if split=='train' else 2),
                    'Rank-sharded ROOT replay/private generator/next-input identity')
        ranks(row['actual_model_continuation'])
        for proof in row['actual_model_continuation']:
            require(proof['passed'] is True and proof['world_size']==2 and proof['updates']==3 and proof['replayed']==3
                and proof['full_state'] is True and proof['exact_restore'] is True and proof['private_generator_exact'] is True
                and hash_string(proof['first_input_sha256']) and proof['first_input_sha256']==proof['reference_input_sha256']
                and finite(proof.get('max_error',0)) and 0<=proof.get('max_error',0)<=cfg.PARITY['restart_absolute']
                and finite(proof.get('max_tolerance_ratio',0)) and 0<=proof.get('max_tolerance_ratio',0)<=1,'Actual ROOT model/Ranger continuation')
            if cfg.method=='covariance':
                from .covariance_continuation import validate_proof
                validate_proof(proof.get('trajectory_health'))
                nested=row['native'][proof['rank']]['checks']['stream_replay']['model_continuation']
                require(nested==proof,'Native/distributed actual continuation evidence binding')
        ranks(row['profile'])
        for proof in row['profile']:
            require(proof['passed'] is True and proof['world_size']==2 and proof['backward'] is True
                and set(proof['stages'])=={'sporc.forward','sporc.backward','sporc.optimizer'}
                and type(proof['visible_forward_backward_flops']) is int and isinstance(proof['excluded_operations'],list),'Executed actual-DDP/backward profiles')
            require(all(type(p['calls']) is int and p['calls']>0 and finite(p['cpu_us']) and p['cpu_us']>=0
                and finite(p['device_us']) and p['device_us']>=0 for p in proof['stages'].values()),'Observed DDP profile stages')

    def timing(records,arm,spec,*,warmup,steps,windows,real=False):
        ranks(records);mapped='control' if arm=='control' else cfg.source_arm
        for row in records:
            local=dict(row)
            key={'radiation':'physics','covariance':'covariance_health'}.get(cfg.method)
            if arm=='candidate' and key:
                local['warmup_history']=[dict(h,**{key:h['local_health']}) for h in row['warmup_history']]
                local['attempts']=[dict(h,**{key:h['local_health']}) for h in row['attempts']]
            native.timed(local,warmup=warmup,steps=steps,windows=windows,arm=mapped,spec=spec['native_proof_spec'])
            require(row['local_batch']==256,'Exact local training batch')
            for h in row['warmup_history']+row['attempts']:population(h['physical_counts'],512)
            require(all(type(w['allocated_after']) is int and w['allocated_after']>0 and type(w['reserved_after']) is int
                and w['allocated_after']<=w['reserved_after'] for w in row['windows']),'Post-backward allocation observations')
            if real:require(row['windows'][-1]['allocated_after']-row['windows'][0]['allocated_after']<=64*2**20,'Post-backward allocation growth')
        for key in ('warmup_history','attempts'):
            for offset in range(len(records[0][key])):
                a,b=[r[key][offset] for r in records]
                require(all(a[k]==b[k] for k in ('skipped','scale','lookahead','physical_counts')),'Both-rank scaler/Lookahead/population agreement')
        for i in range(len(windows)):host([r['windows'][i]['host'] for r in records])

    def validate(row,spec,launch):
        require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw benchmark checksum')
        require(row.get('schema')==SCHEMA and row.get('method')==cfg.method and row.get('complete') is True,'Incomplete/mismatched SPORC benchmark')
        require(row.get('campaign_sha256')==spec['content_hash'] and row.get('launch_sha256')==launch['content_hash']
            and row.get('science_sha256')==cfg.science_hash() and row.get('source_sha256')==spec['source_sha256']
            and row.get('data_contents_sha256')==spec['data_contents_sha256']
            and row.get('environment_sha256')==digest(spec['environment']) and row.get('parameters')==cfg.COUNTS,'Frozen science/source/data/environment authority')
        require(positive(row['seconds']) and row['seconds']<=cfg.POLICY['max_seconds'],'Complete evidence within benchmark deadline')
        runtime=row['runtime'];gpu=runtime['gpu']
        require(runtime['platform']=='sporc' and runtime['resources']==cfg.RESOURCES and runtime['world_size']==2
            and runtime['global_batch']==512 and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False
            and runtime['nccl_environment']=={'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1'} and runtime.get('memory_lifecycle')==MEMORY_POLICY
            and 'A100' in gpu['name'] and gpu['capability']==[8,0] and positive(gpu['total_memory'])
            and type(gpu['cuda_rng_state_bytes']) is int and gpu['cuda_rng_state_bytes']>0,'Actual same-node two-A100 execution identity')
        require(row.get('prepared_evidence_sha256')==spec['prepared_evidence_sha256'],'Prepared input/audit evidence binding')
        from .preparation import validate as validate_prepared
        validate_prepared(ctx,spec)
        if cfg.method=='radiation':
            from part_ev_radiation.proxy_evidence import validate as validate_proxy
            proofs=row['checks']['proxy_preflight'];ranks(proofs)
            for proof in proofs:
                require(str(proof.get('device','')).startswith('cuda'),'Actual CUDA proxy preflight required')
                validate_proxy(proof)
        checks(row['checks'],spec)
        require(set(row['models'])=={'control','candidate'},'Disposable native plus candidate timing required')
        for arm,m in row['models'].items():
            require(m['arm']==arm and m['parameters']==cfg.COUNTS[arm] and m['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
                and positive(m['cold_start_seconds']),'Fresh seeded architecture and cold start')
            timing(m['training'],arm,spec,warmup=20,steps=4200,windows=cfg.POLICY['windows'],real=True)
            timing(m['stress'],arm,spec,warmup=10,steps=40,windows=[40])
            v=m['validation'];require(v['events']==128000 and positive(v['seconds']) and finite(v['metric_seconds'])
                and 0<=v['metric_seconds']<v['seconds'],'Actual global FP32 validation timing')
            native.precision(v['precision'],'torch.float32','control' if arm=='control' else cfg.source_arm,spec['native_proof_spec'])
            population(v['physical_counts'],128000)
            for name,b,w,n in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
                inf=m['inference'][name]
                require((inf['batch'],inf['particles'],inf['warmup'],inf['steps'])==(b,128,w,n) and positive(inf['seconds']),'Full native-plus-extension inference coverage')
                native.precision(inf['precision'],'torch.float32','control' if arm=='control' else cfg.source_arm,spec['native_proof_spec'])
            ranks(m['memory']);host([r['host'] for r in m['memory']])
            for record in m['memory']:
                require(0<record['allocated']<=record['reserved']<=.9*gpu['total_memory'],'Actual allocated/reserved GPU headroom')
            validate_memory(m,cfg.method,arm,gpu['total_memory'])
            for t in m['training']:
                require(all(w['reserved_after']<=.9*gpu['total_memory'] for w in t['windows']),'Reserved per-window GPU ceiling')
        ranks(row['verification_memory']);host([r['host'] for r in row['verification_memory']])
        require(all(0<r['allocated']<=r['reserved']<=.9*gpu['total_memory'] for r in row['verification_memory']),'Verification/profiling GPU memory')
        require([r['first_batch_sha256'] for r in row['models']['control']['training']]==
                [r['first_batch_sha256'] for r in row['models']['candidate']['training']],'Paired first rank input batches')
        candidate=row['models']['candidate'];total=empty_counts()
        for r in candidate['training'][0]['attempts']:total=add_counts(total,r['physical_counts'])
        require(total['method']==cfg.method and candidate['validation']['physical_counts']['method']==cfg.method and supported(total) and supported(candidate['validation']['physical_counts']),'Separately bounded real training and validation unsupported populations')
        io=candidate['io'];f=candidate['finite_file']
        require(io['passed'] is True and io['exact_complete_roundtrip'] is True and io['strict_whole_model'] is True
            and len(io['restart_write_samples'])==3 and len(io['weight_write_samples'])==3
            and all(positive(v) for v in io['restart_write_samples']+io['weight_write_samples'])
            and io['restart_seconds']==max(io['restart_write_samples']) and io['weights_seconds']==max(io['weight_write_samples'])
            and positive(io['load_seconds']) and positive(io['weights_load_seconds']),'Actual worst-of-three complete-state I/O and reload')
        p=cfg.COUNTS['candidate']
        require(0<io['restart_bytes']<=24*p+16*2**20 and 0<io['weights_bytes']<=8*p+2*2**20,'Measured serialization/storage budget')
        require(f['passed'] is True and f['events']==100000 and f['file']['num_entries']==100000 and f['reader']=='native_finite_file_workers0'
            and f['sidecar_authenticated'] is True and hash_string(f['sidecar_sha256'])
            and all(positive(f[k]) for k in ('processing_seconds','write_seconds','read_seconds','bytes')),'Actual finite-file/evaluator/prediction path')
        population(f['physical_counts'],100000)
        expected={'tie','comb','mixed'} if cfg.method=='grammar' else {'highboost','transition','collinear_low','mixed'} if cfg.method=='frames' else set()
        require(len(candidate['pathological'])==2 and all(set(p)==expected for p in candidate['pathological']),'Both-rank pathological execution coverage')
        for kind in expected:
            rows=[r[kind] for r in candidate['pathological']]
            timing(rows,'candidate',spec,warmup=10,steps=40,windows=[40])
            for r in rows:
                v=r['fp32_validation']
                require((v['batch'],v['particles'],v['warmup'],v['steps'])==(512,128,1,3) and positive(v['seconds']),'Full-batch pathological FP32 validation')
                native.precision(v['precision'],'torch.float32',cfg.source_arm,spec['native_proof_spec'])
        storage=row['storage']
        require(0<storage['probe_bytes']<=cfg.POLICY['benchmark_bytes'] and 0<storage['source_bytes']<=cfg.POLICY['source_bytes']
            and storage['output_bytes']>=storage['probe_bytes']+storage['source_bytes'],'Bounded actual owned evidence/source storage')
        return candidate

    def summarize(row,spec,launch):
        result=dict(schema=SCHEMA,method=cfg.method,passed=False,complete=row.get('complete',False),authorizes_training=False,
            allocation=ALLOCATION,failures=[],recommendation=None)
        try:
            m=validate(row,spec,launch);io=m['io'];v=m['validation'];f=m['finite_file']
            step=max(w['seconds']/w['steps'] for rank in m['training'] for w in rank['windows'])
            compute=1000000*step;validation=500*v['seconds'];writes=1102*io['restart_seconds']+51*io['weights_seconds']
            total=1.30*(compute+validation+writes+m['cold_start_seconds']);hours=math.ceil(total/3600)
            metric=max(r['checks']['metrics']['seconds'] for r in row['checks']['native'])
            evaluation=max(5000000/128000*(v['seconds']-v['metric_seconds']),50*f['processing_seconds'])
            evaluation+=50*(f['write_seconds']+f['read_seconds'])+io['weights_load_seconds']+metric
            file_phase=max(p['seconds'] for r in m['memory_trace'] for p in r['phases'] if p['name']=='finite_file')
            file_overhead=max(0.,file_phase-f['processing_seconds']-f['write_seconds']-f['read_seconds'])
            evaluation+=50*file_overhead
            evaluate_hours=math.ceil(1.30*evaluation/3600)
            require(evaluate_hours<=launch['max_evaluate_hours'],'Measured full evaluation exceeds reviewed ceiling')
            train_hours=ALLOCATION['train_hours'];usable_hours=train_hours-ALLOCATION['shutdown_margin_seconds']/3600
            result.update(passed=True,recommendation=dict(arm='candidate',parameters=cfg.COUNTS['candidate'],train_hours=train_hours,
                estimated_total_train_hours=hours,estimated_allocations_no_replay=max(1,math.ceil(total/(usable_hours*3600))),
                evaluate_hours=evaluate_hours,train_compute_seconds=compute,validation_seconds=validation,write_seconds=writes,
                cold_start_seconds=m['cold_start_seconds'],seconds_per_attempt=step,evaluation_seconds=evaluation,
                evaluation_phase_overhead_seconds=50*file_overhead,margin=1.30,
                total_estimate_includes_replay=False,requires_continuation_expected=hours>usable_hours,
                note=f'{train_hours}h is an allocation cap, not total-runtime prediction. Planned stop 1h early. Full schedule unchanged; queue, stalls and future replay excluded.'))
        except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError,AssertionError) as exc:
            result['failures'].append(f'{type(exc).__name__}: {exc}')
        return result
    return SimpleNamespace(validate=validate,summarize=summarize,checks=checks,timing=timing,host=host)
