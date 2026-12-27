"""Reconstruct actual two-rank admission; full native identity and unchanged numerical bounds."""
import math
from part_ev_relational_template import evidence as M
from part_ev_relational_template.health import validate as health,verify_recorded_pair
from part_ev_relational_template.config import PROFILE_SCOPES
from .config import SCHEMA,PLATFORM,COUNTS,POLICY
from .continuation import recommend
from .memory_evidence import validate as memory_trace
from .loader_evidence import validate_shutdown,validate_group

CHECKS={'independent','normalization','gradients','failures','learning','restart','stream_replay','actual_model_continuation','profile','metrics','software'}
CHECKS|={'compiler','compiled_profile'}
require=M.require
positive=M.positive
finite=M.finite

def ranks(rows):
    require(isinstance(rows,list) and len(rows)==2 and [r['rank'] for r in rows]==[0,1],'Both actual rank records required')

def numeric(row,rtol,atol):
    M.witness(row);require((row['rtol'],row['atol'])==(rtol,atol),'Frozen numerical tolerance')


def partitioner_guard(record,spec):
    from .execution import H
    reference=spec['environment']['partitioner_guard']
    require(record is not None and record['active'] is True and record['cpu_test'] is False
        and record['restored'] is False and record['installed_source_unchanged'] is True,
        'Actual active process-local partitioner guard required')
    require(record['policy']==reference['policy']==H.CORE_POLICY and record['path']==reference['path'],
        'Frozen partitioner runtime/source policy differs')
    for key in ('original_function_ast_sha256','fixed_function_ast_sha256'):
        require(M.hash_string(reference[key]) and record[key]==reference[key],'Authenticated partitioner AST differs')
    require(record['original_function_ast_sha256']!=record['fixed_function_ast_sha256']
        and M.hash_string(record['original_code_sha256']) and M.hash_string(record['fixed_code_sha256'])
        and record['original_code_sha256']!=record['fixed_code_sha256'],'Missing executable duplicate-heap guard')


def compiler_checks(records,spec):
    from .execution import POLICY as execution_policy
    ranks(records);names={p['name'] for p in spec['model_inventories']['candidate']}
    expected=[('torch.float64',3)]+[('torch.float32',n) for n in (1,2,3,7,17,65,97,128)]
    for p in records:
        require(p['passed'] is True and p['world_size']==2 and p['policy']==execution_policy
            and positive(p['seconds']) and p['optimizer_updates']==0,'Actual compiled numerical qualification required')
        e=p['execution'];c=e['compiler']
        partitioner_guard(e.get('partitioner'),spec)
        require(e['policy']==execution_policy and e['backend_calls']>0 and c['backend']=='inductor'
            and c['cpu_test'] is False and c['graphs'] and c['compiled_blocks']>0
            and c['profile']==execution_policy['solver'],'Actual Inductor compiler execution required')
        require([(a['dtype'],a['n']) for a in p['sweep_qualification']]==expected,'Complete compiled sweep fixtures')
        for a in p['sweep_qualification']:
            require(a['passed'] is True and len(a['values'])==2
                and set(a['gradients'])=={'kernel','log_source','log_target','target_mass'},'All compiled sweep derivatives')
            double=a['dtype']=='torch.float64'
            for v in a['values']:numeric(v,1e-8 if double else 2e-4,1e-10 if double else 2e-5)
            for v in a['gradients'].values():numeric(v,1e-7 if double else 1e-3,1e-9 if double else 2e-4)
        require(p['gradients']['passed'] is True and p['gradients']['active_tensors']==309,'All active compiled DDP tensors')
        for bank in (p['full_model_qualification'],p['gradients']['cases']):
            require([(a['amp'],a['n']) for a in bank]==[(amp,n) for amp in (False,True) for n in (3,7)],
                'Complete compiled FP32/AMP cases')
            for a in bank:
                require(a['passed'] is True and a['gradient_tensors']==309 and set(a['gradients'])==names,'Prepared compiled parameter identities')
                for v in a['gradients'].values():numeric(v,1e-2 if a['amp'] else 1e-3,1e-3 if a['amp'] else 2e-4)
                if 'value' in a:numeric(a['value'],2e-3 if a['amp'] else 2e-4,2e-3 if a['amp'] else 2e-5)
                else:
                    require(a['rng_exact'] is True,'Compiler RNG behavior changed')
                    for key in ('logits','loss'):numeric(a[key],2e-3 if a['amp'] else 2e-4,2e-3 if a['amp'] else 2e-5)

def health_inventory(row,spec):
    health(row);expected={p['name']:p['parameters'] for p in spec['model_inventories']['candidate']}
    require(set(row['gradients'])==set(expected) and all(row['gradients'][n]['elements']==v for n,v in expected.items()),'Complete prepared rank health inventory')

def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    require(set(checks)==CHECKS,'Complete A100 correctness/continuation/software gate inventory')
    compiler_checks(checks['compiler'],spec)
    ranks(checks['compiled_profile'])
    for p in checks['compiled_profile']:
        require(p['passed'] is True and p['world_size']==2 and p['local_batch']==256 and p['particles']==128
            and p['backend_calls']>0 and p['graphs_before']==p['graphs_after']
            and p['operators'] and all('name' in op and 'calls' in op for op in p['operators']),
            'Actual compiled full-capacity forward/backward profile required')
    names={p['name'] for p in spec['model_inventories']['candidate']}
    require(len(names)==309,'Full retained-native and added-head parameter inventory')
    ranks(checks['independent'])
    from part_ev_state_compare.identity import validate_post_forward_state
    from .config import IDENTITY_POLICY
    native={p['name'] for p in spec['model_inventories']['control']}
    for proof in checks['independent']:
        require('A100' in proof['device'],'Actual local A100 proofs required')
        row=proof['checks'];require(set(row)=={'math','identity_fp32','identity_amp','active_fp32','active_amp','execution','failures'},'Complete independent relational model proofs')
        M.validate_math(row['math']);require(row['math']['execution']=='cuda','Actual CUDA relational math required')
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
                and a['parameters']==2358233 and a['gradient_tensors']==309 and set(a['active_parameters'])==names
                and [c['n'] for c in a['cases']]==[3,7],'Complete independent active native and head')
            for case in a['cases']:
                numeric(case['value'],*((2e-3,2e-3) if amp else (2e-4,2e-5)))
                numeric(case['loss'],*((2e-3,2e-3) if amp else (2e-4,2e-5)))
                require(set(case['gradients'])==names,'Every native/head independent derivative')
                for w in case['gradients'].values():numeric(w,*((1e-2,1e-3) if amp else (1e-3,2e-4)))
        ex=row['execution'];require(ex['passed'] is True and ex['execution']=='actual_A100_local'
            and all(ex[k] is True for k in ('checkpoint_rng_exact','two_forwards','checkpoint_backward','permutation','batch_isolation_eval','exception_cleanup','diagnostics_not_double_counted'))
            and ex['multiplicities']==[1,2,7,8,17,65,97,128] and set(ex['gradients'])==names
            and len(ex['native_calls'])==22 and all(v==1 for v in ex['native_calls'].values()),'Full pure checkpoint/native-route execution')
        for w in ex['values']:numeric(w,2e-3,2e-3)
        for w in ex['gradients'].values():numeric(w,1e-2,1e-3)
        f=row['failures'];require(f['passed'] is f['before_backward'] is True and f['rejected_cases']==10
            and set(f['cases'])=={'empty','nan','inf','shape','processed_tracking','atom_norm','marginal','moments','polynomial','self_exclusion'},'Full fatal relational failure coverage')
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
        require(proof['passed'] is True and proof['world_size']==2 and proof['parameters']==2358233 and proof['gradient_tensors']==309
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
            and {n for n in names if n.startswith('mod.relational_template.') or '.state.' in n}<=set(proof['changed_parameters']),'Actual full-model DDP Ranger learning')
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
    from pathlib import Path
    from . import restart_evidence,restart_packets
    require(packet_root is not None and job_id is not None and gpu is not None,'Bound actual restart packets required')
    restart_evidence.validate(checks['restart'],Path(packet_root)/'probes/restart',
        restart_packets.binding(spec,job_id,gpu),checks['learning'],cuda_bytes=gpu['cuda_rng_state_bytes'],actual=True)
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
    # Both ranks share one requested node. Sum their process-tree high-water
    # bounds and also check the shared cgroup high-water mark.
    peak=sum(M.process_peak(r) for r in records)
    for r in records:
        require(not any(r.get('memory.events',{}).get(k,0) for k in ('oom','oom_kill')),'Host OOM')
        if type(r.get('memory.max')) is int and type(r.get('memory.peak')) is int:peak=max(peak,r['memory.peak'])
    require(peak<.90*128*2**30,'Complete joint host high-water bound')

def validate_loader_evidence(row):
    """Reconstruct real lifecycle evidence in both summary and dispatch."""
    for rank,p in enumerate(row['checks']['stream_replay']):
        for split in ('train','val'):
            rows=p['splits'][split]['loader_shutdown']
            require(isinstance(rows,list) and len(rows)==2,'Both fresh replay loader shutdowns')
            for proof in rows:
                if split=='val' and rank==1:require(proof is None,'Peer must not own a validation loader')
                else:validate_shutdown(proof,1 if split=='train' else 2)
    for rank,p in enumerate(row['checks']['actual_model_continuation']):
        rows=p['loader_shutdown']
        require(isinstance(rows,list) and len(rows)==2,'Uninterrupted and resumed loader shutdowns')
        for proof in rows:validate_group(proof,rank)
    margin=max(POLICY['shutdown_margin'],row['models']['candidate']['io']['restart_seconds'])
    for m in row['models'].values():
        rows=m['loader_shutdown']
        require(isinstance(rows,list) and len(rows)==2,'Both timing-arm loader shutdown ranks')
        for rank,proof in enumerate(rows):
            validate_group(proof,rank)
            require(sum(r['seconds'] for r in proof.values())<=margin,'Measured cleanup exceeds existing shutdown allowance')
    rows=row['models']['candidate']['replay_timing']['loader_shutdown']
    require(isinstance(rows,list) and len(rows)==2,'Both replay-timing loader shutdown ranks')
    for rank,proof in enumerate(rows):validate_group(proof,rank)


def validate(row,spec,launch,*,packet_root=None):
    from part_ev_fullscale.protocol import digest
    require(row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),'Raw proof checksum')
    require(row.get('schema')==SCHEMA and row.get('complete') is True,'Incomplete actual A100 benchmark')
    for key,expected in [('campaign_sha256',spec['content_hash']),('launch_sha256',launch['content_hash']),
        ('source_sha256',spec['source_sha256']),('science_sha256',spec['science_sha256']),
        ('data_contents_sha256',spec['data_contents_sha256']),('environment_sha256',digest(spec['environment']))]:require(row.get(key)==expected,'Evidence identity '+key)
    require(row['parameters']==COUNTS and positive(row['seconds']) and row['seconds']<=POLICY['max_seconds'],'Benchmark completeness/cap')
    runtime=row['runtime'];gpu=runtime['gpu']
    require(runtime['platform']=='sporc' and runtime['resources']==PLATFORM and runtime['world_size']==2
        and runtime['global_batch']==512 and runtime['local_batch']==256 and runtime['tf32'] is False and runtime['cudnn_benchmark'] is False
        and 'A100' in gpu['name'] and gpu['capability']==[8,0] and positive(gpu['total_memory']) and gpu['cuda_rng_state_bytes']>0,'Actual two-A100 execution')
    validate_checks(row['checks'],spec,packet_root=packet_root,job_id=row['job_id'],gpu=gpu)
    peers=row['peers'];require([p['rank'] for p in peers]==[0,1] and len({p['hostname'] for p in peers})==1
        and all(p['gpu']==gpu for p in peers),'Actual same-node runtime evidence')
    from .execution import POLICY as execution_policy
    require(len(row['compiled_execution'])==2,'Both final compiler evidence records required')
    for proof in row['compiled_execution']:
        partitioner_guard(proof.get('partitioner'),spec)
        require(proof['policy']==execution_policy and proof['backend_calls']>0 and proof['compiled_outer_calls']>0
            and proof['audited_eager_outer_calls']>0 and proof['cache_bytes']<=execution_policy['cache_bytes'],
            'Actual declared compiled and eager-audit paths required')
    require(row['storage']['probe_bytes']+max(p['cache_bytes'] for p in row['compiled_execution'])<=POLICY['benchmark_bytes'],
        'Combined probes/compiler storage exceeds the original budget')
    require(set(row['models'])=={'control','candidate'},'Both disposable timing arms')
    validate_loader_evidence(row)
    ranks(row['memory']);require(all(r['host'].get('samples',0)>0 for r in row['memory']),'Continuous host sampling required')
    host([r['host'] for r in row['memory']])
    require(len(row['verification_memory'])==2,'Both verification memory peaks')
    for r in row['verification_memory']:require(0<r['allocated']<=r['reserved']<.90*gpu['total_memory'],'Verification transient GPU peak')
    for arm,m in row['models'].items():
        require(m['arm']==arm and m['parameters']==COUNTS[arm] and m['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
            and positive(m['cold_start_seconds']) and m['cold_start_seconds']>=row['process_entry_seconds'],'Actual fresh initialization/startup timing')
        memory_trace(m,'relational_template',arm,gpu['total_memory'])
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
            for key in ('warmup_history','attempts'):
                for a,b in zip(m[name][0][key],m[name][1][key]):
                    require(all(a[k]==b[k] for k in ('skipped','scale','growth_tracker','lookahead','exposure_counts')),'Shared rank optimizer/scaler/attempt clocks')
            for i in range(len(windows)):host([r['windows'][i]['host'] for r in m[name]])
        v=m['validation'];require(v['events']==128000 and 0<=v['metric_seconds']<v['seconds'],'128k global validation timing')
        precision(v['precision'],'torch.float32',arm,spec)
        for key,batch,warm,steps in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]:
            p=m['inference'][key];require((p['batch'],p['particles'],p['warmup'],p['steps'])==(batch,128,warm,steps) and positive(p['seconds']),'Complete FP32 inference timing')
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
        require(set(cases)=={'seam_tails','mixed_multiplicity','slack_extreme','near_symmetric'},'Maximum-shape adversarial capacity')
        for kind,p in cases.items():
            require(p['full_state_restored'] is True and p['target_extreme_override'] is (kind=='slack_extreme'),'Exact restoration of disposable stress overrides')
            require(p['rank']==rank and p['local_batch']==256,'Actual rank adversarial batch')
            timed(p,warmup=10,steps=40,windows=[40],arm='candidate',spec=spec)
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
        # Startup requalification and all candidate warmups bound first-use/lazy
        # compiler costs. Retain the original 1.30 margin on the full total.
        compiler_cold=max(p['seconds'] for p in row['checks']['compiler'])
        compiler_cold+=max(sum(p['compiled_execution']['warmup_seconds'] for p in
            [m['training'][rank],m['stress'][rank],*m['pathological'][rank].values()]) for rank in (0,1))
        result['recommendation']=recommend(timing,m['validation'],m['io'],m['cold_start_seconds']+compiler_cold,m['replay_timing'],
            row['checks']['metrics']['seconds'],m['finite_file'],launch,audit_seconds=row['admission_audit_seconds'])
        result['passed']=True
    except (ValueError,KeyError,TypeError,OSError,IndexError,AttributeError,OverflowError,ZeroDivisionError) as error:
        result['failures'].append(type(error).__name__+': '+str(error))
    return result


def precision(row,dtype,arm,spec,*,backward=False):
    from .precision import validate
    validate(row,dtype,candidate=arm=='candidate',inventory=spec['linear_inventories'][arm],backward=backward)
    if backward and arm=='candidate':
        require(sum(row.get('gradient_buckets',[]))==2358233,'Actual full DDP gradient-bucket inventory required')

def timed(row,*,warmup,steps,windows,arm,spec):
    from .execution import POLICY as execution_policy
    proof=row['compiled_execution']
    require(proof['policy']==execution_policy and proof['candidate'] is (arm=='candidate')
        and proof['graphs_before']==proof['graphs_after'] and positive(proof['warmup_seconds'])
        and (arm!='candidate' or proof['measured_backend_calls']>0),'Measured compiler path/recompilation evidence')
    for index,r in enumerate(row['warmup_history']+row['attempts']):
        route=r['solver_execution']
        if arm=='candidate':
            expected='exact_eager_audit' if index==0 else 'compiled'
            require(route['route']==expected and ((route['backend_calls']==0 and route['audited_outer_calls']>=8)
                if index==0 else (route['backend_calls']>=32 and route['audited_outer_calls']==0)),
                'Every timed candidate attempt must use its declared actual execution route')
        else:require(route==dict(route='native_control',backend_calls=0,audited_outer_calls=0),'Native control execution changed')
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
        require(initial['population']['jets']==256,'Actual rank-local numerical health population')
        banks=row['precision']['shapes']['forward']['relations']
        require(all(shape[0]==256 for shape in banks),'Actual local-256 all-class relation execution')
        if steps==40:require([256,2,128,128] in banks,'Actual length-128 relation bank')
