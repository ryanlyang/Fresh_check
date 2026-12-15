"""Reconstruct actual two-rank admission; no native-ParT identity requirement."""
import math
from part_ev_particle_field import evidence as M
from part_ev_particle_field.health import validate as health,verify_recorded_pair
from part_ev_particle_field.config import PROFILE_SCOPES
from .config import SCHEMA,PLATFORM,COUNTS,POLICY,DDP_GRADIENT_CASES
from .continuation import recommend
from .memory_evidence import validate as memory_trace
from .loader_evidence import validate_group,validate_shutdown
from part_ev_particle_field import amp_policy as A,forward_policy as F

CHECKS={'independent','gradients','failures','learning','restart','stream_replay','actual_model_continuation','profile','metrics','software'}
require=M.require
positive=M.positive
finite=M.finite

def ranks(rows):
    require(isinstance(rows,list) and len(rows)==2 and [r['rank'] for r in rows]==[0,1],'Both actual rank records required')

def numeric(row,rtol,atol):
    M.witness(row);require((row['rtol'],row['atol'])==(rtol,atol),'Frozen numerical tolerance')

def health_inventory(row,spec):
    health(row);expected={p['name']:p['parameters'] for p in spec['model_inventories']['candidate']}
    require(set(row['gradients'])==set(expected) and all(row['gradients'][n]['elements']==v for n,v in expected.items()),'Complete prepared rank health inventory')


def validate_gradients(rows,spec):
    """Reconstruct coverage and input identity; no zero-gradient exemptions."""
    from .verification import gradient_fixture
    from part_ev_screen.data import batch_fingerprint
    from part_ev_gpu_scaling.benchmark import split_batch
    names={p['name'] for p in spec['model_inventories']['candidate']}
    require(len(names)==227,'Full replacement gradient inventory')
    ranks(rows)
    for rank,proof in enumerate(rows):
        require(proof['passed'] is True and proof['world_size']==2 and proof['parameters']==2458763 and proof['gradient_tensors']==227
            and proof['rank_multiplicities']==([1,1,17] if rank==0 else [1,9,17]),'Actual DDP gradient/unequal-length/singleton coverage')
        require([(r['geometry'],r['n']) for r in proof['cases']]==list(DDP_GRADIENT_CASES),'Complete zero-angle and distinct-angle gradient fixtures')
        active=set();angular=set()
        for case in proof['cases']:
            raw=gradient_fixture(case['n'],case['geometry'])
            require(case['global_input_sha256']==batch_fingerprint(raw)
                and case['local_input_sha256']==batch_fingerprint(split_batch(raw,rank,2)),'Exact declared gradient fixture/rank inputs')
            numeric(case['value'],2e-5,2e-6);require(set(case['gradients'])==names,'Every DDP gradient compared')
            for w in case['gradients'].values():numeric(w,2e-4,2e-5)
            observed=case['active_parameters']
            require(isinstance(observed,list) and observed==sorted(set(observed)) and set(observed)<=names,'Typed per-case active-gradient inventory')
            active.update(observed)
            if case['geometry']=='distinct_angles':angular.update(observed)
        require(active==angular==set(proof['active_parameters'])==names and proof['active_parameters']==sorted(names),
            'Full distributed active-gradient union including all imaginary filters')

def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    require(set(checks)==CHECKS,'Complete SPORC correctness/continuation/software gate inventory')
    names={p['name'] for p in spec['model_inventories']['candidate']}
    require(len(names)==227,'Full replacement parameter inventory')
    ranks(checks['independent'])
    for proof in checks['independent']:
        require('A100' in proof['device'],'Actual local A100 proofs required')
        row=proof['checks'];require(set(row)=={'forward_qualification','math','active_fp32','active_amp','execution','failures'},'Complete independent model proofs')
        M.validate_math(row['math'])
        identity=F.binding(spec,platform='sporc',rank=proof['rank'],job_id=job_id,gpu=gpu)
        F.validate_qualification(row['forward_qualification'],packet_root,identity,spec['forward_qualification_fixtures'],spec['linear_inventories']['candidate'],'actual_A100_local')
        for key,amp in [('active_fp32',False),('active_amp',True)]:
            if amp:
                identity=A.binding(spec,platform='sporc',rank=proof['rank'],job_id=job_id,gpu=gpu)
                A.validate_active(row[key],packet_root,identity,spec['model_inventories']['candidate'],spec['amp_gradient_fixtures'],'actual_A100_local')
                continue
            a=row[key];require(a['passed'] is True and a['execution']=='actual_A100_local' and a['amp']==amp
                and a['parameters']==2458763 and a['gradient_tensors']==227 and set(a['active_parameters'])==names
                and set(a['gradients'])==names and [c['n'] for c in a['cases']]==[3,7],'Independent active complete replacement')
            numeric(a['value'],2e-5,2e-6)
            for witness in a['gradients'].values():numeric(witness,2e-4,2e-5)
            for case in a['cases']:M.validate_active_numerics(case,names,amp=amp)
        ex=row['execution'];require(ex['passed'] is True and ex['execution']=='actual_A100_local'
            and all(ex[k] is True for k in ('checkpoint_rng_exact','two_graphs','native_trimmer_exact','recompute_exception_cleanup','diagnostics_not_double_counted'))
            and ex['trimmer_calls']==8 and set(ex['gradients'])==names and set(ex['input_gradients'])=={'ordinary','momentum'},'Full field checkpoint/input-gradient/trimmer/exception execution')
        for w in ex['values']:numeric(w,2e-3,2e-3)
        for w in [*ex['gradients'].values(),*ex['input_gradients'].values()]:numeric(w,1e-2,1e-3)
        M.validate_whole(ex['independent_dense']);numeric(ex['cleanup'],2e-5,2e-6)
        require(row['failures']['passed'] is True and set(row['failures']['cases'])=={'empty','nan','inf','shape','negative_energy','basis_buffer'},'Numerical/input/buffer failure detection')
    validate_gradients(checks['gradients'],spec)
    ranks(checks['failures'])
    for proof in checks['failures']:
        require(proof['passed'] is True and proof['world_size']==2 and set(proof['rejected'])=={'empty','nonfinite'}
            and all(proof[k] is True for k in ('coordinated_stop','coordinated_overflow','optimizer_exact','weights_exact','success_after','rank_local_io'))
            and positive(proof['initial_scale']) and proof['final_scale']==proof['initial_scale']/2
            and proof['lookahead_before']==proof['lookahead_after'],'Actual joint overflow/input/stop coordination')
    ranks(checks['learning'])
    for proof in checks['learning']:
        require(proof['passed'] is True and proof['world_size']==2 and proof['successful_updates']==16 and 16<=proof['attempts']<=64
            and set(proof['active_parameters'])==set(proof['changed_parameters'])==names,'Actual full-model DDP Ranger learning')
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
        start=learned['attempts'];require(proof['passed'] is True and proof['world_size']==2 and proof['updates']==12
            and proof['initial_attempt']==start and proof['initial_successful_updates']==16 and proof['full_state'] is True
            and proof['root_validation_boundary'] is True,'Populated actual DDP continuation')
        require([t['trial'] for t in proof['trials']]==['uninterrupted','repeat','disk','resumed'],'Independent repeat/disk/rolling trials')
        reference=proof['trials'][0]
        for trial in proof['trials']:
            require(trial['exact_restore'] is True and [r['attempt'] for r in trial['updates']]==list(range(start+1,start+13))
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
        and p['initial_phases']==['prepare','benchmark','summary','dispatch'] and p['unknown_no_retry'] is True,'Substantive transaction/S4/S5/controller rejection tests')

def host(records):
    peak=sum(M.process_peak(r) for r in records)
    for r in records:
        require(not any(r.get('memory.events',{}).get(k,0) for k in ('oom','oom_kill')),'Host OOM')
        if type(r.get('memory.max')) is int and type(r.get('memory.peak')) is int:peak=max(peak,r['memory.peak'])
    require(peak<.90*128*2**30,'Complete joint host high-water bound')

def validate_loader_evidence(row):
    """Summary and dispatch require new real lifecycle proofs, never the diagnostic."""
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
    margin=max(900,row['models']['candidate']['io']['restart_seconds'])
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
    validate_loader_evidence(row)
    ranks(row['memory']);require(all(r['host'].get('samples',0)>0 for r in row['memory']),'Continuous host sampling required')
    host([r['host'] for r in row['memory']])
    require(len(row['verification_memory'])==2,'Both verification memory peaks')
    for r in row['verification_memory']:require(0<r['allocated']<=r['reserved']<.90*gpu['total_memory'],'Verification transient GPU peak')
    for arm,m in row['models'].items():
        require(m['arm']==arm and m['parameters']==COUNTS[arm] and m['initial_parameter_sha256']==spec['initial_parameter_sha256'][arm]
            and positive(m['cold_start_seconds']) and m['cold_start_seconds']>=row['process_entry_seconds'],'Actual fresh initialization/startup timing')
        memory_trace(m,'particle_field',arm,gpu['total_memory'])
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
        require(set(cases)=={'seam_tails','mixed_multiplicity'},'Maximum-shape adversarial capacity')
        for p in cases.values():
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
        timing=dict(training=slowest(m['training']),stress=slowest(m['stress']))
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
        require(sum(row.get('gradient_buckets',[]))==2458763,'Actual full DDP gradient-bucket inventory required')

def timed(row,**kwargs):
    M.timed(row,**kwargs)
    precision(row['precision'],'torch.float16',kwargs['arm'],kwargs['spec'],backward=True)
