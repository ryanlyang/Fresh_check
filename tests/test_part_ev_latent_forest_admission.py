"""Explicit SYNTHETIC controller fixtures; never hardware/admission evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_latent_forest import evidence as E,protocol as P,verification as V,runtime as R,precision as A
from part_ev_latent_forest.config import COUNTS,SCHEMA,PLATFORM,POLICY,PROFILE_SCOPES
from part_ev_latent_forest.model import build_model,inventory
from part_ev_state_compare.identity import state_inventory

torch.set_num_threads(2)

def witness(rtol,atol):return dict(actual=0.,reference=0.,maximum_error=0.,maximum_tolerance_ratio=0.,rtol=rtol,atol=atol,elements=1)

@pytest.fixture(scope='module')
def synthetic_controller():
    models={arm:build_model(arm) for arm in COUNTS}
    spec=dict(content_hash='c'*64,science_sha256='b'*64,source_sha256='f'*64,data_contents_sha256='d'*64,
        environment=dict(fixture='SYNTHETIC_CONTROLLER_NOT_HARDWARE'),native_identity_inventory=state_inventory(models['control']),
        model_inventories={a:inventory(m) for a,m in models.items()},
        linear_inventories={a:sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))) for a,model in models.items()},
        initial_parameter_sha256={a:R.parameter_digest(m) for a,m in models.items()})
    launch=dict(content_hash='a'*64,max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=120,single_training_allocation=True)
    names={r['name'] for r in spec['model_inventories']['forest']}
    # Mathematical evidence really executes locally; all timing/remote metadata
    # below is manufactured solely to exercise reducer acceptance/rejection.
    mathematical=V.math_checks();mathematical['execution']='cuda'  # SYNTHETIC remote metadata only
    model,opt,scaler=R.fresh('forest',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(4,3),torch.device('cpu'));observed=R.step(model,opt,scaler,xs,y,0,amp=False,audit=True)
    h=observed['diagnostics'];trace=observed['precision']
    native=V.identity(torch.device('cpu'))
    def precision(arm,dtype,batch=512,n=128,backward=False):
        row=deepcopy(trace)
        row.update(candidate=arm=='forest',expected_activation_dtype=dtype)
        row['observed_activations']={'forward':{name:'torch.float32' if name in A.EXCEPTIONS else dtype for name in spec['linear_inventories'][arm]}}
        row['gelus']={p:{k:dtype for k in entries} for p,entries in row['gelus'].items()}
        if arm=='forest':
            shapes={k:[[batch,n,n]] for k in ('weights','matrix','factor','kernel','edge','assignment','joint')}
            shapes.update(directions=[[batch,n,16]],geometry=[[batch,n,4]],roots=[[batch,n]],alpha=[[batch]],
                messages=[[batch,n,98]],joint_features=[[batch,16,16]],statistics=[[batch,6]],pool=[[batch,64]],
                norm=[[batch,n,128]],bounded_values=[[batch,n,32]],bounded_features=[[batch,n,16]],scores=[[batch],[batch,n]],correction=[[batch,10]])
            row['shapes']['forward']=shapes
            row['native_shapes']=[[batch,n]]
            for records in row['native_largest'].values():records.update(batch=batch,particles=n)
            for view in row['native_pair_views']:
                view.update(batch=batch,particles=n,source_shape=[batch,8,n,n],shape=[batch*8,n,n],elements=batch*8*n*n)
        for phase in ('forward','backward','recompute'):
            row['kernels'].setdefault(phase,{})
            for dtype0 in (('torch.float64',) if phase=='recompute' else ('torch.float16','torch.float32','torch.float64')):
                row['kernels'][phase]['SYNTHETIC_TEST_ONLY->'+dtype0]=1
        if not backward:row['kernels'].pop('backward',None)
        return row
    def history(count,start=1):
        return [dict(attempt=i,loss=2.5-.01*(i%100),skipped=0,scale=65536.*2**(i//2000),growth_tracker=i%2000,
            gradient_norm=1.,learning_rate=.001,lookahead=i%6) for i in range(start,start+count)]
    learned=history(16)
    learned[0].update(diagnostics=h,precision=precision('forest','torch.float16',batch=4,n=3,backward=True))
    checks=dict(math=mathematical)
    for suffix,amp in (('fp32',False),('amp',True)):
        checks['identity_'+suffix]=dict(deepcopy(native),amp=amp)
        fr,fa=(2e-3,2e-3) if amp else (2e-4,2e-5);gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
        checks['active_'+suffix]=dict(passed=True,execution='gh200',parameters=2383690,gradient_tensors=308,amp=amp,
            active_parameters=sorted(names),cases=[dict(n=n,value=witness(fr,fa),loss=witness(fr,fa),gradients={k:witness(gr,ga) for k in names}) for n in (3,7)])
    checks['learning']=dict(passed=True,execution='gh200',successful_updates=16,attempts=16,active_parameters=sorted(names),changed_parameters=sorted(names),
        initial_lookahead=0,initial_scale=65536.,history=learned,initial_parameter_sha256=spec['initial_parameter_sha256']['forest'],
        initial_loss_mean=sum(r['loss'] for r in learned[:4])/4,final_loss_mean=sum(r['loss'] for r in learned[-4:])/4,
        fresh_repeat=dict(passed=True,fresh_initializer=True,successful_updates=16,attempts=16,initial_parameter_sha256=spec['initial_parameter_sha256']['forest'],actual_health=h,reference_health=h))
    calls={**dict(trimmer=1,embed=1,pairs=1,fc=1),**{f'block{i}':1 for i in range(8)},**{f'mha{i}':1 for i in range(8)},**{f'class{i}':1 for i in range(2)}}
    checks['execution']=dict(passed=True,execution='gh200',checkpoint_rng_exact=True,two_forwards=True,checkpoint_backward=True,permutation=True,
        batch_isolation_eval=True,exception_cleanup=True,diagnostics_not_double_counted=True,multiplicities=[1,2,3,7,17,63,64,65,97,128],native_calls=calls,
        values=[witness(2e-3,2e-3)]*2,gradients={k:witness(1e-2,1e-3) for k in names})
    checks['restart']=dict(passed=True,updates=7,full_state=True,health_compared=True,initial_attempt=16,initial_successful_updates=16,initial_skipped=0,
        trials=[dict(trial=t,exact_restore=True,health=h,updates=[dict(attempt=i,loss=2.,skipped=0,lookahead=i%6,scale=65536.,lr=.001,input_sha256='e'*64) for i in range(17,24)]) for t in ('uninterrupted','repeat','disk','resumed')])
    checks['stream_replay']=dict(passed=True,real_root_stream=True,splits={s:dict(private_generator_exact=True,batch=512,workers=2,next_input_sha256='e'*64,reference_input_sha256='e'*64) for s in ('train','val')},
        model_continuation=dict(full_state=True,exact_restore=True,health_compared=True,first_input_sha256='e'*64,reference_input_sha256='e'*64,
            validation_boundary=True,validation_batches=1,validation_input_sha256='e'*64,reference_validation_input_sha256='e'*64,actual_health=h,reference_health=h))
    checks['overflow']=dict(passed=True,execution='gh200',skipped=1,optimizer_exact=True,attempt_advanced=True,successful_before=1,attempt=2,initial_skipped=0,
        lookahead=1,initial_scale=65536.,final_scale=32768.)
    checks['failure_detection']=dict(passed=True,rejected_cases=16,before_backward=True,cases=['negative_weights','nan_weights','invalid_roots','asymmetry','factor_failure','non_spd','fixed_buffer','wrong_joint','double_entropy','dummy_roots','bad_mask','empty_jet','tracking','nonfinite','dimensions','labels'])
    checks['retention']=dict(passed=True,two_generations=True,atomic_pointer=True,orphan_reconciled=True,validation_selection_transaction=True,completion_idempotent=True,
        prediction_intent_recovery=True,prediction_crash_points=['before_prediction_intent','after_prediction_intent','after_prediction_replace','after_prediction_commit'],
        validation_crash_points=['before_payload','after_payload','before_pointer','after_pointer','after_reclaim'],
        completion_rejections=['step','validated_checks','validation_batches_consumed','successful_updates','best_check','phase'],evaluation_rejections=['incomplete_population','wrong_checkpoint','changed_prediction_chunk'])
    checks['submission']=dict(passed=True,source_sha256=spec['source_sha256'],cases=['initial_dispatch_dependency','duplicate_rejected','unknown_intent_no_retry'],fixture='fake_slurm_controller_only_not_hardware_or_scheduler_proof')
    checks['profile']=dict(passed=True,events=2,stages={k:dict(calls=1,cpu_us=1.,device_us=1.) for k in PROFILE_SCOPES})
    host=dict(process_tree_hwm_sum=2**30,process_tree_rss=2**30,sampled_process_tree_peak=2**30,samples=10)
    checks['metrics']=dict(passed=True,events=5000000,isolated_cpu_process=True,seconds=2.,host=host)
    def timed(arm,warm,count,windows):
        scaled=deepcopy(h);scaled['population']=dict(events=512,valid_nodes=512*128,singletons=0,valid_pairs=512*128*127)
        for group in ('health','summary'):
            for key,d in scaled[group].items():d['count']=512*128 if key=='q' else 5120 if key=='correction' else 512
        scaled['summary']['multiplicity'].update(minimum=1.,maximum=1.)
        return dict(warmup=warm,measured_steps=count,global_batch=512,initial_lookahead=0,initial_scale=65536.,initial_growth_tracker=0,
            warmup_history=history(warm),measured_initial_lookahead=warm%6,measured_initial_scale=65536.,measured_initial_growth_tracker=warm,
            attempts=history(count,warm+1),final_lookahead=(warm+count)%6,final_scale=65536.*2**((warm+count)//2000),skips=0,
            windows=[dict(steps=w,seconds=w*.1,host=host) for w in windows],seconds=count*.1,first_batch_sha256='e'*64,first_fetch_seconds=.01,
            precision=precision(arm,'torch.float16',backward=True),initial_health=scaled if arm=='forest' else {})
    arms={}
    for arm in COUNTS:
        arms[arm]=dict(arm=arm,parameters=COUNTS[arm],initial_parameter_sha256=spec['initial_parameter_sha256'][arm],cold_start_seconds=1.,
            cold_probe=dict(from_process_entry=True,events=512,seconds=.5,initial_parameter_sha256=spec['initial_parameter_sha256'][arm],first_batch_sha256='e'*64),
            training=timed(arm,20,4200,POLICY['windows']),stress=timed(arm,10,40,[40]),freed_live_bytes=[100]*4,
            validation=dict(events=128000,seconds=10.,metric_seconds=1.,precision=precision(arm,'torch.float32')),
            inference={name:dict(batch=batch,particles=128,warmup=w,steps=s,seconds=1.,cpu_wall_seconds=1.,events_per_second=batch*s,resident_cuda_event_seconds=.5,resident_cuda_event_mean_ms=500/s,precision=precision(arm,'torch.float32',batch=batch)) for name,batch,w,s in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]},
            memory=dict(allocated=10*2**30,reserved=12*2**30,host=host))
    candidate=arms['forest'];candidate['active_output_max']=.02
    candidate['adversarial']={k:timed('forest',10,40,[40]) for k in ('duplicate_geometry','mixed_multiplicity','root_alpha_low','root_alpha_high')}
    for stress in candidate['adversarial'].values():stress['full_state_restored']=True
    mixed=candidate['adversarial']['mixed_multiplicity']['initial_health']
    counts=[(1,2,17,65,97,128)[i%6] for i in range(512)]
    mixed['population']=dict(events=512,valid_nodes=sum(counts),singletons=counts.count(1),valid_pairs=sum(n*(n-1) for n in counts))
    mixed['summary']['q']['count']=sum(counts)
    io=dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,restart_seconds=1.,load_seconds=1.,weights_seconds=1.,weights_load_seconds=1.,restart_bytes=60000000,weights_bytes=10000000)
    candidate['io']=dict(io,samples=[io]*3)
    candidate['finite_file']=dict(passed=True,events=100000,file=dict(num_entries=100000),reader='native_finite_file_workers0',processing_seconds=1.,write_seconds=.1,read_seconds=.1,bytes=4800000)
    replay={}
    for split in ('train','val'):
        replay[split+'_windows']=[dict(batches=n,seconds=n*.001) for n in (64,128,64)];replay[split+'_seconds_per_batch']=.001
    candidate['replay_timing']=replay
    raw=P.hashed(dict(schema=SCHEMA,complete=True,job_id='42',campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],science_sha256=spec['science_sha256'],source_sha256=spec['source_sha256'],
        data_contents_sha256=spec['data_contents_sha256'],environment_sha256=P.digest(spec['environment']),parameters=COUNTS,seconds=4000.,models=arms,checks=checks,
        runtime=dict(platform='tigris',resources=PLATFORM,global_batch=512,tf32=False,cudnn_benchmark=False,gpu=dict(name='SYNTHETIC GH200 METADATA NOT MEASURED',total_memory=96*2**30,cuda_rng_state_bytes=16)),
        memory=dict(allocated=10*2**30,reserved=12*2**30,host=host),storage=dict(probe_bytes=200000000,source_bytes=70000000,output_bytes=280000000,remaining=dict(required_bytes=8*2**30,available_bytes=16*2**30,quota=dict(verified=True,source='quota_blocks_1024',records=[dict(filesystem='SYNTHETIC_QUOTA_METADATA_ONLY',limit_bytes=32*2**30,used_bytes=16*2**30)],available_bytes=16*2**30))),
        admission_audit=dict(seconds=1.,operations=['prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads'])))
    return raw,spec,launch

def test_synthetic_controller_positive_path_reconstructs_every_family(synthetic_controller):
    raw,spec,launch=synthetic_controller;summary=E.summarize(raw,spec,launch)
    assert summary['passed'],summary
    assert summary['authorizes_training'] is False and summary['recommendation']['segments']==1

@pytest.mark.parametrize('family',sorted(E.CHECKS))
def test_each_missing_remote_family_blocks_even_resealed_green_summary(synthetic_controller,family):
    raw,spec,launch=synthetic_controller;bad=deepcopy(raw);bad['checks'].pop(family)
    bad=P.hashed({k:v for k,v in bad.items() if k!='content_hash'})
    assert not E.summarize(bad,spec,launch)['passed']

@pytest.mark.parametrize('fault',['head_gradient','native_gradient','bn','health','recompute','full_batch','full_length','peak','oom','window','skip','restart','stream','io','profile','adversarial','cost','audit'])
def test_resealed_numeric_and_scope_tampering_blocks_production(synthetic_controller,fault):
    raw,spec,launch=synthetic_controller;bad=deepcopy(raw);launch=deepcopy(launch);c=bad['checks'];m=bad['models']['forest']
    if fault in ('head_gradient','native_gradient'):
        prefix='mod.latent_forest.' if fault=='head_gradient' else 'mod.blocks.'
        case=c['active_amp']['cases'][0];case['gradients'].pop(next(n for n in case['gradients'] if n.startswith(prefix)))
    if fault=='bn':c['identity_amp']['post_forward_state']['batchnorm_errors'].popitem()
    if fault=='health':c['learning']['fresh_repeat']['actual_health']['health']['row_error']['maximum']=.01
    if fault=='recompute':m['training']['precision']['sensitive']['recompute'].pop('kernel')
    if fault=='full_batch':m['stress']['precision']['shapes']['forward']['matrix'][0][0]=1
    if fault=='full_length':m['stress']['precision']['shapes']['forward']['matrix'][0][2]=7
    if fault=='peak':m['memory']['reserved']=96*2**30
    if fault=='oom':m['memory']['host']['memory.events']={'oom_kill':1}
    if fault=='window':m['training']['windows'][0]['steps']=999
    if fault=='skip':m['training']['attempts'][0]['skipped']=1
    if fault=='restart':c['restart']['trials'][2]['max_tolerance_ratio']=1.1
    if fault=='stream':c['stream_replay']['model_continuation']['validation_input_sha256']='0'*64
    if fault=='io':m['io']['samples'].pop()
    if fault=='profile':c['profile']['stages'].pop('forest.factor')
    if fault=='adversarial':m['adversarial'].pop('root_alpha_high')
    if fault=='cost':launch['max_train_hours']=1
    if fault=='audit':bad['admission_audit']['operations'].pop()
    bad=P.hashed({k:v for k,v in bad.items() if k!='content_hash'})
    assert not E.summarize(bad,spec,launch)['passed']

def test_green_summary_does_not_replace_missing_raw_benchmark(tmp_path,monkeypatch):
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,complete=True)))
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:{});monkeypatch.setattr(P,'load',lambda *a,**k:{})
    with pytest.raises(FileNotFoundError):P.production_spec(tmp_path)
    assert P.review(tmp_path)['passed'] is False
