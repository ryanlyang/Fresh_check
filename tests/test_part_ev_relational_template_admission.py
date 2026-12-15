"""Explicit SYNTHETIC controller fixtures; never hardware/admission evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_relational_template import evidence as E,protocol as P,verification as V,runtime as R,precision as A
from part_ev_relational_template.config import COUNTS,SCHEMA,PLATFORM,POLICY,PROFILE_SCOPES
from part_ev_relational_template.model import build_model,inventory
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
    launch=dict(content_hash='a'*64,max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=120)
    names={r['name'] for r in spec['model_inventories']['candidate']}
    # Mathematical evidence really executes locally; all timing/remote metadata
    # below is manufactured solely to exercise reducer acceptance/rejection.
    mathematical=V.math_checks();mathematical['execution']='cuda'  # SYNTHETIC remote metadata only
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(4,3),torch.device('cpu'));observed=R.step(model,opt,scaler,xs,y,0,amp=False,audit=True)
    h=observed['diagnostics'];trace=observed['precision']
    native=V.identity(torch.device('cpu'))
    def precision(arm,dtype,batch=512,n=128,backward=False):
        row=deepcopy(trace)
        row.update(candidate=arm=='candidate',expected_activation_dtype=dtype)
        row['observed_activations']={'forward':{name:'torch.float32' if name in A.EXCEPTIONS else dtype for name in spec['linear_inventories'][arm]}}
        row['gelus']={p:{k:dtype for k in entries} for p,entries in row['gelus'].items()}
        if arm=='candidate':
            row['shapes']['forward']['relations']=[[batch,2,n,n]]
            row['shapes']['forward']['costs']=[[batch,10,n,9]];row['shapes']['forward']['solver']=[[batch,10,n,9]]
            row['shapes']['forward'].update(directions=[[batch,n,32]],masses=[[batch,n]],powers=[[batch,2,5,n]],moments=[[10,4,9,9]],
                quadratic=[[batch,10,4]],relation_gradient=[[batch,10,n,9]],summaries=[[batch,10,8,42]],objectives=[[batch,10,12]],
                pool=[[batch,10,32]],correction=[[batch,10],[batch,10,64]])
            row['native_shapes']=[[batch,n]]
            row['native_largest']['forward']=dict(elements=batch*128*n*n,shape=[batch,128,n,n],operator='aten.zeros.default',
                dtype=dtype,provenance='registered_native_module',module='mod.pair_embed',batch=batch,particles=n)
            for record in row['native_largest'].values():record.update(batch=batch,particles=n)
            for phase in set(row['largest'])|set(row['native_largest']):
                maximum=max([bank[phase] for bank in (row['largest'],row['native_largest']) if phase in bank],key=lambda w:w['elements'])
                row['whole_model_largest'][phase]={k:deepcopy(maximum[k]) for k in ('elements','shape','operator','dtype')}
        for p in ('forward','backward','recompute'):
            row['kernels'].setdefault(p,{})
            for d in ('torch.float16','torch.float32','torch.float64'):row['kernels'][p]['SYNTHETIC_TEST_ONLY->'+d]=1
        if not backward:row['kernels'].pop('backward',None)
        return row
    def history(count,start=1):
        return [dict(attempt=i,loss=2.5-.01*(i%100),skipped=0,scale=65536.*2**(i//2000),growth_tracker=i%2000,
            gradient_norm=1.,learning_rate=.001,lookahead=i%6) for i in range(start,start+count)]
    learned=history(16)
    learned[0].update(diagnostics=h,precision=precision('candidate','torch.float16',batch=4,n=3,backward=True))
    checks=dict(math=mathematical)
    for suffix,amp in (('fp32',False),('amp',True)):
        checks['identity_'+suffix]=dict(deepcopy(native),amp=amp)
        fr,fa=(2e-3,2e-3) if amp else (2e-4,2e-5);gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
        checks['active_'+suffix]=dict(passed=True,execution='gh200',parameters=2358233,gradient_tensors=309,amp=amp,
            active_parameters=sorted(names),cases=[dict(n=n,value=witness(fr,fa),loss=witness(fr,fa),gradients={k:witness(gr,ga) for k in names}) for n in (3,7)])
    checks['learning']=dict(passed=True,execution='gh200',successful_updates=16,attempts=16,active_parameters=sorted(names),changed_parameters=sorted(names),
        initial_lookahead=0,initial_scale=65536.,history=learned,initial_parameter_sha256=spec['initial_parameter_sha256']['candidate'],
        initial_loss_mean=sum(r['loss'] for r in learned[:4])/4,final_loss_mean=sum(r['loss'] for r in learned[-4:])/4,
        fresh_repeat=dict(passed=True,fresh_initializer=True,successful_updates=16,attempts=16,initial_parameter_sha256=spec['initial_parameter_sha256']['candidate'],actual_health=h,reference_health=h))
    calls={**dict(trimmer=1,embed=1,pairs=1,fc=1),**{f'block{i}':1 for i in range(8)},**{f'mha{i}':1 for i in range(8)},**{f'class{i}':1 for i in range(2)}}
    checks['execution']=dict(passed=True,execution='gh200',checkpoint_rng_exact=True,two_forwards=True,checkpoint_backward=True,permutation=True,
        batch_isolation_eval=True,exception_cleanup=True,diagnostics_not_double_counted=True,multiplicities=[1,2,7,8,17,65,97,128],native_calls=calls,
        values=[witness(2e-3,2e-3)]*2,gradients={k:witness(1e-2,1e-3) for k in names})
    checks['restart']=dict(passed=True,updates=12,full_state=True,health_compared=True,initial_attempt=16,initial_successful_updates=16,initial_skipped=0,
        trials=[dict(trial=t,exact_restore=True,health=h,updates=[dict(attempt=i,loss=2.,skipped=0,lookahead=i%6,scale=65536.,lr=.001,input_sha256='e'*64) for i in range(17,29)]) for t in ('uninterrupted','repeat','disk','resumed')])
    checks['stream_replay']=dict(passed=True,real_root_stream=True,splits={s:dict(private_generator_exact=True,batch=512,workers=2,next_input_sha256='e'*64,reference_input_sha256='e'*64) for s in ('train','val')},
        model_continuation=dict(full_state=True,exact_restore=True,health_compared=True,first_input_sha256='e'*64,reference_input_sha256='e'*64,
            validation_boundary=True,validation_batches=1,validation_input_sha256='e'*64,reference_validation_input_sha256='e'*64,actual_health=h,reference_health=h))
    checks['overflow']=dict(passed=True,execution='gh200',skipped=1,optimizer_exact=True,attempt_advanced=True,successful_before=1,attempt=2,initial_skipped=0,
        lookahead=1,initial_scale=65536.,final_scale=32768.)
    checks['failure_detection']=dict(passed=True,rejected_cases=10,before_backward=True,cases=['empty','nan','inf','shape','processed_tracking','atom_norm','marginal','moments','polynomial','self_exclusion'])
    checks['retention']=dict(passed=True,two_generations=True,atomic_pointer=True,orphan_reconciled=True,validation_selection_transaction=True,completion_idempotent=True,
        prediction_intent_recovery=True,prediction_crash_points=['before_prediction_intent','after_prediction_intent','after_prediction_replace','after_prediction_commit'],
        validation_crash_points=['before_payload','after_payload','before_pointer','after_pointer','after_reclaim'],
        completion_rejections=['step','validated_checks','validation_batches_consumed','successful_updates','best_check','phase'],evaluation_rejections=['incomplete_population','wrong_checkpoint','changed_prediction_chunk'])
    checks['submission']=dict(passed=True,source_sha256=spec['source_sha256'],cases=['initial_dispatch_dependency','duplicate_rejected','unknown_intent_no_retry'],fixture='fake_slurm_controller_only_not_hardware_or_scheduler_proof')
    checks['profile']=dict(passed=True,events=2,stages={k:dict(calls=1,cpu_us=1.,device_us=1.) for k in PROFILE_SCOPES})
    host=dict(process_tree_hwm_sum=2**30,process_tree_rss=2**30,sampled_process_tree_peak=2**30,samples=10)
    checks['metrics']=dict(passed=True,events=5000000,isolated_cpu_process=True,seconds=2.,host=host)
    def timed(arm,warm,count,windows):
        scaled=deepcopy(h);scaled['population']=dict(jets=512,valid_particles=512*128,singletons=0)
        for group in [*('outer_'+str(i) for i in range(8)),'summary']:
            for key,d in scaled[group].items():d['count']=80 if group=='summary' and key=='atom_norm' else 512 if group=='summary' and key=='delta' else 5120
        for key,population in [('saturated',1952),('near_zero',5120)]:scaled[key]=dict(count=0,population=population,examples=[])
        return dict(warmup=warm,measured_steps=count,global_batch=512,initial_lookahead=0,initial_scale=65536.,initial_growth_tracker=0,
            warmup_history=history(warm),measured_initial_lookahead=warm%6,measured_initial_scale=65536.,measured_initial_growth_tracker=warm,
            attempts=history(count,warm+1),final_lookahead=(warm+count)%6,final_scale=65536.*2**((warm+count)//2000),skips=0,
            windows=[dict(steps=w,seconds=w*.1,host=host) for w in windows],seconds=count*.1,first_batch_sha256='e'*64,first_fetch_seconds=.01,
            precision=precision(arm,'torch.float16',backward=True),initial_health=scaled if arm=='candidate' else {})
    arms={}
    for arm in COUNTS:
        arms[arm]=dict(arm=arm,parameters=COUNTS[arm],initial_parameter_sha256=spec['initial_parameter_sha256'][arm],cold_start_seconds=1.,
            cold_probe=dict(from_process_entry=True,events=512,seconds=.5,initial_parameter_sha256=spec['initial_parameter_sha256'][arm],first_batch_sha256='e'*64),
            training=timed(arm,20,4200,POLICY['windows']),stress=timed(arm,10,40,[40]),freed_live_bytes=[100]*4,
            validation=dict(events=128000,seconds=10.,metric_seconds=1.,precision=precision(arm,'torch.float32')),
            inference={name:dict(batch=batch,particles=128,warmup=w,steps=s,seconds=1.,precision=precision(arm,'torch.float32',batch=batch)) for name,batch,w,s in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]},
            memory=dict(allocated=10*2**30,reserved=12*2**30,host=host))
    candidate=arms['candidate'];candidate['active_output_max']=.02
    candidate['adversarial']={k:timed('candidate',10,40,[40]) for k in ('seam_tails','mixed_multiplicity','slack_extreme','near_symmetric')}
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
        memory=dict(allocated=10*2**30,reserved=12*2**30,host=host),storage=dict(probe_bytes=200000000,source_bytes=70000000,output_bytes=280000000),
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
    raw,spec,launch=synthetic_controller;bad=deepcopy(raw);launch=deepcopy(launch);c=bad['checks'];m=bad['models']['candidate']
    if fault in ('head_gradient','native_gradient'):
        prefix='mod.relational_template.' if fault=='head_gradient' else 'mod.blocks.'
        case=c['active_amp']['cases'][0];case['gradients'].pop(next(n for n in case['gradients'] if n.startswith(prefix)))
    if fault=='bn':c['identity_amp']['post_forward_state']['batchnorm_errors'].popitem()
    if fault=='health':c['learning']['fresh_repeat']['actual_health']['outer_0']['row_error']['maximum']=.01
    if fault=='recompute':m['training']['precision']['sensitive']['recompute'].pop('relation_gradient')
    if fault=='full_batch':m['stress']['precision']['shapes']['forward']['relations'][0][0]=1
    if fault=='full_length':m['stress']['precision']['shapes']['forward']['relations'][0][2]=7
    if fault=='peak':m['memory']['reserved']=96*2**30
    if fault=='oom':m['memory']['host']['memory.events']={'oom_kill':1}
    if fault=='window':m['training']['windows'][0]['steps']=999
    if fault=='skip':m['training']['attempts'][0]['skipped']=1
    if fault=='restart':c['restart']['trials'][2]['max_tolerance_ratio']=1.1
    if fault=='stream':c['stream_replay']['model_continuation']['validation_input_sha256']='0'*64
    if fault=='io':m['io']['samples'].pop()
    if fault=='profile':c['profile']['stages'].pop('relational.outer')
    if fault=='adversarial':m['adversarial'].pop('slack_extreme')
    if fault=='cost':launch['max_train_hours']=1
    if fault=='audit':bad['admission_audit']['operations'].pop()
    bad=P.hashed({k:v for k,v in bad.items() if k!='content_hash'})
    assert not E.summarize(bad,spec,launch)['passed']

def test_green_summary_does_not_replace_missing_raw_benchmark(tmp_path,monkeypatch):
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,complete=True)))
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:{});monkeypatch.setattr(P,'load',lambda *a,**k:{})
    with pytest.raises(FileNotFoundError):P.production_spec(tmp_path)
    assert P.review(tmp_path)['passed'] is False
