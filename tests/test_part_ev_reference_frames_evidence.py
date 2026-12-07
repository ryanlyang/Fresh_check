"""Synthetic admission records test guards, never stand in for GPU evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_reference_frames import evidence as E,protocol as P
from part_ev_reference_frames.config import COUNTS,SCHEMA,PLATFORM,POLICY,IDENTITY_POLICY,PROFILE_SCOPES
from part_ev_reference_frames.model import build_model,inventory,head_key
from part_ev_reference_frames.observations import empty_counts
from part_ev_state_compare.identity import state_inventory


def population(jets,unsupported=0):
    return dict(empty_counts(),jets=jets,unsupported=unsupported)


def reseal(row):
    return P.hashed({k:v for k,v in row.items() if k!='content_hash'})


def health():
    stage=dict(healthy=True,gamma_max=2.,rho_min=.25,coefficient_min=.2,coefficient_max=.8,
        support_mean=.8,fallback_fraction=0.,transition_fraction=0.,observer_separation_mean=.1,
        observer_separation_min=.01,h_min=0.,h_max=1.,z_sum_max_error=1e-15)
    return dict(proxy=dict(jets=512,unsupported=0,maximum_relative_deficit=0.),
        after4=deepcopy(stage),after6=deepcopy(stage),
        **{f'block{i}':dict(bias_rms=.1,frame_value_rms=.01,native_value_rms=1.,bias_saturation=0.) for i in range(4,8)})


@pytest.fixture(scope='module')
def admitted():
    control=build_model('control');candidate=build_model()
    spec=dict(content_hash='c'*64,science_sha256='s'*64,source_sha256='f'*64,
        data_contents_sha256='d'*64,environment={'fixture':'not measured'},
        model_inventories={a:inventory(m) for a,m in [('control',control),('frames',candidate)]},
        linear_inventories={a:sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
            for a,model in [('control',control),('frames',candidate)]},
        identity_inventory=state_inventory(control),initial_parameter_sha256={'control':'a'*64,'frames':'b'*64})
    launch=dict(content_hash='l'*64,max_train_hours=480,max_evaluate_hours=24)
    names=[r['name'] for r in spec['model_inventories']['frames']]
    heads=[n for n in names if head_key(n)];states=[n for n in names if '.state.' in n]
    identity=dict(policy=IDENTITY_POLICY,inventory=spec['identity_inventory'],
        exact_keys=sorted(set(spec['identity_inventory']['tensors'])-set(spec['identity_inventory']['batchnorm_running_stats'])),
        batchnorm_errors={n:dict(max_abs_error=0.,max_tolerance_ratio=0.,exact=True)
            for n in spec['identity_inventory']['batchnorm_running_stats']})
    checks=dict(math=dict(passed=True,cases=['ordinary','rest','zero','tiny','collinear','proxy_roundoff','unsupported','highboost','transition'],
        independent_boost_matrix=True,independent_minkowski_pairs=True,independent_derived_features=True,complementary_conservation=True,
        gradcheck=True,interior_fallback_gradients=True,causal_proxy_policy=True,
        maximum_value_ratio=.1,maximum_mass_ratio=.1,maximum_gradient_ratio=.1,
        highboost_feature_boundary='fp32_18_channel_v1',maximum_highboost_feature_ratio=.1,
        scorer_finite_difference=dict(passed=True,indices=[0,7,31],epsilon=1e-5,maximum_ratio=.1)))
    for suffix,amp in [('fp32',False),('amp',True)]:
        checks['identity_'+suffix]=dict(passed=True,amp=amp,initial_exact=True,native_rng_exact=True,native_state_active=True,
            shared_gradient_tensors=len(spec['model_inventories']['control']),output_ratio=.1,gradient_ratio=.1,post_forward_state=identity)
        checks['active_'+suffix]=dict(passed=True,amp=amp,independent_dense_pair_encoding=True,active_parameters=heads,
            native_state_parameters=states,gradient_tensors=len(names),maximum_output_ratio=.1,maximum_gradient_ratio=.1,
            layerwise_bias_parameters=[n for n in names if '.pair_embed.reference.embed.heads.' in n])
        checks['chunks_'+suffix]=dict(passed=True,amp=amp,production_chunk=64,reference_chunk=128,checkpoint_vs_dense=True,
            cases=[dict(particles=n,output_ratio=.1,gradient_ratio=.1) for n in (17,67,128)])
        checks['attention_'+suffix]=dict(passed=True,amp=amp,native_calls=1,dropout_calls=1,post_dropout_exact=True,
            rng_exact=True,nonunit_dropout_rows=True,no_double_output_bias=True,maximum_output_ratio=.1,maximum_gradient_ratio=.1)
        calls=dict(trimmer=1,embed=1,pairs=1,fc=1)
        for prefix,count in [('block',8),('mha',8),('class',2)]:calls.update({f'{prefix}{i}':1 for i in range(count)})
        checks['boundaries_'+suffix]=dict(passed=True,amp=amp,multiplicities=[1,2,3,4,16,17,63,64,67,97,128],native_calls=calls,
            two_forwards=True,backward_lifetimes=True,permutation=True,batch_isolation=True,exception_cleanup=True,stage_B_through_A=True)
    checks['failure_detection']=dict(passed=True,nonfinite_scorer_rejected=True,zero_outputs_no_bypass=True,rejected_before_backward=True,optimizer_not_advanced=True)
    checks['overflow']=dict(passed=True,cuda_amp=True,skipped=1,attempts=2,consumed_batches=2,
        optimizer_unchanged_on_skip=True,next_successful=True,different_inputs=True)
    checks['learning']=dict(passed=True,successful_updates=16,attempts=16,history=[dict(skipped=0)]*16,
        parameters=[dict(name=n,gradient_max=.01,maximum_update=.001) for n in heads])
    trials=[]
    for name in ('uninterrupted','repeat','disk','resumed'):
        trials.append(dict(trial=name,exact_restore=True,max_error=0.,max_tolerance_ratio=0.,validation_transaction=True,committed_checks=1,updates=[
            dict(attempt=i,loss=2.,skipped=0,lookahead=i%6,scale=128.,lr=.001,input_sha256='e'*64,
                physical_counts=population(10),probe_validated_checks=int(i>=4)) for i in range(1,8)]))
    checks['restart']=dict(passed=True,updates=7,full_state=True,validation_boundaries=1,validation_transaction=True,
        actual_stream_replay_required=True,trials=trials)
    checks['stream_replay']=dict(passed=True,real_root_stream=True,splits={s:dict(passed=True,replayed=2,
        workers=2,batch=512,private_generator_exact=True,next_input_sha256='a'*64,reference_input_sha256='a'*64) for s in ('train','val')})
    checks['retention']=dict(passed=True,two_generations=True,atomic_pointer=True,orphan_reconciled=True)
    checks['profile']=dict(passed=True,backward_and_recomputation=True,no_bound_views=True,
        stages={n:dict(calls=2,cpu_us=10.,device_us=100.) for n in PROFILE_SCOPES},visible_forward_backward_flops=1000000,
        analytic_full128_partial_forward_macs_per_jet=146817024,excluded_operations=['aten::exp'],
        cases={n:dict(seconds=1.,caches_clear=True,health=health()) for n in ('real','highboost','transition','collinear_low','mixed')})
    host=dict(process_tree_hwm_sum=1024**3,process_tree_rss=1024**3,**{'memory.events':{'oom':0,'oom_kill':0}})
    checks['metrics']=dict(passed=True,events=5000000,seconds=60.,host=host,isolated_cpu_process=True)
    def precision(arm,dtype):
        return dict(passed=True,expected_activation_dtype=dtype,parameter_dtypes=['torch.float32'],
            observed_activations={n:'torch.float32' if n in E.FP32_OUTPUTS else dtype for n in spec['linear_inventories'][arm]},
            sensitive={n:[v] for n,v in E.SENSITIVE.items()} if arm=='frames' else {})
    def timed(arm,warm,count,windows):
        def attempt(i):return dict(attempt=i,loss=2.,skipped=0,scale=128.,gradient_norm=1.,learning_rate=.001,lookahead=i%6,physical_counts=population(512))
        return dict(warmup=warm,measured_steps=count,global_batch=512,initial_lookahead=0,initial_scale=128.,
            warmup_history=[attempt(i) for i in range(1,warm+1)],measured_initial_lookahead=warm%6,
            measured_initial_scale=128.,attempts=[attempt(i) for i in range(warm+1,warm+count+1)],
            final_lookahead=(warm+count)%6,final_scale=128.,skips=0,
            windows=[dict(steps=n,seconds=n*.1,host=host,allocated_after=2**30,reserved_after=2*2**30) for n in windows],seconds=count*.1,
            elapsed_seconds=count*.1,precision=precision(arm,'torch.float16'),first_batch_sha256='e'*64,first_fetch_seconds=1.,
            health_samples=[dict(attempt=1,diagnostics=health())] if arm=='frames' else [])
    models={}
    for arm in COUNTS:
        models[arm]=dict(arm=arm,parameters=COUNTS[arm],initial_parameter_sha256=spec['initial_parameter_sha256'][arm],
            cold_start_seconds=1.,training=timed(arm,20,4200,POLICY['windows']),stress=timed(arm,10,40,[40]),
            validation=dict(events=128000,seconds=10.,metric_seconds=1.,precision=precision(arm,'torch.float32'),physical_counts=population(128000)),
            inference={n:dict(batch=b,particles=128,warmup=w,steps=s,seconds=1.,precision=precision(arm,'torch.float32'),
                cuda_event_seconds=.5,device_scope='device_resident_inputs_includes_all_frame_math_and_python_launch_gaps',input_transfer_excluded=True,
                host_standard_inputs_seconds=1.1,host_standard_inputs_include_transfer=True)
                for n,b,w,s in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]},
            memory=dict(allocated=20*2**30,reserved=24*2**30,host=host))
    models['frames']['io']=dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
        restart_seconds=1.,load_seconds=1.,weights_seconds=1.,weights_load_seconds=1.,restart_bytes=60000000,weights_bytes=10000000,
        restart_write_samples=[.9,1.,.8],weight_write_samples=[.9,1.,.8])
    models['frames']['finite_file']=dict(passed=True,events=100000,file=dict(num_entries=100000),
        reader='native_finite_file_workers0',processing_seconds=10.,write_seconds=.1,read_seconds=.1,bytes=4800000,
        sidecar_authenticated=True,sidecar_sha256='7'*64,physical_counts=population(100000))
    models['frames']['pathological']={k:timed('frames',10,40,[40]) for k in ('highboost','transition','collinear_low','mixed')}
    for stress in models['frames']['pathological'].values():
        stress['fp32_validation']=dict(batch=512,particles=128,warmup=1,steps=3,seconds=1.,precision=precision('frames','torch.float32'))
    raw=P.hashed(dict(schema=SCHEMA,complete=True,campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],
        science_sha256=spec['science_sha256'],source_sha256=spec['source_sha256'],data_contents_sha256=spec['data_contents_sha256'],
        environment_sha256=P.digest(spec['environment']),parameters=COUNTS,seconds=4000.,models=models,checks=checks,
        storage=dict(probe_bytes=200000000,source_bytes=70000000,output_bytes=280000000),
        runtime=dict(platform='tigris',resources=PLATFORM,global_batch=512,tf32=False,cudnn_benchmark=False,
            gpu=dict(name='NVIDIA GH200',cuda_rng_state_bytes=16,total_memory=96*2**30))))
    return raw,spec,launch


def test_complete_synthetic_admission_and_runtime_arithmetic(admitted):
    row,spec,launch=admitted;result=E.summarize(row,spec,launch)
    assert result['passed'],result
    assert not result['authorizes_training']
    assert result['recommendation']['train_compute_seconds']==100000
    assert result['recommendation']['write_seconds']==1153


@pytest.mark.parametrize('case',['checksum','missing_gate','false_gate','physics','observer','head_gradient','native_bn',
    'precision','fp32_output','stream','restart','cursor','counter','skip','warmup','window','nan',
    'gpu_oom','host_oom','metric_oom','io_size','finite_reader','profile','missing_pathology','same_input',
    'walltime','extra_arm','learning','live_growth','train_unsupported','val_unsupported','finite_count','biased_stage'])
def test_bad_evidence_cannot_authorize_production(case,admitted):
    row,spec,launch=deepcopy(admitted);m=row['models']['frames'];c=row['checks']
    if case=='checksum':row['seconds']+=1
    elif case=='missing_gate':del c['attention_amp']
    elif case=='false_gate':c['learning']['passed']=False
    elif case=='physics':c['math']['interior_fallback_gradients']=False
    elif case=='observer':m['training']['health_samples'][0]['diagnostics']['after4']['gamma_max']=2000
    elif case=='head_gradient':c['active_fp32']['maximum_gradient_ratio']=1.1
    elif case=='native_bn':c['identity_fp32']['post_forward_state']['batchnorm_errors'].popitem()
    elif case=='precision':m['training']['precision']['sensitive']['after4.boost']=['torch.float32']
    elif case=='fp32_output':m['training']['precision']['observed_activations'][next(iter(E.FP32_OUTPUTS))]='torch.float16'
    elif case=='stream':c['stream_replay']['splits']['train']['private_generator_exact']=False
    elif case=='restart':c['restart']['trials'][3]['max_tolerance_ratio']=1.01
    elif case=='cursor':c['restart']['trials'][3]['updates'][4]['physical_counts']['jets']=11
    elif case=='counter':m['training']['attempts'][10]['lookahead']=9
    elif case=='skip':m['training']['attempts'][0]['skipped']=1
    elif case=='warmup':m['training']['warmup_history'].pop()
    elif case=='window':m['training']['windows'][0]['steps']=999
    elif case=='nan':m['training']['attempts'][0]['loss']=float('nan')
    elif case=='gpu_oom':m['memory']['reserved']=96*2**30
    elif case=='host_oom':m['memory']['host']['memory.events']['oom']=1
    elif case=='metric_oom':c['metrics']['host']['process_tree_hwm_sum']=8*2**30
    elif case=='io_size':m['io']['restart_bytes']=10**10
    elif case=='finite_reader':m['finite_file']['reader']='different'
    elif case=='profile':del c['profile']['stages']['frames.boost']
    elif case=='missing_pathology':del m['pathological']['transition']
    elif case=='same_input':m['training']['first_batch_sha256']='9'*64
    elif case=='walltime':launch['max_train_hours']=1
    elif case=='extra_arm':row['models']['extra']=deepcopy(m)
    elif case=='learning':c['learning']['parameters'][0]['gradient_max']=0
    elif case=='live_growth':m['training']['windows'][-1]['allocated_after']+=100*2**20
    elif case=='train_unsupported':
        for a in m['training']['attempts'][:5]:a['physical_counts']['unsupported']=512
    elif case=='val_unsupported':m['validation']['physical_counts']['unsupported']=129
    elif case=='finite_count':m['finite_file']['physical_counts']['jets']=99999
    elif case=='biased_stage':c['boundaries_amp']['stage_B_through_A']=False
    if case not in ('checksum','nan'):row=reseal(row)
    assert not E.summarize(row,spec,launch)['passed'],case


def test_synthetic_stress_does_not_masquerade_as_real_population(admitted):
    row,spec,launch=deepcopy(admitted)
    for attempt in row['models']['frames']['pathological']['mixed']['attempts']:
        attempt['physical_counts'].update(unsupported=5,inactive=5)
    assert E.summarize(reseal(row),spec,launch)['passed']


def test_joint_ceiling_is_not_allowed_to_hide_bad_validation_population(admitted):
    row,spec,launch=deepcopy(admitted)
    row['models']['frames']['validation']['physical_counts']['unsupported']=129
    result=E.summarize(reseal(row),spec,launch)
    assert not result['passed'] and 'validation unsupported' in str(result['failures'])


def test_actual_cpu_records_match_admission_schema_without_claiming_cuda(admitted,tmp_path):
    from part_ev_reference_frames import verification as V,runtime as R,restart as S,diagnostics as D
    torch.set_num_threads(2)
    row,spec,launch=deepcopy(admitted);checks=row['checks'];device=torch.device('cpu')
    checks['math']=V.math_checks(device)
    for key,fn in [('identity_fp32',V.identity),('active_fp32',V.active_parity),('chunks_fp32',V.chunk_equivalence),
                   ('attention_fp32',V.attention_semantics),('boundaries_fp32',V.boundaries),('failure_detection',V.failures)]:
        checks[key]=fn(device)
    model,opt,scaler,checks['learning']=V.learning(device)
    checks['restart']=S.probe(model,opt,scaler,device,tmp_path/'probe')
    checks['profile']=D.profile(device)
    # AMP, overflow, GH200 memory/timings and ROOT replay here remain explicitly
    # synthetic fixture values. This unit test cannot admit an actual campaign.
    E.validate_checks(checks,spec)
