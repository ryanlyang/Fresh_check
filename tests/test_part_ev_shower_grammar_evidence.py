"""Synthetic evidence exercises admission, NOT a substitute for remote evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_shower_grammar import evidence as E,protocol as P
from part_ev_shower_grammar.config import COUNTS,SCHEMA,PLATFORM,POLICY,IDENTITY_POLICY
from part_ev_shower_grammar.model import build_model,inventory
from part_ev_state_compare.identity import state_inventory


@pytest.fixture(scope='module')
def admitted():
    control=build_model('control');candidate=build_model()
    spec=dict(content_hash='c'*64,science_sha256='s'*64,source_sha256='f'*64,
        data_contents_sha256='d'*64,backend_sha256='1'*64,environment={'fixture':'not measured'},
        model_inventories={a:inventory(m) for a,m in [('control',control),('grammar',candidate)]},
        linear_inventories={a:sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
            for a,model in [('control',control),('grammar',candidate)]},
        identity_inventory=state_inventory(control),initial_parameter_sha256={'control':'a'*64,'grammar':'b'*64})
    launch=dict(content_hash='l'*64,max_train_hours=480,max_evaluate_hours=24)
    names=[r['name'] for r in spec['model_inventories']['grammar']]
    heads=[n for n in names if '.shower_grammar.' in n]
    states=[n for n in names if '.state.' in n and '.shower_grammar.' not in n]
    identity=dict(policy=IDENTITY_POLICY,inventory=spec['identity_inventory'],
        exact_keys=sorted(set(spec['identity_inventory']['tensors'])-set(spec['identity_inventory']['batchnorm_running_stats'])),
        batchnorm_errors={n:dict(max_abs_error=0.,max_tolerance_ratio=0.,exact=True)
            for n in spec['identity_inventory']['batchnorm_running_stats']})
    checks=dict(math=dict(passed=True,cases=[dict(n=n,kind=k) for n in (1,2,3,4,6)
        for k in ('random','constant','zero','tiny','saturated')],gradcheck=True,
        independent_ordered_enumeration=True,body_orders=[2,3,4],receiver_exclusion=True,unsupported_exact_zero=True,
        maximum_raw_tolerance_ratio=.1,maximum_double_tolerance_ratio=.1,
        maximum_normalized_tolerance_ratio=.1,maximum_gradient_tolerance_ratio=.1,
        semantic={k:True for k in ('signed_distinct_not_product_of_means','ordered_factorial',
            'unsupported_gradients_zero','masked_source_gradient_zero','padding_nan_ignored',
            'valid_source_overflow_rejected','actual_head_gradient_oracle','weight_scale_invariance')}))
    for suffix,amp in [('fp32',False),('amp',True)]:
        checks['identity_'+suffix]=dict(passed=True,amp=amp,initial_exact=True,native_rng_exact=True,native_state_active=True,
            shared_gradient_tensors=len(spec['model_inventories']['control']),comparisons=[
                dict(label=label,output_ratio=.1,gradient_ratio=.1,post_forward_state=identity)
                for label in ('native_tile16','candidate_zero')])
        checks['active_'+suffix]=dict(passed=True,amp=amp,independent_ordered_enumeration=True,active_parameters=heads,
            native_state_parameters=states,gradient_tensors=len(names),maximum_gradient_tolerance_ratio=.1,
            maximum_output_tolerance_ratio=.1,layerwise_bias_parameters=[n for n in names if '.pair_embed.reference.embed.heads.' in n])
        checks['tiles_'+suffix]=dict(passed=True,amp=amp,production_tile=16,oracle_tile=64,checkpoint_vs_uncheckpointed=True,
            cases=[dict(particles=n,output_ratio=.1,gradient_ratio=.1) for n in (17,65,97)])
        calls=dict(trimmer=1,embed=1,pairs=1,fc=1)
        calls.update({f'block{i}':1 for i in range(8)});calls.update({f'mha{i}':1 for i in range(8)})
        calls.update({f'class{i}':1 for i in range(2)})
        checks['boundaries_'+suffix]=dict(passed=True,amp=amp,multiplicities=[1,2,3,4,16,17,63,64,65,97,128],
            native_calls=calls,tile_calls_at_17={str(i):1 if i<6 else 2 for i in range(8)},global_eligibility_verified=True,
            two_forwards=True,checkpoint_backward=True,permutation=True,
            batch_isolation_eval=True,exception_cleanup=True)
    checks['failure_detection']=dict(passed=True,pre_tanh_overflow_rejected=True,invalid_supported_mass_rejected=True,
        zero_readouts_no_bypass=True,rejected_before_backward=True,optimizer_not_advanced=True)
    checks['overflow']=dict(passed=True,cuda_amp=True,skipped=1,attempts=2,consumed_batches=2,
        optimizer_unchanged_on_skip=True,next_successful=True,different_inputs=True)
    checks['learning']=dict(passed=True,successful_updates=16,attempts=16,history=[dict(skipped=0)]*16,
        parameters=[dict(name=n,gradient_max=.01,maximum_update=.001) for n in heads])
    trials=[]
    for name in ('uninterrupted','repeat','disk','resumed'):
        trials.append(dict(trial=name,exact_restore=True,max_error=0.,max_tolerance_ratio=0.,updates=[
            dict(attempt=i,loss=2.,skipped=0,lookahead=i%6,scale=128.,lr=.001,input_sha256='e'*64) for i in range(1,8)]))
    checks['restart']=dict(passed=True,updates=7,full_state=True,validation_boundaries=1,
        actual_stream_replay_required=True,trials=trials)
    checks['stream_replay']=dict(passed=True,real_root_stream=True,splits={s:dict(passed=True,replayed=2,
        workers=2,batch=512,private_generator_exact=True,next_input_sha256='a'*64,reference_input_sha256='a'*64)
        for s in ('train','val')})
    checks['retention']=dict(passed=True,two_generations=True,atomic_pointer=True,orphan_reconciled=True)
    scopes={'native_model_forward','grammar.native_state_features','grammar.role_projection',
        'grammar.weight_normalization','grammar.moments','grammar.distinct_correction',
        'grammar.order_normalization','grammar.readouts','backward','optimizer'}
    checks['profile']=dict(passed=True,stages={n:dict(calls=2,cpu_us=10.,device_us=100.) for n in scopes},
        visible_forward_backward_flops=1000000,checkpoint_recomputation_included=True,analytical_full128_added_forward_subtotal=364904448)
    host=dict(process_tree_hwm_sum=1024**3,process_tree_rss=1024**3,**{'memory.events':{'oom':0,'oom_kill':0}})
    checks['metrics']=dict(passed=True,events=5000000,seconds=60.,host=host,isolated_cpu_process=True)
    def precision(arm,dtype):
        return dict(passed=True,expected_activation_dtype=dtype,parameter_dtypes=['torch.float32'],
            observed_activations={n:'torch.float32' if n in E.FP32_OUTPUTS else dtype for n in spec['linear_inventories'][arm]},
            sensitive={n:['torch.float32'] for n in E.SENSITIVE} if arm=='grammar' else {})
    def timed(arm,warm,count,windows):
        def attempt(i):return dict(attempt=i,loss=2.,skipped=0,scale=128.,gradient_norm=1.,learning_rate=.001,lookahead=i%6)
        return dict(warmup=warm,measured_steps=count,global_batch=512,initial_lookahead=0,initial_scale=128.,
            warmup_history=[attempt(i) for i in range(1,warm+1)],measured_initial_lookahead=warm%6,
            measured_initial_scale=128.,attempts=[attempt(i) for i in range(warm+1,warm+count+1)],
            final_lookahead=(warm+count)%6,final_scale=128.,skips=0,
            windows=[dict(steps=n,seconds=n*.1,host=host) for n in windows],seconds=count*.1,
            elapsed_seconds=count*.1,precision=precision(arm,'torch.float16'),first_batch_sha256='e'*64,first_fetch_seconds=1.)
    models={}
    for arm in COUNTS:
        models[arm]=dict(arm=arm,parameters=COUNTS[arm],initial_parameter_sha256=spec['initial_parameter_sha256'][arm],
            cold_start_seconds=1.,training=timed(arm,20,4200,POLICY['windows']),stress=timed(arm,10,40,[40]),
            validation=dict(events=128000,seconds=10.,metric_seconds=1.,precision=precision(arm,'torch.float32')),
            inference={n:dict(batch=b,particles=128,warmup=w,steps=s,seconds=1.,precision=precision(arm,'torch.float32'))
                for n,b,w,s in [('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3)]},
            memory=dict(allocated=20*2**30,reserved=24*2**30,host=host))
    models['grammar']['io']=dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
        restart_seconds=1.,load_seconds=1.,weights_seconds=1.,weights_load_seconds=1.,restart_bytes=60000000,weights_bytes=10000000)
    models['grammar']['finite_file']=dict(passed=True,events=100000,file=dict(num_entries=100000),
        reader='native_finite_file_workers0',processing_seconds=10.,write_seconds=.1,read_seconds=.1,bytes=4800000)

    checks['math']=dict(passed=True,cases=[dict(n=n,kind=k) for n in (1,2,3,7,17,128)
        for k in ('random','tie','zero','comb')],inside_outside=True,brute_force=True,gradcheck=True,
        partition_gradient_marginals=True,alternate_contraction_order=True,maximum_value_ratio=.1,maximum_gradient_ratio=.1)
    checks['math']['independent_readout']=dict(passed=True,explicit_node_edge_pools=True,brute_marginal_readout=True,
        inside_outside_readout=True,maximum_output_ratio=.1,maximum_gradient_ratio=.1)
    checks['geometry']=dict(passed=True,backend_sha256=spec['backend_sha256'],native=dict(passed=True,cases=29,abi_bytes=53000,
        max_distance_calls=16129,heap_oracle_parity=True,thread_repeatability=True,capacity_errors=True,
        native_validation=True,corruption_cases=12),
        **{k:True for k in ('permutation','child_exchange','near_ties','duplicates','holes','immutable_outputs')})
    from part_ev_shower_grammar.native_packing_contract import PACKING_VERSION
    checks['geometry']['packing']=dict(passed=True,version=PACKING_VERSION,cases=[1,2,3,17,63,64,65,97,128],
        full_batch=512,exact_metadata=True,legacy_decoder_oracle=True,stable_reduction_order=True,
        unique_owners=True,three_bulk_banks=True,lazy_diagnostics=True,
        full_batch_timing=dict(native_call_seconds=.1,native_validation_seconds=.01,vectorized_packing_seconds=.05,
            legacy_decode_seconds=.2,legacy_packing_seconds=1.,events=512,particles=128))
    checks['overlap']=dict(passed=True,same_compiled_backend=True,backend_sha256=spec['backend_sha256'],
        two_forward_backward=True,scaffold_exact=True,output_ratio=.1,gradient_ratio=.1)
    for suffix,amp in [('fp32',False),('amp',True)]:
        checks.pop('tiles_'+suffix)
        checks['identity_'+suffix]=dict(passed=True,amp=amp,initial_exact=True,native_rng_exact=True,native_state_active=True,
            shared_gradient_tensors=len(spec['model_inventories']['control']),output_ratio=.1,gradient_ratio=.1,post_forward_state=identity,
            output_dtypes=dict(control='torch.float16' if amp else 'torch.float32',grammar='torch.float32',comparison='torch.float32'))
        checks['active_'+suffix]=dict(passed=True,amp=amp,independent_geometry_and_inside_outside=True,
            active_parameters=heads,gradient_tensors=len(names),maximum_output_ratio=.1,maximum_gradient_ratio=.1)
        calls={k:v for k,v in checks['boundaries_'+suffix]['native_calls'].items() if not k.startswith('mha')}
        checks['boundaries_'+suffix]=dict(passed=True,amp=amp,multiplicities=[1,2,3,4,16,17,63,64,65,97,128],
            native_calls=calls,two_forwards=True,backward_lifetimes=True,permutation=True,batch_isolation=True,exception_cleanup=True)
    checks['failure_detection']=dict(passed=True,pre_tanh_overflow_rejected=True,zero_output_no_bypass=True,
        rejected_before_backward=True,optimizer_not_advanced=True)
    for trial in checks['restart']['trials']:
        trial.update(validation_transaction=True,committed_checks=1)
        for i,row in enumerate(trial['updates']):row.update(scaffold_sha256='4'*64,probe_validated_checks=int(i>=3))
    checks['restart']['validation_transaction']=True
    from part_ev_shower_grammar.config import PROFILE_SCOPES
    checks['profile']=dict(passed=True,actual_native_backend=True,backward_included=True,finite_profiles=True,
        no_unbounded_handles=True,visible_forward_backward_flops=1000000,
        stages={n:dict(calls=2,cpu_us=10.,device_us=100.) for n in PROFILE_SCOPES},
        cases={n:dict(seconds=1.,started=4,completed=4,inflight=0,cpu_geometry_seconds=.2,wait_seconds=.1)
            for n in ('real','tie','comb','mixed')})
    models['grammar']['pathological']={k:timed('grammar',10,40,[40]) for k in ('tie','comb','mixed')}
    for m in models.values():
        for r in m['inference'].values():
            r['device_resident']=dict(kind='fixed_resident_scaffold_cuda_events_not_end_to_end',warmup=r['warmup'],steps=r['steps'],
                seconds=.5,wall_seconds=.6,includes_python_launch_gaps=True,excludes_geometry_and_metadata_copies=True)
    models['grammar']['io'].update(restart_write_samples=[.9,1.,.8],weight_write_samples=[.9,1.,.8])
    models['grammar']['finite_file'].update(sidecar_authenticated=True,sidecar_sha256='7'*64)
    for stress in models['grammar']['pathological'].values():
        stress['fp32_validation']=dict(batch=512,particles=128,warmup=1,steps=3,seconds=1.,precision=precision('grammar','torch.float32'))

    raw=P.hashed(dict(schema=SCHEMA,complete=True,campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],
        science_sha256=spec['science_sha256'],source_sha256=spec['source_sha256'],data_contents_sha256=spec['data_contents_sha256'],
        environment_sha256=P.digest(spec['environment']),parameters=COUNTS,seconds=4000.,models=models,checks=checks,
        storage=dict(probe_bytes=200000000,source_bytes=70000000,output_bytes=280000000),
        runtime=dict(platform='tigris',resources=PLATFORM,global_batch=512,tf32=False,cudnn_benchmark=False,
            gpu=dict(name='NVIDIA GH200',cuda_rng_state_bytes=16,total_memory=96*2**30))))
    return raw,spec,launch


@pytest.fixture(scope='module',autouse=True)
def explicit_local_diagnostic_backend():
    from part_ev_shower_grammar.backend import ACTIVE_BACKEND,OracleBackend
    token=ACTIVE_BACKEND.set(OracleBackend())
    yield
    ACTIVE_BACKEND.reset(token)


def test_complete_synthetic_admission_and_runtime_arithmetic(admitted):
    row,spec,launch=admitted;result=E.summarize(row,spec,launch)
    assert result['passed'],result
    assert not result['authorizes_training']
    assert result['recommendation']['train_compute_seconds']==100000
    assert result['recommendation']['write_seconds']==1153


@pytest.mark.parametrize('case',['checksum','missing_gate','false_gate','math_case','geometry','overlap','head_gradient',
    'native_bn','precision','fp32_output','stream','restart','scaffold','counter','skip','warmup','window','nan',
    'gpu_oom','host_oom','metric_oom','io_size','finite_reader','profile','missing_pathology','same_input',
    'walltime','extra_arm','learning','packing','packing_version','packing_timing','native_validation'])
def test_bad_evidence_cannot_authorize_production(case,admitted):
    row,spec,launch=deepcopy(admitted);m=row['models']['grammar'];c=row['checks']
    if case=='checksum':row['seconds']+=1
    elif case=='missing_gate':del c['overlap']
    elif case=='false_gate':c['learning']['passed']=False
    elif case=='math_case':c['math']['cases'].pop()
    elif case=='geometry':c['geometry']['near_ties']=False
    elif case=='packing':c['geometry']['packing']['exact_metadata']=False
    elif case=='packing_version':c['geometry']['packing']['version']='unchecked'
    elif case=='packing_timing':c['geometry']['packing']['full_batch_timing']['vectorized_packing_seconds']=-1.
    elif case=='native_validation':c['geometry']['native']['native_validation']=False
    elif case=='overlap':c['overlap']['scaffold_exact']=False
    elif case=='head_gradient':c['active_fp32']['maximum_gradient_ratio']=1.1
    elif case=='native_bn':c['identity_fp32']['post_forward_state']['batchnorm_errors'].popitem()
    elif case=='precision':m['training']['precision']['sensitive']['reverse']=['torch.float16']
    elif case=='fp32_output':m['training']['precision']['observed_activations']['mod.shower_grammar.output']='torch.float16'
    elif case=='stream':c['stream_replay']['splits']['train']['private_generator_exact']=False
    elif case=='restart':c['restart']['trials'][3]['max_tolerance_ratio']=1.01
    elif case=='scaffold':c['restart']['trials'][3]['updates'][4]['scaffold_sha256']='2'*64
    elif case=='counter':m['training']['attempts'][10]['lookahead']=9
    elif case=='skip':m['training']['attempts'][0]['skipped']=1
    elif case=='warmup':m['training']['warmup_history'].pop()
    elif case=='window':m['training']['windows'][0]['steps']=999
    elif case=='nan':m['training']['attempts'][0]['loss']=float('nan')
    elif case=='gpu_oom':m['memory']['reserved']=96*2**30
    elif case=='host_oom':m['memory']['host']['memory.events']['oom']=1
    elif case=='metric_oom':c['metrics']['host']['process_tree_hwm_sum']=128*2**30
    elif case=='io_size':m['io']['restart_bytes']=2**30
    elif case=='finite_reader':m['finite_file']['reader']='synthetic'
    elif case=='profile':c['profile']['stages'].pop('grammar.compress')
    elif case=='missing_pathology':m['pathological'].pop('comb')
    elif case=='same_input':m['training']['first_batch_sha256']='f'*64
    elif case=='walltime':launch['max_train_hours']=1
    elif case=='extra_arm':row['models']['extra']=m
    elif case=='learning':next(p for p in c['learning']['parameters'] if p['name'].endswith('output.weight'))['maximum_update']=0
    if case not in ('checksum','nan'):row['content_hash']=P.digest({k:v for k,v in row.items() if k!='content_hash'})
    result=E.summarize(row,spec,launch)
    assert not result['passed'] and not result['authorizes_training'] and result['failures']


def test_executed_cpu_mathematics_and_model_records_fit_admission_schema(admitted):
    from part_ev_shower_grammar import verification as V
    row,spec,launch=deepcopy(admitted)
    torch.set_num_threads(2)
    for key,fn in [('math',V.math_checks),('identity_fp32',V.identity),('active_fp32',V.active_parity),
                   ('boundaries_fp32',V.boundaries),('failure_detection',V.failures)]:
        row['checks'][key]=fn(torch.device('cpu'))
    row['content_hash']=P.digest({k:v for k,v in row.items() if k!='content_hash'})
    result=E.summarize(row,spec,launch)
    # Geometry, CUDA and timing records here remain explicitly synthetic.
    assert result['passed'],result
    assert not result['authorizes_training']


@pytest.mark.parametrize('suffix',['fp32','amp'])
@pytest.mark.parametrize('field',['control','grammar','comparison','missing'])
def test_identity_output_precision_evidence_is_required(suffix,field,admitted):
    row,spec,launch=deepcopy(admitted)
    identity=row['checks']['identity_'+suffix]
    if field=='missing':identity.pop('output_dtypes')
    else:identity['output_dtypes'][field]='torch.float64'
    row=P.hashed({k:v for k,v in row.items() if k!='content_hash'})
    result=E.summarize(row,spec,launch)
    assert not result['passed'] and not result['authorizes_training']
    assert any('output precision contract' in failure for failure in result['failures'])
