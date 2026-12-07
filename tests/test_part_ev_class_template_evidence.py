"""Synthetic evidence exercises admission, NOT a substitute for remote evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_class_template import evidence as E,protocol as P
from part_ev_class_template.config import COUNTS,SCHEMA,PLATFORM,POLICY,IDENTITY_POLICY
from part_ev_class_template.model import build_model,inventory
from part_ev_state_compare.identity import state_inventory


@pytest.fixture(scope='module')
def admitted():
    control=build_model('control');candidate=build_model()
    spec=dict(content_hash='c'*64,science_sha256='s'*64,source_sha256='f'*64,
        data_contents_sha256='d'*64,environment={'fixture':'not measured'},
        model_inventories={a:inventory(m) for a,m in [('control',control),('template',candidate)]},
        linear_inventories={a:sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
            for a,model in [('control',control),('template',candidate)]},
        identity_inventory=state_inventory(control),initial_parameter_sha256={'control':'a'*64,'template':'b'*64})
    launch=dict(content_hash='l'*64,max_train_hours=480,max_evaluate_hours=24)
    names=[r['name'] for r in spec['model_inventories']['template']]
    heads=[n for n in names if n.startswith('mod.class_template.')]
    states=[n for n in names if '.state.' in n]
    identity=dict(policy=IDENTITY_POLICY,inventory=spec['identity_inventory'],
        exact_keys=sorted(set(spec['identity_inventory']['tensors'])-set(spec['identity_inventory']['batchnorm_running_stats'])),
        batchnorm_errors={n:dict(max_abs_error=0.,max_tolerance_ratio=0.,exact=True)
            for n in spec['identity_inventory']['batchnorm_running_stats']})
    checks=dict(math=dict(passed=True,cases=[dict(n=n,kind=k) for n in (1,2,3,7,17,128)
        for k in ('random','identical','zero','opposite')],gradcheck=True,
        independent_primal_scaling=True,constrained_primal_shapes=[[2,2],[3,3]],
        explicit_summaries=True,kl_gap_identity=True,collision_budget=True,constant_cost=True,
        maximum_fit_tolerance_ratio=.1,maximum_convergence_error=1e-5,maximum_gradient_error=1e-12))
    for suffix,amp in [('fp32',False),('amp',True)]:
        checks['identity_'+suffix]=dict(passed=True,amp=amp,initial_exact=True,native_rng_exact=True,
            shared_gradient_tensors=len(spec['model_inventories']['control']),post_forward_state=identity)
        checks['active_'+suffix]=dict(passed=True,amp=amp,independent_primal_scaling=True,active_parameters=heads,
            native_state_parameters=states,gradient_tensors=len(names),maximum_gradient_tolerance_ratio=.1)
        calls=dict(trimmer=1,embed=1,pairs=1,fc=1)
        calls.update({f'block{i}':1 for i in range(8)});calls.update({f'mha{i}':1 for i in range(8)})
        calls.update({f'class{i}':1 for i in range(2)})
        checks['boundaries_'+suffix]=dict(passed=True,amp=amp,multiplicities=[1,2,16,17,65,97,128],
            native_calls=calls,two_forwards=True,checkpoint_backward=True,permutation=True,
            batch_isolation_eval=True,exception_cleanup=True)
    checks['failure_detection']=dict(passed=True,invalid_mass=True,invalid_atom=True,
        invalid_marginal_full_model=True,amp_skip_schedule=True,
        solver_failure_rejected_before_backward=True,optimizer_not_advanced=True)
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
    checks['stream_replay']['model_continuation']=dict(passed=True,updates=3,replayed=3,full_state=True,
        exact_restore=True,private_generator_exact=True,first_input_sha256='a'*64,reference_input_sha256='a'*64)
    checks['retention']=dict(passed=True,two_generations=True,atomic_pointer=True,orphan_reconciled=True)
    checks['retention'].update(validation_selection_transaction=True,completion_idempotent=True,
        validation_crash_points=['before_payload','after_payload','before_pointer','after_pointer','after_reclaim'])
    scopes={'native','template.views_masses','template.independent','template.matching',
        'template.solver.row','template.solver.column','template.summaries','template.scoring','backward','optimizer'}
    checks['profile']=dict(passed=True,stages={n:dict(calls=2,cpu_us=10.,device_us=100.) for n in scopes},
        visible_forward_backward_flops=1000000,full_capacity_logsumexp_input_visits=1509949440,
        full_capacity_plan_bytes=23592960)
    host=dict(process_tree_hwm_sum=1024**3,process_tree_rss=1024**3,**{'memory.events':{'oom':0,'oom_kill':0}})
    checks['metrics']=dict(passed=True,events=5000000,seconds=60.,host=host,isolated_cpu_process=True)
    def precision(arm,dtype):
        return dict(passed=True,expected_activation_dtype=dtype,parameter_dtypes=['torch.float32'],
            observed_activations={n:'torch.float32' if n in E.FP32_OUTPUTS else dtype for n in spec['linear_inventories'][arm]},
            sensitive={n:['torch.float32'] for n in E.SENSITIVE} if arm=='template' else {})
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
    models['template']['io']=dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
        restart_seconds=1.,load_seconds=1.,weights_seconds=1.,weights_load_seconds=1.,restart_bytes=60000000,weights_bytes=10000000)
    models['template']['finite_file']=dict(passed=True,events=100000,file=dict(num_entries=100000),
        reader='native_finite_file_workers0',processing_seconds=10.,write_seconds=.1,read_seconds=.1,bytes=4800000)
    raw=P.hashed(dict(schema=SCHEMA,complete=True,campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],
        science_sha256=spec['science_sha256'],source_sha256=spec['source_sha256'],data_contents_sha256=spec['data_contents_sha256'],
        environment_sha256=P.digest(spec['environment']),parameters=COUNTS,seconds=4000.,models=models,checks=checks,
        storage=dict(probe_bytes=200000000,source_bytes=70000000,output_bytes=280000000),
        runtime=dict(platform='tigris',resources=PLATFORM,global_batch=512,tf32=False,cudnn_benchmark=False,
            gpu=dict(name='NVIDIA GH200',cuda_rng_state_bytes=16,total_memory=96*2**30))))
    return raw,spec,launch


def test_complete_semantic_evidence_and_projection(admitted):
    row,spec,launch=admitted;summary=E.summarize(row,spec,launch)
    assert summary['passed'],summary
    assert summary['authorizes_training'] is False
    assert summary['recommendation']['train_compute_seconds']==100000
    assert summary['recommendation']['write_seconds']==1153


@pytest.mark.parametrize('case',['checksum','false_gate','missing_gate','deleted_case','native_bn','native_gradient',
    'gradient_bound','missing_precision','fit_precision','amp_policy','stream','restart','counter','skip','warmup',
    'window','nan','gpu_oom','host_oom','metric_oom','io_size','finite_reader','profile','same_input','over_limit','extra_arm',
    'root_model','validation_transaction','convergence','collision','overflow'])
def test_invalid_evidence_never_authorizes(case,admitted):
    original,spec,launch=admitted;row=deepcopy(original);launch=deepcopy(launch)
    m=row['models']['template'];checks=row['checks']
    if case=='checksum':row['seconds']+=1
    elif case=='false_gate':checks['learning']['passed']=False
    elif case=='missing_gate':del checks['restart']
    elif case=='deleted_case':checks['math']['cases'].pop()
    elif case=='native_bn':checks['identity_fp32']['post_forward_state']['batchnorm_errors'].popitem()
    elif case=='native_gradient':checks['active_amp']['native_state_parameters'].pop()
    elif case=='gradient_bound':checks['active_fp32']['maximum_gradient_tolerance_ratio']=1.01
    elif case=='missing_precision':m['validation']['precision']['observed_activations'].popitem()
    elif case=='fit_precision':m['training']['precision']['sensitive']['solver']=['torch.float16']
    elif case=='amp_policy':m['training']['precision']['observed_activations'][next(iter(E.FP32_OUTPUTS))]='torch.float16'
    elif case=='stream':checks['stream_replay']['splits']['train']['private_generator_exact']=False
    elif case=='restart':checks['restart']['trials'][3]['max_tolerance_ratio']=1.01
    elif case=='counter':m['training']['attempts'][10]['lookahead']=9
    elif case=='skip':m['training']['attempts'][0]['skipped']=1
    elif case=='warmup':m['training']['warmup_history'].pop()
    elif case=='window':m['training']['windows'][0]['steps']=999
    elif case=='nan':m['training']['attempts'][0]['loss']=float('nan')
    elif case=='gpu_oom':m['memory']['reserved']=96*2**30
    elif case=='host_oom':m['memory']['host']['memory.events']['oom']=1
    elif case=='metric_oom':checks['metrics']['host']['process_tree_hwm_sum']=128*2**30
    elif case=='io_size':m['io']['restart_bytes']=2**30
    elif case=='finite_reader':m['finite_file']['reader']='synthetic'
    elif case=='profile':checks['profile']['stages'].pop('template.summaries')
    elif case=='same_input':m['training']['first_batch_sha256']='f'*64
    elif case=='over_limit':launch['max_train_hours']=1
    elif case=='extra_arm':row['models']['extra']=m
    elif case=='root_model':checks['stream_replay']['model_continuation']['exact_restore']=False
    elif case=='validation_transaction':checks['retention']['validation_selection_transaction']=False
    elif case=='convergence':checks['math']['maximum_convergence_error']=.1
    elif case=='collision':checks['math']['collision_budget']=False
    elif case=='overflow':checks['failure_detection']['amp_skip_schedule']=False
    if case not in ('checksum','nan'):
        row['content_hash']=P.digest({k:v for k,v in row.items() if k!='content_hash'})
    result=E.summarize(row,spec,launch)
    assert result['passed'] is False and result['authorizes_training'] is False
    assert result['failures']
