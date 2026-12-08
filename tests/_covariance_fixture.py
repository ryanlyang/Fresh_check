"""Explicitly synthetic controller fixtures, never GPU or JetClass evidence."""
from copy import deepcopy
from part_ev_covariance import quality,protocol as P
LABELS=('HToBB','HToCC','HToGG','HToWW2Q1L','HToWW4Q','TTBar','TTBarLep','WToQQ','ZToQQ','ZJetsToNuNu')

def physical(events,*,supported=True,constant=False):
    from part_ev_covariance.observations import COUNTERS,MAXIMA,MINIMA
    out={k:0 for k in COUNTERS};out.update({k:0. for k in MAXIMA+MINIMA})
    out.update(events=events,active=events if supported and not constant else 0,
        offdiagonal=events if supported and not constant else 0,zero_covariance=events if constant else 0,
        floor_dominated=events if constant else 0,trace_min=0. if constant else .5,trace_max=0. if constant else .5,
        neff_min=64.,neff_max=64.,alpha_min=.05+.45*32/95,alpha_max=.05+.45*32/95,
        offdiagonal_fraction_max=.5 if supported and not constant else 0.,
        entropy_min=.9,entropy_max=.9,floor_slack_min=.001)
    return out

def input_fixture():
    rows=[dict(name=n+'_000.root',path='/unit/train/'+n+'_000.root',num_entries=100000,
               size_bytes=100,mtime_ns=10) for n in LABELS]
    inventory=dict(splits={'train':dict(files=rows),'val':dict(files=[])})
    contents={r['path']:'f'*64 for r in rows};yaml='e'*64
    counts=dict.fromkeys(quality.COUNTERS,0)
    counts.update(events=10000,particles=30000,wrapped_padding_rows=1250000)
    fetch=dict(before_repair={n:dict(values=30000,nan=0,nonfinite=0) for n in quality.RAW_FIELDS},processed=counts)
    row=dict(schema='covariance_native_input_quality_v1',split='train',real_root_stream=True,
        loader='unchanged_native_loader_workers0_bounded_observer',batch=512,workers=0,
        files=[dict(r,sha256=contents[r['path']]) for r in rows],parent_inventory_sha256=P.digest(inventory),
        data_config_sha256=yaml,preprocessing=quality.expected_preprocessing(),
        fetches=[deepcopy(fetch),deepcopy(fetch)],observer_restored=True,
        scope='two 1% ranges from one file per class; bounded native-input sample, not independent observations')
    return row,inventory,contents,yaml

from functools import lru_cache

@lru_cache(maxsize=2)
def _math_fixture(small):
    import torch
    from part_ev_covariance.verification import math_checks
    torch.set_num_threads(1)
    return math_checks(torch.device('cpu'),small=small)

def math_fixture(small=True):return deepcopy(_math_fixture(small))

def prepared_fixture():
    q,inventory,contents,yaml=input_fixture()
    return dict(inventory=inventory,data_contents=contents,data_config_sha256=yaml,cpu_math=math_fixture(),
                input_quality=q,input_quality_sha256='d'*64)

def complete_admission_fixture():
    """Fully shaped synthetic raw records for controller tests, NOT GPU evidence."""
    import torch
    from part_ev_covariance import evidence as E
    from part_ev_covariance.config import (COUNTS,PLATFORM,IDENTITY_POLICY,POLICY,SCHEMA,
                                               SCIENCE,TASK,PARITY,recipe,science_hash)
    from part_ev_covariance.model import build_model,inventory as parameter_inventory
    from part_ev_state_compare.identity import state_inventory
    spec=prepared_fixture();spec.update(content_hash='a'*64,science_sha256=science_hash(),source_sha256='c'*64,
        data_contents_sha256=P.digest(spec['data_contents']),environment={'fixture':'controller_unit_only'},
        schema=SCHEMA,science=SCIENCE,parameters=COUNTS,tasks=[TASK],launch_sha256='2'*64,
        recipes={'ranger_full_v1':recipe()},policy=POLICY,parity=PARITY,identity_policy=IDENTITY_POLICY,
        authorizes_training=False)
    spec['model_inventories']={};spec['linear_inventories']={};spec['initial_parameter_sha256']={}
    for arm in COUNTS:
        model=build_model(arm)
        spec['model_inventories'][arm]=parameter_inventory(model)
        spec['linear_inventories'][arm]=sorted(n for n,m in model.named_modules()
                                             if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
        spec['initial_parameter_sha256'][arm]='1'*64
        if arm=='control':spec['identity_inventory']=state_inventory(model)
    launch=dict(content_hash='2'*64,source_sha256=spec['source_sha256'],
                max_train_hours=480,max_evaluate_hours=24)
    heads={r['name'] for r in spec['model_inventories']['covariance'] if r['name'].startswith('mod.covariance.')}
    states={r['name'] for r in spec['model_inventories']['covariance'] if '.state.' in r['name']}
    def precision(arm,dtype):
        result=dict(passed=True,expected_activation_dtype=dtype,parameter_dtypes=['torch.float32'],
            observed_activations={n:'torch.float32' if n in E.FP32_OUTPUTS else dtype for n in spec['linear_inventories'][arm]})
        if arm=='covariance':result['sensitive']=deepcopy(E.SENSITIVE)
        return result
    def history(count,first=1,start=0):
        return [dict(attempt=first+i,loss=2.,skipped=0,scale=128.,learning_rate=.001,
                     lookahead=(start+i+1)%6,gradient_norm=1.,covariance_health=physical(512)) for i in range(count)]
    checks={k:dict(passed=True) for k in E.CHECKS};checks['math']=math_fixture(small=False)
    inv=spec['identity_inventory'];stats=inv['batchnorm_running_stats']
    post=dict(policy=IDENTITY_POLICY,inventory=inv,exact_keys=sorted(set(inv['tensors'])-set(stats)),
              batchnorm_errors={k:dict(max_abs_error=0.,max_tolerance_ratio=0.,exact=True) for k in stats})
    for suffix,amp in (('fp32',False),('amp',True)):
        checks['identity_'+suffix].update(initial_exact=True,native_rng_exact=True,amp=amp,
            shared_gradient_tensors=len(spec['model_inventories']['control']),post_forward_state=post)
        checks['active_'+suffix].update(amp=amp,independent_finite_program=True,active_parameters=sorted(heads),
            native_state_parameters=sorted(states),native_bias_parameters=sorted(r['name'] for r in spec['model_inventories']['covariance'] if '.embed.heads.' in r['name']),gradient_tensors=len(spec['model_inventories']['covariance']),
            maximum_gradient_tolerance_ratio=0.)
        calls={'trimmer':1,'embed':1,'pairs':1,'fc':1}
        calls.update({f'block{i}':1 for i in range(8)});calls.update({f'class{i}':1 for i in range(2)})
        calls.update({f'mha{i}':1 for i in range(8)})
        checks['boundaries_'+suffix].update(amp=amp,multiplicities=[1,2,16,17,65,97,128],native_calls=calls,
            two_forwards=True,checkpoint_backward=True,permutation=True,batch_isolation_eval=True,exception_cleanup=True)
    checks['failure_detection'].update({k:True for k in ('invalid_neural','invalid_score','invalid_matrix','invalid_spd',
        'amp_skip_schedule','forward_failure_rejected_before_backward','optimizer_not_advanced')})
    checks['learning'].update(successful_updates=16,attempts=16,history=history(16),
        parameters=[dict(name=n,gradient_max=.1,maximum_update=.01) for n in sorted(heads)])
    updates=[dict(attempt=i+1,skipped=0,lookahead=(i+1)%6,scale=128.,lr=.001,
                  input_sha256='3'*64,loss=2.) for i in range(7)]
    checks['restart'].update(updates=7,full_state=True,validation_boundaries=1,actual_stream_replay_required=True,
        trials=[dict(trial=t,exact_restore=True,updates=deepcopy(updates),max_error=0.,max_tolerance_ratio=0.)
                for t in ('uninterrupted','repeat','disk','resumed')])
    replay=dict(passed=True,replayed=2,workers=2,batch=512,private_generator_exact=True,
                next_input_sha256='4'*64,reference_input_sha256='4'*64)
    checks['stream_replay'].update(real_root_stream=True,splits={s:deepcopy(replay) for s in ('train','val')},
        model_continuation=dict(passed=True,updates=3,replayed=3,full_state=True,exact_restore=True,
            private_generator_exact=True,first_input_sha256='4'*64,reference_input_sha256='4'*64,
            max_error=0.,max_tolerance_ratio=0.))
    checks['adversarial_stress'].update(events=512,particles=128,
        cases=[dict(kind=k,covariance_health=physical(512,supported=k!='isotropic',constant=k=='constant'),
            loss=2.,skipped=0,scope='full_native_model_declared_projected_pattern_not_projection_gradient_evidence',
            memory=dict(allocated=2*2**30,reserved=3*2**30,
                host=dict(process_tree_hwm_sum=256*2**20,process_tree_rss=128*2**20)))
            for k in ('rank_one','isotropic','constant','floor_dominated','maximal_trace')])
    checks['retention'].update(two_generations=True,atomic_pointer=True,orphan_reconciled=True,
        validation_selection_transaction=True,completion_idempotent=True,
        validation_crash_points=['before_payload','after_payload','before_pointer','after_pointer','after_reclaim'])
    scopes={'native','covariance.view','covariance.scorer','covariance.masses','covariance.centering_gram',
        'covariance.shrink_normalize','covariance.root_segment_0','covariance.root_segment_1',
        'covariance.root_segment_2','covariance.root_segment_3','covariance.matrix_health',
        'covariance.svec_encode','covariance.fusion','backward','optimizer'}
    checks['profile'].update(stages={s:dict(calls=1,cpu_us=1.,device_us=1.) for s in scopes},
        visible_forward_backward_flops=1,fp64_row_bank_bytes=512*128*32*8,fp64_matrix_bytes=512*32*32*8,
        naive_iteration_triples_bytes=512*32*32*8*3*12,checkpoint_boundary_bytes=512*32*32*8*2*4,
        root_forward_macs=512*32**3*36,gram_forward_macs=512*128*32**2,residual_forward_macs=512*32**3*2)
    host=dict(process_tree_hwm_sum=256*2**20,process_tree_rss=128*2**20)
    checks['metrics'].update(events=5000000,seconds=30.,host=host,isolated_cpu_process=True)
    models={}
    for arm in COUNTS:
        def timed(warm,steps,windows):
            return dict(warmup=warm,measured_steps=steps,global_batch=512,initial_lookahead=0,initial_scale=128.,
                warmup_history=history(warm),measured_initial_lookahead=warm%6,measured_initial_scale=128.,
                attempts=history(steps,first=warm+1,start=warm%6),skips=0,final_lookahead=(warm+steps)%6,final_scale=128.,
                windows=[dict(steps=n,seconds=n*.5,host=host) for n in windows],seconds=steps*.5,
                elapsed_seconds=steps*.5+1,first_batch_sha256='5'*64,first_fetch_seconds=.1,
                precision=precision(arm,'torch.float16'))
        models[arm]=dict(arm=arm,parameters=COUNTS[arm],initial_parameter_sha256=spec['initial_parameter_sha256'][arm],
            cold_start_seconds=10.,training=timed(20,4200,POLICY['windows']),stress=timed(10,40,[40]),
            validation=dict(events=128000,seconds=100.,metric_seconds=1.,precision=precision(arm,'torch.float32'),covariance_health=physical(128000)),
            inference={n:dict(batch=b,particles=128,warmup=w,steps=s,seconds=10.,precision=precision(arm,'torch.float32'))
                       for n,b,w,s in (('throughput',256,10,20),('latency',1,10,100),('full_validation',512,1,3))},
            memory=dict(allocated=2*2**30,reserved=3*2**30,settled_live_allocated=[2**30]*4,host=host))
    models['covariance'].update(io=dict(passed=True,exact_complete_roundtrip=True,strict_whole_model=True,
        restart_seconds=.2,load_seconds=.2,weights_seconds=.1,weights_load_seconds=.1,
        restart_write_samples=[.2,.18,.19],weights_write_samples=[.1,.08,.09],
        restart_bytes=24*COUNTS['covariance'],weights_bytes=8*COUNTS['covariance']),
        finite_file=dict(passed=True,events=100000,file=dict(num_entries=100000),reader='native_finite_file_workers0',
                         processing_seconds=80.,write_seconds=.1,read_seconds=.1,bytes=100000*48,covariance_health=physical(100000)))
    row=P.hashed(dict(schema=E.SCHEMA,complete=True,campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],
        science_sha256=spec['science_sha256'],source_sha256=spec['source_sha256'],
        data_contents_sha256=spec['data_contents_sha256'],environment_sha256=P.digest(spec['environment']),
        parameters=COUNTS,input_quality_sha256=spec['input_quality_sha256'],job_id='602',seconds=6000.,
        storage=dict(probe_bytes=2**20,source_bytes=2**20,output_bytes=3*2**20),
        runtime=dict(platform='tigris',resources=PLATFORM,global_batch=512,tf32=False,cudnn_benchmark=False,
                     gpu=dict(name='GH200 UNIT FIXTURE NOT A MEASUREMENT',cuda_rng_state_bytes=16,total_memory=96*2**30)),
        checks=checks,models=models,fixture='controller_unit_only_no_GPU_claim'))
    return row,spec,launch
