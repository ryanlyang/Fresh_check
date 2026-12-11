"""Synthetic guard fixtures only: never evidence of actual GPU performance."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import pytest
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc.config import REGISTRY,SCHEMA
from part_ev_readouts_sporc.artifacts import hashed,digest
from part_ev_readouts_sporc.population import empty_counts
from part_ev_frontier_sporc.memory_policy import POLICY as MEMORY_POLICY
from tests._sporc_memory_fixture import attach as attach_memory


def population(n):return dict(empty_counts(),jets=n)


@pytest.fixture(scope='module',params=REGISTRY)
def admitted(request):
    method=request.param;ctx=Context(method);cfg=ctx.config
    from importlib import import_module
    fixture=import_module('tests._'+{'origin':'origin_tracking','radiation':'radiation','covariance':'covariance'}[method]+'_fixture')
    native,spec,launch=fixture.complete_admission_fixture()
    if method=='origin':spec['input_quality']=spec['measurement_audit']['input_quality'];spec['input_quality_sha256']='d'*64
    keys=['input_quality','input_quality_sha256','cpu_math']
    if method=='origin':keys+=['measurement_contract_sha256','measurement_audit','measurement_audit_sha256']
    spec['prepared_evidence_sha256']=digest({k:spec[k] for k in keys})
    def health(n):
        if method=='origin':return None
        if method=='covariance':return fixture.physical(n)
        return dict(events=n,input_lifts=0,composite_lifts=0,direction_failures=0,active_axes=4*n,supported_pairs=6*n)
    def population(n):return dict(jets=n,method=method,health=health(n))
    if method in ('radiation','covariance'):
        stress=native['checks']['adversarial_stress'];stress['events']=256
        for case in stress['cases']:
            key='physics' if method=='radiation' else 'covariance_health'
            h=case[key]
            if method=='radiation':
                for k in h:h[k]//=2
            else:
                from part_ev_covariance.observations import COUNTERS
                for k in COUNTERS:h[k]//=2
    source_spec=deepcopy(spec)
    spec=deepcopy(spec);spec['native_proof_spec']=source_spec
    for name in ('model_inventories','linear_inventories','initial_parameter_sha256'):
        spec[name]={'control':spec[name]['control'],'candidate':spec[name][cfg.source_arm]}
    row=deepcopy(native)
    row.update(prepared_evidence_sha256=spec['prepared_evidence_sha256'],schema=SCHEMA,method=method,science_sha256=cfg.science_hash(),parameters=cfg.COUNTS)
    row['runtime']=dict(platform='sporc',resources=cfg.RESOURCES,world_size=2,global_batch=512,tf32=False,cudnn_benchmark=False,
        memory_lifecycle=deepcopy(MEMORY_POLICY),nccl_environment={'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1'},gpu=dict(name='NVIDIA A100-PCIE-40GB',driver='fixture',capability=[8,0],
            cuda_rng_state_bytes=16,total_memory=40*2**30))
    host=dict(process_tree_hwm_sum=2**30,process_tree_rss=2**30,**{'memory.events':{'oom':0,'oom_kill':0}})
    row['verification_memory']=[dict(rank=i,allocated=2**30,reserved=2*2**30,host=deepcopy(host)) for i in range(2)]
    def timing(value):
        results=[]
        for rank in range(2):
            record=deepcopy(value);record.update(rank=rank,local_batch=256)
            for r in record['warmup_history']+record['attempts']:r.update(physical_counts=population(512),local_health=health(256))
            for w in record['windows']:w.update(allocated_after=2**30,reserved_after=2*2**30,host=deepcopy(host))
            results.append(record)
        return results
    row['models']={}
    for arm in ('control','candidate'):
        m=deepcopy(native['models']['control' if arm=='control' else cfg.source_arm]);m['arm']=arm
        m['training']=timing(m['training']);m['stress']=timing(m['stress'])
        m['memory']=deepcopy(row['verification_memory']);m['validation']['physical_counts']=population(128000)
        m['pathological']=[{k:timing(v)[rank] for k,v in m.get('pathological',{}).items()} for rank in range(2)]
        if arm=='candidate':
            io=m['io'];io.update(restart_write_samples=[.9,1.,.8],weight_write_samples=[.9,1.,.8],restart_seconds=1.,weights_seconds=1.)
            m['finite_file'].update(sidecar_authenticated=True,sidecar_sha256='7'*64,physical_counts=population(100000))
        attach_memory(m,method,arm)
        row['models'][arm]=m
    names=[r['name'] for r in spec['model_inventories']['candidate']]
    heads=[n for n in names if ctx.model.head_key(n)]
    c={}
    c['native']=[dict(rank=i,device='NVIDIA A100',normalization='local_native_BatchNorm',seconds=100.,checks=deepcopy(native['checks'])) for i in range(2)]
    identity=dict(policy=cfg.source.IDENTITY_POLICY,inventory=spec['identity_inventory'],
        exact_keys=sorted(set(spec['identity_inventory']['tensors'])-set(spec['identity_inventory']['batchnorm_running_stats'])),
        batchnorm_errors={n:dict(max_abs_error=0.,max_tolerance_ratio=0.,exact=True) for n in spec['identity_inventory']['batchnorm_running_stats']})
    for suffix,amp in (('fp32',False),('amp',True)):
        dtype='torch.float16' if amp else 'torch.float32'
        c['identity_'+suffix]=[dict(passed=True,rank=i,amp=amp,world_size=2,normalization='SyncBatchNorm',fixed_restored_trials=True,retries=0,
            optimizer_steps=0,maximum_ratio=0.,shared_gradients=len(spec['model_inventories']['control']),control_dtype=dtype,
            candidate_dtype='torch.float32' if method in ('origin','radiation','covariance') else dtype,native_rng_exact=True,
            post_forward_states=[deepcopy(identity) for _ in range(4)]) for i in range(2)]
    c['distributed']=[dict(passed=True,rank=i,world_size=2,normalization='SyncBatchNorm',manual_gradient_average=True,find_unused_parameters=False,
        maximum_ratio=0.,active_parameters=heads,rank_multiplicities=([1,1,17] if i==0 else [1,9,17])) for i in range(2)]
    c['failures']=[dict(passed=True,rank=i,world_size=2,invalid_inputs=True,rank_local_io=True,rank_local_head=True,coordinated_overflow=True,
        parameters_and_optimizer_unchanged_on_skip=True,success_after=True,coordinated_stop=True) for i in range(2)]
    c['learning']=[dict(passed=True,rank=i,world_size=2,successful_updates=16,attempts=16,history=[dict(skipped=0)]*16,
        parameters=[dict(name=n,gradient_max=.01,maximum_update=.001) for n in heads]) for i in range(2)]
    trials=[dict(trial=t,exact_restore=True,validation_transaction=True,max_error=0.,max_tolerance_ratio=0.,updates=[
        dict(attempt=i+1,loss=2.,skipped=0,lookahead=i%6,scale=128.,input_sha256='e'*64,validated_checks=int(i>=3)) for i in range(7)])
        for t in ('uninterrupted','repeat','disk','resumed')]
    c['restart']=[dict(passed=True,rank=i,world_size=2,updates=7,full_state=True,validation_transaction=True,
        diagnostic_validation_interval=4,production_interval_unchanged=20000,trials=deepcopy(trials),memory_lifecycle=deepcopy(MEMORY_POLICY)) for i in range(2)]
    c['stream_replay']=[dict(passed=True,rank=i,world_size=2,real_root_stream=True,splits={s:dict(passed=True,replayed=2,
        private_generator_exact=True,next_input_sha256='e'*64,reference_input_sha256='e'*64,batch=256 if s=='train' else 512,
        workers=1 if s=='train' else 2) for s in ('train','val')}) for i in range(2)]
    c['actual_model_continuation']=[dict(passed=True,rank=i,world_size=2,updates=3,replayed=3,full_state=True,
        exact_restore=True,private_generator_exact=True,first_input_sha256='e'*64,reference_input_sha256='e'*64,max_error=0.,max_tolerance_ratio=0.) for i in range(2)]
    if method=='covariance':
        from part_ev_readouts_sporc.covariance_continuation import POLICY as continuation_policy,population_pair
        for proof in c['actual_model_continuation']:
            populations=dict(physical_train=population_pair(population(3072),population(3072)),
                             physical_validation=population_pair(empty_counts(),empty_counts()))
            proof['trajectory_health']=dict(policy=deepcopy(continuation_policy),world_size=2,
                attempted_updates=6,validation_checks=0,populations=populations)
            c['native'][proof['rank']]['checks']['stream_replay']['model_continuation']=deepcopy(proof)
    c['profile']=[dict(passed=True,rank=i,world_size=2,backward=True,stages={n:dict(calls=1,cpu_us=1.,device_us=1.)
        for n in ('sporc.forward','sporc.backward','sporc.optimizer')},visible_forward_backward_flops=1,excluded_operations=['fixture']) for i in range(2)]
    if method=='radiation':
        from tests._radiation_fixture import proxy_fixture
        c['proxy_preflight']=[dict(proxy_fixture(),rank=i,device='cuda:'+str(i)) for i in range(2)]
    row['checks']=c
    return ctx,hashed({k:v for k,v in row.items() if k!='content_hash'}),spec,launch


def test_full_synthetic_evidence_is_admitted_but_not_training_authority(admitted):
    ctx,row,spec,launch=admitted;result=ctx.evidence.summarize(row,spec,launch)
    assert result['passed'],result
    assert result['authorizes_training'] is False and result['recommendation']['train_hours']==ctx.config.ALLOCATION['train_hours']
    assert result['recommendation']['estimated_total_train_hours']>0


def test_honest_total_can_exceed_eight_and_twenty_days_without_shortening_schedule(admitted):
    ctx,row,spec,launch=admitted;row=deepcopy(row)
    for rank in row['models']['candidate']['training']:
        for w in rank['windows']:w['seconds']*=30
        rank['seconds']*=30;rank['elapsed_seconds']*=30
    attach_memory(row['models']['candidate'],ctx.config.method,'candidate')
    row=hashed({k:v for k,v in row.items() if k!='content_hash'})
    result=ctx.evidence.summarize(row,spec,launch)
    assert result['passed'],result
    rec=result['recommendation'];assert rec['train_hours']==ctx.config.ALLOCATION['train_hours'] and rec['estimated_total_train_hours']>480
    assert rec['estimated_allocations_no_replay']>=3 and rec['total_estimate_includes_replay'] is False
    import math
    total=rec['margin']*(rec['train_compute_seconds']+rec['validation_seconds']+rec['write_seconds']+rec['cold_start_seconds'])
    usable=ctx.config.ALLOCATION['train_hours']*3600-ctx.config.ALLOCATION['shutdown_margin_seconds']
    assert rec['estimated_allocations_no_replay']==max(1,math.ceil(total/usable))
    assert rec['requires_continuation_expected'] is True


@pytest.mark.parametrize('case',('checksum','rank','dtype','native','world','gradient','restart','rng','cursor','stream','root_model',
    'skip','counter','gpu_oom','host_oom','missing_peak','allocation_growth','full_batch','precision','io','finite','profile','unsupported'))
def test_bad_raw_evidence_cannot_dispatch(case,admitted):
    ctx,row,spec,launch=admitted;row=deepcopy(row);c=row['checks'];m=row['models']['candidate']
    if case=='checksum':row['seconds']+=1
    elif case=='rank':m['training'][1]['rank']=0
    elif case=='dtype':c['identity_amp'][0]['control_dtype']='torch.float32'
    elif case=='native':c['native'][1]['checks']['math']['passed']=False
    elif case=='world':row['runtime']['world_size']=1
    elif case=='gradient':c['distributed'][0]['active_parameters'].pop()
    elif case=='restart':c['restart'][0]['trials'][2]['max_tolerance_ratio']=1.01
    elif case=='rng':c['identity_fp32'][0]['native_rng_exact']=False
    elif case=='cursor':c['restart'][1]['trials'][3]['updates'][5]['validated_checks']=0
    elif case=='stream':c['stream_replay'][0]['splits']['train']['batch']=512
    elif case=='root_model':c['actual_model_continuation'][1]['first_input_sha256']='f'*64
    elif case=='skip':m['training'][0]['attempts'][10]['skipped']=1
    elif case=='counter':m['training'][1]['attempts'][10]['lookahead']=9
    elif case=='gpu_oom':m['memory'][0]['reserved']=40*2**30
    elif case=='host_oom':m['memory'][1]['host']['memory.events']['oom']=1
    elif case=='missing_peak':del row['verification_memory']
    elif case=='allocation_growth':m['training'][0]['windows'][-1]['allocated_after']+=65*2**20
    elif case=='full_batch':m['training'][1]['local_batch']=512
    elif case=='precision':m['training'][0]['precision']['observed_activations'].popitem()
    elif case=='io':m['io']['restart_bytes']=2**30
    elif case=='finite':m['finite_file']['events']=99999
    elif case=='profile':del c['profile'][0]['stages']['sporc.backward']
    elif case=='unsupported':m['validation']['physical_counts']['jets']-=1
    if case!='checksum':row=hashed({k:v for k,v in row.items() if k!='content_hash'})
    assert not ctx.evidence.summarize(row,spec,launch)['passed'],case


@pytest.mark.parametrize('fault',('missing','policy','population','invalid_health','event_counter','unrecorded_change','nested','optimizer'))
def test_covariance_new_health_evidence_is_mandatory_and_reconstructed(fault,admitted):
    ctx,row,spec,launch=admitted
    if ctx.config.method!='covariance':pytest.skip('Covariance-only comparison policy')
    row=deepcopy(row);proof=row['checks']['actual_model_continuation'][0]
    if fault=='missing':del proof['trajectory_health']
    elif fault=='policy':proof['trajectory_health']['policy']['version']='old_or_invented'
    elif fault=='population':
        for key in ('actual','reference'):
            p=proof['trajectory_health']['populations']['physical_train'][key];p['jets']-=1;p['health']['events']-=1
    elif fault=='invalid_health':proof['trajectory_health']['populations']['physical_train']['actual']['health']['root_residual_max']=1e-8
    elif fault=='event_counter':proof['trajectory_health']['populations']['physical_train']['actual']['health']['singletons']+=1
    elif fault=='unrecorded_change':proof['trajectory_health']['populations']['physical_train']['actual']['health']['projection_saturated']+=1
    elif fault=='nested':proof['trajectory_health']['populations']['physical_train']['actual']['health']['correction_max']=.1
    elif fault=='optimizer':proof['max_tolerance_ratio']=1.3368
    # Bind both copies except when intentionally testing disagreement. The raw
    # health validator must still reject, rather than only relying on this copy.
    if fault!='nested':row['checks']['native'][0]['checks']['stream_replay']['model_continuation']=deepcopy(proof)
    row=hashed({k:v for k,v in row.items() if k!='content_hash'})
    assert not ctx.evidence.summarize(row,spec,launch)['passed']
