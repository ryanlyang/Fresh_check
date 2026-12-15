"""Explicit SYNTHETIC controller records; never measured GPU evidence."""
from copy import deepcopy
import pytest
import torch
from tests.test_part_ev_latent_forest_admission import synthetic_controller,witness
from tests._sporc_memory_fixture import attach,phase
from part_ev_latent_forest_sporc import evidence as E,protocol as P
from part_ev_latent_forest_sporc.config import SCHEMA,PLATFORM
from part_ev_latent_forest_sporc.model import build_model


@pytest.fixture(scope='module')
def distributed_controller(synthetic_controller):
    raw,spec,launch=deepcopy(synthetic_controller)
    launch.update(allocation_limit_hours=480,single_training_allocation=True)
    for key in ('model_inventories','linear_inventories','initial_parameter_sha256'):
        spec[key]['candidate']=spec[key].pop('forest')
    names=[p['name'] for p in spec['model_inventories']['candidate']]
    sync=[n for n,m in build_model().named_modules() if isinstance(m,torch.nn.SyncBatchNorm)]
    spec['environment']['constructor_compatibility']={'candidate':{'normalization':sync}}
    old=raw['checks']
    def precision(row,*,buckets=False,batch=None):
        row=deepcopy(row);row['gradient_buckets']=[2383690] if buckets else [];row['gradient_storage']={}
        if row['candidate']:
            if batch is not None:
                for records in row['shapes'].values():
                    for shapes in records.values():
                        for shape in shapes:
                            if shape and shape[0]==512:shape[0]=batch
            geometries=sorted({(b,n) for b,n,_ in row['shapes']['forward']['matrix']})
            row['native_shapes']=[list(s) for s in geometries]
            b,n=max(geometries,key=lambda s:s[0]*s[1]*s[1])
            row['native_largest']['forward']=dict(elements=b*128*n*n,shape=[b,128,n,n],operator='aten.zeros.default',
                dtype=row['expected_activation_dtype'],provenance='registered_native_module',module='mod.pair_embed',batch=b,particles=n)
            for w in row['native_largest'].values():w.update(batch=b,particles=n)
            for view in row['native_pair_views']:
                view.update(batch=b,particles=n,source_shape=[b,8,n,n],shape=[b*8,n,n],elements=b*8*n*n)
            for key in set(row['largest'])|set(row['native_largest']):
                values=[r[key] for r in (row['largest'],row['native_largest']) if key in r]
                largest=max(values,key=lambda w:w['elements'])
                row['whole_model_largest'][key]={k:deepcopy(largest[k]) for k in ('elements','shape','operator','dtype')}
        return row
    independent={k:deepcopy(old[k]) for k in ('math','identity_fp32','identity_amp','active_fp32','active_amp','execution')}
    independent['failures']=deepcopy(old['failure_detection'])
    for row in independent.values():
        if row.get('execution')=='gh200':row['execution']='actual_A100_local'
    checks={'independent':[dict(rank=i,device='SYNTHETIC A100 METADATA NOT MEASURED',checks=deepcopy(independent)) for i in (0,1)]}
    native=old['identity_fp32']
    checks['normalization']=[dict(rank=i,world_size=2,passed=True,unequal_population=[3,5],native_rng_exact=True,
        sync_modules=sync,post_forward_state=native['post_forward_state'],value=native['value'],native_gradients=native['gradients'],
        population_witnesses={k:witness(1e-4,1e-5) for k in ('value','input_gradient','weight_gradient','bias_gradient','running_mean','running_var')}) for i in (0,1)]
    for proof in checks['normalization']:
        proof['amp_identity']={k:deepcopy(proof[k]) for k in ('passed','native_rng_exact','sync_modules','post_forward_state','value','native_gradients')}
        proof['amp_identity']['amp']=True
    checks['gradients']=[dict(rank=i,world_size=2,passed=True,parameters=2383690,gradient_tensors=308,
        active_parameters=names,rank_multiplicities=[1,1 if i==0 else 9,17],cases=deepcopy(old['active_fp32']['cases'])) for i in (0,1)]
    checks['failures']=[dict(rank=i,world_size=2,passed=True,rejected=['empty','nonfinite','head_health'],coordinated_stop=True,
        coordinated_overflow=True,optimizer_exact=True,weights_exact=True,success_after=True,rank_local_io=True,
        initial_scale=65536.,final_scale=32768.,lookahead_before=1,lookahead_after=1) for i in (0,1)]
    for key in ('learning','restart','stream_replay','actual_model_continuation','profile'):checks[key]=[]
    for i in (0,1):
        learning=deepcopy(old['learning']);learning.update(rank=i,world_size=2,initial_growth_tracker=0)
        for row in learning['history']:row.update(global_loss=row['loss'],exposure_counts={'jets':20})
        learning['history'][0]['precision']=precision(learning['history'][0]['precision'],buckets=True)
        checks['learning'].append(learning)
        restart=deepcopy(old['restart']);restart.update(rank=i,world_size=2,root_validation_boundary=True)
        for trial in restart['trials']:
            for row in trial['updates']:row['growth_tracker']=row['attempt']
        checks['restart'].append(restart)
        stream=deepcopy(old['stream_replay']);stream.update(rank=i,world_size=2)
        for split,row in stream['splits'].items():row.update(passed=True,replayed=2,batch=256 if split=='train' else 512,workers=1 if split=='train' else 2)
        checks['stream_replay'].append(stream)
        boundary=stream['model_continuation'];boundary.update(rank=i,world_size=2,passed=True,updates=3)
        checks['actual_model_continuation'].append(boundary)
        checks['profile'].append(dict(old['profile'],rank=i,world_size=2,backward=True))
    checks['metrics']=deepcopy(old['metrics'])
    checks['software']=dict(old['retention'],transaction_points=old['retention']['validation_crash_points'],
        evaluation_rejections=['incomplete_population','wrong_checkpoint','changed_chunk'],duplicate_rejected=True,
        initial_phases=['prepare','benchmark','summary','dispatch'],unknown_no_retry=True)
    raw['checks']=checks
    def local_health(row,rank,*,mixed=False):
        row=deepcopy(row);start=rank*256
        counts=[(1,2,17,65,97,128)[i%6] if mixed else 128 for i in range(start,start+256)]
        row['population']=dict(events=256,valid_nodes=sum(counts),singletons=counts.count(1),valid_pairs=sum(n*(n-1) for n in counts))
        for group in ('health','summary'):
            for key,item in row[group].items():item['count']=sum(counts) if key=='q' else 2560 if key=='correction' else 256
        return row
    def timing(row,rank,arm,*,mixed=False):
        row=deepcopy(row);row.update(rank=rank,local_batch=256,elapsed_seconds=row['seconds']+.1)
        for update in row['warmup_history']+row['attempts']:update['exposure_counts']={'jets':512}
        row['health_samples']=[]
        if arm=='candidate':
            h=local_health(row['initial_health'],rank,mixed=mixed)
            row['health_samples']=[dict(attempt=i,diagnostics=deepcopy(h)) for i in [1]+list(range(1000,row['warmup']+row['measured_steps']+1,1000))]
        row['precision']=precision(row['precision'],buckets=arm=='candidate',batch=256)
        for window in row['windows']:window.update(allocated_after=2**30,reserved_after=2*2**30)
        return row
    raw['models']['candidate']=raw['models'].pop('forest')
    host=raw['memory']['host']
    for arm,model in raw['models'].items():
        model['arm']=arm
        for key in ('training','stress'):model[key]=[timing(model[key],i,arm) for i in (0,1)]
        model['validation']['precision']=precision(model['validation']['precision'])
        for inf in model['inference'].values():inf['precision']=precision(inf['precision'])
        model['memory']=[dict(rank=i,allocated=2**30,reserved=2*2**30,host=host) for i in (0,1)]
        model['freed_live_bytes']=[[100]*4 for _ in (0,1)]
        if arm=='candidate':
            model['pathological']=[{kind:dict(timing(row,i,arm,mixed=kind=='mixed_multiplicity'),full_state_restored=True,
                root_alpha_override=kind.startswith('root_alpha_')) for kind,row in model['adversarial'].items()} for i in (0,1)]
            io=model['io']
            for key,target in [('restart_seconds','restart_write_samples'),('load_seconds','restart_load_samples'),('weights_seconds','weight_write_samples'),('weights_load_seconds','weight_load_samples'),('restart_bytes','restart_byte_samples'),('weights_bytes','weight_byte_samples')]:io[target]=[io[key]]*3
            model['finite_file']['sidecar_authenticated']=True
        attach(model,'template',arm)
        if arm=='candidate':
            for trace in model['memory_trace']:
                index=next(i for i,p in enumerate(trace['phases']) if p['name']=='inference')
                trace['phases'][index:index]=[dict(phase('pathological.'+k+'.train'),seconds=6.) for k in model['pathological'][0]]
    raw.update(schema=SCHEMA,parameters={'control':2327462,'candidate':2383690},environment_sha256=P.digest(spec['environment']),
        runtime=dict(platform='sporc',resources=PLATFORM,world_size=2,global_batch=512,local_batch=256,tf32=False,cudnn_benchmark=False,
            gpu=dict(name='SYNTHETIC A100 METADATA NOT MEASURED',capability=[8,0],total_memory=40*2**30,cuda_rng_state_bytes=16)),
        verification_memory=[dict(allocated=2**30,reserved=2*2**30)]*2,memory=[dict(rank=i,host=host) for i in (0,1)],
        process_entry_seconds=.1,admission_audit_seconds=1.,admission_audit_operations=raw['admission_audit']['operations'])
    return P.hashed({k:v for k,v in raw.items() if k!='content_hash'}),spec,launch


def test_entire_synthetic_reducer_acceptance_path(distributed_controller):
    raw,spec,launch=distributed_controller;result=E.summarize(raw,spec,launch)
    assert result['passed'],result
    assert result['authorizes_training'] is False and result['recommendation']['segments']==1


@pytest.mark.parametrize('fault',['normalization','identity','active_amp','head','native','gradients','health','restart','stream','memory',
    'stress','restoration','buckets','predictions','completion','report_time','cost','sync_amp','math','joint','quota','population','event_timing'])
def test_resealed_tampering_never_authorizes_production(distributed_controller,fault):
    raw,spec,launch=deepcopy(distributed_controller);c=raw['checks'];m=raw['models']['candidate']
    if fault=='sync_amp':c['normalization'][1]['amp_identity']['native_rng_exact']=False
    if fault=='normalization':c['normalization'][1]['population_witnesses'].pop('input_gradient')
    if fault=='identity':c['independent'][0]['checks']['identity_amp']['native_rng_exact']=False
    if fault=='active_amp':c['independent'][1]['checks']['active_amp']['cases'][0]['gradients'][next(iter(c['independent'][1]['checks']['active_amp']['cases'][0]['gradients']))]['maximum_tolerance_ratio']=2.
    if fault in ('head','native'):
        row=c['learning'][0];row['active_parameters'].remove(next(n for n in row['active_parameters'] if n.startswith('mod.latent_forest.') is (fault=='head')))
    if fault=='gradients':c['gradients'][0]['cases'][0]['gradients'].pop(next(iter(c['gradients'][0]['cases'][0]['gradients'])))
    if fault=='health':m['training'][1]['health_samples'][0]['diagnostics']['health']['row_error']['maximum']=.01
    if fault=='restart':c['restart'][0]['trials'][1]['updates'][0]['skipped']=1
    if fault=='stream':c['stream_replay'][1]['splits']['train']['workers']=2
    if fault=='memory':m['memory_trace'][1]['phases'].pop()
    if fault=='stress':m['pathological'][0].pop('root_alpha_high')
    if fault=='restoration':m['pathological'][1]['duplicate_geometry']['full_state_restored']=False
    if fault=='buckets':m['training'][0]['precision']['gradient_buckets']=[]
    if fault=='predictions':c['software']['prediction_intent_recovery']=False
    if fault=='completion':c['software']['completion_rejections'].remove('step')
    if fault=='report_time':c['metrics']['seconds']=4000.
    if fault=='cost':launch['max_train_hours']=1
    if fault=='math':c['independent'][0]['checks']['math']['enumeration'][1]['operands']['q'][0]*=2
    if fault=='joint':m['training'][0]['precision']['sensitive']['recompute'].pop('joint')
    if fault=='quota':raw['storage']['remaining']['quota']['verified']=False
    if fault=='population':m['stress'][1]['health_samples'][0]['diagnostics']['population']['valid_nodes']-=1
    if fault=='event_timing':m['inference']['latency']['resident_cuda_event_seconds']=0.
    raw=P.hashed({k:v for k,v in raw.items() if k!='content_hash'})
    assert not E.summarize(raw,spec,launch)['passed']
