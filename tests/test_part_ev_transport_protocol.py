import copy
from types import SimpleNamespace
import pytest
from tests.tigris_identity_fixtures import inventory as identity_inventory,post_forward,transport_repeat
from part_ev_transport import protocol as P
from part_ev_transport.config import *
from part_ev_transport.evidence import validate
from part_ev_transport.diagnostics import expected_scopes
from part_ev_transport.precision import EXCEPTIONS,SENSITIVE
EXCEPTION=sorted(EXCEPTIONS)[0]

def precision(dtype,arm):
    activations={'native.linear':dtype};sensitive={}
    if arm=='transport':
        activations.update({n:'torch.float32' for n in EXCEPTIONS})
        sensitive={n:['torch.float32'] for n in SENSITIVE}
        for n in ('native_P0','mixed_native','dropout'):sensitive[n]=[dtype]
    return dict(passed=True,parameter_dtypes=['torch.float32'],expected_activation_dtype=dtype,
        observed_activations=activations,sensitive=sensitive,fp32_exceptions=sorted(EXCEPTIONS))

def evidence():
    record=dict(name='validation.root',num_entries=100000)
    spec=dict(content_hash='campaign',model_inventories={a:{'x':{},'y':{}} for a in COUNTS},
        inventory={'splits':{'val':{'files':[record]}}},initial_parameter_sha256={a:'a'*64 for a in COUNTS})
    spec['identity_inventory']=identity_inventory()
    runtime=dict(platform='tigris',resources=PLATFORMS['tigris'],global_batch=512,tf32=False,
        cudnn_benchmark=False,nccl_environment={},gpu=dict(name='NVIDIA GH200',total_memory=100*2**30,
            driver='fixture',capability=[9,0],cuda_rng_state_bytes=16))
    models=[]
    for arm in COUNTS:
        def attempts(n,start=0):return [dict(attempt=i+1,loss=1.,skipped=0,scale=8192.,lookahead=(start+i+1)%6,
            learning_rate=.001,gradient_norm=1.) for i in range(n)]
        def timing(n,windows):
            warmup=20 if n==4200 else 10
            before=0 if n==4200 else (20+4200)%6
            after=(before+warmup)%6;history=attempts(warmup,before)
            return dict(measured_steps=n,global_batch=512,seconds=float(n),jets_per_second=512.,skips=0,
                ranks=[dict(rank=0,seconds=float(n),skips=0,scale=8192.,lookahead=(after+n)%6,parameters_sha256='f'*64,
                    initial_lookahead=after,initial_scale=8192.,initial_parameters_sha256='b'*64,
                    warmup_history=history,warmup_initial_lookahead=before,warmup_initial_scale=8192.,
                    warmup_initial_parameters_sha256='a'*64 if n==4200 else 'f'*64,
                    multiplicity=[dict(attempt=i+1,events=512,minimum=128,maximum=128,mean=128.,input_particles=128)
                        for i in range(warmup+n) if i in (0,warmup) or (i>=warmup and (i-warmup)%1000==0)],
                    windows=[dict(steps=k,seconds=float(k)) for k in windows],
                    precision=precision('torch.float16',arm),attempts=attempts(n,after))])
        native={'trimmer','embedding','pairs','classifier',*{f'particle_{i}' for i in range(8)},
            'class_0','class_1'}
        checks=dict(initial_identity=dict(passed=True,native_pipeline={n:1 for n in native},rng_exact=True,
            base_state_initial_exact=True,nonzero_state=True,amp=False,block_outputs=list(range(8))),
            active_fp32=dict(passed=True,amp=False,gradients=2,checkpoint_backward=True,
                source_gradients=True,dense_active_reference=True),
            active_amp=dict(passed=True,amp=True,gradients=2,checkpoint_backward=True,
                source_gradients=True,dense_active_reference=True),
            learning=dict(passed=True,successful_updates=16,attempts=16,skips=0,changes={'parameter':1.},
                lookahead_crossed=True,history=attempts(16),initial_lookahead=0,initial_scale=8192.),
            rejection=dict(passed=True,empty_input=True,nonfinite=True,
                overflow=dict(tested=True,passed=True,successful_after=True)))
        checks['initial_identity']['post_forward_state']=post_forward(spec['identity_inventory'],IDENTITY_POLICY)
        checks['initial_amp_identity']=dict(checks['initial_identity'],amp=True)
        for n,amp in [('initial_identity',False),('initial_amp_identity',True)]:
            checks[n].update(forced_native_only=True,native_repeat=transport_repeat(spec['identity_inventory'],native,amp=amp))
        if arm=='transport':
            checks['primitive']=dict(passed=True,**{label:dict(passed=True,amp=amp,
                packed_projections=1,score_evaluations=1,dropouts=1,shared_weight_object=True,
                out_bias_once=True,native_gradients=True,rng_exact=True,nonzero_state=True,
                native_dtype='torch.float32',mixed_dtype='torch.float32') for label,amp in [('fp32',False),('amp',True)]})
            checks['math_oracle']=dict(passed=True,precision='fp64',independent_positive=True,
                gradients=True,budget_formula=True,budget_gradients=True,sizes=[1,2,3,7],head_groups=[1,2,8],cross_row_jacobian=.1,finite_difference=.1)
            checks['boundaries']=dict(passed=True,**{label:dict(passed=True,amp=amp,
                checkpoint_particles=65,gradients=2,shapes=[1,2,3,17,65,97,128],
                particle_permutation=True,event_isolation=True,two_forwards=True)
                for label,amp in [('fp32',False),('amp',True)]})
        restart=dict(passed=True,updates=7,full_state=True,policy=PARITY,validation_boundaries=1,
            trials=[dict(trial=t,exact_initial_restore=True,max_state_error=0.,updates=[
                dict(update=i+1,skipped=0,scale=8192.,loss=1.,lookahead=i%6,input_sha256='f'*64,learning_rate=.001) for i in range(7)])
                for t in ('reference','repeat','disk','resumed')])
        models.append(dict(arm=arm,parameters=COUNTS[arm],finite_state=True,stream=timing(4200,POLICY['windows']),
            fixed=timing(40,[40]),first_batch_sha256=['f'*64],cold_fetch_seconds=1.,
            correctness=[dict(rank=0,checks=checks,restart=restart)],
            gpus=[dict(rank=0,peak_allocated=10*2**30,peak_reserved=11*2**30,host={'VmHWM_bytes':1})],
            validation=dict(events=128000,seconds=100.,metric_seconds=5.,precision=precision('torch.float32',arm)),
            inference={n:dict(batch=b,particles=128,steps=k,seconds=1.,precision=precision('torch.float32',arm))
                for n,b,k in [('throughput',256,20),('latency',1,100),('full_validation',512,3)]},
            profiles=[dict(rank=0,profiles=[dict(training=t,events=2,particles=17,
                stages={s:dict(calls=1,cpu_us=0.,device_us=1.) for s in expected_scopes(arm,t)}) for t in (True,False)])],
            diagnostics=dict(events=8,particles=17,finite=True),
            checkpoint=dict(restart_seconds=1.,load_seconds=1.,weights_seconds=1.,
                exact_complete_roundtrip=True,strict_whole_candidate_reload=True),
            prediction_io=dict(events=100000,verified=True,write_seconds=1.,read_seconds=1.,
                reader='native_finite_file_workers0',first_fetch_seconds=1.,processing_seconds=100.,model_precision='torch.float32',file=record),
            metric_5m=dict(events=5000000,class_counts=[500000]*10,rejection_signals=sorted(CLASSES[1:]),
                merge_seconds=1.,metric_seconds=100.)))
    row=dict(schema=SCHEMA,complete=True,campaign_sha256='campaign',policy=POLICY,parity=PARITY,
        runtime=runtime,models=models,stream_replay=[dict(rank=0,passed=True,real_stream=True,model_updates=0,
            rng_restored=True,streams={s:dict(consumed_batches=2,passed=True,next_sha256='a'*64) for s in ('train','val')})])
    return spec,row,dict(platform='tigris',resources=PLATFORMS['tigris'],max_train_hours=480,max_evaluate_hours=24)

def test_raw_admission_projection_and_fp32_exception():
    spec,row,launch=evidence();summary=validate(spec,row,launch)
    assert summary['passed'] and not summary['authorizes_training']
    assert summary['models'][0]['train_hours']>=362

def test_reviewed_ceiling_blocks_benchmark_admission_not_clamps_it():
    spec,row,launch=evidence();launch['max_train_hours']=10
    with pytest.raises(ValueError,match='ceiling'):validate(spec,row,launch)

@pytest.mark.parametrize('bad',[
    lambda r:r['models'][1]['correctness'][0]['checks']['primitive']['amp'].update(dropouts=2),
    lambda r:r['models'][1]['correctness'][0]['checks']['math_oracle'].update(cross_row_jacobian=0.),
    lambda r:r['models'][1]['stream']['ranks'][0]['multiplicity'].clear(),
    lambda r:r['models'][1]['fixed']['ranks'][0]['multiplicity'][0].update(minimum=64),
])
def test_transport_specific_coverage_cannot_be_waived(bad):
    spec,row,launch=evidence();bad(row)
    with pytest.raises((ValueError,KeyError)):validate(spec,row,launch)

@pytest.mark.parametrize('mutate',[
    lambda r:r.update(complete=False),
    lambda r:r['models'].pop(),
    lambda r:r['models'][0]['stream']['ranks'][0]['windows'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][0]['attempts'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][0]['precision']['observed_activations'].update({EXCEPTION:'torch.float16'}),
    lambda r:r['models'][1]['stream']['ranks'][0]['precision']['sensitive'].clear(),
    lambda r:r['models'][1]['gpus'][0].update(peak_allocated=95*2**30),
    lambda r:r['models'][1]['correctness'][0]['checks']['learning'].update(successful_updates=8),
    lambda r:r['models'][1]['correctness'][0]['checks'].pop('math_oracle'),
    lambda r:r['models'][1]['correctness'][0]['checks']['rejection']['overflow'].update(tested=False),
    lambda r:r['models'][0]['correctness'][0]['restart']['trials'][1]['updates'][0].update(loss=1.01),
    lambda r:r['models'][0]['correctness'][0]['restart']['trials'][2]['updates'][0].update(lookahead=5),
    lambda r:r['models'][0]['correctness'][0]['checks']['initial_identity']['native_pipeline'].update(mha_7=2),
    lambda r:r['models'][1]['profiles'][0]['profiles'][0]['stages'].clear(),
    lambda r:r['models'][1]['checkpoint'].update(strict_whole_candidate_reload=False),
    lambda r:r['models'][1]['prediction_io'].update(events=1000),
    lambda r:r['models'][1]['metric_5m'].update(events=100000),
    lambda r:r['stream_replay'][0]['streams'].pop('val'),
    lambda r:r['runtime']['nccl_environment'].update(NCCL_DEBUG='INFO'),
    lambda r:r['models'][0]['validation']['precision'].update(passed=False),
])
def test_incomplete_forged_evidence_is_rejected(mutate):
    spec,row,launch=evidence();mutate(row)
    with pytest.raises((ValueError,KeyError)):validate(spec,row,launch)

@pytest.mark.parametrize('mode',['fresh','reuse'])
def test_owned_storage_floor_foreign_budget_advisory(tmp_path,monkeypatch,capsys,mode):
    launch=dict(repo=str(tmp_path),output=str(tmp_path/'new'),auto_production=True,control_mode=mode)
    needed=POLICY['reserve_bytes']+campaign_budget(mode)
    monkeypatch.setattr(P,'required_storage',lambda *a:100*2**30)
    monkeypatch.setattr('shutil.disk_usage',lambda p:SimpleNamespace(free=needed))
    assert P.check_storage(launch)==needed
    assert 'advisory' in capsys.readouterr().err
    monkeypatch.setattr('shutil.disk_usage',lambda p:SimpleNamespace(free=needed-1))
    with pytest.raises(OSError):P.check_storage(launch)

def test_bad_foreign_records_never_block(tmp_path,monkeypatch,capsys):
    launch=dict(repo=str(tmp_path),output=str(tmp_path/'new'),auto_production=True,control_mode='fresh')
    monkeypatch.setattr(P,'required_storage',lambda *a:(_ for _ in ()).throw(ValueError('stale foreign')))
    monkeypatch.setattr('shutil.disk_usage',lambda p:SimpleNamespace(free=48*2**30))
    assert P.check_storage(launch)>0 and 'advisory' in capsys.readouterr().err

def test_stable_environment_and_source_inventory(tmp_path):
    import sys
    before=P.runtime_environment();sys.path.append('/tmp/artificial_setuptools_vendor')
    try:assert P.runtime_environment()==before
    finally:sys.path.pop()
    source=tmp_path/'source';source.mkdir();(source/'a.py').write_text('original')
    P.write(tmp_path/'source_manifest.json',P.inventory(source));P.verify_snapshot(tmp_path)
    (source/'a.py').write_text('changed')
    with pytest.raises(ValueError):P.verify_snapshot(tmp_path)

