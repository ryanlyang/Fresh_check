import copy
from types import SimpleNamespace
import pytest
from tests.tigris_identity_fixtures import inventory as identity_inventory,post_forward,transport_repeat
from part_ev_decay_hypotheses import protocol as P
from part_ev_decay_hypotheses.config import *
from part_ev_decay_hypotheses.evidence import validate
from part_ev_decay_hypotheses.diagnostics import expected_scopes
from part_ev_decay_hypotheses.precision import OUTPUT,GRU,DOUBLE,SINGLE
EXCEPTION=OUTPUT

def precision(dtype,arm):
    activations={'native.linear':dtype};sensitive={}
    if arm=='decay':
        names={f'mod.decay_hypotheses.{family}.{n}' for family in ('pair','nested','twopair') for n in ('input','output')}
        names|={f'mod.decay_hypotheses.pools.{f}.{n}' for f in ('pair','nested','twopair') for n in ('query','key','value')}
        names|={f'mod.decay_hypotheses.core.{n}' for n in ('query','key','value','fc1','fc2')}
        names|={'mod.decay_hypotheses.slot','mod.decay_hypotheses.hidden'}
        activations.update({n:dtype for n in names})
        activations.update({OUTPUT:'torch.float32',GRU:'torch.float32'})
        sensitive={**{k:['torch.float64'] for k in DOUBLE},**{k:['torch.float32'] for k in SINGLE}}
    return dict(passed=True,parameter_dtypes=['torch.float32'],expected_activation_dtype=dtype,
        observed_activations=activations,sensitive=sensitive,exceptions={OUTPUT:'torch.float32',GRU:'torch.float32'})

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
            base_state_initial_exact=True,nonzero_state=True,amp=False,whole_head_executed=True),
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
        if arm=='decay':
            checks['math_oracle']=dict(passed=True,precision='fp64',slot_gru=True,attached_locality_gradients=True,
                combination_gradients=True,conservation=True,null_pooling=True,counts=[21,105,105],chunks=[1,21,32,105])
            checks['call_audit']=dict(passed=True,forward_calls=dict(core=1,key=1,value=1,query=3,gru=3,pair=1,nested=4,twopair=4,fusion=1),
                unsupported_arity_still_executes=True,pair_reused=True,candidates=231)
            checks['physical_contract']=dict(passed=True,zero_lightlike_gradients=True,negative_m2_relative=2e-6,
                conservation_relative=1e-10,small_roundoff_accepted=True,material_spacelike_rejected=True,full_zero_correction_failure_rejected=True)
            checks['source_identity']=dict(passed=True,**{label:dict(passed=True,amp=amp,retained_vectors=True,
                one_trim=True,hidden_H8=True,native_context=True) for label,amp in [('fp32',False),('amp',True)]})
            checks['boundaries']=dict(passed=True,**{label:dict(passed=True,amp=amp,checkpoint_particles=65,gradients=2,
                shapes=[1,2,3,4,7,17,65,97,128],particle_permutation=True,foreground_permutation=True,
                event_isolation=True,two_forwards=True) for label,amp in [('fp32',False),('amp',True)]})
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
            diagnostics=dict(events=8,particles=17,finite=True,summary=dict(correction_rms=.01,conservation_bound_fraction=.001,
                assignment_entropy=.8,negative_m2_count=0,nonnull_mean=[[.4,.4]]*3,occupancy_reliability=[.8]*8)),
            checkpoint=dict(restart_seconds=1.,load_seconds=1.,weights_seconds=1.,
                exact_complete_roundtrip=True,strict_whole_candidate_reload=True),
            prediction_io=dict(events=100000,verified=True,write_seconds=1.,read_seconds=1.,
                reader='native_finite_file_workers0',first_fetch_seconds=1.,processing_seconds=100.,model_precision='torch.float32',
                geometry_precision='torch.float64' if arm=='decay' else None,file=record),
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
    lambda r:r['models'][1]['correctness'][0]['checks']['call_audit'].update(candidates=21),
    lambda r:r['models'][1]['correctness'][0]['checks']['physical_contract'].update(negative_m2_relative=1.),
    lambda r:r['models'][1]['stream']['ranks'][0]['multiplicity'].clear(),
    lambda r:r['models'][1]['fixed']['ranks'][0]['multiplicity'][0].update(minimum=64),
])
def test_decay_specific_coverage_cannot_be_waived(bad):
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


