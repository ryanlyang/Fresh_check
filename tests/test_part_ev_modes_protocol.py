import copy
from types import SimpleNamespace
import pytest
from part_ev_modes import protocol as P
from part_ev_modes.config import *
from part_ev_modes.evidence import validate
from part_ev_modes.diagnostics import expected_scopes
from part_ev_modes.precision import SENSITIVE

def precision(dtype,arm):
    return dict(passed=True,expected_activation_dtype=dtype,parameter_dtypes=['torch.float32'],
        observed_activations={'native.linear':dtype},
        sensitive={n:['torch.float32'] for n in SENSITIVE} if arm=='modes' else {},
        fp32_exceptions=['whole_mod.fc'] if arm=='modes' else [])


def evidence():
    file=dict(name='validation.root',num_entries=100000)
    inventories={'control':{'x':{},'y':{}},'modes':{
        'mod.fc.prototypes':{},'mod.fc.class_bias':{},'mod.fc.raw_scale':{}}}
    for parameters in inventories.values():
        parameters['weight']={}
        for metadata in parameters.values():metadata['shape']=[2]
    for n,shape in [('mod.fc.prototypes',[10,4,128]),('mod.fc.class_bias',[10]),('mod.fc.raw_scale',[])]:
        inventories['modes'][n]['shape']=shape
    identity_inventory=dict(tensors={
        'bn.running_mean':dict(shape=[2],dtype='torch.float32',role='buffer'),
        'bn.running_var':dict(shape=[2],dtype='torch.float32',role='buffer'),
        'bn.num_batches_tracked':dict(shape=[],dtype='torch.int64',role='buffer'),
        'weight':dict(shape=[2],dtype='torch.float32',role='parameter')},
        batchnorm_running_stats={n:dict(module='bn',buffer=n.split('.')[-1])
            for n in ('bn.running_mean','bn.running_var')})
    identity_state=dict(policy=IDENTITY_POLICY,inventory=identity_inventory,
        exact_keys=['bn.num_batches_tracked','weight'],batchnorm_errors={
            n:dict(max_abs_error=0.,max_tolerance_ratio=0.,exact=True)
            for n in identity_inventory['batchnorm_running_stats']})
    spec=dict(content_hash='campaign',model_inventories=inventories,
        identity_policy=IDENTITY_POLICY,identity_inventory=identity_inventory,identity_probe_policy=IDENTITY_PROBE_POLICY,
        active_probe_policy=ACTIVE_PROBE_POLICY,
        inventory={'splits':{'val':{'files':[file]}}},initial_parameter_sha256={a:'a'*64 for a in COUNTS})
    runtime=dict(platform='sporc',resources=PLATFORMS['sporc'],global_batch=512,tf32=False,cudnn_benchmark=False,
        nccl_environment={'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1'},
        gpu=dict(name='NVIDIA A100-SXM4-40GB',total_memory=40_000_000_000,capability=[8,0],driver='fixture',cuda_rng_state_bytes=16))
    def history(n,start=0):return [dict(attempt=i+1,loss=1.,skipped=0,scale=8192.,lookahead=(start+i+1)%6,learning_rate=.001,
        local_batch=256,actual_particles=128) for i in range(n)]
    models=[]
    for arm in COUNTS:
        def timing(n,windows):
            warmup=20 if n==4200 else 10;before=0 if n==4200 else 4220%6;after=(before+warmup)%6
            ranks=[]
            for rank in (0,1):
                ranks.append(dict(rank=rank,seconds=float(n),skips=0,scale=8192.,lookahead=(after+n)%6,
                    prototype_health=True,head_direction_changes=[[1.]*4 for _ in range(10)],
                    parameters_sha256='f'*64,initial_lookahead=after,initial_scale=8192.,initial_parameters_sha256='b'*64,
                    warmup_initial_lookahead=before,warmup_initial_scale=8192.,warmup_history=history(warmup,before),
                    warmup_initial_parameters_sha256='a'*64 if n==4200 else 'f'*64,
                    windows=[dict(steps=k,seconds=float(k),host={'VmHWM_bytes':1}) for k in windows],
                    precision=precision('torch.float16',arm),attempts=history(n,after)))
            return dict(measured_steps=n,global_batch=512,seconds=float(n),jets_per_second=512.,skips=0,ranks=ranks)
        native={'trimmer','embedding','pairs','classifier',*{f'particle_{i}' for i in range(8)},'class_0','class_1'}
        def error(shape):return dict(shape=shape,dtype='torch.float32',exact=True,max_abs_error=0.,max_tolerance_ratio=0.)
        feature_errors={n:error(shape) for n,shape in dict(H8=[11,4,128],class_0=[1,4,128],class_1=[1,4,128],z=[4,128]).items()}
        def trial(name):return dict(name=name,model='native' if name.startswith('native') else 'modes',
            amp=False,forward_backward_calls=1,native_pipeline={n:1 for n in native},full_state_restore_exact=True,
            rank_rng_restore_exact=True,gradients_cleared=True,parameters_unchanged=True,
            optimizer_unchanged=True,scaler_unchanged=True,inputs_unchanged=True)
        probe=dict(policy=IDENTITY_PROBE_POLICY,optimizer_steps=0,retries=0,local_events=4,
            warmup=[trial(n) for n in IDENTITY_PROBE_POLICY['warmup_trials']],
            post_warmup_restore={m:dict(full_state_exact=True,rank_rng_exact=True,gradients_cleared=True) for m in ('native','modes')},
            trials=[trial(n) for n in IDENTITY_PROBE_POLICY['measurement_trials']],cold_features=copy.deepcopy(feature_errors),
            comparisons={n:dict(trials=names,rng_exact=True,features=copy.deepcopy(feature_errors),
                gradients={'weight':error([2])},post_forward_state=copy.deepcopy(identity_state))
                for n,names in IDENTITY_PROBE_POLICY['comparisons'].items()})
        checks=dict(initial_identity=dict(passed=True,amp=False,native_pipeline={n:1 for n in native},
            initial_state_exact=True,copied_state_exact=True,post_forward_state=identity_state,
            identity_probe=probe,
            rng_exact=True,nonzero_state=True,native_gradients=True,common_z_probe=True,
            feature_points=['H8','class_0','class_1','z'],compares_logits=False),
            active_fp32=dict(passed=True,amp=False,gradients=len(inventories[arm]),checkpoint_backward=True,dense_active_reference=True,source_gradients=True),
            active_amp=dict(passed=True,amp=True,gradients=len(inventories[arm]),checkpoint_backward=True,dense_active_reference=True,source_gradients=True),
            distributed=dict(passed=True,world_size=2,global_events=8,fp32=True,dropout=False,one_particle=True,
                unequal_lengths=True,find_unused_parameters=False),
            learning=dict(passed=True,attempts=16,successful_updates=16,skips=0,history=history(16),
                initial_lookahead=0,initial_scale=8192.,lookahead_crossed=True,direction_changes=[[1.]*4 for _ in range(10)],
                changes={n:1. for n in inventories[arm] if n.startswith('mod.fc.')}),
            rejection=dict(passed=True,empty_input=True,nonfinite=True,rank_local_io=True,stop=True,degenerate_head=arm=='modes',
                overflow=dict(tested=True,passed=True,successful_after=True,rank_local=True)))
        checks['initial_amp_identity']=copy.deepcopy(checks['initial_identity']);checks['initial_amp_identity']['amp']=True
        for trial in checks['initial_amp_identity']['identity_probe']['warmup']+checks['initial_amp_identity']['identity_probe']['trials']:
            trial['amp']=True
        if arm=='modes':
            from part_ev_modes.component_probe import KIND
            checks['active_amp'].update(verification_kind=KIND,full_amp_oracle_gradient_admission=False)
            checks['math_oracle']=dict(passed=True,precision='fp64',independent_loops=True,gradients=True,
                single_mode=True,duplicates=True,responsibility_gradients=True,finite_zero_backward=True)
            checks['boundaries']=dict(passed=True,**{label:dict(passed=True,amp=amp,
                shapes=[1,2,3,17,65,97,128],checkpoint_particles=65,gradients=len(inventories[arm]),
                particle_permutation=True,event_isolation=True) for label,amp in (('fp32',False),('amp',True))})
        def restart(rank):return dict(passed=True,rank=rank,updates=7,full_state=True,policy=PARITY,validation_boundaries=1,
            trials=[dict(trial=t,exact_initial_restore=True,max_state_error=0.,updates=[
                dict(update=i+1,skipped=0,scale=8192.,loss=1.,lookahead=i%6,input_sha256='f'*64,learning_rate=.001)
                for i in range(7)]) for t in ('reference','repeat','disk','resumed')])
        models.append(dict(arm=arm,parameters=COUNTS[arm],finite_state=True,stream=timing(4200,POLICY['windows']),fixed=timing(40,[40]),
            first_batch_sha256=['f'*64,'e'*64],cold_fetch_seconds=1.,
            correctness=[dict(rank=r,checks=copy.deepcopy(checks),restart=restart(r)) for r in (0,1)],
            gpus=[dict(rank=r,peak_allocated=10*2**30,peak_reserved=11*2**30,host={'VmHWM_bytes':1}) for r in (0,1)],
            validation=dict(events=128000,seconds=100.,metric_seconds=5.,precision=precision('torch.float32',arm)),
            inference={n:dict(batch=b,particles=128,steps=k,seconds=1.,precision=precision('torch.float32',arm))
                for n,b,k in (('throughput',256,20),('latency',1,100),('full_validation',512,3))},
            profiles=[dict(rank=r,profiles=[dict(training=t,events=2,particles=17,
                stages={s:dict(calls=1,cpu_us=0.,device_us=1.) for s in
                    expected_scopes(arm)-({'modes.backward','modes.optimizer'} if not t else set())})
                for t in (True,False)]) for r in (0,1)],
            diagnostics=dict(events=8,particles=17,
                summary=dict(label_conditioning=False,events=8,mean_responsibility=[[.25]*4 for _ in range(10)],scale=16.),
                interventions={s:1. for s in ('collapse_first','mean_direction','half_scale')}),
            checkpoint=dict(restart_seconds=1.,load_seconds=1.,weights_seconds=1.,exact_complete_roundtrip=True,strict_whole_candidate_reload=True),
            prediction_io=dict(events=100000,verified=True,write_seconds=1.,read_seconds=1.,reader='native_finite_file_workers0',
                first_fetch_seconds=1.,processing_seconds=100.,model_precision='torch.float32',file=file),
            metric_5m=dict(events=5000000,class_counts=[500000]*10,rejection_signals=sorted(CLASSES[1:]),merge_seconds=1.,metric_seconds=100.)))
        from tests.sporc_modes_active_fixtures import proof as active_proof
        for record in models[-1]['correctness']:
            for label,amp in (('active_fp32',False),('active_amp',True)):
                record['checks'][label]['active_repeat']=active_proof(spec,arm,amp=amp,rank=record['rank'])
    replay=[dict(rank=r,passed=True,real_stream=True,model_updates=0,rng_restored=True,
        streams={s:dict(passed=True,consumed_batches=2,next_sha256='a'*64) for s in ('train','val')}) for r in (0,1)]
    row=dict(schema=SCHEMA,complete=True,campaign_sha256='campaign',policy=POLICY,parity=PARITY,
        runtime=runtime,models=models,stream_replay=replay,arm_order=list(COUNTS))
    return spec,row,dict(platform='sporc',resources=PLATFORMS['sporc'])

def test_two_a100_raw_admission_projection_and_output_exceptions():
    spec,row,launch=evidence();summary=validate(spec,row,launch)
    assert summary['passed'] and not summary['authorizes_training']
    assert summary['models'][0]['train_hours']>=362
    # Real 40-GB A100 reports less than 40 GiB: no spurious 80-GiB GH200 gate.
    assert row['runtime']['gpu']['total_memory']<40*2**30


@pytest.mark.parametrize('mutate',[
    lambda r:r.update(initial_state_exact=False),
    lambda r:r.update(copied_state_exact=False),
    lambda r:r['post_forward_state']['batchnorm_errors']['bn.running_mean'].update(max_tolerance_ratio=1.01),
    lambda r:r['post_forward_state']['policy'].update(atol=2e-3),
    lambda r:r['post_forward_state']['exact_keys'].remove('bn.num_batches_tracked'),
    lambda r:r['post_forward_state']['batchnorm_errors'].pop('bn.running_var'),
    lambda r:r.update(post_forward_state={}),
])
def test_initial_identity_admission_requires_typed_narrow_policy_on_both_precisions(mutate):
    spec,row,launch=evidence()
    mutate(row['models'][1]['correctness'][1]['checks']['initial_amp_identity'])
    with pytest.raises(ValueError):validate(spec,row,launch)

def test_recommendation_exceeding_reviewed_ceiling_fails_instead_of_clamping():
    spec,row,launch=evidence();launch['max_train_hours']=24
    with pytest.raises(ValueError,match='never clamp'):validate(spec,row,launch)

@pytest.mark.parametrize('mutate',[
    lambda r:r.update(complete=False),lambda r:r['models'].pop(),lambda r:r['stream_replay'].pop(),
    lambda r:r['models'][0]['stream']['ranks'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][1]['attempts'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][1].update(parameters_sha256='c'*64),
    lambda r:r['models'][1]['stream']['ranks'][0]['windows'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][0]['precision']['sensitive'].update(scores=['torch.float16']),
    lambda r:r['models'][1]['stream']['ranks'][0]['precision'].update(fp32_exceptions=[]),
    lambda r:r['models'][1]['gpus'][1].update(peak_allocated=38*2**30),
    lambda r:r['models'][1]['correctness'][1]['checks']['learning'].update(successful_updates=8),
    lambda r:r['models'][1]['correctness'][1]['checks']['distributed'].update(world_size=1),
    lambda r:r['models'][1]['correctness'][1]['checks']['learning'].update(direction_changes=[[0.]*4]*10),
    lambda r:r['models'][1]['correctness'][1]['checks']['rejection']['overflow'].update(rank_local=False),
    lambda r:r['models'][0]['correctness'][1]['restart']['trials'][1]['updates'][0].update(loss=1.01),
    lambda r:r['models'][1]['profiles'][1]['profiles'][0]['stages'].clear(),
    lambda r:r['models'][1]['checkpoint'].update(strict_whole_candidate_reload=False),
    lambda r:r['models'][1]['prediction_io'].update(events=1000),
    lambda r:r['models'][1]['metric_5m'].update(events=100000),
    lambda r:r['runtime']['nccl_environment'].update(NCCL_DEBUG='INFO'),
    lambda r:r['runtime'].update(platform='tigris'),
])
def test_forged_missing_or_single_rank_evidence_fails(mutate):
    spec,row,launch=evidence();mutate(row)
    with pytest.raises((ValueError,KeyError)):validate(spec,row,launch)

@pytest.mark.parametrize('mode',['fresh','reuse'])
def test_campaign_storage_only_aggregate_advisory(tmp_path,monkeypatch,capsys,mode):
    launch=dict(repo=str(tmp_path),output=str(tmp_path/'new'),auto_production=True,control_mode=mode)
    needed=POLICY['reserve_bytes']+campaign_budget(mode)
    monkeypatch.setattr(P,'required_storage',lambda *a:100*2**30)
    monkeypatch.setattr('shutil.disk_usage',lambda p:SimpleNamespace(free=needed))
    assert P.check_storage(launch)==needed and 'advisory' in capsys.readouterr().err
    monkeypatch.setattr('shutil.disk_usage',lambda p:SimpleNamespace(free=needed-1))
    with pytest.raises(OSError):P.check_storage(launch)

def test_bad_foreign_records_do_not_block(tmp_path,monkeypatch,capsys):
    launch=dict(repo=str(tmp_path),output=str(tmp_path/'new'),auto_production=True,control_mode='fresh')
    monkeypatch.setattr(P,'required_storage',lambda *a:(_ for _ in ()).throw(ValueError('stale foreign')))
    monkeypatch.setattr('shutil.disk_usage',lambda p:SimpleNamespace(free=48*2**30))
    assert P.check_storage(launch)>0 and 'advisory' in capsys.readouterr().err

def test_site_packages_stable_and_snapshot_inventory_fails_tamper(tmp_path):
    import sys
    before=P.runtime_environment();sys.path.append('/tmp/artificial_setuptools_vendor')
    try:assert P.runtime_environment()==before
    finally:sys.path.pop()
    source=tmp_path/'source';source.mkdir();(source/'a.py').write_text('original')
    P.write(tmp_path/'source_manifest.json',P.inventory(source));P.verify_snapshot(tmp_path)
    (source/'a.py').write_text('changed')
    with pytest.raises(ValueError):P.verify_snapshot(tmp_path)


def test_real_prepare_model_qr_manifests_and_later_torch_drift_rejected(tmp_path,monkeypatch):
    from part_ev_modes.model import build_model
    source=tmp_path/'source'
    for name in SCOPED_NATIVE:
        path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('frozen fixture')
    env={'torch_cuda':'fixture'}
    launch=P.hashed(dict(environment=env,source_sha256='frozen',control_mode='fresh'))
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:launch)
    monkeypatch.setattr(P,'runtime_environment',lambda:env)
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:None)
    monkeypatch.setitem(launch,'data','fixture_no_files_opened')
    monkeypatch.setattr('part_ev_fullscale.data.inspect_dataset',lambda *a,**k:{'splits':{'train':{},'val':{}}})
    monkeypatch.setattr('part_ev_message_study.controls.verify_data_contents',lambda *a,**k:{'bytes':'fixture'})
    monkeypatch.setattr(P,'verify_data',lambda *a:None)
    prepared=P.prepare(tmp_path)
    assert prepared['parameters']==COUNTS and prepared['head_initialization']==build_model().mod.fc.initialization
    assert prepared['model_inventories']['modes']['mod.fc.prototypes']['shape']==[10,4,128]
    assert prepared['identity_probe_policy']==IDENTITY_PROBE_POLICY
    assert prepared['active_probe_policy']==ACTIVE_PROBE_POLICY
    assert set(prepared['torch_sources'])=={'mha','projection','syncbn','scaler','checkpoint'}
    assert P.load(tmp_path)==prepared
    monkeypatch.setattr(P,'torch_source_identity',lambda:{'changed':'source'})
    with pytest.raises(ValueError,match='Torch source'):P.load(tmp_path)


def test_legacy_identity_record_without_fixed_warmup_evidence_cannot_be_admitted():
    spec,row,launch=evidence()
    row['models'][1]['correctness'][0]['checks']['initial_identity'].pop('identity_probe')
    with pytest.raises((ValueError,KeyError)):validate(spec,row,launch)


@pytest.mark.parametrize('mutate',[
    lambda r:r['models'][1]['stream']['ranks'][0].update(prototype_health=False),
    lambda r:r['models'][1]['fixed']['ranks'][1]['head_direction_changes'][2].__setitem__(1,0.),
    lambda r:r['models'][1]['stream']['ranks'][0]['attempts'][0].update(local_batch=512),
    lambda r:r['models'][1]['fixed']['ranks'][0]['attempts'][0].update(actual_particles=97),
    lambda r:r['models'][1]['correctness'][0]['checks']['initial_identity'].update(compares_logits=True),
    lambda r:r['models'][1]['correctness'][1]['checks']['rejection'].update(degenerate_head=False),
])
def test_multimode_specific_evidence_cannot_be_replaced_by_pass_flags(mutate):
    spec,row,launch=evidence();mutate(row)
    with pytest.raises(ValueError):validate(spec,row,launch)
