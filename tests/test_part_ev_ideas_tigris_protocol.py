"""Independent one-GH200 raw admission; original SPORC fixtures remain two-rank."""
import copy
from importlib import import_module
from types import SimpleNamespace
import pytest
from part_ev_ideas_tigris.context import Context
from part_ev_ideas_tigris.config import REGISTRY


def evidence(method):
    ctx=Context(method);cfg=ctx.config
    source=import_module('tests.test_'+cfg.source_package+'_protocol')
    spec,row,launch=copy.deepcopy(source.evidence())
    spec['model_inventories']['candidate']=spec['model_inventories'].pop(cfg.source_arm)
    spec['initial_parameter_sha256']['candidate']=spec['initial_parameter_sha256'].pop(cfg.source_arm)
    if method=='modes':
        spec['active_probe_policy']=copy.deepcopy(cfg.SCIENCE['active_probe'])
    row.update(schema=cfg.SCHEMA,method=method,policy=cfg.POLICY,parity=cfg.PARITY,arm_order=['control','candidate'])
    row['runtime'].update(platform='tigris',resources=cfg.PLATFORMS['tigris'],nccl_environment={})
    row['runtime']['gpu'].update(name='NVIDIA GH200',total_memory=96*2**30,capability=[9,0])
    row['stream_replay']=row['stream_replay'][:1]
    launch.update(platform='tigris',resources=cfg.PLATFORMS['tigris'])
    native={'trimmer','embedding','pairs','classifier','class_0','class_1',*{f'particle_{i}' for i in range(8)}}
    for model,arm in zip(row['models'],cfg.COUNTS):
        model.update(arm=arm,parameters=cfg.COUNTS[arm])
        model['first_batch_sha256']=model['first_batch_sha256'][:1]
        for part in ('stream','fixed'):model[part]['ranks']=model[part]['ranks'][:1]
        for field in ('gpus','profiles','correctness'):model[field]=model[field][:1]
        model['diagnostics']['finite']=True
        checks=model['correctness'][0]['checks']
        if method=='modes':
            from tests.modes_active_fixtures import proof as active_proof
            for name,amp in (('active_fp32',False),('active_amp',True)):
                checks[name].update(gradients=len(spec['model_inventories'][arm]),active_repeat=active_proof(ctx,spec,arm,amp=amp))
                if arm=='candidate' and amp:
                    from part_ev_ideas_tigris.component_probe import KIND
                    checks[name].update(verification_kind=KIND,full_amp_oracle_gradient_admission=False)
        original=copy.deepcopy(checks)
        checks.pop('distributed')
        checks['single_device']=dict(passed=True,world_size=1,global_events=8,native_batchnorm=True,ddp=False,
            fp32=True,one_particle=True,variable_lengths=True)
        for label,amp in (('initial_identity',False),('initial_amp_identity',True)):
            if method=='routing':
                state=copy.deepcopy(checks[label]['post_forward_state'])
                checks[label]=dict(passed=True,amp=amp,policy=cfg.PROBE_POLICY,initial_exact=True,full_restores_exact=True,
                    gradients_cleared=True,optimizer_steps=0,retries=0,warmups_per_model=1,
                    measured_trials=cfg.PROBE_POLICY['measured_trials'],native_pipeline={n:1 for n in native},
                    comparisons={k:dict(passed=True,rng_exact=True,original_gradients=2,post_forward_state=copy.deepcopy(state))
                        for k in ('native_repeat','candidate_repeat','native_vs_candidate','native_vs_candidate_repeat')})
            else:
                probe=checks[label]['identity_probe'];probe['local_events']=8
                errors=[probe['cold_features']]+[c['features'] for c in probe['comparisons'].values()]
                for rows in errors:
                    for name,r in rows.items():r['shape'][0 if name=='z' else 1]=8
        if arm=='candidate':
            raw=dict(math_oracle=checks.pop('math_oracle'))
            boundaries=checks.pop('boundaries')
            for label in ('fp32','amp'):raw['boundaries_'+label]=boundaries[label]
            if method=='modes':
                for label in ('fp32','amp'):raw['boundaries_'+label]['gradients']=len(spec['model_inventories'][arm])
            if method=='routing':
                raw['history']=checks.pop('history');traces=checks.pop('source_trace')
                for label in ('fp32','amp'):raw['source_trace_'+label]=traces[label]
            checks['components']=dict(passed=True,device='GH200',native_batchnorm=True,checks=raw)
            if method=='modes':model['validation']['mode_diagnostics']=dict(events=8192)
    return ctx,spec,row,launch


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_only_actual_gh200_evidence_admits(method):
    ctx,spec,row,launch=evidence(method)
    result=ctx.evidence.validate(spec,row,launch)
    assert result['passed'] and result['authorizes_training'] is False
    assert result['models'][1]['train_hours']>=362
    launch['max_train_hours']=24
    with pytest.raises(ValueError,match='never clamp'):ctx.evidence.validate(spec,row,launch)


@pytest.mark.parametrize('method',tuple(REGISTRY))
@pytest.mark.parametrize('mutation',[
    lambda r:r.update(complete=False),
    lambda r:r['models'].pop(),
    lambda r:r['stream_replay'].clear(),
    lambda r:r['models'][1]['stream']['ranks'].append(copy.deepcopy(r['models'][1]['stream']['ranks'][0])),
    lambda r:r['models'][1]['stream']['ranks'][0]['attempts'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][0]['precision']['sensitive'].clear(),
    lambda r:r['models'][1]['correctness'][0]['checks']['single_device'].update(native_batchnorm=False),
    lambda r:r['models'][1]['correctness'][0]['checks']['single_device'].update(world_size=2,ddp=True),
    lambda r:r['models'][1]['correctness'][0]['checks']['components']['checks'].pop('math_oracle'),
    lambda r:r['models'][1]['correctness'][0]['checks']['components']['checks']['boundaries_amp'].update(gradients=1),
    lambda r:r['models'][1]['correctness'][0]['checks']['learning'].update(successful_updates=1),
    lambda r:r['models'][1]['correctness'][0]['checks']['rejection']['overflow'].update(successful_after=False),
    lambda r:r['models'][1]['correctness'][0]['restart']['trials'][1]['updates'][0].update(loss=1.01),
    lambda r:r['models'][1]['gpus'][0].update(peak_allocated=95*2**30),
    lambda r:r['models'][1]['profiles'][0]['profiles'][0]['stages'].clear(),
    lambda r:r['models'][1]['prediction_io'].update(events=10),
    lambda r:r['models'][1]['metric_5m'].update(events=10),
    lambda r:r['runtime'].update(platform='sporc'),
    lambda r:r['runtime']['gpu'].update(name='NVIDIA A100',capability=[8,0]),
    lambda r:r['runtime']['nccl_environment'].update(TORCH_NCCL_ASYNC_ERROR_HANDLING='1'),
])
def test_forged_missing_wrong_platform_evidence_fails(method,mutation):
    ctx,spec,row,launch=evidence(method);mutation(row)
    with pytest.raises((ValueError,KeyError)):ctx.evidence.validate(spec,row,launch)


@pytest.mark.parametrize('field',['local_events','shape','logits','rng','gradient','bound','warmup'])
def test_multimode_feature_probe_uses_eight_event_native_bn_contract(field):
    ctx,spec,row,launch=evidence('modes')
    p=row['models'][1]['correctness'][0]['checks']['initial_identity']
    probe=p['identity_probe']
    if field=='local_events':probe['local_events']=4
    elif field=='shape':probe['comparisons']['native_vs_modes']['features']['H8']['shape']=[11,4,128]
    elif field=='logits':p['compares_logits']=True
    elif field=='rng':probe['comparisons']['native_repeat']['rng_exact']=False
    elif field=='gradient':probe['comparisons']['modes_repeat']['gradients'].clear()
    elif field=='bound':probe['comparisons']['native_repeat']['features']['z'].update(max_abs_error=.01,max_tolerance_ratio=1.1,exact=False)
    else:probe['warmup'].pop()
    with pytest.raises(ValueError):ctx.evidence.validate(spec,row,launch)


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_owned_storage_and_reserve_only(method,tmp_path,monkeypatch,capsys):
    ctx=Context(method);cfg=ctx.config;launch=dict(output=str(tmp_path/'new'),auto_production=True)
    needed=cfg.campaign_budget()+cfg.POLICY['reserve_bytes']
    monkeypatch.setattr('shutil.disk_usage',lambda path:SimpleNamespace(free=needed))
    assert ctx.protocol.check_storage(launch)==needed and 'advisory' in capsys.readouterr().err
    monkeypatch.setattr('shutil.disk_usage',lambda path:SimpleNamespace(free=needed-1))
    with pytest.raises(OSError):ctx.protocol.check_storage(launch)

