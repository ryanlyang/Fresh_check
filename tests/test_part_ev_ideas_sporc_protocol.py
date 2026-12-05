"""Raw admission tests combine source-method math with independent two-rank evidence."""
import copy
from importlib import import_module
from types import SimpleNamespace
import pytest
from part_ev_ideas_sporc.context import Context
from part_ev_ideas_sporc.config import REGISTRY
from tests.test_part_ev_depth_routing_protocol import evidence as ddp_evidence


def evidence(method):
    ctx=Context(method);cfg=ctx.config
    source=import_module('tests.test_'+cfg.source_package+'_protocol')
    original_spec,original,_=source.evidence();sourcechecks=original['models'][1]['correctness'][0]['checks']
    spec,row,launch=ddp_evidence()
    spec=copy.deepcopy(spec);row=copy.deepcopy(row)
    spec['model_inventories']={'control':{'x':{},'y':{}},'candidate':{'x':{},'y':{}}}
    spec['initial_parameter_sha256']={a:'a'*64 for a in cfg.COUNTS}
    spec['identity_policy']=cfg.IDENTITY_POLICY
    identity=copy.deepcopy(row['models'][0]['correctness'][0]['checks']['initial_identity']['post_forward_state'])
    identity['policy']=cfg.IDENTITY_POLICY
    row.update(schema=cfg.SCHEMA,method=method,policy=cfg.POLICY,parity=cfg.PARITY,arm_order=list(cfg.COUNTS))
    row['runtime']['resources']=cfg.PLATFORMS['sporc'];launch['resources']=cfg.PLATFORMS['sporc']
    for model,arm in zip(row['models'],cfg.COUNTS):
        model['arm']=arm;model['parameters']=cfg.COUNTS[arm]
        native={'trimmer','embedding','pairs','classifier','class_0','class_1'}
        native|={f'particle_{i}' for i in range(7 if method=='hypothesis' else 8)}
        if method=='hypothesis':native|={f'mha_{i}' for i in range(8)}
        for record in model['correctness']:
            c=record['checks']
            wanted={'initial_identity','initial_amp_identity','active_fp32','active_amp','distributed','learning','rejection'}
            record['checks']={k:v for k,v in c.items() if k in wanted};c=record['checks']
            for name,amp in [('initial_identity',False),('initial_amp_identity',True)]:
                c[name]=dict(passed=True,amp=amp,policy=cfg.PROBE_POLICY,initial_exact=True,full_restores_exact=True,
                    gradients_cleared=True,optimizer_steps=0,retries=0,warmups_per_model=1,
                    measured_trials=cfg.PROBE_POLICY['measured_trials'],native_pipeline={n:1 for n in native},
                    comparisons={k:dict(passed=True,rng_exact=True,original_gradients=2,post_forward_state=copy.deepcopy(identity))
                        for k in ('native_repeat','candidate_repeat','native_vs_candidate','native_vs_candidate_repeat')})
                if method in ('hypothesis','decay'):
                    from part_ev_ideas_sporc.logit_identity import policy_for
                    for label,comparison in c[name]['comparisons'].items():
                        actual=label!='native_repeat';expected=label=='candidate_repeat'
                        native_dtype='torch.float16' if amp else 'torch.float32'
                        comparison['logit_identity']=dict(policy=copy.deepcopy(policy_for(method)),
                            actual_dtype='torch.float32' if actual else native_dtype,
                            expected_dtype='torch.float32' if expected else native_dtype,
                            candidate_actual=actual,candidate_expected=expected,comparison_dtype='torch.float32')
            for name in ('active_fp32','active_amp'):c[name]['syncbn_world']=2
            record['restart']['policy']=cfg.PARITY
            if arm=='candidate':
                c['learning']['changes']={'new':1.}
                raw={'math_oracle':sourcechecks['math_oracle'],
                     'local_learning':sourcechecks['learning'],'local_rejection':sourcechecks['rejection']}
                for label in ('fp32','amp'):
                    raw['boundaries_'+label]=sourcechecks['boundaries'][label]
                    raw['active_local_'+label]=sourcechecks['active_'+label]
                    raw[('primitive_' if method=='transport' else 'source_')+label]=sourcechecks[
                        'primitive' if method=='transport' else 'source_identity'][label]
                if method=='decay':
                    raw.update(call_audit=sourcechecks['call_audit'],physical_contract=sourcechecks['physical_contract'])
                c['components']=dict(passed=True,device='A100',local_native_bn=True,checks=copy.deepcopy(raw))
        for part in ('stream','fixed'):
            for rank in model[part]['ranks']:rank['precision']=source.precision('torch.float16','control' if arm=='control' else cfg.source_arm)
        model['validation']['precision']=source.precision('torch.float32','control' if arm=='control' else cfg.source_arm)
        for r in model['inference'].values():r['precision']=copy.deepcopy(model['validation']['precision'])
        for r in model['profiles']:
            for p in r['profiles']:
                p['stages']={s:dict(calls=1,cpu_us=0.,device_us=1.) for s in ctx.diagnostics.expected_scopes(arm,p['training'])}
        model['diagnostics']=dict(events=8,particles=17,finite=True)
    return ctx,spec,row,launch


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_full_two_a100_evidence_and_projection(method):
    ctx,spec,row,launch=evidence(method)
    result=ctx.evidence.validate(spec,row,launch)
    assert result['passed'] and result['authorizes_training'] is False
    assert {m['arm'] for m in result['models']}=={'control','candidate'}
    assert result['models'][1]['train_hours']>=362
    launch['max_train_hours']=24
    with pytest.raises(ValueError,match='never clamp'):ctx.evidence.validate(spec,row,launch)


@pytest.mark.parametrize('method',tuple(REGISTRY))
@pytest.mark.parametrize('mutation',[
    lambda r:r.update(complete=False),
    lambda r:r['models'].pop(),
    lambda r:r['stream_replay'].pop(),
    lambda r:r['models'][1]['stream']['ranks'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][1]['attempts'].pop(),
    lambda r:r['models'][1]['stream']['ranks'][0]['precision']['sensitive'].clear(),
    lambda r:r['models'][1]['correctness'][1]['checks']['initial_identity'].update(retries=1),
    lambda r:r['models'][1]['correctness'][1]['checks']['initial_identity']['comparisons']['native_repeat'].update(rng_exact=False),
    lambda r:r['models'][1]['correctness'][1]['checks']['initial_amp_identity']['comparisons']['candidate_repeat']['post_forward_state']['exact_keys'].remove('bn.num_batches_tracked'),
    lambda r:r['models'][1]['correctness'][1]['checks']['initial_identity']['comparisons']['native_vs_candidate']['post_forward_state']['batchnorm_errors']['bn.running_mean'].update(max_tolerance_ratio=1.1),
    lambda r:r['models'][1]['correctness'][1]['checks']['active_amp'].update(syncbn_world=1),
    lambda r:r['models'][1]['correctness'][1]['checks']['components']['checks'].pop('math_oracle'),
    lambda r:r['models'][1]['correctness'][1]['checks']['components']['checks']['boundaries_amp'].update(gradients=1),
    lambda r:r['models'][1]['correctness'][1]['checks']['components']['checks']['local_learning'].update(successful_updates=1),
    lambda r:r['models'][1]['correctness'][1]['checks']['rejection']['overflow'].update(rank_local=False),
    lambda r:r['models'][1]['correctness'][1]['restart']['trials'][1]['updates'][0].update(loss=1.01),
    lambda r:r['models'][1]['gpus'][1].update(peak_allocated=38*2**30),
    lambda r:r['models'][1]['profiles'][1]['profiles'][0]['stages'].clear(),
    lambda r:r['models'][1]['prediction_io'].update(events=10),
    lambda r:r['models'][1]['metric_5m'].update(events=10),
    lambda r:r['runtime'].update(platform='tigris'),
])
def test_missing_forged_or_single_rank_evidence_never_authorizes(method,mutation):
    ctx,spec,row,launch=evidence(method);mutation(row)
    with pytest.raises((ValueError,KeyError)):ctx.evidence.validate(spec,row,launch)


@pytest.mark.parametrize('method',tuple(REGISTRY))
def test_owned_storage_budget_and_reserve_only(method,tmp_path,monkeypatch,capsys):
    ctx=Context(method);cfg=ctx.config
    launch=dict(output=str(tmp_path/'new'),auto_production=True)
    needed=cfg.campaign_budget()+cfg.POLICY['reserve_bytes']
    monkeypatch.setattr('shutil.disk_usage',lambda path:SimpleNamespace(free=needed))
    assert ctx.protocol.check_storage(launch)==needed and 'advisory' in capsys.readouterr().err
    monkeypatch.setattr('shutil.disk_usage',lambda path:SimpleNamespace(free=needed-1))
    with pytest.raises(OSError):ctx.protocol.check_storage(launch)

