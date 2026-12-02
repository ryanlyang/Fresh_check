"""Raw error evidence and CPU-light admission for the disposable feature probe."""
import math
from part_ev_modes.config import IDENTITY_PROBE_POLICY,IDENTITY_POLICY
from part_ev_state_compare.identity import validate_post_forward_state

FEATURES=('H8','class_0','class_1','z')


def tensor_evidence(actual,expected,*,rtol,atol):
    import torch
    if (actual.shape!=expected.shape or actual.dtype!=expected.dtype or actual.device!=expected.device
            or not actual.is_floating_point() or not torch.isfinite(actual).all() or not torch.isfinite(expected).all()):
        raise ValueError('Malformed/nonfinite identity feature or gradient')
    error=(actual.detach().double()-expected.detach().double()).abs()
    ratio=error/(atol+rtol*expected.detach().double().abs())
    return dict(shape=list(actual.shape),dtype=str(actual.dtype),exact=torch.equal(actual,expected),
        max_abs_error=float(error.max()) if error.numel() else 0.,
        max_tolerance_ratio=float(ratio.max()) if ratio.numel() else 0.)


def validate_probe(row,spec,*,amp):
    def require(value,message):
        if not value:raise ValueError('Fixed identity probe admission: '+message)
    require(row['policy']==IDENTITY_PROBE_POLICY==spec['identity_probe_policy'],'policy/version')
    require(type(row['optimizer_steps']) is int and type(row['retries']) is int
        and row['optimizer_steps']==row['retries']==0,'no steps or retries')
    require(type(row['local_events']) is int and row['local_events']==8,'single-GH200 full fixture')
    native={'trimmer','embedding','pairs','classifier',*{f'particle_{i}' for i in range(8)},'class_0','class_1'}
    for kind,names in (('warmup',IDENTITY_PROBE_POLICY['warmup_trials']),('trials',IDENTITY_PROBE_POLICY['measurement_trials'])):
        trials=row[kind]
        require([t['name'] for t in trials]==names,'fixed ordered '+kind)
        for trial in trials:
            require(trial['model']==('native' if trial['name'].startswith('native') else 'modes')
                and trial['amp'] is amp and type(trial['forward_backward_calls']) is int and trial['forward_backward_calls']==1
                and trial['native_pipeline']=={n:1 for n in native}
                and all(type(v) is int for v in trial['native_pipeline'].values()),'single native path per trial')
            require(all(trial[k] is True for k in ('full_state_restore_exact','rank_rng_restore_exact',
                'gradients_cleared','parameters_unchanged','optimizer_unchanged','scaler_unchanged','inputs_unchanged')),
                'exact restoration / no warmup mutation')
    require(row['post_warmup_restore']=={m:dict(full_state_exact=True,rank_rng_exact=True,gradients_cleared=True)
        for m in ('native','modes')},'both full states restored after warmup')
    require(all(v is True for r in row['post_warmup_restore'].values() for v in r.values()),'typed exact restore flags')
    shapes={'H8':[11,8,128],'class_0':[1,8,128],'class_1':[1,8,128],'z':[8,128]}
    def error(value,shape,*,bounded,dtype=None):
        require(set(value)=={'shape','dtype','exact','max_abs_error','max_tolerance_ratio'},'complete tensor evidence')
        require(value['shape']==shape and value['dtype'] in ('torch.float32','torch.float16')
            and (dtype is None or value['dtype']==dtype),'tensor shape / dtype')
        require(type(value['exact']) is bool and all(type(value[k]) in (int,float)
            and math.isfinite(value[k]) and value[k]>=0 for k in ('max_abs_error','max_tolerance_ratio')),'finite raw errors')
        require(value['exact']==(value['max_abs_error']==0)
            and (value['max_abs_error']==0)==(value['max_tolerance_ratio']==0),'consistent error evidence')
        if bounded:require(value['max_tolerance_ratio']<=1,'unchanged feature/gradient bound')
    cold=row['cold_features']
    require(set(cold)==set(FEATURES),'cold descriptive coverage')
    for name in FEATURES:error(cold[name],shapes[name],bounded=False)
    require(set(row['comparisons'])==set(IDENTITY_PROBE_POLICY['comparisons']),'native and candidate repeat coverage')
    gradients={n:v for n,v in spec['identity_inventory']['tensors'].items() if v['role']=='parameter'}
    for label,names in IDENTITY_PROBE_POLICY['comparisons'].items():
        comparison=row['comparisons'][label]
        require(comparison['trials']==names and comparison['rng_exact'] is True,'ordered comparisons / RNG')
        require(set(comparison['features'])==set(FEATURES) and set(comparison['gradients'])==set(gradients),
                'all common features and original gradients')
        for name in FEATURES:error(comparison['features'][name],shapes[name],bounded=True)
        for name,metadata in gradients.items():
            error(comparison['gradients'][name],metadata['shape'],bounded=True,dtype=metadata['dtype'])
        validate_post_forward_state(comparison['post_forward_state'],spec['identity_inventory'],IDENTITY_POLICY)
