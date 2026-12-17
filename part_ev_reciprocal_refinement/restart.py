"""Exact full-state restoration and separately bounded later trajectories."""
from copy import deepcopy
import math
import re
import random
from pathlib import Path
import numpy as np
import torch
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state,atomic_torch_save,trusted_load
from .config import SCHEMA,TASK,PARITY,recipe
from .model import inventory
from . import runtime as R

def cpu_copy(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    return deepcopy(value)

def compare(actual,expected,*,exact=False,path='state',errors=None):
    if type(actual)!=type(expected):raise ValueError('State type changed: '+path)
    if not exact and path in ('state.state.last_health','state.last_health') and expected is not None:
        from .health import compare_observations
        differences=compare_observations(actual,expected)
        if errors is not None and differences:errors.setdefault('health_differences',[]).append(differences)
        return
    if not exact and type(expected) is float and re.fullmatch(r'state(?:\.optimizer)?\.inner\.param_groups\[\d+\]\.buffer\[\d+\]\[[12]\]',path):
        limit=min(PARITY['restart_absolute'],PARITY['restart_atol']+PARITY['restart_rtol']*abs(expected))
        if not math.isfinite(actual) or abs(actual-expected)>limit:raise ValueError('RAdam cache trajectory bound')
        return
    if isinstance(expected,torch.Tensor):
        if actual.shape!=expected.shape or actual.dtype!=expected.dtype:raise ValueError('Tensor layout changed: '+path)
        a,b=actual.detach().cpu(),expected.detach().cpu()
        if exact or not a.is_floating_point():
            if not torch.equal(a,b):raise ValueError('Exact tensor changed: '+path)
            return
        error=(a.double()-b.double()).abs()
        limit=torch.minimum(torch.full_like(error,PARITY['restart_absolute']),
                            PARITY['restart_atol']+PARITY['restart_rtol']*b.double().abs())
        if not bool(torch.isfinite(a).all()) or not bool((error<=limit).all()):
            raise ValueError(f'Rolling state bound exceeded at {path}: {float(error.max())}')
        worst=float(error.max()) if error.numel() else 0.
        if errors is not None and worst>errors.get('max_error',0):errors.update(max_error=worst,worst_path=path)
        if errors is not None and error.numel():
            errors['max_tolerance_ratio']=max(errors.get('max_tolerance_ratio',0.),float((error/limit).max()))
    elif isinstance(expected,np.ndarray):
        if not np.array_equal(actual,expected):raise ValueError('Exact RNG array changed: '+path)
    elif isinstance(expected,dict):
        if actual.keys()!=expected.keys():raise ValueError('State key coverage changed: '+path)
        for k in expected:compare(actual[k],expected[k],exact=exact,path=path+'.'+str(k),errors=errors)
    elif isinstance(expected,(list,tuple)):
        if len(actual)!=len(expected):raise ValueError('State length changed: '+path)
        for i,(a,b) in enumerate(zip(actual,expected)):compare(a,b,exact=exact,path=f'{path}[{i}]',errors=errors)
    elif actual!=expected:raise ValueError('Exact scalar/counter changed: '+path)

def modes(model):
    return dict(training={n:m.training for n,m in model.named_modules()},
                precision='reciprocal_refinement_scoped_v1',
                trimmer_enabled={n:m.enabled for n,m in model.named_modules() if hasattr(m,'_counter')})

def restore_rng_modes(model,row):
    declared=row['modes'];modules=dict(model.named_modules())
    if set(declared['training'])!=set(modules):raise ValueError('Mode inventory changed')
    if declared['precision']!='reciprocal_refinement_scoped_v1':raise ValueError('Precision policy changed')
    for name,value in declared['training'].items():
        if type(value) is not bool:raise ValueError('Invalid module mode')
        modules[name].training=value
    for name,value in declared['trimmer_enabled'].items():modules[name].enabled=value
    restore_rank_state(model,row['rng'])

def snapshot(model,opt,scaler,state,authority,*,loader_generators=None):
    if opt.inner.degenerated_to_sgd is not True:raise ValueError('Native early RAdam behavior changed')
    return cpu_copy(dict(schema=SCHEMA,authority=authority,task=TASK,inventory=inventory(model),
        model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
        rng=capture_rank_state(model),modes=modes(model),state=state,
        loader_generators={} if loader_generators is None else loader_generators))

def validate_payload(row,model,authority,*,cuda_bytes=None):
    if (set(row)!={'schema','authority','task','inventory','model','optimizer','scaler','rng','modes','state','loader_generators'}
            or row['schema']!=SCHEMA or row['authority']!=authority or row['task']!=TASK
            or row['inventory']!=inventory(model) or set(row['model'])!=set(model.state_dict())):
        raise ValueError('Incomplete/mismatched complete restart authority/inventory')
    for name,value in model.state_dict().items():
        saved=row['model'][name]
        if saved.shape!=value.shape or saved.dtype!=value.dtype:raise ValueError('Restart tensor layout: '+name)
    if hasattr(model,'validate_buffers'):
        model.validate_buffers()
        for name,value in model.fixed_buffers().items():
            if not torch.equal(row['model'][name].cpu(),value.detach().cpu()):raise ValueError('Fixed restart buffer changed: '+name)
    if not R.finite_state((row['model'],row['optimizer'],row['scaler'])):raise ValueError('Nonfinite restart state')
    opt=row['optimizer'];state=row['state']
    for name,module in model.named_modules():
        if isinstance(module,torch.nn.BatchNorm1d):
            if int(row['model'][name+'.num_batches_tracked'])!=state['step']:
                raise ValueError('BN counter differs from attempted forward budget: '+name)
            if bool((row['model'][name+'.running_var']<0).any()):raise ValueError('Negative BN running variance')
    if 'last_health' not in state:raise ValueError('Missing serialized health state')
    if state['last_health'] is not None:
        from .health import validate
        validate(state['last_health'])
        if state['last_health']['attempt']>state['step']:raise ValueError('Health observation beyond committed attempt')
        gradients=state['last_health']['gradients'];sizes={n:p.numel() for n,p in model.named_parameters()}
        if set(gradients)!=set(sizes) or any(gradients[n]['elements']!=size for n,size in sizes.items()):
            raise ValueError('Saved health gradient inventory differs from model')
    if (opt.get('schema')!='full_ranger_v1' or len(opt.get('slow',[]))!=len(list(model.parameters()))
            or type(opt.get('step_counter')) is not int or not 0<=opt['step_counter']<6):
        raise ValueError('Incomplete Ranger slow weights/counter')
    parameters=list(model.parameters())
    for saved,value in zip(opt['slow'],parameters):
        if not isinstance(saved,torch.Tensor) or saved.shape!=value.shape or saved.dtype!=value.dtype:
            raise ValueError('Ranger slow weight layout changed')
    if (any(type(state.get(k)) is not int for k in ('step','successful_updates','amp_skipped_steps',
            'validated_checks','train_batches_consumed','validation_batches_consumed'))
            or not 0<=state['step']<=recipe()['total_steps']
            or state['successful_updates']!=state['step']-state['amp_skipped_steps']
            or not 0<=state['amp_skipped_steps']<=state['step']
            or state['train_batches_consumed']!=state['step']
            or opt['step_counter']!=state['successful_updates']%6
            or not 0<=state['validated_checks']<=state['step']//20000
            or state['step']//20000-state['validated_checks']>1
            or state['validation_batches_consumed']!=state['validated_checks']*2500
            or state['phase'] not in ('train','validation_pending','complete')):
        raise ValueError('Incomplete/mismatched attempt/optimizer/validation cursors')
    if set(row['modes']['training'])!=set(dict(model.named_modules())):
        raise ValueError('Missing named module modes')
    if (set(row['modes'])!={'training','precision','trimmer_enabled'} or row['modes']['precision']!='reciprocal_refinement_scoped_v1'
            or set(row['modes']['trimmer_enabled'])!={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            or any(type(v) is not bool for v in row['modes']['trimmer_enabled'].values())
            or any(type(v) is not bool for v in row['modes']['training'].values())):
        raise ValueError('Invalid named module/native AMP modes')
    rng=row['rng']
    if set(rng)!={'python','numpy','torch','cuda','trimmers'}:raise ValueError('Incomplete RNG state')
    if (rng['torch'].dtype!=torch.uint8 or rng['torch'].ndim!=1
            or set(rng['trimmers'])!={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            or any(type(v) is not int or v<0 for v in rng['trimmers'].values())):
        raise ValueError('Invalid CPU RNG/native trimming state')
    if rng['torch'].shape!=torch.get_rng_state().shape:raise ValueError('CPU RNG format changed')
    try:
        random.Random().setstate(rng['python'])
        private=np.random.RandomState();private.set_state(rng['numpy'])
        torch.Generator(device='cpu').set_state(rng['torch'])
    except (TypeError,ValueError,RuntimeError,IndexError) as error:raise ValueError('Malformed complete RNG state') from error
    npstate=rng['numpy']
    if (not isinstance(npstate,tuple) or len(npstate)!=5 or npstate[0]!='MT19937'
            or not isinstance(npstate[1],np.ndarray) or npstate[1].dtype!=np.uint32 or npstate[1].shape!=(624,)
            or type(npstate[2]) is not int or not 0<=npstate[2]<=624 or npstate[3] not in (0,1)
            or not math.isfinite(npstate[4])):raise ValueError('Malformed private NumPy RNG state')
    if rng['python'][2] is not None and not math.isfinite(rng['python'][2]):raise ValueError('Nonfinite Python RNG cache')
    if cuda_bytes is not None and (len(rng['cuda'])!=1 or rng['cuda'][0].dtype!=torch.uint8
            or rng['cuda'][0].shape!=(cuda_bytes,)):
        raise ValueError('CUDA RNG bytes differ from admitted runtime')
    if cuda_bytes is not None and torch.cuda.is_available():
        try:torch.Generator(device='cuda').set_state(rng['cuda'][0])
        except RuntimeError as error:raise ValueError('Malformed native CUDA RNG state') from error
    if cuda_bytes is not None:
        scaler=row['scaler']
        if (set(scaler)!={'scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'}
                or type(scaler['scale']) is not float or not 0<scaler['scale']<float('inf')
                or scaler['growth_factor']!=2. or scaler['backoff_factor']!=.5
                or scaler['growth_interval']!=2000 or type(scaler['_growth_tracker']) is not int
                or not 0<=scaler['_growth_tracker']<2000):
            raise ValueError('Incomplete native CUDA GradScaler growth state')
    if len(opt['inner']['param_groups'])!=1:raise ValueError('Exactly one unchanged Ranger parameter group required')
    for group in opt['inner']['param_groups']:
        if 'buffer' not in group or len(group['buffer'])!=10:raise ValueError('Missing native RAdam cache')
        if group.get('betas')!=(.95,.999) or group.get('eps')!=1e-5 or group.get('weight_decay')!=0:
            raise ValueError('Native Ranger arithmetic changed')
        from part_ev_fullscale.protocol import learning_rate
        if group['lr']!=learning_rate(max(0,state['step']-1),recipe()):raise ValueError('Saved attempted LR position differs')
        for entry in group['buffer']:
            if not isinstance(entry,list) or len(entry)!=3:raise ValueError('Malformed RAdam cache entry')
            step=entry[0]
            if step is None:
                if entry!=[None,None,None]:raise ValueError('Unpopulated RAdam cache changed')
            elif type(step) is not int or not 1<=step<=state['successful_updates'] or any(
                    type(value) not in (int,float) or not math.isfinite(value) for value in entry[1:]):
                raise ValueError('Populated RAdam cache changed')
    ids=[i for g in opt['inner']['param_groups'] for i in g['params']]
    if ids!=list(range(len(parameters))) or (state['successful_updates']>0 and set(opt['inner']['state'])!=set(ids)):
        raise ValueError('Missing/changed ordered RAdam parameter state')
    for i,moment in opt['inner']['state'].items():
        if i not in ids or set(moment)!={'step','exp_avg','exp_avg_sq'} or moment['step']!=state['successful_updates']:
            raise ValueError('Incomplete RAdam moment/success counter')
        for name in ('exp_avg','exp_avg_sq'):
            if moment[name].shape!=parameters[i].shape or moment[name].dtype!=parameters[i].dtype:
                raise ValueError('RAdam moment layout changed')
    if 'production_sha256' in authority and set(row['loader_generators'])!={'train','val'}:
        raise ValueError('Missing private loader generator state')
    if 'production_sha256' in authority:
        if (state.get('skip_window_start')!=state['step']-state['step']%1000
                or type(state.get('skip_window_skips')) is not int
                or not 0<=state['skip_window_skips']<=state['step']%1000):
            raise ValueError('Missing/mismatched global skip-window continuation')
        streams=state.get('streams',{})
        if set(streams)!={'train','val'}:raise ValueError('Missing consumed/next stream fingerprints')
        for split,count in (('train',state['step']),('val',state['validation_batches_consumed'])):
            entry=streams[split]
            if set(entry)!={'consumed','last_batch_sha256','next_batch_sha256'} or entry['consumed']!=count:
                raise ValueError('Invalid continuation stream descriptor')
            for key in ('next_batch_sha256','last_batch_sha256'):
                value=entry[key]
                if key=='last_batch_sha256' and count==0:
                    if value is not None:raise ValueError('Nonempty initial stream history')
                elif not isinstance(value,str) or re.fullmatch('[0-9a-f]{64}',value) is None:raise ValueError('Invalid stream fingerprint')
    for value in row['loader_generators'].values():
        if not isinstance(value,torch.Tensor) or value.dtype!=torch.uint8 or value.ndim!=1:
            raise ValueError('Invalid private loader generator state')
    return True

def restore(row,model,opt,scaler,authority,*,apply_rng=True,cuda_bytes=None):
    validate_payload(row,model,authority,cuda_bytes=cuda_bytes)
    model.load_state_dict(row['model'],strict=True);opt.load_state_dict(row['optimizer'])
    scaler.load_state_dict(row['scaler'])
    compare(cpu_copy(model.state_dict()),row['model'],exact=True)
    compare(cpu_copy(opt.state_dict()),row['optimizer'],exact=True)
    compare(scaler.state_dict(),row['scaler'],exact=True)
    if apply_rng:
        restore_rng_modes(model,row)
        compare(capture_rank_state(model),row['rng'],exact=True)
        compare(modes(model),row['modes'],exact=True)
    return deepcopy(row['state'])

def probe(model,opt,scaler,device,directory,*,learning=None,proof_binding=None):
    from .restart_probe import run
    if learning is None:raise ValueError('Actual populated learning history required')
    return run(model,opt,scaler,device,directory,learning,proof_binding=proof_binding)
