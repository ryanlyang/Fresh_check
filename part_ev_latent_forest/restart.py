"""Exact full-state restoration and separately bounded later trajectories."""
from copy import deepcopy
import math
import re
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
        if errors is not None and differences:errors.setdefault('health_differences',[]).append(dict(actual=actual,reference=expected,differences=differences))
        return
    if (not exact and type(expected) is float
            and re.fullmatch(r'state(?:\.optimizer)?\.inner\.param_groups\[\d+\]\.buffer\[\d+\]\[[12]\]',path)):
        limit=min(PARITY['restart_absolute'],PARITY['restart_atol']+PARITY['restart_rtol']*abs(expected))
        error=abs(actual-expected)
        if not math.isfinite(actual) or not math.isfinite(expected) or error>limit:raise ValueError('RAdam cache floating trajectory bound: '+path)
        if errors is not None:
            if error>errors.get('max_error',0):errors.update(max_error=error,worst_path=path)
            errors['max_tolerance_ratio']=max(errors.get('max_tolerance_ratio',0.),error/limit)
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
                precision='latent_forest_scoped_v1',native_amp=model.mod.use_amp,
                trimmer_enabled={n:m.enabled for n,m in model.named_modules() if hasattr(m,'_counter')})

def restore_rng_modes(model,row):
    declared=row['modes'];modules=dict(model.named_modules())
    if set(declared['training'])!=set(modules):raise ValueError('Mode inventory changed')
    if declared['precision']!='latent_forest_scoped_v1':raise ValueError('Precision policy changed')
    for name,value in declared['training'].items():
        if type(value) is not bool:raise ValueError('Invalid module mode')
        modules[name].training=value
    for name,value in declared['trimmer_enabled'].items():modules[name].enabled=value
    model.mod.use_amp=declared['native_amp']
    restore_rank_state(model,row['rng'])

def snapshot(model,opt,scaler,state,authority,*,loader_generators=None):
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
    if hasattr(model.mod,'latent_forest'):
        model.mod.latent_forest.validate_buffers()
        for name,value in model.mod.latent_forest.named_buffers():
            if not torch.equal(row['model']['mod.latent_forest.'+name].cpu(),value.detach().cpu()):
                raise ValueError('Fixed forest restart buffer changed: '+name)
    if hasattr(model,'validate_buffers'):
        model.validate_buffers()
        for name,value in model.named_buffers():
            if not torch.equal(row['model'][name].cpu(),value.detach().cpu()):raise ValueError('Fixed restart buffer changed: '+name)
    if not R.finite_state((row['model'],row['optimizer'],row['scaler'])):raise ValueError('Nonfinite restart state')
    opt=row['optimizer'];state=row['state']
    if 'last_health' not in state:raise ValueError('Missing serialized health state')
    if state['last_health'] is not None:
        from .health import validate
        validate(state['last_health'])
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
    if (set(row['modes'])!={'training','precision','trimmer_enabled','native_amp'} or row['modes']['precision']!='latent_forest_scoped_v1'
            or set(row['modes']['trimmer_enabled'])!={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            or any(type(v) is not bool for v in row['modes']['trimmer_enabled'].values())
            or type(row['modes']['native_amp']) is not bool
            or any(type(v) is not bool for v in row['modes']['training'].values())):
        raise ValueError('Invalid named module/native AMP modes')
    rng=row['rng']
    if set(rng)!={'python','numpy','torch','cuda','trimmers'}:raise ValueError('Incomplete RNG state')
    if (rng['torch'].dtype!=torch.uint8 or rng['torch'].ndim!=1
            or set(rng['trimmers'])!={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            or any(type(v) is not int or v<0 for v in rng['trimmers'].values())):
        raise ValueError('Invalid CPU RNG/native trimming state')
    if cuda_bytes is not None and (len(rng['cuda'])!=1 or rng['cuda'][0].dtype!=torch.uint8
            or rng['cuda'][0].shape!=(cuda_bytes,)):
        raise ValueError('CUDA RNG bytes differ from admitted runtime')
    if cuda_bytes is not None:
        scaler=row['scaler']
        if (set(scaler)!={'scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'}
                or not isinstance(scaler['scale'],(float,int)) or not 0<scaler['scale']<float('inf')
                or scaler['growth_factor']!=2. or scaler['backoff_factor']!=.5
                or scaler['growth_interval']!=2000 or type(scaler['_growth_tracker']) is not int
                or not 0<=scaler['_growth_tracker']<2000):
            raise ValueError('Incomplete native CUDA GradScaler growth state')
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

def probe(model,opt,scaler,device,directory,*,learning=None):
    """Populated full Ranger/RNG trials with a diagnostic validation boundary."""
    from part_ev_screen.data import batch_fingerprint
    from part_ev_screen.precision import model_precision
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    # Optimizer's real successful-step counter is reflected in the probe state.
    steps=max((s.get('step',0) for s in opt.inner.state.values()),default=0)
    if learning is None:
        if scaler.is_enabled():raise ValueError('Enabled-scaler continuation requires actual learning attempt history')
        attempts=int(steps);skipped=0
    else:
        attempts=learning['attempts'];skipped=sum(r['skipped'] for r in learning['history'])
        if (attempts!=len(learning['history']) or attempts-skipped!=steps
                or learning['successful_updates']!=steps):raise ValueError('Populated learning attempt/success history differs')
    state=dict(step=attempts,successful_updates=int(steps),amp_skipped_steps=skipped,
        validated_checks=0,train_batches_consumed=attempts,validation_batches_consumed=0,
        phase='train',best_file=None,best_checkpoint_sha256=None,checks=[],last_health=None)
    authority=dict(probe='seven_update_full_state_v1')
    initial=snapshot(model,opt,scaler,state,authority);atomic_torch_save(initial,directory/'initial.pt')
    reference=[];trials=[];reference_raw={}
    from .observations import raw_capture
    from .health import comparison_raw
    for trial in ('uninterrupted','repeat','disk','resumed'):
        source=trusted_load(directory/'initial.pt') if trial in ('disk','resumed') else initial
        state=restore(source,model,opt,scaler,authority);errors={};updates=[];first=None;current_raw={}
        for i in range(7):
            if trial=='resumed' and i==4:
                middle=snapshot(model,opt,scaler,state,authority)
                atomic_torch_save(middle,directory/'middle.pt')
                state=restore(trusted_load(directory/'middle.pt'),model,opt,scaler,authority)
            raw=R.fixed_batch(10,7+i%3);values,y=R.tensors(raw,device)
            with raw_capture(current_raw):result=R.step(model,opt,scaler,values,y,state['step'],amp=device.type=='cuda',audit=i==0)
            if result['skipped']:raise ValueError('Settled restart probe skipped')
            if result['diagnostics']:state['last_health']=deepcopy(result['diagnostics'])
            state['step']+=1;state['successful_updates']+=1;state['train_batches_consumed']+=1
            if i==3:
                with torch.no_grad(),model_precision(model,device,training=False):
                    model.eval();output=model(*values)
                    if not bool(output.isfinite().all()):raise ValueError('Nonfinite probe validation')
            saved=snapshot(model,opt,scaler,state,authority)
            fingerprint=batch_fingerprint(raw)
            if trial=='uninterrupted':reference.append((result['loss'],saved,fingerprint))
            else:
                loss,expected,expected_input=reference[i]
                limit=min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(loss))
                if abs(result['loss']-loss)>limit or fingerprint!=expected_input:
                    raise ValueError('Restart loss/input sequence changed')
                compare(saved['rng'],expected['rng'],exact=True)
                compare(saved['scaler'],expected['scaler'],exact=True)
                compare(saved['modes'],expected['modes'],exact=True)
                compare(saved['optimizer'],expected['optimizer'],errors=errors)
                compare(saved['model'],expected['model'],errors=errors)
                with comparison_raw(current_raw,reference_raw):compare(saved['state'],expected['state'],path='state.state',errors=errors)
                if (errors.get('max_error',0)>0 or errors.get('health_differences')) and first is None:first=i+1
            updates.append(dict(attempt=state['step'],loss=result['loss'],skipped=0,
                lookahead=result['lookahead'],scale=result['scale'],lr=result['learning_rate'],input_sha256=fingerprint))
        if trial=='uninterrupted':reference_raw=deepcopy(current_raw)
        trials.append(dict(trial=trial,updates=updates,exact_restore=True,first_float_difference=first,
                           health=deepcopy(state['last_health']),**errors))
    return dict(passed=True,updates=7,full_state=True,validation_boundaries=1,health_compared=True,
                initial_attempt=attempts,initial_successful_updates=int(steps),initial_skipped=skipped,
                actual_stream_replay_required=True,trials=trials)
