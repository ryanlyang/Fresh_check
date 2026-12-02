"""Exact restoration and bounded seven-update trajectory probes, not training."""
import copy
import random
from pathlib import Path
import numpy as np
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save, trusted_load, capture_rank_state, restore_rank_state
from part_ev_fullscale.protocol import file_sha256


from types import SimpleNamespace


def create(ctx):
    R,PARITY=ctx.runtime,ctx.config.PARITY

    def cpu_copy(value):
        if isinstance(value,torch.Tensor): return value.detach().cpu().clone()
        if isinstance(value,dict): return {k:cpu_copy(v) for k,v in value.items()}
        if isinstance(value,list): return [cpu_copy(v) for v in value]
        if isinstance(value,tuple): return tuple(cpu_copy(v) for v in value)
        return copy.deepcopy(value)


    def validate_rank_state(model,saved,*,cuda_state_bytes=None,cuda_devices=2):
        """Authenticate RNG/counter structure on CPU without restoring a CUDA RNG."""
        if set(saved)!={'python','numpy','torch','cuda','trimmers'}:raise ValueError('Incomplete native RNG state')
        try:
            random.Random(0).setstate(saved['python'])
            np.random.RandomState(0).set_state(saved['numpy'])
            cpu=saved['torch']
            if not isinstance(cpu,torch.Tensor) or cpu.dtype!=torch.uint8 or cpu.ndim!=1:
                raise ValueError('Malformed CPU RNG tensor')
            torch.Generator(device='cpu').set_state(cpu.cpu())
            expected={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            if set(saved['trimmers'])!=expected or any(type(v) is not int or v<0 for v in saved['trimmers'].values()):
                raise ValueError('Native trimmer counters changed')
            cuda=saved['cuda']
            if not isinstance(cuda,list) or len(cuda)!=(0 if cuda_state_bytes is None else cuda_devices):
                raise ValueError('CUDA RNG device coverage changed')
            for state in cuda:
                if (not isinstance(state,torch.Tensor) or state.dtype!=torch.uint8 or state.ndim!=1
                        or state.numel()!=cuda_state_bytes):raise ValueError('CUDA RNG tensor shape/dtype changed')
        except (TypeError,RuntimeError,KeyError) as exc:raise ValueError('Malformed complete native RNG state') from exc


    def compare(actual,expected,*,exact=False,path='state',details=None):
        worst=0.
        if isinstance(expected,torch.Tensor):
            if not isinstance(actual,torch.Tensor) or actual.shape!=expected.shape or actual.dtype!=expected.dtype:
                raise ValueError('Tensor identity changed: '+path)
            a,b=actual.detach().cpu(),expected.detach().cpu()
            if exact or not a.is_floating_point():
                if not torch.equal(a,b): raise ValueError('Exact tensor changed: '+path)
            else:
                error=(a-b).abs();limit=torch.minimum(torch.full_like(b,PARITY['restart_absolute']),
                    PARITY['restart_atol']+PARITY['restart_rtol']*b.abs())
                if not torch.isfinite(a).all() or not (error<=limit).all():
                    raise ValueError(f'Bounded state error at {path}: {error.max().item()}')
                worst=float(error.max()) if error.numel() else 0.
                if details is not None and worst>details.get('maximum_error',0.):
                    details.update(maximum_error=worst,worst_tensor_path=path)
        elif isinstance(expected,np.ndarray):
            if not np.array_equal(actual,expected): raise ValueError('RNG array changed: '+path)
        elif isinstance(expected,dict):
            if actual.keys()!=expected.keys(): raise ValueError('State keys changed: '+path)
            for k,v in expected.items(): worst=max(worst,compare(actual[k],v,exact=exact,path=path+'.'+str(k),details=details))
        elif isinstance(expected,(list,tuple)):
            if type(actual)!=type(expected) or len(actual)!=len(expected): raise ValueError('State length/type changed: '+path)
            for i,(a,b) in enumerate(zip(actual,expected)):
                worst=max(worst,compare(a,b,exact=exact,path=path+f'.{i}',details=details))
        elif actual!=expected: raise ValueError('Scalar metadata changed: '+path)
        return worst


    def snapshot(base,opt,scaler):
        return cpu_copy(dict(model=base.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=capture_rank_state(base)))

    def pack_snapshot(base,opt,scaler,world):
        local=snapshot(base,opt,scaler)
        hashes=R.gather(R.state_digest({k:v for k,v in local.items() if k!='rng'}),world)
        if len(set(hashes))!=1:raise ValueError('Shared complete state differs between ranks')
        rank_states=R.gather(dict(rng=local['rng'],scaler=local['scaler']),world)
        return dict(shared={k:v for k,v in local.items() if k not in ('rng','scaler')},rank_states=rank_states)

    def rank_snapshot(packed,rank):
        return dict(packed['shared'],**packed['rank_states'][rank])


    def load(saved,base,opt,scaler):
        base.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler']);restore_rank_state(base,saved['rng'])
        compare(snapshot(base,opt,scaler),saved,exact=True)


    def probe(base,model,opt,scaler,device,rank,world,directory):
        directory=Path(directory)
        base.mod.trimmer.enabled=True
        base.mod.trimmer._counter=5
        initial=snapshot(base,opt,scaler)
        all_initial=pack_snapshot(base,opt,scaler,world)
        path=directory/'initial.pt'
        R.root_call(lambda:atomic_torch_save(all_initial,path),rank,world)
        reference=[];evidence=[]
        for trial in ('reference','repeat','disk','resumed'):
            saved=R.all_call(lambda:rank_snapshot(trusted_load(path),rank),world) if trial in ('disk','resumed') else initial
            load(saved,base,opt,scaler)
            rows=[];maximum=0.;differences={};first_difference=None
            for i in range(7):
                if trial=='resumed' and i==3:
                    middle=pack_snapshot(base,opt,scaler,world)
                    midpath=directory/'middle.pt'
                    R.root_call(lambda:atomic_torch_save(middle,midpath),rank,world)
                    saved=R.all_call(lambda:rank_snapshot(trusted_load(midpath),rank),world)
                    load(saved,base,opt,scaler)
                batch=R.fixed_batch(8,7+i%3)
                from part_ev_screen.data import batch_fingerprint
                local_batch=R.split_batch(batch,rank,world)
                input_sha256=batch_fingerprint(local_batch)
                values,y=R.tensors(local_batch,device)
                row=R.step(base,model,opt,scaler,values,y,100+i,world)
                if row['skipped']: raise ValueError('Settled restart probe skipped an update')
                if i==3:
                    # Diagnostic validation boundary: FP32, mode/RNG/trimmer restored.
                    rng=capture_rank_state(base);flags=[(m,m.training) for m in base.modules()]
                    base.eval()
                    def validate_root():
                        with torch.no_grad():
                            from part_ev_screen.precision import model_precision
                            with model_precision(base,device,training=False):pred=base(*values)
                            if not torch.isfinite(pred).all():raise ValueError('Probe validation nonfinite')
                    R.root_call(validate_root,rank,world)
                    for m,flag in flags:m.training=flag
                    restore_rank_state(base,rng)
                state=snapshot(base,opt,scaler)
                if trial=='reference': reference.append((row['loss'],state))
                else:
                    loss,expected=reference[i]
                    limit=min(PARITY['loss_absolute'],PARITY['loss_atol']+PARITY['loss_rtol']*abs(loss))
                    if abs(row['loss']-loss)>limit: raise ValueError('Restart loss bound exceeded')
                    compare(state['rng'],expected['rng'],exact=True)
                    compare(state['scaler'],expected['scaler'],exact=True)
                    maximum=max(maximum,compare(state['model'],expected['model'],path='model',details=differences),
                                compare(state['optimizer'],expected['optimizer'],path='optimizer',details=differences))
                    if maximum>0 and first_difference is None:first_difference=i+1
                    if input_sha256!=evidence[0]['updates'][i]['input_sha256']:
                        raise ValueError('Restart input fingerprint changed')
                rows.append(dict(update=i+1,loss=row['loss'],skipped=row['skipped'],scale=scaler.get_scale(),
                                 lookahead=opt.step_counter,input_sha256=input_sha256,learning_rate=row['learning_rate']))
            evidence.append(dict(trial=trial,updates=rows,max_state_error=maximum,exact_initial_restore=True,
                first_float_difference=first_difference,worst_tensor_path=differences.get('worst_tensor_path')))
        return dict(passed=True,rank=rank,updates=7,trials=evidence,full_state=True,
                    validation_boundaries=1,policy=PARITY,
                    initial_sha256=file_sha256(path),middle_sha256=file_sha256(directory/'middle.pt'))

    exported=locals()
    return SimpleNamespace(**{n:exported[n] for n in ["cpu_copy","validate_rank_state","compare","snapshot","pack_snapshot","rank_snapshot","load","probe"]},trusted_load=trusted_load,
        atomic_torch_save=atomic_torch_save,capture_rank_state=capture_rank_state,restore_rank_state=restore_rank_state)

