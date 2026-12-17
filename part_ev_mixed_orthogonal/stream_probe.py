"""Actual ROOT/two-worker continuation with two independently restored tails."""
from copy import deepcopy
from pathlib import Path
import torch
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_fullscale.checkpoint import seed_everything,atomic_torch_save,trusted_load
from part_ev_screen.data import batch_fingerprint
from part_ev_screen.precision import model_precision
from . import runtime as R,restart as S,packets as Q
from .engine import initial_state
from .streams import TrackedIterator
from .restart_probe import StateBank,binding

def run(spec,device,output):
    root=Path(output);bank=StateBank(root);model,opt,scaler=R.fresh('candidate',device)
    state=initial_state();state['probe_validation_batches']=0;loaders={};iterators={}
    import os
    auth=dict(probe='actual_root_diagnostic_v1',binding=binding(spec,os.environ.get('SLURM_JOB_ID'),spec['_probe_gpu']))
    def make():
        for split in ('train','val'):
            loaders[split],_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
            iterators[split]=TrackedIterator(iter(loaders[split]))
    def close():
        for loader in loaders.values():shutdown_loader(loader)
        loaders.clear();iterators.clear()
    def snap():
        state['streams']={k:v.witness() for k,v in iterators.items()}
        return S.snapshot(model,opt,scaler,state,auth,loader_generators={k:v.generator.get_state() for k,v in loaders.items()})
    def update(success_target):
        rows=[];validation_hash=None
        if state['phase']=='validation_pending':
            raw=next(iterators['val']);validation_hash=batch_fingerprint(raw);v,y=R.tensors(raw,device)
            with torch.no_grad(),model_precision(model,device,training=False):
                model.eval();pred=model(*v)
            if not pred.isfinite().all():raise ValueError('Actual ROOT validation nonfinite')
            state['probe_validation_batches']+=1;state['phase']='train'
        successes=0
        for i in range(64):
            if R.stopped():raise TimeoutError('Actual ROOT continuation interrupted')
            raw=next(iterators['train']);v,y=R.tensors(raw,device)
            if len(y)!=512:raise ValueError('ROOT probe requires batch512')
            r=R.step(model,opt,scaler,v,y,state['step'],amp=True,audit=i==0)
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=r['skipped'];state['successful_updates']=state['step']-state['amp_skipped_steps']
            if r['diagnostics'] is not None:state['last_health']=deepcopy(r['diagnostics'])
            successes+=1-r['skipped'];saved=snap()
            rows.append(dict(input_sha256=batch_fingerprint(raw),loss=r['loss'],skipped=r['skipped'],
                scale=r['scale'],lookahead=r['lookahead'],learning_rate=r['learning_rate'],state=bank.put(saved)))
            if successes==success_target:return rows,validation_hash
        raise ValueError('ROOT continuation exhausted64 attempts')
    trials=[]
    try:
        make();seed_everything(101);update(3);state['phase']='validation_pending';saved=snap()
        origin=bank.put(saved);path=root/origin['file'];S.compare(trusted_load(path),saved,exact=True)
        reference,vhash=update(3)
        trials.append(dict(trial='reference',initial_state=origin,validation_sha256=vhash,records=reference))
    finally:close()
    for name in ('restored','restored_again'):
        model,opt,scaler=R.fresh('candidate',device);disk=trusted_load(path)
        state=S.restore(disk,model,opt,scaler,auth,apply_rng=False)
        try:
            make()
            R.replay(iterators['train'],state['train_batches_consumed']);R.replay(iterators['val'],state['probe_validation_batches'])
            for split,loader in loaders.items():
                iterators[split].verify(state['streams'][split]);S.compare(loader.generator.get_state(),disk['loader_generators'][split],exact=True)
            S.restore_rng_modes(model,disk);rows,observed=update(3)
            if observed!=vhash or len(rows)!=len(reference):raise ValueError('ROOT validation/attempt count changed')
            for a,b in zip(rows,reference):
                for key in ('input_sha256','skipped','scale','lookahead','learning_rate'):
                    if a[key]!=b[key]:raise ValueError('ROOT input/discrete trajectory changed')
                if abs(a['loss']-b['loss'])>min(2e-4,1e-4+1e-5*abs(b['loss'])):raise ValueError('ROOT loss trajectory bound')
                actual,expected=Q.load(root,a['state']),Q.load(root,b['state'])
                for key in ('rng','scaler','modes','loader_generators'):S.compare(actual[key],expected[key],exact=True)
                for key in ('model','optimizer','state'):S.compare(actual[key],expected[key],path='state.'+key)
            trials.append(dict(trial=name,initial_state=origin,validation_sha256=observed,records=rows))
        finally:close()
    return dict(passed=True,kind='actual_root_probe',binding=auth['binding'],trials=trials,private_generators=True,batch=512,workers=2)

def validate(row,root,spec,job,gpu):
    from .model import build_model
    if row.get('kind')!='actual_root_probe' or row.get('binding')!=binding(spec,job,gpu) or row.get('batch')!=512 or row.get('workers')!=2:
        raise ValueError('Unbound real ROOT continuation')
    if [r['trial'] for r in row['trials']]!=['reference','restored','restored_again']:raise ValueError('Missing repeated ROOT tail')
    model=build_model();reference=row['trials'][0]
    for trial in row['trials']:
        origin=Q.load(root,trial['initial_state']);S.validate_payload(origin,model,origin['authority'],cuda_bytes=gpu['cuda_rng_state_bytes'])
        if origin['state']['phase']!='validation_pending' or origin['state']['probe_validation_batches']!=0 or origin['state']['validated_checks']!=0:raise ValueError('Forged diagnostic validation')
        if trial['validation_sha256']!=reference['validation_sha256'] or len(trial['records'])!=len(reference['records']):raise ValueError('ROOT cursor population changed')
        successes=0
        for a,b in zip(trial['records'],reference['records']):
            actual,expected=Q.load(root,a['state']),Q.load(root,b['state'])
            S.validate_payload(actual,model,actual['authority'],cuda_bytes=gpu['cuda_rng_state_bytes'])
            if actual['state']['probe_validation_batches']!=1 or actual['state']['validated_checks']!=0:raise ValueError('Diagnostic authority cannot commit production checks')
            successes+=1-a['skipped']
            if any(a[k]!=b[k] for k in ('input_sha256','skipped','scale','lookahead','learning_rate')):raise ValueError('ROOT exact transcript')
            if abs(a['loss']-b['loss'])>min(2e-4,1e-4+1e-5*abs(b['loss'])):raise ValueError('ROOT CE bound')
            for key in ('rng','scaler','modes','loader_generators'):S.compare(actual[key],expected[key],exact=True)
            for key in ('model','optimizer','state'):S.compare(actual[key],expected[key],path='state.'+key)
        if successes!=3:raise ValueError('ROOT probe needs three actual successful calls per tail')
