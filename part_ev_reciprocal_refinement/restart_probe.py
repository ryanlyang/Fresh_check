"""Populated continuation trajectories, real overflow, raw per-step state proofs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
from part_ev_screen.data import batch_fingerprint
from part_ev_screen.precision import model_precision
from . import restart as S,runtime as R,packets as Q
from .engine import initial_state

def state_hash(value):
    h=hashlib.sha256()
    def add(x):
        h.update(type(x).__name__.encode())
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy();h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
        elif isinstance(x,np.ndarray):h.update(str((x.shape,x.dtype)).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):add(k);add(x[k])
        elif isinstance(x,(tuple,list)):
            for v in x:add(v)
        else:h.update(repr(x).encode())
    add(value);return h.hexdigest()

class StateBank:
    def __init__(self,root):self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
    def put(self,row):
        from . import protocol as P
        key=state_hash(row);relative='probes/states/'+key+'.pt';path=P.owned(self.root,relative)
        if path.exists():
            S.compare(trusted_load(path),row,exact=True)
            from . import protocol as P
            return dict(file=relative,sha256=P.sha(path),bytes=path.stat().st_size)
        if len(list((self.root/'probes/states').glob('*.pt')))>=96:raise ValueError('96 distinct raw full-state packet cap exceeded')
        return Q.save(self.root,relative,row,limit=64*2**20)

def binding(spec,job,gpu):
    return dict(campaign_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],job=str(job),gpu=gpu,kind='probe')

def run(model,opt,scaler,device,directory,learning,*,proof_binding=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    root=directory.parent.parent;bank=StateBank(root)
    state=initial_state();attempts=learning['attempts'];skips=sum(r['skipped'] for r in learning['history'])
    state.update(step=attempts,successful_updates=attempts-skips,amp_skipped_steps=skips,
                 train_batches_consumed=attempts,probe_validation_batches=0)
    auth=dict(probe='reciprocal_twelve_success_continuation_v1',binding=proof_binding)
    initial=S.snapshot(model,opt,scaler,state,auth);path=root/bank.put(initial)['file']
    S.compare(trusted_load(path),initial,exact=True)
    references={};rows=[];split=None
    def trajectory(origin,name,*,inject=False):
        nonlocal state,split
        state=S.restore(origin,model,opt,scaler,auth);before=deepcopy(state);records=[];successes=0;split_done=False
        for index in range(64):
            if name=='resumed' and successes==3 and not split_done:
                mid=S.snapshot(model,opt,scaler,state,auth);middle_path=root/bank.put(mid)['file']
                state=S.restore(trusted_load(middle_path),model,opt,scaler,auth)
                split_done=True
            raw=R.fixed_batch(10,7+index%3);v,y=R.tensors(raw,device)
            pre=S.snapshot(model,opt,scaler,state,auth) if inject and index==0 else None
            row=R.step(model,opt,scaler,v,y,state['step'],amp=device.type=='cuda',inject_overflow=inject and index==0,audit=index==0)
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped'];state['successful_updates']=state['step']-state['amp_skipped_steps']
            if row['diagnostics'] is not None:state['last_health']=deepcopy(row['diagnostics'])
            successes+=1-row['skipped']
            if successes==4 and not row['skipped']:
                state['phase']='validation_pending'
                with torch.no_grad(),model_precision(model,device,training=False):
                    model.eval();logits=model(*v)
                    if not logits.isfinite().all():raise ValueError('Nonfinite diagnostic validation')
                state['probe_validation_batches']+=1;state['phase']='train'
            post=S.snapshot(model,opt,scaler,state,auth)
            if pre is not None:
                if row['skipped']!=1:raise ValueError('Native GradScaler did not skip injected overflow')
                S.compare(post['optimizer'],pre['optimizer'],exact=True)
                for n,p in model.named_parameters():S.compare(post['model'][n],pre['model'][n],exact=True)
                for n,m in model.named_modules():
                    if isinstance(m,torch.nn.BatchNorm1d) and int(post['model'][n+'.num_batches_tracked'])!=int(pre['model'][n+'.num_batches_tracked'])+1:raise ValueError('Overflow BN advance')
            record=dict(attempt=state['step'],successes=successes,input_sha256=batch_fingerprint(raw),
                loss=row['loss'],skipped=row['skipped'],scale=row['scale'],lookahead=row['lookahead'],
                learning_rate=row['learning_rate'],growth_tracker=row['growth_tracker'],state=bank.put(post))
            records.append(record)
            family='overflow' if inject else 'ordinary'
            if family not in references:pass
            else:
                if index>=len(references[family]):raise ValueError('Continuation attempts differ')
                expected=references[family][index];expected_state=Q.load(root,expected['state'])
                limit=min(2e-4,1e-4+1e-5*abs(expected['loss']))
                if abs(record['loss']-expected['loss'])>limit:raise ValueError('Continuation CE bound')
                for key in ('attempt','successes','input_sha256','skipped','scale','lookahead','learning_rate','growth_tracker'):
                    if record[key]!=expected[key]:raise ValueError('Continuation discrete state: '+key)
                for key in ('rng','scaler','modes','loader_generators'):S.compare(post[key],expected_state[key],exact=True)
                for key in ('model','optimizer','state'):S.compare(post[key],expected_state[key],path='state.'+key)
            if not inject and name=='uninterrupted' and successes==3:split=deepcopy(post)
            if successes==12:break
        if successes!=12:raise ValueError('Continuation exhausted64 attempts')
        family='overflow' if inject else 'ordinary'
        if family not in references:references[family]=records
        elif len(records)!=len(references[family]):raise ValueError('Continuation tail count differs')
        rows.append(dict(trial=name,initial_state=bank.put(origin),records=records,successes=12))
    for trial in ('uninterrupted','repeat','disk','resumed'):
        trajectory(trusted_load(path) if trial in ('disk','resumed') else initial,trial)
    if device.type=='cuda':
        overflow_path=root/bank.put(split)['file']
        for trial in ('overflow_reference','overflow_restored','overflow_restored_again'):
            trajectory(trusted_load(overflow_path),trial,inject=True)
    return dict(passed=True,kind='probe',binding=proof_binding,updates=12,full_state=True,exact_restore=True,
        overflow_executed=device.type=='cuda',trials=rows,raw_states=True)
