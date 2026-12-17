"""Paired 10+40 instrumentation parity, raw worst witness for every gradient unit."""
import time
import torch
from part_ev_fullscale.checkpoint import capture_rank_state
from . import runtime as R,restart as S,packets as Q
from .engine import initial_state
from .verification import gradients

def run(root,device):
    model,opt,scaler=R.fresh('candidate',device,trim=False)
    origin=S.snapshot(model,opt,scaler,initial_state(),dict(probe='paired_instrumentation_v1'))
    v,y=R.tensors(R.fixed_batch(512,128),device);reference=[];worst={};arms=[]
    for audited in (False,True):
        S.restore(origin,model,opt,scaler,origin['authority']);times=[];rows=[];precision=None
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        for i in range(50):
            R.synchronize(device);start=time.monotonic()
            r=R.step(model,opt,scaler,v,y,i,amp=device.type=='cuda',audit=audited)
            R.synchronize(device);elapsed=time.monotonic()-start
            if audited and i==49:precision=r['precision']
            if i<10:continue
            g=gradients(model);record={k:r[k] for k in ('attempt','loss','skipped','scale','lookahead','growth_tracker','learning_rate')}
            bn={n:int(m.num_batches_tracked) for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm1d)}
            rng=S.cpu_copy(capture_rank_state(model))
            if not audited:reference.append((record,g,rng,bn))
            else:
                ref,rg,rrng,rbn=reference[i-10]
                for key in record:
                    if key=='loss':
                        if abs(record[key]-ref[key])>min(2e-4,1e-4+1e-5*abs(ref[key])):raise ValueError('Instrumentation loss differs')
                    elif record[key]!=ref[key]:raise ValueError('Instrumentation discrete result changed')
                S.compare(rng,rrng,exact=True)
                if bn!=rbn:raise ValueError('Instrumentation BN progression changed')
                for name in g:
                    actual,expected=Q.gradient_units(name,g[name]),Q.gradient_units(name,rg[name])
                    for unit in actual:
                        witness=Q.close(actual[unit],expected[unit],rtol=2e-4,atol=2e-5)
                        if unit not in worst or witness['maximum_tolerance_ratio']>=worst[unit]['comparison']['maximum_tolerance_ratio']:
                            worst[unit]=dict(attempt=i+1,actual=actual[unit],reference=expected[unit],comparison=witness)
            rows.append(record);times.append(elapsed)
        arms.append(dict(audited=audited,settling=10,measured=40,seconds=sum(times),attempts=rows,
          allocated=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
          reserved=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None))
    packet=Q.save(root,'probes/audit_pair.pt',dict(worst=worst),limit=32*2**20)
    return dict(passed=True,arms=arms,packet=packet,precision=precision,raw_units=len(worst),
      capture='Raw gradient copying is outside each measured step in both arms; all40 comparisons executed.')

def validate(row,root,spec):
    from .precision import validate as precision
    if [r['audited'] for r in row['arms']]!=[False,True] or any(r['settling']!=10 or r['measured']!=40 or len(r['attempts'])!=40 or r['seconds']<=0 for r in row['arms']):raise ValueError('Incomplete audited/unaudited10+40 arms')
    raw=Q.load(root,row['packet']);expected=set()
    for p in spec['model_inventories']['candidate']:
        expected.update(Q.gradient_units(p['name'],torch.empty(p['shape'])))
    if set(raw['worst'])!=expected or row['raw_units']!=len(expected):raise ValueError('Incomplete audit gradient unit witnesses')
    for r in raw['worst'].values():
        result=Q.close(r['actual'],r['reference'],rtol=2e-4,atol=2e-5)
        if result!=r['comparison'] or not 11<=r['attempt']<=50:raise ValueError('Changed instrumentation comparison')
    for a,b in zip(row['arms'][0]['attempts'],row['arms'][1]['attempts']):
        if any(a[k]!=b[k] for k in a if k!='loss') or abs(a['loss']-b['loss'])>min(2e-4,1e-4+1e-5*abs(a['loss'])):raise ValueError('Audited attempt transcript mismatch')
    precision(row['precision'],'torch.float16',inventory=spec['linear_inventories']['candidate'],backward=True)
