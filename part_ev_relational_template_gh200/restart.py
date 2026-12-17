"""Exact shared Ranger state and genuine per-rank RNG/scaler/health state."""
from copy import deepcopy
from types import SimpleNamespace
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from part_ev_relational_template import restart as native
from .config import SCHEMA,TASK

RAW_PAIRS=ContextVar('relational_template_gh200_raw_pairs',default=None)

@contextmanager
def health_raw(actual,reference):
    token=RAW_PAIRS.set((actual,reference))
    try:yield
    finally:RAW_PAIRS.reset(token)

def create(ctx):
    R=ctx.runtime;private={'rng','modes','scaler','loader_generators','last_health'}
    def snapshot(base,opt,scaler,state,authority,*,loader_generators,world):
        local_state=dict(state,last_health=R.LAST_HEALTH)
        row=native.snapshot(base,opt,scaler,local_state,authority,loader_generators=loader_generators)
        row['last_health']=row['state']['last_health'];row['state']=deepcopy(dict(state,last_health=None))
        shared={k:v for k,v in row.items() if k not in private}
        if len(set(R.gather(R.state_digest(shared),world)))!=1:raise ValueError('Replicas disagree on model/Ranger/canonical counters')
        ranks=R.gather({k:row[k] for k in private},world)
        return dict(schema=SCHEMA,task=TASK,world_size=world,state=deepcopy(shared['state']),shared=shared,rank_states=ranks)
    def local_row(row,rank):
        part=row['rank_states'][rank]
        return dict(row['shared'],state=dict(row['state'],last_health=part['last_health']),
            **{k:v for k,v in part.items() if k!='last_health'})
    def validate_payload(row,base,authority,*,cuda_bytes=None,world=2):
        if cuda_bytes is None and next(base.parameters()).device.type=='cuda':cuda_bytes=torch.cuda.get_rng_state().numel()
        if (set(row)!={'schema','task','world_size','state','shared','rank_states'} or row['schema']!=SCHEMA or row['task']!=TASK
                or row['world_size']!=world or len(row['rank_states'])!=world or row['state']!=row['shared']['state']):
            raise ValueError('Incomplete or wrong GH200 rank-state authority')
        for rank,part in enumerate(row['rank_states']):
            if set(part)!=private:raise ValueError('Missing per-rank private continuation state')
            local=local_row(row,rank);native.validate_payload(local,base,authority,cuda_bytes=None)
            if cuda_bytes is not None:
                rng=part['rng']['cuda'];sc=part['scaler']
                if len(rng)!=1 or any(x.dtype!=torch.uint8 or x.shape!=(cuda_bytes,) for x in rng):raise ValueError('Exactly one visible CUDA generator per rank required')
                if (set(sc)!={'scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'}
                        or not 0<sc['scale']<float('inf') or sc['growth_factor']!=2. or sc['backoff_factor']!=.5
                        or sc['growth_interval']!=2000 or type(sc['_growth_tracker']) is not int
                        or not 0<=sc['_growth_tracker']<2000):raise ValueError('Incomplete actual rank scaler')
            elif next(base.parameters()).device.type=='cpu' and part['rng']['cuda']:
                # CPU completion inspection supplies admitted cuda_bytes; local
                # CPU fixtures cannot silently masquerade as CUDA execution.
                raise ValueError('CUDA state requires admitted runtime byte authority')
        if any(p['scaler']!=row['rank_states'][0]['scaler'] for p in row['rank_states']):raise ValueError('Rank scalers diverged')
        return True
    def restore(row,base,opt,scaler,authority,*,rank=0,world=2,cuda_bytes=None,apply_rng=False):
        validate_payload(row,base,authority,cuda_bytes=cuda_bytes,world=world)
        local=local_row(row,rank);base.load_state_dict(local['model'],strict=True)
        opt.load_state_dict(local['optimizer']);scaler.load_state_dict(local['scaler'])
        native.compare(native.cpu_copy(base.state_dict()),local['model'],exact=True)
        native.compare(native.cpu_copy(opt.state_dict()),local['optimizer'],exact=True)
        native.compare(scaler.state_dict(),local['scaler'],exact=True)
        R.LAST_HEALTH=deepcopy(local['state']['last_health'])
        if apply_rng:restore_rank(row,base,rank)
        return deepcopy(row['state'])
    def restore_rank(row,base,rank):
        native.restore_rng_modes(base,local_row(row,rank));R.LAST_HEALTH=deepcopy(row['rank_states'][rank]['last_health'])
        native.compare(native.capture_rank_state(base),row['rank_states'][rank]['rng'],exact=True)
        native.compare(native.modes(base),row['rank_states'][rank]['modes'],exact=True)
    def exact_loaded(row,base,opt,scaler,state,authority,loader_generators,world):
        current=snapshot(base,opt,scaler,state,authority,loader_generators=loader_generators,world=world)
        native.compare(current,row,exact=True)
    return SimpleNamespace(snapshot=snapshot,validate_payload=validate_payload,restore=restore,restore_rank=restore_rank,
        rank_row=local_row,exact_loaded=exact_loaded,cpu_copy=native.cpu_copy,compare=compare)

cpu_copy=native.cpu_copy
def compare(actual,expected,*,exact=False,errors=None,**kwargs):
    if not exact and isinstance(actual,dict) and 'rank_states' in actual and 'rank_states' in expected:
        from part_ev_relational_template.health import compare_observations,comparison_raw
        from contextlib import nullcontext
        if len(actual['rank_states'])!=len(expected['rank_states']):raise ValueError('Rank state coverage changed')
        copies=[]
        for index,(row,reference) in enumerate(zip(actual['rank_states'],expected['rank_states'])):
            a,b=row['last_health'],reference['last_health']
            if (a is None)!=(b is None):raise ValueError('Rank health coverage changed')
            if a is not None:
                raw=RAW_PAIRS.get()
                with comparison_raw(raw[0][index],raw[1][index]) if raw is not None else nullcontext():
                    differences=compare_observations(a,b)
                if errors is not None and differences:errors.setdefault('health_differences',[]).append(dict(actual=a,reference=b,differences=differences))
            copies.append((dict(row,last_health=None),dict(reference,last_health=None)))
        actual=dict(actual,rank_states=[x[0] for x in copies]);expected=dict(expected,rank_states=[x[1] for x in copies])
    return native.compare(actual,expected,exact=exact,errors=errors,**kwargs)
def restore(*a,**kw):
    from .context import context
    return context().restart.restore(*a,**kw)
def validate_payload(*a,**kw):
    from .context import context
    return context().restart.validate_payload(*a,**kw)
