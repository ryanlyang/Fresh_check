"""One shared complete Ranger state plus exact per-rank RNG/modes/cursors."""
from copy import deepcopy
from types import SimpleNamespace
import torch
from .config import SCHEMA


def create(ctx):
    native=ctx.source('restart');R=ctx.runtime;cfg=ctx.config
    private_keys={'rng','modes','scaler','loader_generators'}
    def snapshot(base,opt,scaler,state,authority,*,loader_generators,world):
        ctx.model.assert_clear(base)
        local=R.all_call(lambda:native.snapshot(base,opt,scaler,state,authority,loader_generators=loader_generators),world)
        shared={k:v for k,v in local.items() if k not in private_keys}
        identities=R.gather(R.state_digest(shared),world)
        if len(set(identities))!=1:raise ValueError('Model/Ranger/cursors disagree across replicas')
        ranks=R.gather({k:local[k] for k in private_keys},world)
        return dict(schema=SCHEMA,method=cfg.method,world_size=world,state=deepcopy(state),shared=shared,rank_states=ranks)

    def rank_row(row,rank):return dict(row['shared'],**row['rank_states'][rank])

    def validate_payload(row,base,authority,*,cuda_bytes=None,world=2):
        if (set(row)!={'schema','method','world_size','state','shared','rank_states'} or row['schema']!=SCHEMA
            or row['method']!=cfg.method or row['world_size']!=world or len(row['rank_states'])!=world
            or row['state']!=row['shared']['state']):
            raise ValueError('Incomplete two-rank checkpoint authority')
        if any(set(part)!=private_keys for part in row['rank_states']):raise ValueError('Missing rank-local continuation state')
        if 'production_sha256' in authority:
            from .population import candidate_population
            for key,expected in (('physical_train',row['state']['step']*512),
                    ('physical_validation',row['state']['validated_checks']*1280000)):
                candidate_population(row['state'].get(key,{}),cfg.method,expected)
        if cuda_bytes is None and next(base.parameters()).device.type=='cuda':cuda_bytes=torch.cuda.get_rng_state().numel()
        for rank in range(world):
            local=rank_row(row,rank)
            # Native validators retain all model/inventory/RAdam/Lookahead,
            # mode, cursor and loader checks. CUDA coverage is two visible
            # generators per process here, not the Tigris validator's one.
            validation_view=local
            if authority.get('probe')=='frontier_seven_update_v1':
                expected={'probe','origin','diagnostic_validation_interval','diagnostic_validation_batches'}
                if (set(authority)!=expected or type(authority['origin']) is not int or authority['origin']<0
                    or authority['diagnostic_validation_interval']!=4 or authority['diagnostic_validation_batches']!=1):
                    raise ValueError('Invalid isolated diagnostic validation authority')
                state=local['state'];progress=state['step']-authority['origin']
                if (not 0<=state['validated_checks']<=progress//4 or progress//4-state['validated_checks']>1
                    or state['validation_batches_consumed']!=state['validated_checks']):
                    raise ValueError('Diagnostic validation transaction/cursor changed')
                # Native validators differ in whether they expose a short
                # diagnostic interval. Check their unchanged full model/Ranger
                # structure using the same genuine step/moments, while this
                # wrapper independently validates the four-attempt transaction.
                validation_view=dict(local,state=dict(state,validated_checks=0,validation_batches_consumed=0))
            native.validate_payload(validation_view,base,authority,cuda_bytes=None)
            rng=local['rng']['cuda']
            if cuda_bytes is not None:
                if (len(rng)!=2 or any(v.dtype!=torch.uint8 or v.shape!=(cuda_bytes,) for v in rng)):
                    raise ValueError('Both visible CUDA generators required for each rank')
                s=local['scaler']
                if (set(s)!={'scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'}
                    or not isinstance(s['scale'],(int,float)) or not 0<s['scale']<float('inf')
                    or s['growth_factor']!=2. or s['backoff_factor']!=.5 or s['growth_interval']!=2000
                    or type(s['_growth_tracker']) is not int or not 0<=s['_growth_tracker']<2000):
                    raise ValueError('Incomplete rank CUDA GradScaler state')
            elif rng:raise ValueError('CPU proof unexpectedly contains CUDA generators')
            for value in local['loader_generators'].values():torch.Generator().set_state(value)
        scalers=[p['scaler'] for p in row['rank_states']]
        if any(s!=scalers[0] for s in scalers):raise ValueError('Coordinated scaler states diverged')
        return True

    def restore(row,base,opt,scaler,authority,*,rank,world,cuda_bytes=None,apply_rng=False):
        validate_payload(row,base,authority,cuda_bytes=cuda_bytes,world=world)
        local=rank_row(row,rank)
        base.load_state_dict(local['model'],strict=True);opt.load_state_dict(local['optimizer']);scaler.load_state_dict(local['scaler'])
        native.compare(native.cpu_copy(base.state_dict()),local['model'],exact=True)
        native.compare(native.cpu_copy(opt.state_dict()),local['optimizer'],exact=True)
        native.compare(scaler.state_dict(),local['scaler'],exact=True)
        if apply_rng:
            native.restore_rng_modes(base,local)
            from part_ev_fullscale.checkpoint import capture_rank_state
            native.compare(capture_rank_state(base),local['rng'],exact=True)
            native.compare(native.modes(base),local['modes'],exact=True)
        return deepcopy(local['state'])

    def restore_rank(row,base,rank):native.restore_rng_modes(base,rank_row(row,rank))

    def exact_loaded(row,base,opt,scaler,state,authority,loader_generators,world):
        current=snapshot(base,opt,scaler,state,authority,loader_generators=loader_generators,world=world)
        native.compare(current,row,exact=True)

    result=SimpleNamespace(snapshot=snapshot,rank_row=rank_row,validate_payload=validate_payload,restore=restore,
        restore_rank=restore_rank,exact_loaded=exact_loaded,cpu_copy=native.cpu_copy,compare=native.compare)
    if cfg.method=='covariance':
        from .covariance_continuation import compare_trajectory
        def trajectory(actual,reference,*,errors=None):
            return compare_trajectory(actual,reference,original_compare=native.compare,errors=errors)
        result.compare_trajectory=trajectory
    return result
