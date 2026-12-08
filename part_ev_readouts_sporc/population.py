"""Exact jet ledgers plus source-specific health; extrema are never summed."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from importlib import import_module


def empty_counts():return dict(jets=0,method=None,health=None)


def validate(row):
    if set(row)!={'jets','method','health'} or type(row['jets']) is not int or row['jets']<0:
        raise ValueError('Malformed population ledger')
    method=row['method'];h=row['health']
    if method is None:
        if h is not None:raise ValueError('Unattributed health')
    elif method=='origin':
        if h is not None:raise ValueError('Origin has no invented detector-calibration counter')
    elif method=='radiation':
        from part_ev_radiation.evidence import physics
        physics(h,row['jets'])
    elif method=='covariance':
        from part_ev_covariance.evidence import covariance_health
        covariance_health(h,row['jets'])
    else:raise ValueError('Unknown population method')
    return row


def add_counts(a,b):
    validate(a);validate(b)
    if a['method'] is not None and b['method'] is not None and a['method']!=b['method']:
        raise ValueError('Mixed scientific populations')
    if a['jets'] and b['jets'] and (a['method'] is None)!=(b['method'] is None):
        raise ValueError('Missing method health in nonempty population')
    method=a['method'] or b['method'];h=None
    if method in ('radiation','covariance'):
        if a['health'] is None:h=deepcopy(b['health'])
        elif b['health'] is None:h=deepcopy(a['health'])
        elif method=='radiation':h={k:a['health'][k]+b['health'][k] for k in a['health']}
        else:
            from part_ev_covariance.observations import COUNTERS,MAXIMA,MINIMA
            h={k:a['health'][k]+b['health'][k] for k in COUNTERS}
            h.update({k:max(a['health'][k],b['health'][k]) for k in MAXIMA})
            h.update({k:min(a['health'][k],b['health'][k]) for k in MINIMA})
    return validate(dict(jets=a['jets']+b['jets'],method=method,health=h))


@contextmanager
def count_scope(ctx):
    method=ctx.config.method
    factory=({'radiation':'physical_health','covariance':'core_health'}).get(method)
    with (getattr(ctx.observations,factory)() if factory else nullcontext(None)) as health:
        yield dict(method=method,health=health)


def counts_from(scope,events,*,candidate):
    row=dict(jets=events,method=scope['method'] if candidate else None,
             health=deepcopy(scope['health']) if candidate else None)
    return validate(row)


def supported(row):
    validate(row)
    return True  # No invented support/causality cut; source numerical bounds above apply.


def candidate_population(row,method,events):
    validate(row)
    if row['jets']!=events or (events and row['method']!=method):
        raise ValueError('Candidate population/method health missing or changed')
    return row
