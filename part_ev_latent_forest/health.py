"""Closed forest-specific trajectory policy; no optimizer/discrete-state waiver."""
from contextlib import contextmanager
import math
from .inference import HEALTH_FIELDS

SUMMARY={'q','alpha','correction','multiplicity','root_fraction','variance_fraction','entropy_fraction','distinct_support','effective_fraction'}
ROOT={'schema','trajectory','population','inventory','health','summary','gradient_overflow','skipped','gradients'}

@contextmanager
def comparison_raw(actual,reference):
    # No threshold predicates have been declared for this method.
    yield

def number(x):return type(x) in (int,float) and math.isfinite(x)

def validate(row):
    if (set(row)!=ROOT or row['schema']!='latent_forest_health_v1' or row['trajectory']!='latent_forest_trajectory_v1'):
        raise ValueError('Incomplete forest health schema')
    p=row['population']
    if (set(p)!={'events','singletons','valid_nodes','valid_pairs'} or any(type(v) is not int or v<0 for v in p.values())
            or not 1<=p['events']<=p['valid_nodes']<=128*p['events'] or p['singletons']>p['events']
            or not 0<=p['valid_pairs']<=127*p['valid_nodes']):raise ValueError('Invalid forest population')
    if row['inventory']!=dict(graphs=1,core_dtype='torch.float64',failures=0):raise ValueError('Forest method/precision/failure inventory')
    for group,fields in (('health',set(HEALTH_FIELDS)),('summary',SUMMARY)):
        if set(row[group])!=fields:raise ValueError('Missing forest health fields')
        for key,r in row[group].items():
            expected=p['valid_nodes'] if key=='q' else 10*p['events'] if key=='correction' else p['events']
            if (set(r)!={'minimum','maximum','count'} or r['count']!=expected or type(r['count']) is not int
                    or not number(r['minimum']) or not number(r['maximum']) or r['minimum']>r['maximum']):
                raise ValueError('Malformed forest health extrema/count')
    bounds=dict(residual=(0,1e-10),skew_t=(0,1e-12),skew_k=(0,1e-12),row_error=(0,1e-10),
        conservation=(0,128e-9),probability_min=(-1e-10,1+1e-10),probability_max=(-1e-10,1+1e-10),
        entropy=(-128e-10,127*math.log(129)+128e-10),variance=(-128e-10,127/4+128e-10),
        distinct=(-128e-10,128*127+128e-10),mean=(1-128e-10,128+128e-10),
        effective=(1-128e-10,128+128e-10),moment_excess=(-1,128e-10))
    bounds.update(q=(1/3-1e-12,3+1e-12),alpha=(.125-1e-12,256+1e-12),
        multiplicity=(math.log(2)/math.log(129)-1e-12,1+1e-12),root_fraction=(1/128-1e-10,1+1e-10),
        variance_fraction=(-1e-10,.25+1e-10),entropy_fraction=(-1e-10,1+1e-10),
        distinct_support=(-128e-10,1+1e-10),effective_fraction=(1/128-1e-10,1+1e-10))
    for key,(low,high) in bounds.items():
        r=row['health'].get(key,row['summary'].get(key))
        if not low<=r['minimum']<=r['maximum']<=high:raise ValueError('Forest health bound: '+key)
    if type(row['gradient_overflow']) is not bool or type(row['skipped']) is not int or row['skipped'] not in (0,1) or row['gradient_overflow'] and row['skipped']!=1:
        raise ValueError('Unaccounted native AMP overflow')
    if len(row['gradients'])!=308 or sum(n.startswith('mod.latent_forest.') for n in row['gradients'])!=23:
        raise ValueError('Incomplete forest/native gradient inventory')
    for r in row['gradients'].values():
        if (set(r)!={'elements','finite'} or type(r['elements']) is not int or r['elements']<1
                or type(r['finite']) is not bool or not r['finite'] and not row['gradient_overflow']):
            raise ValueError('Concealed invalid gradient')
    return True

def compare_observations(actual,reference,*,witnesses=()):
    validate(actual);validate(reference);differences=[]
    for key in ROOT-{'health','summary'}:
        if actual[key]!=reference[key]:raise ValueError('Exact forest health field changed: '+key)
    for group in ('health','summary'):
        for name in actual[group]:
            a,b=actual[group][name],reference[group][name]
            if a['count']!=b['count']:raise ValueError('Exact forest health population changed')
            for k in ('minimum','maximum'):
                if a[k]!=b[k]:differences.append(dict(path=group+'.'+name+'.'+k,actual=a[k],reference=b[k]))
    return differences

def verify_recorded_pair(actual,reference,proof):
    differences=compare_observations(actual,reference)
    if differences and not any(r.get('actual')==actual and r.get('reference')==reference and r.get('differences')==differences
                               for r in proof.get('health_differences',[])):
        raise ValueError('Missing recorded forest trajectory differences')
    return differences
