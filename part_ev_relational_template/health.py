"""Closed trajectory schema: exact populations; independently valid extrema."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
RAW_PAIR=ContextVar('relational_health_pair',default=None)
GROUPS={**{'outer_'+str(i):{'row_error','target_error','objective','surrogate','displacement'} for i in range(8)},
    'summary':{'energy','competition','pair_fraction','delta','atom_norm','correction'}}
ROOT={'schema','trajectory','population','inventory','saturated','near_zero','gradient_overflow','skipped','gradients'}|set(GROUPS)

@contextmanager
def comparison_raw(actual,reference):
    token=RAW_PAIR.set((actual,reference))
    try:yield
    finally:RAW_PAIR.reset(token)

def number(v):return type(v) in (int,float) and math.isfinite(v)
def validate(row):
    if (set(row)!=ROOT or row['schema']!='relational_template_health_v1'
            or row['trajectory']!='relational_template_trajectory_v1'):raise ValueError('Incomplete relational health schema')
    p=row['population']
    if (set(p)!={'jets','valid_particles','singletons'} or any(type(v) is not int or v<0 for v in p.values())
            or not 1<=p['jets']<=p['valid_particles']<=128*p['jets'] or p['singletons']>p['jets']):raise ValueError('Invalid input counts')
    if row['inventory']!=dict(classes=10,atoms=8,relations=4,outer_updates=8,sweeps=32):raise ValueError('Incomplete finite program inventory')
    for group,fields in GROUPS.items():
        if set(row[group])!=fields:raise ValueError('Missing health fields: '+group)
        for name,d in row[group].items():
            if (set(d)!={'minimum','maximum','count'} or type(d['count']) is not int or d['count']<1
                    or not number(d['minimum']) or not number(d['maximum']) or d['minimum']>d['maximum']):raise ValueError('Malformed health extrema')
            expected=80 if group=='summary' and name=='atom_norm' else p['jets'] if group=='summary' and name=='delta' else 10*p['jets']
            if d['count']!=expected:raise ValueError('Health computation count disagrees with exact population')
        if group.startswith('outer_'):
            if row[group]['row_error']['maximum']>1e-3 or row[group]['target_error']['maximum']>2e-5:raise ValueError('Solver health violation')
        else:
            if (row[group]['energy']['minimum']<-1e-10 or row[group]['competition']['minimum']<-1e-10
                    or row[group]['atom_norm']['minimum']<1e-3 or row[group]['pair_fraction']['minimum']<-1e-10
                    or row[group]['pair_fraction']['maximum']>1+2e-5 or row[group]['delta']['minimum']<.1-2e-5
                    or row[group]['delta']['maximum']>.4+2e-5):raise ValueError('Summary health violation')
    for key in ('saturated','near_zero'):
        d=row[key]
        if (set(d)!={'count','population','examples'} or type(d['count']) is not int or type(d['population']) is not int
                or not 0<=d['count']<=d['population'] or d['population']<1 or len(d['examples'])>4
                or not all(number(x) for x in d['examples'])):raise ValueError('Invalid observational predicate')
        expected=p['jets']+1440 if key=='saturated' else 10*p['jets']
        if d['population']!=expected:raise ValueError('Predicate population disagrees with program inventory')
    if type(row['gradient_overflow']) is not bool or row['skipped'] not in (0,1) or row['gradient_overflow'] and row['skipped']!=1:raise ValueError('Unaccounted overflow')
    if len(row['gradients'])!=309 or len([n for n in row['gradients'] if n.startswith('mod.relational_template.')])!=24:raise ValueError('Missing native/new gradient inventory')
    for d in row['gradients'].values():
        if set(d)!={'norm','elements','finite'} or type(d['elements']) is not int or d['elements']<1 or type(d['finite']) is not bool:raise ValueError('Malformed gradient observation')
        if d['finite']:
            if not number(d['norm']) or d['norm']<0:raise ValueError('Invalid gradient norm')
        elif d['norm'] is not None or not row['gradient_overflow']:raise ValueError('Concealed nonfinite gradient')
    return True

def compare_observations(actual,reference,*,witnesses=()):
    validate(actual);validate(reference);differences=[]
    for key in ('schema','trajectory','population','inventory','gradient_overflow','skipped'):
        if actual[key]!=reference[key]:raise ValueError('Exact health field changed: '+key)
    for group in GROUPS:
        for name in GROUPS[group]:
            a,b=actual[group][name],reference[group][name]
            if a['count']!=b['count']:raise ValueError('Health computation count changed')
            for k in ('minimum','maximum'):
                if a[k]!=b[k]:differences.append(dict(path=group+'.'+name+'.'+k,actual=a[k],reference=b[k]))
    for key in ('saturated','near_zero'):
        a,b=actual[key],reference[key]
        if a['population']!=b['population']:raise ValueError('Predicate population changed')
        if a==b:continue
        crossings=[]
        predicate=(lambda v:abs(v)<=1e-10) if key=='near_zero' else (lambda v:v<.01 or v>.99)
        if a['count']!=b['count']:
            raw=RAW_PAIR.get()
            if raw is not None:
                import numpy as np
                ar=raw[0][key].astype(np.float64).ravel();br=raw[1][key].astype(np.float64).ravel()
                ap=np.abs(ar)<=1e-10 if key=='near_zero' else (ar<.01)|(ar>.99)
                bp=np.abs(br)<=1e-10 if key=='near_zero' else (br<.01)|(br>.99)
                if ar.size!=a['population'] or br.size!=b['population'] or int(ap.sum())!=a['count'] or int(bp.sum())!=b['count']:raise ValueError('Raw predicate counts disagree')
                crossings=[dict(index=int(i),actual=float(ar[i]),reference=float(br[i])) for i in np.flatnonzero(ap!=bp)[:4]]
            else:
                found=[w for w in witnesses if w.get('path')==key and w.get('actual')==a and w.get('reference')==b]
                if not found:raise ValueError('Missing threshold crossing witness')
                crossings=found[0]['crossings']
            if not 1<=len(crossings)<=4 or any(set(v)!={'index','actual','reference'} or not 0<=v['index']<a['population'] or not all(number(v[k]) for k in ('actual','reference')) or predicate(v['actual'])==predicate(v['reference']) for v in crossings):raise ValueError('Invalid predicate crossing')
        differences.append(dict(path=key,actual=a,reference=b,crossings=crossings))
    if actual['gradients'].keys()!=reference['gradients'].keys():raise ValueError('Gradient inventory changed')
    for name,a in actual['gradients'].items():
        b=reference['gradients'][name]
        if a['elements']!=b['elements'] or a['finite']!=b['finite']:raise ValueError('Gradient inventory/health changed')
        if a['norm']!=b['norm']:differences.append(dict(path='gradients.'+name+'.norm',actual=a['norm'],reference=b['norm']))
    return differences

def verify_recorded_pair(actual,reference,proof):
    witnesses=[]
    for record in proof.get('health_differences',[]):
        validate(record['actual']);validate(record['reference'])
        if record['actual']==actual and record['reference']==reference:witnesses.extend(record['differences'])
    return compare_observations(actual,reference,witnesses=witnesses)
