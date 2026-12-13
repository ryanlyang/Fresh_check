"""Closed particle_field_trajectory_v1 observations; no tensor bound is waived."""
import math
import struct
from contextlib import contextmanager
from contextvars import ContextVar
from .config import TENSORS,POLICY

FIELDS=dict(normalization={'denominator','gain'},
    measures={'sum_error','floor_margin','denominator','support','relative_support','statistics','support_lower_error','support_upper_error'},
    field={'coefficient','correction','real_response','imag_response','returned','U','D','theta_R','theta_I','constant_error','absolute_summand_scale'},
    local={'neighbor_mass','contrast'},updates={'field_ratio','ffn_ratio'},geometry={'count','energy_log','basis','local_mass'})
ROOT={'schema','trajectory','population','input_sha256','inventory','geometry','blocks','normalization','measures','gate_saturated',
    'gradient_overflow','skipped','gradients'}
BLOCK={'normalization','measures','field','local','updates','gate_saturated','coefficient_near_zero'}
RAW_PAIR=ContextVar('particle_field_health_pair',default=None)

@contextmanager
def comparison_raw(actual,reference):
    token=RAW_PAIR.set((actual,reference))
    try:yield
    finally:RAW_PAIR.reset(token)

def number(v):return type(v) in (float,int) and math.isfinite(v)
def distribution(row,fields):
    if set(row)!=fields:raise ValueError('Incomplete field health distribution inventory')
    for value in row.values():
        if (set(value)!={'minimum','maximum','count'} or type(value['count']) is not int or value['count']<1
                or not all(number(value[k]) for k in ('minimum','maximum')) or value['minimum']>value['maximum']):
            raise ValueError('Nonfinite/malformed field health distribution')

def threshold(row):
    if (set(row)!={'count','population','examples'} or type(row['count']) is not int or type(row['population']) is not int
            or not 0<=row['count']<=row['population'] or row['population']<1 or len(row['examples'])>4
            or not all(number(v) for v in row['examples'])):raise ValueError('Invalid bounded threshold observations')

def validate(row):
    if not isinstance(row,dict) or set(row)!=ROOT or row['schema']!='particle_field_health_v1' or row['trajectory']!='particle_field_trajectory_v1':
        raise ValueError('Incomplete typed particle-field health authority')
    p=row['population']
    if (set(p)!={'jets','valid_particles','singletons','zero_energy_jets','eta_tails'} or any(type(v) is not int or v<0 for v in p.values())
            or not 1<=p['jets']<=p['valid_particles']<=128*p['jets'] or p['singletons']>p['jets']
            or p['zero_energy_jets']>p['jets'] or p['eta_tails']>p['valid_particles']):raise ValueError('Invalid exact input health population')
    if row['inventory']!=dict(depth=12,eta_modes=8,phi_frequencies=16,channels=32) or set(row['blocks'])!={str(i) for i in range(12)}:
        raise ValueError('Missing full field block/mode health coverage')
    digest=row['input_sha256']
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Missing input fingerprint')
    distribution(row['geometry'],FIELDS['geometry'])
    for item in [row]+list(row['blocks'].values()):
        if item is not row and set(item)!=BLOCK:raise ValueError('Incomplete block health')
        for name in ('normalization','measures'):distribution(item[name],FIELDS[name])
        threshold(item['gate_saturated']);m=item['measures']
        if (m['sum_error']['maximum']>POLICY['measure_sum_atol'] or m['sum_error']['minimum']<0
                or m['floor_margin']['minimum']<-POLICY['measure_sum_atol']
                or not .5-1e-5<=m['denominator']['minimum']<=m['denominator']['maximum']<=1.5+1e-5
                or m['support']['minimum']<1-2e-5 or m['relative_support']['maximum']>1+2e-5
                or max(m[k]['maximum'] for k in ('support_lower_error','support_upper_error'))>2e-5
                or item['normalization']['denominator']['minimum']<=0):raise ValueError('Measure/support/RMS numerical-health bound')
        if item is not row:
            for name in ('field','local','updates'):distribution(item[name],FIELDS[name])
            threshold(item['coefficient_near_zero'])
            if (item['field']['constant_error']['maximum']>2e-5 or item['field']['constant_error']['minimum']<0
                    or item['local']['neighbor_mass']['minimum']<0 or item['local']['neighbor_mass']['maximum']>127+2e-5
                    or max(abs(item['local']['contrast'][k]) for k in ('minimum','maximum'))>2+2e-5):raise ValueError('Density/local identity health bound')
    if type(row['gradient_overflow']) is not bool or row['skipped'] not in (0,1) or row['gradient_overflow'] and row['skipped']!=1:
        raise ValueError('Unaccounted gradient overflow')
    if len(row['gradients'])!=TENSORS:raise ValueError('Missing field parameter-gradient health')
    for grad in row['gradients'].values():
        if set(grad)!={'norm','elements','finite'} or type(grad['elements']) is not int or grad['elements']<1 or type(grad['finite']) is not bool:
            raise ValueError('Malformed parameter-gradient observation')
        if grad['finite']:
            if not number(grad['norm']) or grad['norm']<0:raise ValueError('Invalid finite gradient norm')
        elif grad['norm'] is not None or not row['gradient_overflow']:raise ValueError('Concealed nonfinite parameter gradient')
    return True

def compare_observations(actual,reference,*,witnesses=()):
    validate(actual);validate(reference);differences=[]
    for key in ('schema','trajectory','population','input_sha256','inventory','gradient_overflow','skipped'):
        if actual[key]!=reference[key]:raise ValueError('Exact field health identity/population changed: '+key)
    if set(actual['gradients'])!=set(reference['gradients']):raise ValueError('Gradient inventory changed')
    def distributions(a,b,path):
        for name in a:
            if a[name]['count']!=b[name]['count']:raise ValueError('Exact health computation count changed: '+path+'.'+name)
            for edge in ('minimum','maximum'):
                if a[name][edge]!=b[name][edge]:differences.append(dict(path=path+'.'+name+'.'+edge,actual=a[name][edge],reference=b[name][edge]))
    def predicates(a,b,path,kind):
        if a['population']!=b['population']:raise ValueError('Exact threshold population changed: '+path)
        if a==b:return
        crossings=[]
        predicate=(lambda x:abs(x)<=1e-6) if kind=='coefficient_near_zero' else (lambda x:x<.01 or x>.99)
        if a['count']!=b['count']:
            raw=RAW_PAIR.get()
            if raw is not None:
                import numpy as np
                ar=raw[0][path].astype(np.float64).ravel();br=raw[1][path].astype(np.float64).ravel()
                ap=(np.abs(ar)<=1e-6) if kind=='coefficient_near_zero' else (ar<.01)|(ar>.99)
                bp=(np.abs(br)<=1e-6) if kind=='coefficient_near_zero' else (br<.01)|(br>.99)
                if ar.size!=a['population'] or br.size!=b['population'] or int(ap.sum())!=a['count'] or int(bp.sum())!=b['count']:
                    raise ValueError('Raw rounded threshold evidence disagrees with counts')
                crossings=[dict(index=int(i),actual=float(ar[i]),reference=float(br[i])) for i in np.flatnonzero(ap!=bp)[:4]]
            else:
                matched=[w for w in witnesses if w.get('path')==path and w.get('actual')==a and w.get('reference')==b]
                if not matched:raise ValueError('Missing raw threshold crossing evidence: '+path)
                crossings=matched[0]['crossings']
            if not 1<=len(crossings)<=4:raise ValueError('Bounded actual crossing examples required')
            indices=set()
            for point in crossings:
                if (set(point)!={'index','actual','reference'} or type(point['index']) is not int or not 0<=point['index']<a['population']
                        or point['index'] in indices or not all(number(point[k]) for k in ('actual','reference'))
                        or any(struct.unpack('f',struct.pack('f',point[k]))[0]!=point[k] for k in ('actual','reference'))
                        or predicate(point['actual'])==predicate(point['reference'])):raise ValueError('Invalid rounded FP32 threshold crossing')
                indices.add(point['index'])
        differences.append(dict(path=path,actual=a,reference=b,crossings=crossings))
    for group in ('geometry','normalization','measures'):distributions(actual[group],reference[group],group)
    predicates(actual['gate_saturated'],reference['gate_saturated'],'gate_saturated','gate_saturated')
    for index in actual['blocks']:
        a,b=actual['blocks'][index],reference['blocks'][index];prefix='blocks.'+index+'.'
        for group in ('normalization','measures','field','local','updates'):distributions(a[group],b[group],prefix+group)
        for name in ('gate_saturated','coefficient_near_zero'):predicates(a[name],b[name],prefix+name,name)
    for name,a in actual['gradients'].items():
        b=reference['gradients'][name]
        if a['elements']!=b['elements']:raise ValueError('Exact gradient tensor size changed')
        for key in ('norm','finite'):
            if a[key]!=b[key]:differences.append(dict(path='gradients.'+name+'.'+key,actual=a[key],reference=b[key]))
    return differences

def verify_recorded_pair(actual,reference,proof):
    witnesses=[]
    for record in proof.get('health_differences',[]):
        validate(record['actual']);validate(record['reference'])
        if record['actual']==actual and record['reference']==reference:witnesses.extend(record['differences'])
    return compare_observations(actual,reference,witnesses=witnesses)
