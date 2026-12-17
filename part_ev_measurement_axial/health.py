"""Complete finite-gradient and mutable-BN health, separately validated."""
import math

def validate(row):
    if not isinstance(row,dict) or row.get('schema')!='measurement_axial_health_v1':raise ValueError('Missing axial health schema')
    if row['events']<1 or row['valid_particles']<row['events']:raise ValueError('Health population')
    for name,value in row['gradients'].items():
        if value['elements']<1 or type(value['finite']) is not bool:raise ValueError('Gradient witness: '+name)
        if value['finite'] and (not math.isfinite(value['norm']) or value['norm']<0):raise ValueError('Gradient norm witness')
        if not value['finite'] and not row['skipped']:raise ValueError('Unrecovered gradient overflow')
    if len(row['bn_counters'])!=12 or any(type(v) is not int or v<0 for v in row['bn_counters'].values()):raise ValueError('BN health coverage')

def compare_observations(a,b):
    validate(a);validate(b)
    if a.keys()!=b.keys() or a['gradients'].keys()!=b['gradients'].keys():raise ValueError('Health coverage changed')
    differences=[]
    for key in a:
        if key!='gradients' and a[key]!=b[key]:raise ValueError('Discrete health changed: '+key)
    for name,ref in b['gradients'].items():
        row=a['gradients'][name]
        if row.keys()!=ref.keys() or row['elements']!=ref['elements'] or row['finite']!=ref['finite']:raise ValueError('Gradient health identity')
        if row['finite']:
            bound=min(1e-4,1e-5+1e-4*abs(ref['norm']))
            if abs(row['norm']-ref['norm'])>bound:raise ValueError('Gradient health numerical bound: '+name)
            if row['norm']!=ref['norm']:differences.append(name)
        elif row['norm'] is not None or ref['norm'] is not None:raise ValueError('Invalid nonfinite norm witness')
    return differences
