"""Closed observational schema; exact restoration is never waived."""
import math

GROUPS={'normalization','contractions','attention','head_norms','ffn','updates','readout'}
META={'schema','events','valid_particles','singletons','gradient_overflow','skipped','gradients','gate_saturation'}
FIELDS=dict(normalization={'scalar_denominator','scalar_gain','vector_denominator','vector_gain','components','observer_norm'},
    contractions={'signed','absolute_scale'},attention={'row_residual','logit_abs','jet_mass','entropy','particle_mass'},
    head_norms={'scalar','vector'},ffn={'gate','contraction'},
    updates={'attention_scalar','attention_vector','ffn_scalar','ffn_vector'},readout={'scalar','vector_projection'})

def validate(row):
    if not isinstance(row,dict) or set(row)!=GROUPS|META or row['schema']!='scalar_vector_health_v1':raise ValueError('Incomplete typed scalar/vector health')
    for key in ('events','valid_particles','singletons'):
        if type(row[key]) is not int or row[key]<0:raise ValueError('Invalid health population')
    if row['events']<1 or not row['events']<=row['valid_particles']<=128*row['events'] or row['singletons']>row['events']:
        raise ValueError('Health populations outside bounds')
    if type(row['gradient_overflow']) is not bool or row['skipped'] not in (0,1) or row['gradient_overflow'] and row['skipped']!=1:
        raise ValueError('Unaccounted gradient-health failure')
    saturation=row['gate_saturation']
    if (set(saturation)!={'lower','upper','values'} or any(type(v) is not int or v<0 for v in saturation.values())
            or saturation['values']<1 or saturation['lower']+saturation['upper']>saturation['values']):
        raise ValueError('Incomplete gate-saturation observations')
    for group in GROUPS:
        if set(row[group])!=FIELDS[group]:raise ValueError('Incomplete health observation group')
        for value in row[group].values():
            if set(value)!={'minimum','maximum','count'} or type(value['count']) is not int or value['count']<1:
                raise ValueError('Invalid observation coverage')
            if not all(type(value[k]) in (int,float) and math.isfinite(value[k]) for k in ('minimum','maximum')) or value['minimum']>value['maximum']:
                raise ValueError('Nonfinite/malformed observation')
    if len(row['gradients'])!=277:raise ValueError('Missing parameter-gradient health')
    for record in row['gradients'].values():
        if set(record)!={'norm','elements','finite'} or type(record['finite']) is not bool or type(record['elements']) is not int or record['elements']<1:raise ValueError('Invalid gradient record')
        if record['finite']:
            if type(record['norm']) not in (int,float) or not math.isfinite(record['norm']) or record['norm']<0:raise ValueError('Invalid gradient magnitude')
        elif record['norm'] is not None or not row['gradient_overflow']:raise ValueError('Nonfinite gradient concealed')
    def upper(group,key,limit):
        if row[group][key]['maximum']>limit:raise ValueError('Numerical-health bound '+group+'.'+key)
    upper('head_norms','scalar',16+1e-4);upper('head_norms','vector',16+1e-4)
    upper('attention','row_residual',1e-5);upper('attention','logit_abs',math.sqrt(32)+1e-4)
    upper('attention','jet_mass',1+1e-6);upper('ffn','gate',2+1e-6)
    upper('attention','particle_mass',1+1e-6);upper('attention','entropy',math.log(129)+1e-5)
    if row['ffn']['gate']['minimum']<0 or row['attention']['jet_mass']['minimum']<0:raise ValueError('Invalid gate/probability')
    nonnegative={'normalization':('components','observer_norm'), 'contractions':('absolute_scale',),
        'attention':tuple(FIELDS['attention']), 'head_norms':tuple(FIELDS['head_norms']), 'updates':tuple(FIELDS['updates'])}
    for group,fields in nonnegative.items():
        if any(row[group][key]['minimum']<0 for key in fields):raise ValueError('Negative magnitude/probability observation')
    if any(row['normalization'][key]['minimum']<=0 for key in ('scalar_denominator','vector_denominator')):
        raise ValueError('Nonpositive normalization denominator')
    return True

def compare_observations(a,b):
    validate(a);validate(b)
    for key in ('schema','events','valid_particles','singletons','gradient_overflow','skipped'):
        if a[key]!=b[key]:raise ValueError('Exact health population/accounting changed')
    if set(a['gradients'])!=set(b['gradients']):raise ValueError('Gradient inventory changed')
    if any(a['gradients'][name]['elements']!=b['gradients'][name]['elements'] for name in a['gradients']):
        raise ValueError('Gradient tensor element inventory changed')
    if a['gate_saturation']['values']!=b['gate_saturation']['values']:raise ValueError('Gate observation coverage changed')
    for group in GROUPS:
        if set(a[group])!=set(b[group]):raise ValueError('Health observation coverage changed')
        for key in a[group]:
            if a[group][key]['count']!=b[group][key]['count']:raise ValueError('Health computation count changed')
    # Recomputed feature-dependent floating extrema are observations. Both complete
    # records are retained by callers; no tensor/RNG/cursor tolerance is changed.
    return True
