"""Torch-free calibration evidence contract; no production precision changes."""
import math

MAX_ATTEMPTS=32
VERSION='exact_case_restore_scaler_only_pilots_v1'


def validate(proof):
    def require(ok,message):
        if not ok:raise ValueError('Adversarial calibration: '+message)
    def finite(x):return type(x) in (int,float) and math.isfinite(x)
    require(proof['version']==VERSION and proof['enabled'] is True and
        proof['maximum_attempts']==MAX_ATTEMPTS and proof['exact_case_restoration'] is True and
        proof['only_scale_changed'] is True and proof['retained_pilot_updates']==0,'policy/restoration')
    rows=proof['history'];scale=proof['initial_scale']
    require(finite(scale) and scale>0 and 1<=len(rows)<=MAX_ATTEMPTS,'bounded AMP pilot history')
    counter=rows[0]['lookahead_before']
    for index,row in enumerate(rows):
        require(row['attempt']==index+1 and finite(row['loss']) and row['scale_before']==scale and
            type(row['skipped']) is int and row['skipped']==int(index<len(rows)-1) and
            row['direction_failures']==0 and row['exact_restore'] is True,'pilot accounting/health')
        require(type(row['lookahead_before']) is int and row['lookahead_before']==counter and 0<=counter<6 and
            row['lookahead_after']==(row['lookahead_before']+1-row['skipped'])%6,'pilot optimizer schedule')
        if row['skipped']:
            require(row['scale_after']==scale/2 and row['optimizer_unchanged_on_skip'] is True,
                    'genuine scaler backoff / unchanged skipped optimizer')
            scale/=2
        else:
            require(row['scale_after'] in (scale,scale*2) and finite(row['gradient_norm']) and
                    row['gradient_norm']>0,'successful finite unscaled pilot gradient')
    require(proof['measured_scale']==scale and 0<scale<=proof['initial_scale'],'measured scale binding')
