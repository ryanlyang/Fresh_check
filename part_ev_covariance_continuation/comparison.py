"""Non-short-circuit inspection. Existing admission comparators stay unchanged."""
import math
import numpy as np
import torch


def plain(value):
    if isinstance(value,(bool,int,str)) or value is None:return value
    if isinstance(value,(float,np.floating)):return float(value) if math.isfinite(value) else repr(value)
    if isinstance(value,np.integer):return int(value)
    return repr(value)[:256]


def category(path):
    if 'physical_' in path or 'local_health' in path:return 'health_diagnostics'
    if 'loader_generators' in path:return 'private_loaders'
    if '.rng' in path:return 'rng'
    if '.modes' in path:return 'modes'
    if '.scaler' in path:return 'scaler'
    if '.optimizer' in path:return 'ranger_radam'
    if '.gradients' in path:return 'gradients'
    if '.model' in path:return 'model_parameters_and_buffers'
    return 'other_state'


def tensor(a,b,parity,*,exact=False):
    row=dict(shape=list(b.shape),dtype=str(b.dtype),actual_shape=list(a.shape),actual_dtype=str(a.dtype))
    if a.shape!=b.shape or a.dtype!=b.dtype:return dict(row,exact=False,existing_rule_passed=False,layout_mismatch=True)
    a=a.detach().cpu();b=b.detach().cpu();equal=torch.equal(a,b)
    if not a.is_floating_point():return dict(row,exact=equal,existing_rule_passed=equal,mismatched_elements=int((a!=b).sum()))
    finite=torch.isfinite(a)&torch.isfinite(b)
    error=(a.double()-b.double()).abs()
    limit=torch.minimum(torch.full_like(error,parity['restart_absolute']),
                        parity['restart_atol']+parity['restart_rtol']*b.double().abs())
    passed=bool(finite.all()) and bool((error<=limit).all())
    return dict(row,exact=equal,existing_rule_passed=equal if exact else passed,
        within_existing_tensor_bounds=passed,nonfinite_elements=int((~finite).sum()),
        mismatched_elements=int((a!=b).sum()),out_of_bounds_elements=int(((error>limit)|~finite).sum()),
        max_abs_error=float(error.max()) if error.numel() and bool(finite.all()) else (0. if not error.numel() else None),
        max_tolerance_ratio=float((error/limit).max()) if error.numel() and bool(finite.all()) else (0. if not error.numel() else None))


def inspect(actual,expected,parity,*,exact=False,path='state'):
    """Visit ALL branches, retaining every changed leaf and structural difference."""
    changed=[];leaves=0
    def difference(p,kind,**fields):changed.append(dict(path=p,category=category(p),kind=kind,**fields))
    def walk(a,b,p):
        nonlocal leaves
        if type(a)!=type(b):difference(p,'type',actual_type=type(a).__name__,expected_type=type(b).__name__,exact=False,existing_rule_passed=False);return
        if isinstance(b,torch.Tensor):
            leaves+=1;r=tensor(a,b,parity,exact=exact)
            if not r['exact']:difference(p,'tensor',**r)
        elif isinstance(b,np.ndarray):
            leaves+=1;native_equal=np.array_equal(a,b);eq=a.shape==b.shape and a.dtype==b.dtype and native_equal
            if not eq:difference(p,'rng_array',actual_shape=list(a.shape),expected_shape=list(b.shape),actual_dtype=str(a.dtype),expected_dtype=str(b.dtype),exact=False,existing_rule_passed=native_equal)
        elif isinstance(b,dict):
            if a.keys()!=b.keys():difference(p,'keys',missing=[str(k) for k in b if k not in a],extra=[str(k) for k in a if k not in b],exact=False,existing_rule_passed=False)
            for k in b:
                if k in a:walk(a[k],b[k],p+'.'+str(k))
        elif isinstance(b,(tuple,list)):
            if len(a)!=len(b):difference(p,'length',actual=len(a),expected=len(b),exact=False,existing_rule_passed=False)
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,f'{p}[{i}]')
        else:
            leaves+=1
            if a!=b:difference(p,'scalar',actual=plain(a),expected=plain(b),exact=False,existing_rule_passed=False)
    walk(actual,expected,path)
    groups={}
    for r in changed:
        g=groups.setdefault(r['category'],dict(changed=0,outside_existing_rules=0));g['changed']+=1;g['outside_existing_rules']+=not r['existing_rule_passed']
    return dict(exact=not changed,existing_rules_passed=all(r['existing_rule_passed'] for r in changed),
        leaves_compared=leaves,changed_leaves=len(changed),first_difference=changed[0]['path'] if changed else None,
        first_existing_rule_failure=next((r['path'] for r in changed if not r['existing_rule_passed']),None),
        groups=groups,differences=changed,inspection_only=True)


def updates(actual,expected,parity):
    differences=[]
    for i,(a,b) in enumerate(zip(actual,expected)):
        for key in ('input_sha256','skipped','scale','lookahead','learning_rate','attempt'):
            if a[key]!=b[key]:differences.append(dict(update=i+1,key=key,actual=plain(a[key]),expected=plain(b[key]),existing_rule_passed=False))
        error=abs(a['loss']-b['loss']);limit=min(parity['loss_absolute'],parity['loss_atol']+parity['loss_rtol']*abs(b['loss']))
        if error or not math.isfinite(error):differences.append(dict(update=i+1,key='loss',actual=plain(a['loss']),expected=plain(b['loss']),
            max_abs_error=plain(error),limit=limit,existing_rule_passed=math.isfinite(error) and error<=limit))
    length_ok=len(actual)==len(expected)
    return dict(length_equal=length_ok,existing_rules_passed=length_ok and all(r['existing_rule_passed'] for r in differences),differences=differences)
