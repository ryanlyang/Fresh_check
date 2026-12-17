"""Pre-forward raw macro witnesses; no observation mutation during recomputation."""
from copy import deepcopy
import math
import torch
from .observations import ACTIVE

def publish(index,x,anchor,bias,valid,parameters,records):
    row=ACTIVE.get()
    if row is None:return
    key=str(index)
    if key in row.setdefault('blocks',{}):raise ValueError('Duplicate macro publication during recomputation')
    def cpu(t):return t.detach().cpu().clone()
    mask=valid[...,None]
    with torch.no_grad(),torch.autocast(x.device.type,enabled=False):
        summaries=[]
        for record in records:
            d=record['diagnostics'];info={}
            for name in ('rms_state_min','rms_projection_min','rms_direction_min','eta','kappa'):
                info[name]=float(d[name])
            for name in ('receiver','sender','separating','direction','anchoring','force'):
                info[name+'_norm']=float(d[name].float().norm())
            for name in ('null_mass','row_mass','column_mass','pair_entropy'):
                value=d[name].masked_select(valid[:,None]);info[name+'_mean']=float(value.mean());info[name+'_max']=float(value.max())
            info['direction_entropy_mean']=float(d['direction_entropy'].masked_select(valid).mean())
            info['energy_before']=d['energy'].cpu().tolist()
            info['update_state_ratio']=float((record['output']-record['input']).norm()/record['input'].norm().clamp_min(1e-30))
            info['anchor_distance']=float((record['output']-anchor).norm())
            info['projection_dtype']=d['projection_dtype'];info['direction_dtype']=d['direction_dtype']
            info['finite']=all(bool(record[k].isfinite().all()) for k in ('input','output','force'))
            summaries.append(info)
        sample=dict(logical_forward=row['logical_forward'],input=cpu(x[:2]),anchor=cpu(anchor[:2]),bias=cpu(bias[:2]),valid=cpu(valid[:2]),
            parameters=parameters,steps=[dict(output=cpu(r['output'][:2]),force=cpu(r['force'][:2])) for r in records],
            precision=records[0]['diagnostics']['projection_dtype'],all_jet=dict(events=len(x),valid_particles=int(valid.sum()),
              singletons=int((valid.sum(-1)==1).sum()),finite=all(s['finite'] for s in summaries)),summary=summaries)
        row['blocks'][key]=sample

def identity(row):
    from .restart_probe import state_hash
    return state_hash(row)

def validate_sample(sample):
    from . import energy as E,packets as Q
    required={'logical_forward','input','anchor','bias','valid','parameters','steps','precision','all_jet','summary'}
    if set(sample)!=required or set(sample['parameters'])!={'P','T','t_raw','q_raw'} or len(sample['steps'])!=2:raise ValueError('Complete two-step health witness')
    x=sample['input'];a=sample['anchor'];b=sample['bias'];v=sample['valid'];p=sample['parameters']
    if (x.shape!=a.shape or x.ndim!=3 or x.shape[-1]!=128 or not 1<=len(x)<=2 or v.shape!=x.shape[:2] or v.dtype!=torch.bool
            or b.shape!=(len(x),8,x.shape[1],x.shape[1]) or p['P'].shape!=(8,16,128) or p['T'].shape!=(512,128)
            or p['t_raw'].shape!=() or p['q_raw'].shape!=()):raise ValueError('Raw macro witness dimensions')
    if sample['precision'] not in ('torch.float16','torch.float32','torch.float64'):raise ValueError('Declared learned contraction precision')
    if not bool(v.any(-1).all()) or not all(bool(t.isfinite().all()) for t in (x,a,b,*p.values())):raise ValueError('Empty/nonfinite raw health operands')
    if x.masked_select(~v[...,None]).count_nonzero() or a.masked_select(~v[...,None]).count_nonzero():raise ValueError('Unmasked new state/anchor')
    flags=sample['all_jet']
    if (flags['finite'] is not True or type(flags['events']) is not int or flags['events']<len(x)
            or not flags['events']<=flags['valid_particles']<=128*flags['events'] or not 0<=flags['singletons']<=flags['events']):raise ValueError('All-jet health scope')
    amp=sample['precision']=='torch.float16';double=x.dtype==torch.float64
    rtol,atol=(1e-8,1e-10) if double else (2e-5,2e-6)
    energies=[];motion=[]
    for step in sample['steps']:
        xx=x.detach().clone().requires_grad_()
        with torch.enable_grad(),torch.autocast('cpu',dtype=torch.float16,enabled=amp):
            expected=E.scalar_force(xx,a,b,v,p['P'],p['T'],p['t_raw'],p['q_raw'],create_graph=False)
            energy=E.potential(xx,a,b,v,p['P'],p['T'],p['t_raw'],p['q_raw'])
        if amp:
            for actual,ref in zip(step['force'],expected):Q.close(actual.double(),ref.double(),rtol=.002,atol=.002,norm=True)
        else:Q.close(step['force'],expected,rtol=1e-7 if double else 2e-4,atol=1e-9 if double else 2e-5)
        update=torch.where(v[...,None],x-(.5*p['t_raw'].sigmoid())*step['force'],0)
        Q.close(step['output'],update,rtol=rtol,atol=atol)
        energies.append(float(energy.detach()));motion.append(float((step['output']-x).norm()));x=step['output']
    with torch.enable_grad(),torch.autocast('cpu',dtype=torch.float16,enabled=amp):
        last=E.potential(x,a,b,v,p['P'],p['T'],p['t_raw'],p['q_raw'])
    return dict(energies=energies+[float(last.detach())],motion_norms=motion,eta=float(.5*p['t_raw'].sigmoid()),
        kappa=float(.05+.95*p['q_raw'].sigmoid()),pre_forward_sha256=identity(p))

def validate(row):
    import io
    buffer=io.BytesIO();torch.save(row,buffer)
    if buffer.tell()>8*2**20:raise ValueError('Routine raw-health witness exceeds 8 MiB')
    if (row.get('schema')!='reciprocal_refinement_health_v1' or set(row.get('blocks',{}))!={'0','1','2'}
            or type(row.get('attempt')) is not int or row['attempt']<1):raise ValueError('Three macro/attempt health coverage')
    previous=None;anchor=None
    for index in range(3):
        sample=row['blocks'][str(index)];validate_sample(sample)
        if sample['logical_forward']!=row['logical_forward']:raise ValueError('Logical forward health identity')
        if any(sample['all_jet'][key]!=row[key] for key in ('events','valid_particles','singletons')):raise ValueError('All-jet observation scope')
        if previous is not None and not torch.equal(sample['input'],previous):raise ValueError('Stale/missing macro transition')
        if anchor is not None and not torch.equal(sample['anchor'],anchor):raise ValueError('Observation anchor changed between macros')
        previous=sample['steps'][-1]['output'];anchor=sample['anchor']
    if len(row['gradients'])!=147 or len(row['bn_counters'])!=10 or any(v!=row['attempt'] for v in row['bn_counters'].values()):raise ValueError('147 gradients/10 BN/attempt health')
    for value in row['gradients'].values():
        if set(value)!={'norm','elements','finite'} or value['elements']<1:raise ValueError('Gradient witness type')
        if value['finite']:
            if value['norm'] is None or not math.isfinite(value['norm']) or value['norm']<0:raise ValueError('Gradient norm')
        elif value['norm'] is not None or not row['skipped']:raise ValueError('Unrecovered overflow health')

def compare_observations(actual,reference):
    from .restart import compare
    validate(actual);validate(reference)
    for key in actual:
        if key not in ('blocks','gradients') and actual[key]!=reference[key]:raise ValueError('Discrete health changed')
    for index,ref in reference['blocks'].items():
        value=actual['blocks'][index]
        compare(value['valid'],ref['valid'],exact=True)
        for key in ('logical_forward','precision','all_jet'):
            if value[key]!=ref[key]:raise ValueError('Discrete macro health scope changed')
        for key in ('parameters','input','anchor','bias','steps'):compare(value[key],ref[key],path='health.'+key)
    for name,ref in reference['gradients'].items():
        value=actual['gradients'][name]
        if value['elements']!=ref['elements'] or value['finite']!=ref['finite']:raise ValueError('Gradient health identity')
        if value['finite'] and abs(value['norm']-ref['norm'])>min(1e-4,1e-5+1e-4*abs(ref['norm'])):raise ValueError('Gradient norm trajectory')
    return []

def summary(row,unused=None):
    result={}
    for index,sample in row['blocks'].items():
        value=validate_sample(sample);value['both_steps']=sample['summary']
        value['P_head_norms']=sample['parameters']['P'].double().flatten(1).norm(dim=-1).tolist()
        value['T_row_norm_min']=float(sample['parameters']['T'].double().norm(dim=-1).min())
        result[index]=value
    return result
