"""CPU-only AMP-gradient v2 reconstruction; does not alter model arithmetic."""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import zipfile

VERSION='scalar_vector_amp_gradient_l2_v2'
PACKET_SCHEMA='scalar_vector_raw_amp_gradients_v2'
CASES=((3,618),(7,1770))
EXPANDED_DIAGNOSTIC_CASES=tuple((n,s) for n in (1,2,3,7,17,65,97,128) for s in (618,1770))
PROFILE=dict(version=VERSION,rtol=.01,atol=.001,scope='cross_precision_AMP_parameter_gradients_only',
    units='each_named_tensor_and_packed_Q_K_V',legacy_elementwise='retained_nonblocking',
    fixtures=[dict(n=n,seed=s) for n,s in CASES],objective='sum_logits_arange_1_to_10_over_10',
    loss_scale=1.,packet_schema=PACKET_SCHEMA,max_packet_bytes=64*2**20,max_rank_bytes=2**30)

def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)

def relative_file(binding,n,seed):
    platform=binding['platform'];rank=binding['rank']
    require(platform in ('tigris','sporc','cpu_test') and type(rank) is int and rank in (0,1),'Invalid AMP packet rank/platform')
    return f'probes/amp_gradients/{platform}_rank_{rank}/n{n}_seed{seed}.npz'

def owned(root,relative):
    root=Path(root)
    require(not root.is_symlink(),'AMP packet root symlink forbidden')
    root=root.resolve();p=Path(relative)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in str(relative),'Noncanonical AMP packet path')
    path=root/p
    require(path.resolve().is_relative_to(root),'AMP packet escaped root')
    current=path
    while current!=root:
        require(not current.is_symlink(),'AMP packet path symlink forbidden');current=current.parent
    return path

def input_digest(inputs):
    h=hashlib.sha256()
    for name in ('ordinary','momentum','valid'):
        a=inputs[name]
        h.update(name.encode());h.update(str((a.shape,str(a.dtype))).encode());h.update(a.tobytes(order='C'))
    return h.hexdigest()

def elementwise(actual,reference,rtol,atol):
    """Original numerical witness, including failed coordinates for reporting."""
    import numpy as np
    require(actual.shape==reference.shape and actual.size>0,'Gradient/logit layout or empty array')
    a=actual.astype(np.float64).ravel();b=reference.astype(np.float64).ravel()
    require(np.isfinite(a).all() and np.isfinite(b).all(),'Nonfinite numerical packet')
    error=np.abs(a-b);ratios=error/(atol+rtol*np.abs(b));i=int(ratios.argmax())
    return dict(actual=float(a[i]),reference=float(b[i]),maximum_error=float(error.max()),
        maximum_tolerance_ratio=float(ratios[i]),rtol=rtol,atol=atol,elements=a.size)

def norm_unit(actual,reference):
    import numpy as np
    a=actual.astype(np.float64).ravel();b=reference.astype(np.float64).ravel();e=a-b
    require(np.isfinite(a).all() and np.isfinite(b).all(),'Nonfinite AMP gradient')
    # Fixed scalar product order and accurate CPU reduction on both write/read.
    es=math.fsum((e*e).tolist());rs=math.fsum((b*b).tolist())
    require(math.isfinite(es) and math.isfinite(rs),'Nonfinite AMP gradient norm reduction')
    error=math.sqrt(es);reference=math.sqrt(rs);limit=.001+.01*reference
    return dict(elements=a.size,error_square_sum=es,reference_square_sum=rs,error_l2=error,
        reference_l2=reference,limit=limit,maximum_tolerance_ratio=error/limit,passed=error<=limit)

def gradient_witness(name,actual,reference):
    import numpy as np
    require(actual.dtype==np.float32 and reference.dtype in (np.dtype('float32'),np.dtype('float64')),'Wrong raw gradient dtype')
    old=elementwise(actual,reference,.01,.001);units={'whole':norm_unit(actual,reference)}
    if re.fullmatch(r'blocks\.(?:[0-9]|1[01])\.attention\.qkv_[sv]\.weight',name):
        require(actual.ndim==2 and actual.shape[0]%3==0,'Invalid packed Q/K/V layout')
        for label,a,b in zip(('q','k','v'),np.split(actual,3,axis=0),np.split(reference,3,axis=0)):
            units[label]=norm_unit(a,b)
    return dict(schema=VERSION,shape=list(actual.shape),actual_dtype=str(actual.dtype),reference_dtype=str(reference.dtype),
        rtol=.01,atol=.001,units=units,maximum_tolerance_ratio=max(v['maximum_tolerance_ratio'] for v in units.values()),
        passed=all(v['passed'] for v in units.values()),elementwise=old,elementwise_passed=old['maximum_tolerance_ratio']<=1,
        elementwise_worst_flat_index=int((np.abs(actual.astype(np.float64)-reference.astype(np.float64))/
            (.001+.01*np.abs(reference.astype(np.float64)))).argmax()),
        elementwise_failed_elements=int(np.count_nonzero(np.abs(actual.astype(np.float64)-reference.astype(np.float64))>
            .001+.01*np.abs(reference.astype(np.float64)))))

def binding(spec,*,platform,rank,job_id,gpu):
    require(spec.get('amp_gradient_policy')==PROFILE,'Missing or changed approved AMP policy')
    world=spec['resources']['gpus']
    require(world in (1,2) and 0<=rank<world,'Invalid actual AMP proof rank')
    require(isinstance(job_id,str) and re.fullmatch(r'[1-9][0-9]*',job_id),'AMP proof requires owned benchmark job ID')
    return dict(profile=VERSION,campaign_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
        science_sha256=spec['science_sha256'],environment_sha256=digest(spec['environment']),
        initial_parameter_sha256=spec['initial_parameter_sha256']['candidate'],gpu_sha256=digest(gpu),
        platform=platform,rank=rank,world_size=world,benchmark_job_id=job_id,
        objective=PROFILE['objective'],loss_scale=1.)

def make_arrays(identity,inventory,inputs,logits,gradients,fixture):
    import numpy as np
    arrays={'input_'+k:np.ascontiguousarray(v) for k,v in inputs.items()}
    arrays.update({'logits_'+k:np.ascontiguousarray(v) for k,v in logits.items()})
    for i,p in enumerate(inventory):
        for role in ('amp','fp32','fp64'):arrays[f'{role}_{i:03d}']=np.ascontiguousarray(gradients[role][p['name']])
    header=dict(schema=PACKET_SCHEMA,profile=deepcopy(PROFILE),binding=identity,inventory=inventory,
        fixture=fixture,input_sha256=input_digest(inputs))
    arrays['header']=np.frombuffer(json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),dtype=np.uint8).copy()
    return arrays

def write_packet(root,identity,inventory,inputs,logits,gradients,fixture):
    import numpy as np
    relative=relative_file(identity,fixture['n'],fixture['seed']);path=owned(root,relative)
    path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists(),'AMP packet already exists; use a fresh benchmark output')
    fd,temp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez(stream,**make_arrays(identity,inventory,inputs,logits,gradients,fixture));stream.flush();os.fsync(stream.fileno())
        require(Path(temp).stat().st_size<=PROFILE['max_packet_bytes'],'AMP packet exceeds declared size allowance')
        os.link(temp,path)  # Exclusive atomic publication; never overwrite an old proof.
        if os.name!='nt':
            directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(directory)
            finally:os.close(directory)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return dict(file=relative,sha256=sha(path),bytes=path.stat().st_size)

def reconstruct(root,packet,identity,inventory,fixture):
    """Reopen raw arrays; a resealed JSON summary is not an AMP proof."""
    import numpy as np
    relative=relative_file(identity,fixture['n'],fixture['seed'])
    require(set(packet)=={'file','sha256','bytes'} and packet['file']==relative,'Wrong AMP packet/case/rank path')
    path=owned(root,relative)
    require(type(packet['bytes']) is int and 0<packet['bytes']<=PROFILE['max_packet_bytes']
        and path.stat().st_size==packet['bytes'] and sha(path)==packet['sha256'],'Missing or changed raw AMP packet')
    expected={'header','input_ordinary','input_momentum','input_valid','logits_amp','logits_fp32','logits_fp64'}
    expected|={f'{role}_{i:03d}' for role in ('amp','fp32','fp64') for i in range(len(inventory))}
    with zipfile.ZipFile(path) as archive:
        records=archive.infolist()
        require(len(records)==len(expected) and {r.filename for r in records}=={k+'.npy' for k in expected}
            and all(r.compress_type==zipfile.ZIP_STORED and r.file_size>0 for r in records)
            and sum(r.file_size for r in records)<=PROFILE['max_packet_bytes'],'Unbounded or changed raw AMP archive layout')
    with np.load(path,allow_pickle=False) as raw:
        require(len(raw.files)==len(expected) and set(raw.files)==expected,'Incomplete or duplicate AMP array inventory')
        h=raw['header'];require(h.dtype==np.uint8 and h.ndim==1 and h.size<=2**20,'Invalid AMP packet header')
        header=json.loads(h.tobytes().decode())
        require(header==dict(schema=PACKET_SCHEMA,profile=PROFILE,binding=identity,inventory=inventory,
            fixture=fixture,input_sha256=fixture['input_sha256']),'AMP packet reference/source/science/initialization/fixture identity changed')
        inputs={k:raw['input_'+k] for k in ('ordinary','momentum','valid')};n=fixture['n']
        require(inputs['ordinary'].shape==(2,n,19) and inputs['momentum'].shape==(2,n,4)
            and inputs['valid'].shape==(2,n) and inputs['ordinary'].dtype==np.float32
            and inputs['momentum'].dtype==np.float32 and inputs['valid'].dtype==np.bool_
            and np.isfinite(inputs['ordinary']).all() and np.isfinite(inputs['momentum']).all()
            and inputs['valid'].any(-1).all() and input_digest(inputs)==fixture['input_sha256'],'Raw AMP input mismatch')
        logits={k:raw['logits_'+k] for k in ('amp','fp32','fp64')}
        require(all(x.shape==(2,10) for x in logits.values()) and logits['amp'].dtype==np.float16
            and logits['fp32'].dtype==np.float32 and logits['fp64'].dtype==np.float64,'Wrong AMP/reference logit precision/layout')
        values={key:elementwise(logits[a],logits[b],rtol,atol) for key,a,b,rtol,atol in (
            ('amp_to_fp32','amp','fp32',.002,.002),('amp_to_fp64','amp','fp64',.002,.002),('fp32_to_fp64','fp32','fp64',2e-5,2e-6))}
        groups={'amp_to_fp32':{},'amp_to_fp64':{},'fp32_to_fp64':{}};active=[];packed=[]
        for i,p in enumerate(inventory):
            a,b,c=(raw[f'{role}_{i:03d}'] for role in ('amp','fp32','fp64'))
            require(a.shape==b.shape==c.shape==tuple(p['shape']) and a.size==p['parameters']
                and a.dtype==b.dtype==np.float32 and c.dtype==np.float64,'Gradient reference dtype/shape/inventory mismatch: '+p['name'])
            groups['amp_to_fp32'][p['name']]=gradient_witness(p['name'],a,b)
            groups['amp_to_fp64'][p['name']]=gradient_witness(p['name'],a,c)
            groups['fp32_to_fp64'][p['name']]=elementwise(b,c,2e-4,2e-5)
            if np.count_nonzero(a):active.append(p['name'])
            if set(groups['amp_to_fp32'][p['name']]['units'])=={'whole','q','k','v'}:
                for label,part in zip(('q','k','v'),np.split(a,3,axis=0)):
                    if np.count_nonzero(part):packed.append(p['name']+'.'+label)
    failures=[]
    for name,v in values.items():
        if v['maximum_tolerance_ratio']>1:failures.append('forward.'+name)
    for role,rows in groups.items():
        for name,v in rows.items():
            if v['maximum_tolerance_ratio']>1:failures.append('gradients.'+role+'.'+name)
    return dict(profile=VERSION,packet=packet,fixture=fixture,binding_sha256=digest(identity),values=values,
        comparisons=groups,active_parameters=active,active_packed_slices=packed,
        legacy_elementwise_failures={role:[name for name,v in groups[role].items() if not v['elementwise_passed']]
            for role in ('amp_to_fp32','amp_to_fp64')},failures=failures,passed=not failures)

def validate_case(row,root,identity,inventory,fixture):
    actual=reconstruct(root,row['packet'],identity,inventory,fixture)
    require(row==actual,'AMP summary disagrees with independently reconstructed raw arrays')
    require(actual['passed'],'AMP numerical qualification failed: '+', '.join(actual['failures']))
    return actual

def aggregate(cases,execution,initial_sha):
    require(len(cases)==len(CASES) and [(c['fixture']['n'],c['fixture']['seed']) for c in cases]==list(CASES),'Complete fixed AMP fixture inventory')
    names=set(cases[0]['comparisons']['amp_to_fp64'])
    require(len(names)==277 and all(set(c['comparisons']['amp_to_fp64'])==names for c in cases),'Complete full-model AMP parameter inventory')
    active=sorted(set().union(*(set(c['active_parameters']) for c in cases)))
    required_slices={name+'.'+part for name in names if re.fullmatch(r'blocks\.(?:[0-9]|1[01])\.attention\.qkv_[sv]\.weight',name) for part in ('q','k','v')}
    packed=sorted(set().union(*(set(c['active_packed_slices']) for c in cases)))
    return dict(profile=VERSION,passed=all(c['passed'] for c in cases) and set(active)==names and set(packed)==required_slices,
        amp=True,parameters=2472074,gradient_tensors=277,cases=cases,execution=execution,
        initial_parameter_sha256=initial_sha,active_parameters=active,active_packed_slices=packed,
        value=max((c['values']['amp_to_fp64'] for c in cases),key=lambda r:r['maximum_tolerance_ratio']),
        gradients={name:max((c['comparisons']['amp_to_fp64'][name] for c in cases),key=lambda r:r['maximum_tolerance_ratio']) for name in sorted(names)})

def validate_active(row,root,identity,inventory,fixtures,execution):
    require(root is not None,'Raw AMP packet root required; scalar summaries cannot admit v2')
    require([(f['n'],f['seed']) for f in fixtures]==list(CASES),'Prepared AMP fixture inventory changed')
    require(len(row.get('cases',[]))==len(fixtures),'Incomplete AMP packet case inventory')
    cases=[validate_case(c,root,identity,inventory,f) for c,f in zip(row['cases'],fixtures)]
    require(sum(c['packet']['bytes'] for c in cases)<=PROFILE['max_rank_bytes'],'AMP per-rank proof allowance exceeded')
    actual=aggregate(cases,execution,identity['initial_parameter_sha256'])
    require(actual['passed'] and row==actual,'Incomplete, inactive or altered AMP aggregate evidence')
    return actual
