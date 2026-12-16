"""Raw v3 admission: approved v2 gradient norms and v3 per-jet forward norms."""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import zipfile
from . import forward_policy as F
from .precision_policy import PROFILE as TRAINING_PRECISION_PROFILE

VERSION='particle_field_amp_gradient_l2_v2'
PACKET_SCHEMA='particle_field_stem_classifier_raw_amp_gradients_v1'
CASES=((3,618),(7,1770))
OBJECTIVES=('cotangent','cross_entropy')
ROLES=('amp','fp32','fp64')
PROFILE=dict(version=VERSION,rtol=.01,atol=.001,scope='cross_precision_AMP_parameter_gradients_only',
    units='each_named_parameter_tensor',legacy_elementwise='retained_nonblocking',
    fixtures=[dict(n=n,seed=s) for n,s in CASES],objectives=list(OBJECTIVES),
    cotangent='sum_logits_arange_1_to_10_over_10',ce_targets=[0,9],loss_scale=1.,
    packet_schema=PACKET_SCHEMA,max_packet_bytes=128*2**20,max_rank_bytes=256*2**20,
    forward_rtol=.002,forward_atol=.002,fp32_reference_gradient_rtol=2e-4,
    fp32_reference_gradient_atol=2e-5,training_precision_profile=TRAINING_PRECISION_PROFILE)

def require(ok,message):
    if not ok:raise ValueError(message)

def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()

def owned(root,relative):
    root=Path(root);require(not root.is_symlink(),'AMP packet root symlink forbidden')
    root=root.resolve();p=Path(relative)
    require(p.parts and not p.is_absolute() and '..' not in p.parts and '\\' not in str(relative),'Noncanonical AMP packet path')
    path=root/p;require(path.resolve().is_relative_to(root),'AMP packet escaped root')
    current=path
    while current!=root:
        require(not current.is_symlink(),'AMP packet path symlink forbidden');current=current.parent
    return path

def relative_file(identity,n,seed):
    platform=identity['platform'];rank=identity['rank']
    require(platform in ('tigris','sporc','cpu_test') and type(rank) is int and rank in (0,1),'Invalid AMP rank/platform')
    require((n,seed) in CASES,'Unexpected AMP fixture')
    return f'probes/amp_gradients/{platform}_rank_{rank}/n{n}_seed{seed}.npz'

def input_digest(inputs):
    h=hashlib.sha256()
    for name in ('ordinary','momentum','valid'):
        value=inputs[name];h.update(name.encode());h.update(str((value.shape,str(value.dtype))).encode());h.update(value.tobytes(order='C'))
    return h.hexdigest()

def elementwise(actual,reference,rtol,atol):
    import numpy as np
    require(actual.shape==reference.shape and actual.size>0,'Gradient/logit layout or empty array')
    a=actual.astype(np.float64).ravel();b=reference.astype(np.float64).ravel()
    require(np.isfinite(a).all() and np.isfinite(b).all(),'Nonfinite numerical packet')
    error=np.abs(a-b);ratios=error/(atol+rtol*np.abs(b));i=int(ratios.argmax())
    return dict(actual=float(a[i]),reference=float(b[i]),maximum_error=float(error.max()),
        maximum_tolerance_ratio=float(ratios[i]),rtol=rtol,atol=atol,elements=a.size)

def gradient_witness(name,actual,reference):
    import numpy as np
    require(isinstance(name,str) and actual.dtype==np.float32 and reference.dtype in (np.dtype('float32'),np.dtype('float64')),'Wrong raw gradient dtype')
    old=elementwise(actual,reference,.01,.001)
    a=actual.astype(np.float64).ravel();b=reference.astype(np.float64).ravel();e=a-b
    es=math.fsum((e*e).tolist());rs=math.fsum((b*b).tolist())
    require(math.isfinite(es) and math.isfinite(rs),'Nonfinite AMP gradient norm reduction')
    error=math.sqrt(es);ref=math.sqrt(rs);limit=.001+.01*ref
    return dict(schema=VERSION,shape=list(actual.shape),actual_dtype=str(actual.dtype),reference_dtype=str(reference.dtype),
        rtol=.01,atol=.001,elements=a.size,error_square_sum=es,reference_square_sum=rs,error_l2=error,
        reference_l2=ref,limit=limit,maximum_tolerance_ratio=error/limit,passed=error<=limit,
        elementwise=old,elementwise_passed=old['maximum_tolerance_ratio']<=1,
        elementwise_worst_flat_index=int((np.abs(e)/(.001+.01*np.abs(b))).argmax()),
        elementwise_failed_elements=int(np.count_nonzero(np.abs(e)>.001+.01*np.abs(b))))

def binding(spec,*,platform,rank,job_id,gpu):
    require(spec.get('training_precision_profile')==TRAINING_PRECISION_PROFILE,'Missing or changed approved Tigris stem precision profile')
    require(spec.get('amp_gradient_policy')==PROFILE,'Missing or changed approved AMP policy')
    require(spec.get('amp_forward_policy')==F.PROFILE,'Missing or changed approved forward policy')
    require(platform in ('tigris','cpu_test'),'Tigris-only stem profile; SPORC is not authorized')
    world=1
    require(world in (1,2) and type(rank) is int and 0<=rank<world,'Invalid actual AMP proof rank')
    require(isinstance(job_id,str) and re.fullmatch(r'[1-9][0-9]*',job_id),'AMP proof requires benchmark job ID')
    return dict(profile=VERSION,campaign_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
        science_sha256=spec['science_sha256'],environment_sha256=digest(spec['environment']),forward_policy_sha256=digest(F.PROFILE),
        training_precision_profile_sha256=digest(TRAINING_PRECISION_PROFILE),
        initial_parameter_sha256=spec['initial_parameter_sha256']['candidate'],gpu_sha256=digest(gpu),
        platform=platform,rank=rank,world_size=world,benchmark_job_id=job_id,
        objectives=list(OBJECTIVES),ce_targets=[0,9],loss_scale=1.)

def make_arrays(identity,inventory,inputs,logits,losses,gradients,fixture):
    import numpy as np
    arrays={'input_'+k:np.ascontiguousarray(v) for k,v in inputs.items()}
    arrays.update({'logits_'+k:np.ascontiguousarray(v) for k,v in logits.items()})
    # np.asarray preserves scalar shape, unlike ascontiguousarray on a scalar.
    arrays.update({'loss_'+k:np.asarray(v) for k,v in losses.items()})
    arrays['ce_targets']=np.array([0,9],dtype=np.int64)
    for objective in OBJECTIVES:
        for i,p in enumerate(inventory):
            for role in ROLES:arrays[f'{objective}_{role}_{i:03d}']=np.ascontiguousarray(gradients[objective][role][p['name']])
    header=dict(schema=PACKET_SCHEMA,profile=deepcopy(PROFILE),forward_policy=deepcopy(F.PROFILE),binding=identity,inventory=inventory,
        fixture=fixture,input_sha256=input_digest(inputs))
    arrays['header']=np.frombuffer(json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),dtype=np.uint8).copy()
    return arrays

def write_packet(root,identity,inventory,inputs,logits,losses,gradients,fixture):
    import numpy as np
    relative=relative_file(identity,fixture['n'],fixture['seed']);path=owned(root,relative)
    path.parent.mkdir(parents=True,exist_ok=True);require(not path.exists(),'AMP packet exists; use a fresh benchmark')
    fd,temp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez(stream,**make_arrays(identity,inventory,inputs,logits,losses,gradients,fixture));stream.flush();os.fsync(stream.fileno())
        require(Path(temp).stat().st_size<=PROFILE['max_packet_bytes'],'AMP packet exceeds size allowance')
        os.link(temp,path)
        if os.name!='nt':
            directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(directory)
            finally:os.close(directory)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return dict(file=relative,sha256=sha(path),bytes=path.stat().st_size)

def reconstruct(root,packet,identity,inventory,fixture):
    """Reopen full raw arrays; neither reported L2 norms nor green flags are authority."""
    import numpy as np
    require(len({p['name'] for p in inventory})==len(inventory),'Duplicate parameter inventory')
    relative=relative_file(identity,fixture['n'],fixture['seed'])
    require(set(packet)=={'file','sha256','bytes'} and packet['file']==relative,'Wrong AMP packet/case/rank path')
    path=owned(root,relative)
    require(type(packet['bytes']) is int and 0<packet['bytes']<=PROFILE['max_packet_bytes']
        and path.stat().st_size==packet['bytes'] and sha(path)==packet['sha256'],'Missing or changed raw AMP packet')
    expected={'header','input_ordinary','input_momentum','input_valid','ce_targets'}
    expected|={prefix+role for prefix in ('logits_','loss_') for role in ROLES}
    expected|={f'{objective}_{role}_{i:03d}' for objective in OBJECTIVES for role in ROLES for i in range(len(inventory))}
    with zipfile.ZipFile(path) as archive:
        records=archive.infolist()
        require(len(records)==len(expected) and {r.filename for r in records}=={k+'.npy' for k in expected}
            and all(r.compress_type==zipfile.ZIP_STORED and r.file_size>0 for r in records)
            and sum(r.file_size for r in records)<=PROFILE['max_packet_bytes'],'Unbounded or changed AMP archive layout')
    with np.load(path,allow_pickle=False) as raw:
        require(len(raw.files)==len(expected) and set(raw.files)==expected,'Incomplete or duplicate AMP array inventory')
        h=raw['header'];require(h.dtype==np.uint8 and h.ndim==1 and h.size<=2**20,'Invalid AMP packet header')
        require(json.loads(h.tobytes().decode())==dict(schema=PACKET_SCHEMA,profile=PROFILE,forward_policy=F.PROFILE,binding=identity,
            inventory=inventory,fixture=fixture,input_sha256=fixture['input_sha256']),'AMP reference/source/science/initialization/fixture identity changed')
        inputs={k:raw['input_'+k] for k in ('ordinary','momentum','valid')};n=fixture['n']
        require(inputs['ordinary'].shape==(2,n,19) and inputs['momentum'].shape==(2,n,4)
            and inputs['valid'].shape==(2,n) and inputs['ordinary'].dtype==np.float32
            and inputs['momentum'].dtype==np.float32 and inputs['valid'].dtype==np.bool_
            and np.isfinite(inputs['ordinary']).all() and np.isfinite(inputs['momentum']).all()
            and inputs['valid'].any(-1).all() and input_digest(inputs)==fixture['input_sha256'],'Raw AMP input mismatch')
        require(raw['ce_targets'].dtype==np.int64 and np.array_equal(raw['ce_targets'],[0,9]),'CE targets changed')
        logits={k:raw['logits_'+k] for k in ROLES};losses={k:raw['loss_'+k] for k in ROLES}
        require(all(x.shape==(2,10) for x in logits.values()) and logits['amp'].dtype==np.float32
            and logits['fp32'].dtype==np.float32 and logits['fp64'].dtype==np.float64,'Wrong AMP/reference logit precision/layout')
        for role in ROLES:
            loss=losses[role];require(loss.shape==() and loss.dtype==np.dtype('float64' if role=='fp64' else 'float32') and np.isfinite(loss),'Wrong CE loss precision/layout')
            terms=[]
            for row,target in zip(logits[role].astype(np.float64),[0,9]):
                maximum=float(row.max());terms.append(maximum+math.log(math.fsum(math.exp(float(x)-maximum) for x in row))-float(row[target]))
            expected_loss=math.fsum(terms)/2
            require(abs(float(loss)-expected_loss)<=2e-6+2e-5*abs(expected_loss),'Stored CE loss does not match raw logits/targets')
        roles=(('amp_to_fp32','amp','fp32',.002,.002),('amp_to_fp64','amp','fp64',.002,.002),('fp32_to_fp64','fp32','fp64',2e-5,2e-6))
        values={key:(F.logit_witness(logits[a],logits[b]) if a=='amp' else elementwise(logits[a],logits[b],rtol,atol))
            for key,a,b,rtol,atol in roles}
        ce={key:elementwise(losses[a],losses[b],rtol,atol) for key,a,b,rtol,atol in roles}
        groups={objective:{key:{} for key,*_ in roles} for objective in OBJECTIVES};active={objective:[] for objective in OBJECTIVES}
        for objective in OBJECTIVES:
            for i,p in enumerate(inventory):
                a,b,c=(raw[f'{objective}_{role}_{i:03d}'] for role in ROLES)
                require(a.shape==b.shape==c.shape==tuple(p['shape']) and a.size==p['parameters']
                    and a.dtype==b.dtype==np.float32 and c.dtype==np.float64,'Gradient dtype/shape/inventory mismatch: '+p['name'])
                groups[objective]['amp_to_fp32'][p['name']]=gradient_witness(p['name'],a,b)
                groups[objective]['amp_to_fp64'][p['name']]=gradient_witness(p['name'],a,c)
                groups[objective]['fp32_to_fp64'][p['name']]=elementwise(b,c,2e-4,2e-5)
                if np.count_nonzero(a):active[objective].append(p['name'])
    failures=[]
    for label,rows in (('forward',values),('cross_entropy_loss',ce)):
        for role,row in rows.items():
            if row['maximum_tolerance_ratio']>1:failures.append(label+'.'+role)
    for objective,roles in groups.items():
        for role,rows in roles.items():
            for name,row in rows.items():
                if row['maximum_tolerance_ratio']>1:failures.append('gradient.'+objective+'.'+role+'.'+name)
    legacy={objective:{role:[name for name,v in groups[objective][role].items() if not v['elementwise_passed']]
        for role in ('amp_to_fp32','amp_to_fp64')} for objective in OBJECTIVES}
    return dict(profile=VERSION,fixture=fixture,packet=packet,values=values,cross_entropy_losses=ce,
        forward_policy=F.VERSION,legacy_forward_elementwise_failures=[key for key,row in values.items() if key.startswith('amp_') and not row['elementwise_passed']],
        comparisons=groups,active_parameters=active,legacy_elementwise_failures=legacy,failures=failures,passed=not failures)

def aggregate(cases,execution,initial_sha):
    require([(c['fixture']['n'],c['fixture']['seed']) for c in cases]==list(CASES),'Complete fixed AMP fixture inventory')
    names=set(cases[0]['comparisons']['cotangent']['amp_to_fp64'])
    require(len(names)==227 and all(set(c['comparisons'][objective][role])==names for c in cases
        for objective in OBJECTIVES for role in ('amp_to_fp32','amp_to_fp64','fp32_to_fp64')),'Complete full-model AMP gradient inventory')
    active={objective:sorted(set().union(*(set(c['active_parameters'][objective]) for c in cases))) for objective in OBJECTIVES}
    return dict(profile=VERSION,passed=all(c['passed'] for c in cases) and all(set(v)==names for v in active.values()),
        amp=True,parameters=2458763,gradient_tensors=227,cases=cases,execution=execution,
        initial_parameter_sha256=initial_sha,active_parameters=active,
        value=max((c['values']['amp_to_fp64'] for c in cases),key=lambda r:r['maximum_tolerance_ratio']))

def validate_active(row,root,identity,inventory,fixtures,execution):
    require(root is not None,'Raw AMP packet root required; scalar summaries cannot admit v3')
    require(len(inventory)==227 and sum(p['parameters'] for p in inventory)==2458763,'Full prepared AMP parameter inventory required')
    require([(f['n'],f['seed']) for f in fixtures]==list(CASES),'Prepared AMP fixture inventory changed')
    require(len(row.get('cases',[]))==len(fixtures),'Incomplete AMP packet case inventory')
    cases=[]
    for case,fixture in zip(row['cases'],fixtures):
        actual=reconstruct(root,case['packet'],identity,inventory,fixture)
        require(case==actual,'AMP summary disagrees with independently reconstructed raw arrays');cases.append(actual)
    require(sum(c['packet']['bytes'] for c in cases)<=PROFILE['max_rank_bytes'],'AMP per-rank proof allowance exceeded')
    actual=aggregate(cases,execution,identity['initial_parameter_sha256'])
    require(actual['passed'] and row==actual,'AMP forward/reference/gradient/active-route qualification failed')
    return actual
