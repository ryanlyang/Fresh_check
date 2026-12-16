"""CPU reconstruction of approved per-jet AMP forward v3 and fresh qualification."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile
from .precision_policy import PROFILE as TRAINING_PRECISION_PROFILE

VERSION='particle_field_amp_forward_per_jet_l2_v3'
PACKET_SCHEMA='particle_field_stem_classifier_raw_forward_qualification_v1'
CASES=tuple((n,s) for n in (1,2,3,7,17,65,97,128) for s in (12409,19081))
ORACLE_LENGTHS=(1,2,3,7)
PROFILE=dict(version=VERSION,rtol=.002,atol=.002,units='each_jet_ten_raw_logits',
    centering=False,rescaling=False,legacy_elementwise='retained_nonblocking_for_AMP_logits_only',
    model_seed=101,batch=2,classes=10,fixtures=[dict(n=n,seed=s) for n,s in CASES],
    oracle_lengths=list(ORACLE_LENGTHS),fp32_reference_rtol=2e-5,fp32_reference_atol=2e-6,
    ce_loss='unchanged_elementwise',native_fp16_reduced_precision_reduction=True,
    packet_schema=PACKET_SCHEMA,max_packet_bytes=128*2**10,max_rank_bytes=4*2**20,
    training_precision_profile=TRAINING_PRECISION_PROFILE)

def require(ok,message):
    if not ok:raise ValueError(message)

def native_backend():
    import torch
    value=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    require(type(value) is bool and value is PROFILE['native_fp16_reduced_precision_reduction'],
        'Original native FP16 reduction setting must remain True; no backend override is admitted')
    return dict(allow_fp16_reduced_precision_reduction=value)

def logit_witness(actual,reference):
    import numpy as np
    from . import amp_policy as A
    require(actual.shape==reference.shape==(2,10),'Two complete ten-class logit vectors required')
    require(actual.dtype==np.float32 and reference.dtype in (np.dtype('float32'),np.dtype('float64')),'Approved raw FP32 AMP classifier/reference logit dtype required')
    old=A.elementwise(actual,reference,.002,.002)
    rows=[]
    for a,b in zip(actual.astype(np.float64),reference.astype(np.float64)):
        es=math.fsum(((a-b)**2).tolist());rs=math.fsum((b*b).tolist())
        require(math.isfinite(es) and math.isfinite(rs),'Finite per-jet norm reductions required')
        error=math.sqrt(es);norm=math.sqrt(rs);limit=.002+.002*norm
        rows.append(dict(error_square_sum=es,reference_square_sum=rs,error_l2=error,reference_l2=norm,
            limit=limit,maximum_tolerance_ratio=error/limit,passed=error<=limit))
    return dict(schema=VERSION,shape=[2,10],actual_dtype=str(actual.dtype),reference_dtype=str(reference.dtype),
        rtol=.002,atol=.002,per_jet=rows,maximum_tolerance_ratio=max(r['maximum_tolerance_ratio'] for r in rows),
        passed=all(r['passed'] for r in rows),elementwise=old,elementwise_passed=old['maximum_tolerance_ratio']<=1)

def binding(spec,*,platform,rank,job_id,gpu):
    from . import amp_policy as A
    result=A.binding(spec,platform=platform,rank=rank,job_id=job_id,gpu=gpu)
    result.update(purpose='prospective_forward_qualification',forward_profile=VERSION,
        linear_inventory_sha256=A.digest(spec['linear_inventories']['candidate']))
    return result

def relative_file(identity,n,seed):
    require((n,seed) in CASES,'Unapproved fresh forward fixture')
    require(identity['platform'] in ('tigris','cpu_test') and type(identity['rank']) is int
        and identity['rank']==0,'Tigris-only stem forward proof platform/rank')
    return f"probes/forward_qualification/{identity['platform']}_rank_{identity['rank']}/n{n}_seed{seed}.npz"

def write_packet(root,identity,inputs,logits,losses,observations,fixture):
    import numpy as np
    from . import amp_policy as A
    path=A.owned(root,relative_file(identity,fixture['n'],fixture['seed']));path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists(),'Forward qualification packet exists; use a fresh benchmark')
    arrays={'input_'+k:np.ascontiguousarray(v) for k,v in inputs.items()}
    arrays.update({'logits_'+k:np.ascontiguousarray(v) for k,v in logits.items()})
    arrays.update({'loss_'+k:np.asarray(v) for k,v in losses.items()});arrays['ce_targets']=np.array([0,9],np.int64)
    header=dict(schema=PACKET_SCHEMA,profile=deepcopy(PROFILE),binding=identity,fixture=fixture,
        input_sha256=A.input_digest(inputs),observations=observations)
    arrays['header']=np.frombuffer(json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),dtype=np.uint8).copy()
    fd,temp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez(stream,**arrays);stream.flush();os.fsync(stream.fileno())
        require(Path(temp).stat().st_size<=PROFILE['max_packet_bytes'],'Forward packet exceeds fixed allowance')
        os.link(temp,path)
        if os.name!='nt':
            descriptor=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(descriptor)
            finally:os.close(descriptor)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return dict(file=path.relative_to(Path(root).resolve()).as_posix(),bytes=path.stat().st_size,sha256=A.sha(path))

def reconstruct(root,packet,identity,fixture,linears):
    import numpy as np
    from . import amp_policy as A
    from .precision import validate as precision
    require(set(packet)=={'file','bytes','sha256'} and packet['file']==relative_file(identity,fixture['n'],fixture['seed']),'Forward packet identity/path changed')
    path=A.owned(root,packet['file'])
    require(type(packet['bytes']) is int and 0<packet['bytes']<=PROFILE['max_packet_bytes']
        and path.stat().st_size==packet['bytes'] and A.sha(path)==packet['sha256'],'Missing or changed raw forward packet')
    require(len(linears)==77 and len(set(linears))==77 and A.digest(linears)==identity['linear_inventory_sha256'],'Prepared forward linear inventory changed')
    roles=('amp','fp32','fp64') if fixture['n'] in ORACLE_LENGTHS else ('amp','fp32')
    expected={'header','input_ordinary','input_momentum','input_valid','ce_targets'}|{prefix+role for prefix in ('logits_','loss_') for role in roles}
    with zipfile.ZipFile(path) as archive:
        records=archive.infolist()
        require(len(records)==len(expected) and {r.filename for r in records}=={k+'.npy' for k in expected}
            and all(r.compress_type==zipfile.ZIP_STORED and r.file_size>0 for r in records)
            and sum(r.file_size for r in records)<=PROFILE['max_packet_bytes'],'Unbounded/duplicate/changed forward archive')
    with np.load(path,allow_pickle=False) as raw:
        require(len(raw.files)==len(expected) and set(raw.files)==expected,'Incomplete forward array inventory')
        h=raw['header'];require(h.dtype==np.uint8 and h.ndim==1 and h.size<=64*2**10,'Malformed forward header')
        header=json.loads(h.tobytes().decode())
        require(set(header)=={'schema','profile','binding','fixture','input_sha256','observations'},'Forward header fields changed')
        fixed=dict(schema=PACKET_SCHEMA,profile=PROFILE,binding=identity,fixture=fixture,input_sha256=fixture['input_sha256'])
        require(all(header[k]==v for k,v in fixed.items()),'Forward source/environment/GPU/initialization/policy/fixture binding changed')
        observed=header['observations']
        require(set(observed)=={'backend_before','backend_after','precision'},'Forward observation coverage changed')
        backend=dict(allow_fp16_reduced_precision_reduction=True)
        require(observed['backend_before']==observed['backend_after']==backend,'Native backend setting changed during qualification')
        precision(observed['precision'],'torch.float16',candidate=True,inventory=set(linears),backward=False)
        inputs={k:raw['input_'+k] for k in ('ordinary','momentum','valid')};n=fixture['n']
        require(inputs['ordinary'].shape==(2,n,19) and inputs['ordinary'].dtype==np.float32
            and inputs['momentum'].shape==(2,n,4) and inputs['momentum'].dtype==np.float32
            and inputs['valid'].shape==(2,n) and inputs['valid'].dtype==np.bool_
            and np.isfinite(inputs['ordinary']).all() and np.isfinite(inputs['momentum']).all()
            and inputs['valid'].any(-1).all() and A.input_digest(inputs)==fixture['input_sha256'],'Fresh numerical inputs changed')
        require(raw['ce_targets'].dtype==np.int64 and np.array_equal(raw['ce_targets'],[0,9]),'Fresh CE targets changed')
        logits={role:raw['logits_'+role] for role in roles};losses={role:raw['loss_'+role] for role in roles}
        for role in roles:
            require(logits[role].shape==(2,10) and logits[role].dtype==np.dtype({'amp':'float32','fp32':'float32','fp64':'float64'}[role]),'Fresh logit shape/dtype changed')
            require(losses[role].shape==() and losses[role].dtype==np.dtype('float64' if role=='fp64' else 'float32') and np.isfinite(losses[role]),'Fresh CE scalar dtype/shape changed')
            require(np.isfinite(logits[role]).all(),'Nonfinite fresh logits')
            terms=[]
            for row,target in zip(logits[role].astype(np.float64),[0,9]):
                maximum=float(row.max());terms.append(maximum+math.log(math.fsum(math.exp(float(v)-maximum) for v in row))-float(row[target]))
            expected_loss=math.fsum(terms)/2
            require(abs(float(losses[role])-expected_loss)<=2e-6+2e-5*abs(expected_loss),'Fresh CE loss disagrees with raw logits')
        values={'amp_to_fp32':logit_witness(logits['amp'],logits['fp32'])}
        losses_proof={'amp_to_fp32':A.elementwise(losses['amp'],losses['fp32'],.002,.002)}
        if 'fp64' in roles:
            values.update(amp_to_fp64=logit_witness(logits['amp'],logits['fp64']),
                fp32_to_fp64=A.elementwise(logits['fp32'],logits['fp64'],2e-5,2e-6))
            losses_proof.update(amp_to_fp64=A.elementwise(losses['amp'],losses['fp64'],.002,.002),
                fp32_to_fp64=A.elementwise(losses['fp32'],losses['fp64'],2e-5,2e-6))
    failures=[kind+'.'+role for kind,rows in (('forward',values),('ce_loss',losses_proof))
        for role,row in rows.items() if row['maximum_tolerance_ratio']>1]
    legacy=[role for role,row in values.items() if role.startswith('amp_') and not row['elementwise_passed']]
    return dict(profile=VERSION,fixture=fixture,packet=packet,values=values,cross_entropy_losses=losses_proof,
        legacy_elementwise_failures=legacy,failures=failures,passed=not failures)

def aggregate(cases,identity,execution):
    require([(c['fixture']['n'],c['fixture']['seed']) for c in cases]==list(CASES),'Complete predeclared fresh numerical population required')
    return dict(profile=VERSION,passed=all(c['passed'] for c in cases),cases=cases,execution=execution,
        initial_parameter_sha256=identity['initial_parameter_sha256'],jets=32,oracle_jets=16,
        maximum_tolerance_ratio=max(row['maximum_tolerance_ratio'] for c in cases for row in c['values'].values()))

def validate_qualification(row,root,identity,fixtures,linears,execution):
    require(root is not None,'Raw fresh-forward packet root required')
    require([(f['n'],f['seed']) for f in fixtures]==list(CASES),'Prepared fresh fixture population changed')
    require(len(row.get('cases',[]))==len(CASES),'Missing fresh forward cases')
    cases=[]
    for case,fixture in zip(row['cases'],fixtures):
        actual=reconstruct(root,case['packet'],identity,fixture,linears)
        require(case==actual,'Fresh forward summary disagrees with raw arrays');cases.append(actual)
    require(sum(c['packet']['bytes'] for c in cases)<=PROFILE['max_rank_bytes'],'Fresh forward proof allowance exceeded')
    actual=aggregate(cases,identity,execution)
    require(row==actual and actual['passed'],'Fresh forward qualification failed; production remains blocked')
    return actual
