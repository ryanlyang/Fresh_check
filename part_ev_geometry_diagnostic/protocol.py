"""Authenticate two separate old snapshots and new, bounded diagnostic outputs."""
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
from .policy import METHODS,SCHEMA,RESOURCES,SCOPE,RAW_LIMIT,INPUT_LIMIT,SOURCE_LIMIT,PACKET_LIMIT


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
    return h.hexdigest()

def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read(path):
    def unique(items):
        row={}
        for k,v in items:
            if k in row:raise ValueError('Duplicate JSON key')
            row[k]=v
        return row
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique)

def checked(path):
    row=read(path)
    if row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):raise ValueError('Changed metadata: '+str(path))
    return row

def sealed(row):return dict(row,content_hash=digest(row))

def plain(path):
    p=Path(path).absolute()
    if any(x.is_symlink() for x in (p,*p.parents)):raise ValueError('Artifact symlink forbidden')
    return p.resolve()

def owned(root,name):
    p=PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or any(c in name for c in ('\\',':','\n')):
        raise ValueError('Noncanonical diagnostic path')
    root=plain(root);target=plain(root.joinpath(*p.parts))
    if not target.is_relative_to(root):raise ValueError('Diagnostic path escape')
    return target

def same_interpreter(a,b):
    def binary(name):
        p=Path(name)
        if not p.is_absolute():raise ValueError('Absolute recorded interpreter required')
        p=p.resolve(strict=True)
        if not p.is_file():raise ValueError('Existing interpreter file required')
        return p
    return binary(a)==binary(b)

def inventory(root):
    root=plain(root);row={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Frozen source symlink forbidden')
        if p.is_file():row[p.relative_to(root).as_posix()]=sha(p)
    if not row:raise ValueError('Empty frozen source')
    return row

def write(path,row):
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(row,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def authenticate(method,launch,spec,benchmark,manifest,original):
    schema='part_ev_'+method+'_sporc_v1'
    if (method not in METHODS or launch.get('schema')!=schema or spec.get('schema')!=schema
        or benchmark.get('schema')!=schema or launch.get('output')!=original
        or spec.get('source_sha256')!=launch.get('source_sha256') or launch['source_sha256']!=digest(manifest)
        or spec.get('launch_sha256')!=launch['content_hash'] or spec.get('science_sha256')!=launch.get('science_sha256')
        or spec.get('authorizes_training') is not False or not isinstance(spec.get('environment'),dict)
        or benchmark.get('source_sha256')!=launch['source_sha256']
        or benchmark.get('campaign_sha256')!=spec['content_hash'] or benchmark.get('launch_sha256')!=launch['content_hash']
        or benchmark.get('science_sha256')!=spec['science_sha256']):raise ValueError('Original method/source/preparation/benchmark binding required')

def selected_refs(method,benchmark):
    rows=benchmark['checks']['independent']
    if len(rows)!=2 or [p['rank'] for p in rows]!=[0,1]:raise ValueError('Both original rank proofs required')
    refs={}
    for rank,row in enumerate(rows):
        if (row.get('world_size')!=2 or row.get('source_package')!='part_ev_'+method
            or row.get('job_id')!=benchmark['job_id'] or row.get('root')!=f'probes/local_rank{rank}'):
            raise ValueError('Original independent proof identity required')
        amp=row['checks']['active_amp']
        if amp.get('amp') is not True or len(amp['cases'])!=3 or len(amp['forward_cases'])!=16:
            raise ValueError('Complete original gradient/forward geometry inventory required')
        for ref in [*amp['cases'],amp['shared_state']]:
            if set(ref)!={'file','sha256','bytes'}:raise ValueError('Exact original packet reference required')
            name=row['root']+'/'+ref['file']
            if name in refs and refs[name]!=dict(ref,file=name):raise ValueError('Conflicting packet references')
            refs[name]=dict(ref,file=name)
    return refs

def verify_ref(root,ref):
    if set(ref)!={'file','sha256','bytes'}:raise ValueError('Exact packet identity required')
    path=owned(root,ref['file'])
    if not path.is_file() or path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:raise ValueError('Changed raw evidence: '+ref['file'])
    return path

def load(output):
    output=plain(output);r=checked(output/'request.json')
    if (r.get('schema')!=SCHEMA or r.get('output')!=str(output) or r.get('resources')!=RESOURCES
        or r.get('scope')!=SCOPE or set(r.get('methods',{}))!=set(METHODS)):
        raise ValueError('Fixed standalone geometry diagnostic identity required')
    manifest=read(output/'source_manifest.json')
    required={'part_ev_geometry_diagnostic/'+n+'.py' for n in ('__init__','policy','protocol','compute','worker','runner')}
    required|={'scripts/run_part_ev_geometry_diagnostic.py','scripts/prepare_part_ev_geometry_diagnostic.py','part_ev_geometry_diagnostic/README.md'}
    if set(manifest)!=required or digest(manifest)!=r['source_sha256'] or inventory(output/'source')!=manifest:
        raise ValueError('Complete unchanged diagnostic source required')
    source_bytes=sum(owned(output/'source',n).stat().st_size for n in manifest);input_bytes=0
    environments=[]
    for method in METHODS:
        branch=r['methods'][method];base=output/'bases'/method
        if set(branch['metadata'])!={'launch.json','campaign.json','benchmark.json','source_manifest.json'}:raise ValueError('Complete original metadata required')
        for name,value in branch['metadata'].items():
            if sha(owned(base,name))!=value:raise ValueError('Original metadata changed')
        launch=checked(base/'launch.json');spec=checked(base/'campaign.json');benchmark=checked(base/'benchmark.json');old=read(base/'source_manifest.json')
        authenticate(method,launch,spec,benchmark,old,branch['original'])
        if inventory(base/'source')!=old:raise ValueError('Original frozen source changed')
        if branch['source_sha256']!=digest(old):raise ValueError('Original source authority changed')
        source_bytes+=sum(owned(base/'source',n).stat().st_size for n in old)
        refs=selected_refs(method,benchmark)
        if branch['proofs']!=refs:raise ValueError('Complete original selected evidence required')
        for ref in refs.values():input_bytes+=verify_ref(output/'inputs'/method,ref).stat().st_size
        if not same_interpreter(r['python'],launch['python']):raise ValueError('Same original interpreter required for both methods')
        environments.append(spec['environment'])
    if environments[0]!=environments[1]:raise ValueError('Original installed environments differ')
    if source_bytes>SOURCE_LIMIT or input_bytes>INPUT_LIMIT:raise ValueError('Frozen diagnostic input/source budget exceeded')
    return r

def save(root,name,value):
    import torch
    root=plain(root);path=owned(root,name);buffer=io.BytesIO();torch.save(value,buffer);data=buffer.getvalue()
    used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if len(data)>PACKET_LIMIT or used+len(data)>RAW_LIMIT:raise ValueError('Diagnostic raw budget exceeded; nothing deleted')
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    return dict(file=name,bytes=len(data),sha256=sha(path))

def tensor_load(root,ref):
    import torch
    return torch.load(verify_ref(root,ref),map_location='cpu',weights_only=False)
