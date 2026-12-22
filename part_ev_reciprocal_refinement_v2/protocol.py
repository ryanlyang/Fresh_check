"""Independent frozen diagnostic identity and bounded new outputs; stdlib only."""
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
from .policy import REQUEST_SCHEMA,VARIANT,RESOURCES,RAW_LIMIT,PACKET_LIMIT,CORE_QUALIFICATION_POLICY

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
    return h.hexdigest()

def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read(path):
    def unique(items):
        row={}
        for key,value in items:
            if key in row:raise ValueError('Duplicate JSON key')
            row[key]=value
        return row
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique)

def checked(path):
    row=read(path)
    if row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):raise ValueError('Changed diagnostic authority: '+str(path))
    return row

def plain(path):
    p=Path(path).absolute()
    if any(x.is_symlink() for x in (p,*p.parents)):raise ValueError('Symlink path forbidden')
    return p.resolve()

def interpreter_file(path):
    """Conda executable aliases are allowed; artifact paths still use plain()."""
    p=Path(path)
    if not p.is_absolute():raise ValueError('Absolute recorded interpreter required')
    resolved=p.resolve(strict=True)
    if not resolved.is_file():raise ValueError('Existing interpreter file required')
    return resolved

def same_interpreter(actual,recorded):
    # Resolve both authorized names; never accept another interpreter merely
    # because it has the same basename or reports a matching Python version.
    return interpreter_file(actual)==interpreter_file(recorded)

def owned(root,relative):
    p=PurePosixPath(relative)
    if not relative or p.is_absolute() or '..' in p.parts or any(c in relative for c in ('\\',':','\n')):raise ValueError('Noncanonical diagnostic path')
    root=plain(root);target=plain(root.joinpath(*p.parts))
    if not target.is_relative_to(root):raise ValueError('Diagnostic path escape')
    return target

def inventory(root):
    row={}
    for path in sorted(Path(root).rglob('*')):
        if path.is_symlink():raise ValueError('Source symlink forbidden')
        if path.is_file():row[path.relative_to(root).as_posix()]=sha(path)
    if not row:raise ValueError('Empty frozen source')
    return row

def write(path,row):
    path=Path(path)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(row,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def sealed(row):return dict(row,content_hash=digest(row))

def validate_base(launch,prepared,manifest):
    if (launch.get('schema')!='part_ev_reciprocal_refinement_sporc_v1' or prepared.get('schema')!=launch['schema']
        or launch.get('source_sha256')!=digest(manifest) or prepared.get('source_sha256')!=launch['source_sha256']
        or prepared.get('launch_sha256')!=launch['content_hash'] or prepared.get('science_sha256')!=launch.get('science_sha256')
        or prepared.get('authorizes_training') is not False):raise ValueError('Original prepared reciprocal-v1 identity required')

def load(output):
    output=plain(output);request=checked(output/'request.json')
    if (request.get('schema')!=REQUEST_SCHEMA or request.get('output')!=str(output)
        or request.get('variant')!=VARIANT or request.get('resources')!=RESOURCES
        or request.get('core_qualification_policy')!=CORE_QUALIFICATION_POLICY
        or request.get('authorizes_training') is not False):raise ValueError('Fixed approved v2 diagnostic identity required')
    for name,ref in request['metadata'].items():
        if name not in ('base_launch.json','base_campaign.json','base_source_manifest.json') or sha(owned(output,name))!=ref:raise ValueError('Changed base metadata')
    if set(request['metadata'])!={'base_launch.json','base_campaign.json','base_source_manifest.json'}:raise ValueError('Complete base metadata required')
    launch=checked(output/'base_launch.json');prepared=checked(output/'base_campaign.json');base=read(output/'base_source_manifest.json')
    validate_base(launch,prepared,base)
    if request.get('base_campaign')!=launch.get('output'):raise ValueError('Original campaign path identity changed')
    manifest=read(output/'source_manifest.json')
    if digest(manifest)!=request['source_sha256'] or inventory(output/'source')!=manifest:raise ValueError('Diagnostic frozen source changed')
    overlay=request['overlay']
    required={'part_ev_reciprocal_refinement_v2/'+name+'.py' for name in ('__init__','policy','config','model','protocol','verification','diagnostic','precision','probe_runtime','core_probe')}
    required|={'scripts/run_part_ev_reciprocal_v2_diagnostic.py','scripts/prepare_part_ev_reciprocal_v2_diagnostic.py'}
    required.add('part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md')
    if not required<=set(overlay):raise ValueError('Complete v2 overlay dependencies required')
    if set(base)&set(overlay) or set(manifest)!=set(base)|set(overlay) or any(manifest.get(k)!=v for k,v in base.items()) or any(manifest.get(k)!=v for k,v in overlay.items()):raise ValueError('Only an additive v2 source overlay is permitted')
    for name in overlay:
        if not (name.startswith('part_ev_reciprocal_refinement_v2/') and PurePosixPath(name).suffix in ('.py','.md')
            or name in ('scripts/run_part_ev_reciprocal_v2_diagnostic.py','scripts/prepare_part_ev_reciprocal_v2_diagnostic.py')):raise ValueError('Unexpected diagnostic overlay dependency')
    if request['python']!=launch['python']:raise ValueError('Original existing interpreter required')
    return request,launch,prepared

def save(root,name,row,*,limit=PACKET_LIMIT):
    import torch
    path=owned(root,name);buffer=io.BytesIO();torch.save(row,buffer);data=buffer.getvalue()
    used=sum(p.stat().st_size for p in Path(root).iterdir() if p.is_file())
    if len(data)>limit or used+len(data)>RAW_LIMIT:raise ValueError('Bounded diagnostic raw storage exceeded; nothing deleted')
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    return dict(file=name,bytes=path.stat().st_size,sha256=sha(path))

def tensor_load(root,ref):
    import torch
    if set(ref)!={'file','bytes','sha256'}:raise ValueError('Exact tensor reference required')
    path=owned(root,ref['file'])
    if path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:raise ValueError('Changed raw tensor packet')
    return torch.load(path,map_location='cpu',weights_only=False)
