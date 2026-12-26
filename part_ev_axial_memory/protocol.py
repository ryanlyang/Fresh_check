"""Standalone, additive frozen snapshot and bounded authenticated raw outputs."""
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import tarfile
from contextlib import contextmanager
from . import policy as K

PACKAGE='part_ev_axial_memory'
FILES={PACKAGE+'/'+n for n in ('__init__.py','policy.py','model.py','runtime.py',
    'protocol.py','proofs.py','precision.py','measure.py','oom.py','worker.py','coordinator.py','evidence.py','cli.py','README.md')}
FILES|={'scripts/submit_part_ev_axial_memory.py','scripts/run_part_ev_axial_memory.py',
    'sbatch/submit_part_ev_axial_memory.sh','sbatch/run_part_ev_axial_memory.sh'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
    return h.hexdigest()

def read(path):
    def unique(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate JSON key')
            result[key]=value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique)

def checked(path):
    row=read(path)
    if row.get('content_hash')!=K.digest({k:v for k,v in row.items() if k!='content_hash'}):
        raise ValueError('Changed metadata: '+str(path))
    return row

def sealed(row):return dict(row,content_hash=K.digest(row))

def plain(path):
    p=Path(path).absolute()
    if any(x.is_symlink() for x in (p,*p.parents)):raise ValueError('Artifact symlink forbidden')
    return p.resolve()

def owned(root,name):
    part=PurePosixPath(name)
    if not name or part.is_absolute() or '..' in part.parts or any(c in name for c in ('\\',':','\n')):
        raise ValueError('Noncanonical diagnostic path')
    root=plain(root);p=plain(root.joinpath(*part.parts))
    if not p.is_relative_to(root):raise ValueError('Path escape')
    return p

def inventory(root):
    row={}
    for p in plain(root).rglob('*'):
        if p.is_symlink():raise ValueError('Source symlink forbidden')
        if p.is_file():row[p.relative_to(root).as_posix()]=sha(p)
    if not row:raise ValueError('Empty source')
    return row

def write(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(row,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if 'results' in path.parts and len(data.encode())>2*2**20:raise ValueError('Bounded result metadata exceeded')
    results=next((p for p in (path.parent,*path.parents) if p.name=='results'),None)
    @contextmanager
    def space():
        if results is None:yield
        else:
            with raw_reservation(results.parent,len(data.encode()),metadata=True):yield
    with space(),path.open('x',encoding='utf-8',newline='\n') as f:
        f.write(data);f.flush();os.fsync(f.fileno())

def same_interpreter(a,b):
    return Path(a).is_absolute() and Path(b).is_absolute() and Path(a).resolve(strict=True)==Path(b).resolve(strict=True)

def base_identity(root):
    launch=checked(root/'launch.json');campaign=checked(root/'campaign.json');benchmark=checked(root/'benchmark.json')
    manifest=read(root/'source_manifest.json')
    if (launch.get('schema')!='part_ev_measurement_axial_sporc_v1' or launch.get('platform')!='sporc'
        or campaign.get('schema')!=launch['schema'] or benchmark.get('schema')!=launch['schema']
        or campaign.get('authorizes_training') is not False or benchmark.get('complete') is not True
        or launch['source_sha256']!=K.digest(manifest) or campaign.get('source_sha256')!=launch['source_sha256']
        or campaign.get('launch_sha256')!=launch['content_hash']
        or campaign.get('science_sha256')!=launch.get('science_sha256')
        or benchmark.get('campaign_sha256')!=campaign['content_hash']
        or benchmark.get('launch_sha256')!=launch['content_hash']
        or benchmark.get('source_sha256')!=launch['source_sha256']
        or benchmark.get('science_sha256')!=campaign.get('science_sha256')
        or inventory(root/'source')!=manifest):raise ValueError('Complete unchanged axial SPORC benchmark binding required')
    return launch,campaign,benchmark,manifest

def overlay(repo):
    dirty=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','-z','--untracked-files=all'],text=True)
    for record in dirty.split('\0'):
        name=record[3:] if len(record)>2 and record[2]==' ' else record
        if name in FILES:raise ValueError('Commit/synchronize diagnostic dependencies first: '+name)
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    names=set(subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only',commit],text=True).splitlines())
    if not FILES<=names:raise ValueError('Complete committed diagnostic source required')
    data=subprocess.check_output(['git','-C',str(repo),'archive','--format=tar',commit,'--',*sorted(FILES)])
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:') as archive:
        members=archive.getmembers()
        if any(not m.isfile() and not m.isdir() or PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts for m in members):
            raise ValueError('Invalid diagnostic source archive')
        result={m.name:archive.extractfile(m).read() for m in members if m.isfile()}
    if set(result)!=FILES:raise ValueError('Incomplete diagnostic archive')
    return commit,result

def reserve(output,amount):
    parent=Path(output)
    while not parent.exists():parent=parent.parent
    if shutil.disk_usage(parent).free<K.POLICY['reserve_bytes']+amount:raise OSError('Insufficient diagnostic storage reserve; nothing deleted')

def prepare(base,output,repo):
    K.require_policy();base=plain(base);output=plain(output)
    if output.exists():raise FileExistsError('Fresh independent diagnostic directory required')
    if output.is_relative_to(base) or base.is_relative_to(output):raise ValueError('Keep diagnostic outside original campaign')
    launch,_,benchmark,old=base_identity(base)
    if launch.get('output')!=str(base):raise ValueError('Original base output identity changed')
    commit,extra=overlay(repo)
    if set(old)&set(extra):raise ValueError('Diagnostic must be additive; no original source replacement')
    size=sum((base/'source'/name).stat().st_size for name in old)+sum(map(len,extra.values()))
    if size>K.POLICY['source_limit']:raise ValueError('Source budget exceeded')
    metadata_size=sum((base/name).stat().st_size for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'))
    if metadata_size>K.POLICY['metadata_limit']:raise ValueError('Base metadata budget exceeded')
    reserve(output,K.POLICY['raw_limit']+size+metadata_size+K.POLICY['log_limit'])
    output.mkdir(parents=True,exist_ok=False)
    for name in sorted(old):
        p=owned(output,'source/'+name);p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/'source'/name,p)
    for name,data in extra.items():
        p=owned(output,'source/'+name);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    metadata={}
    for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'):
        p=owned(output,'base/'+name);p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/name,p);metadata[name]=sha(p)
    if sum((output/'base'/name).stat().st_size for name in metadata)>K.POLICY['metadata_limit']:raise ValueError('Base metadata budget exceeded')
    manifest=inventory(output/'source');write(output/'source_manifest.json',manifest)
    row=sealed(dict(schema=K.SCHEMA,output=str(output),base=str(base),base_job=benchmark['job_id'],
        base_source_sha256=launch['source_sha256'],metadata=metadata,source_sha256=K.digest(manifest),
        overlay={name:sha(owned(output/'source',name)) for name in extra},commit=commit,
        python=launch['python'],policy=K.POLICY,policy_sha256=K.POLICY_SHA256,resources=K.RESOURCES,
        authorizes_training=False))
    write(output/'request.json',row)
    if inventory(base/'source')!=old:raise ValueError('Base changed during copy')
    (output/'logs').mkdir();(output/'results').mkdir()
    (output/'snapshot.sha256').write_text(''.join(value+'  source/'+name+'\n' for name,value in sorted(manifest.items())),encoding='utf-8')
    load(output);return row

def load(output):
    K.require_policy();output=plain(output);row=checked(output/'request.json');manifest=read(output/'source_manifest.json')
    if (row.get('schema')!=K.SCHEMA or row.get('output')!=str(output) or row.get('policy')!=K.POLICY
        or row.get('policy_sha256')!=K.POLICY_SHA256 or row.get('resources')!=K.RESOURCES
        or row.get('authorizes_training') is not False or set(row.get('overlay',{}))!=FILES
        or K.digest(manifest)!=row.get('source_sha256') or inventory(output/'source')!=manifest):
        raise ValueError('Complete frozen diagnostic/source policy required')
    if set(row['metadata'])!={'launch.json','campaign.json','benchmark.json','source_manifest.json'}:raise ValueError('Missing base metadata')
    for name,value in row['metadata'].items():
        if sha(owned(output,'base/'+name))!=value:raise ValueError('Changed base metadata')
    launch=checked(output/'base/launch.json');campaign=checked(output/'base/campaign.json');benchmark=checked(output/'base/benchmark.json')
    old=read(output/'base/source_manifest.json')
    if (set(manifest)!=set(old)|FILES or manifest!=dict(old,**row['overlay']) or set(old)&FILES
        or row['base_source_sha256']!=K.digest(old) or launch['source_sha256']!=K.digest(old)
        or campaign['launch_sha256']!=launch['content_hash'] or benchmark['campaign_sha256']!=campaign['content_hash']
        or campaign['source_sha256']!=launch['source_sha256'] or benchmark['source_sha256']!=launch['source_sha256']
        or campaign['science_sha256']!=launch['science_sha256'] or benchmark['science_sha256']!=launch['science_sha256']
        or benchmark['launch_sha256']!=launch['content_hash'] or campaign.get('authorizes_training') is not False
        or launch.get('schema')!='part_ev_measurement_axial_sporc_v1' or launch.get('platform')!='sporc'
        or benchmark['complete'] is not True or row['base_job']!=benchmark['job_id']
        or launch['output']!=row['base'] or row['python']!=launch['python']):raise ValueError('Base provenance changed')
    if sum(owned(output/'source',n).stat().st_size for n in manifest)>K.POLICY['source_limit']:raise ValueError('Source byte budget')
    if sum(owned(output,'base/'+n).stat().st_size for n in row['metadata'])>K.POLICY['metadata_limit']:raise ValueError('Base metadata byte budget')
    return row,launch,campaign,benchmark

def save(output,name,value):
    import torch
    root=owned(output,'results');p=owned(root,name);p.parent.mkdir(parents=True,exist_ok=True)
    buffer=io.BytesIO();torch.save(value,buffer);data=buffer.getvalue()
    if len(data)>128*2**20:raise ValueError('Bounded raw packet exceeded')
    with raw_reservation(output,len(data)):
        with p.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    return dict(file=name,sha256=sha(p),bytes=len(data))

@contextmanager
def raw_reservation(output,amount,*,metadata=False):
    from part_ev_measurement_axial_sporc.context import context
    with context().protocol.file_lock(Path(output)/'.raw.lock',blocking=True):
        root=owned(output,'results');used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        limit=K.POLICY['raw_limit']-(0 if metadata else 8*2**20)
        if used+amount>limit:raise ValueError('Combined diagnostic raw budget exceeded; metadata reserve retained')
        reserve(output,amount);yield

def tensor_load(output,ref):
    from part_ev_fullscale.checkpoint import trusted_load
    if set(ref)!={'file','sha256','bytes'}:raise ValueError('Raw packet identity required')
    p=owned(owned(output,'results'),ref['file'])
    if not p.is_file() or p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']:raise ValueError('Changed raw diagnostic packet')
    return trusted_load(p)
