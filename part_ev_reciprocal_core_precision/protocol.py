"""Additive, dependency-complete snapshot; bounded immutable raw publications."""
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import tarfile
from . import policy as K

FILES={K.PACKAGE+'/'+n for n in ('__init__.py','policy.py','protocol.py','compute.py','cli.py','README.md')}
FILES|={'scripts/manage_part_ev_reciprocal_core_precision.py','sbatch/run_part_ev_reciprocal_core_precision.sh',
    'scripts/investigate_part_ev_reciprocal_v2_core_scaling.py','scripts/review_part_ev_reciprocal_v2_core_replay.py'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
    return h.hexdigest()


def read(path):
    def unique(items):
        row={}
        for k,v in items:
            if k in row:raise ValueError('Duplicate metadata key')
            row[k]=v
        return row
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique)


def checked(path):
    row=read(path)
    if row.get('content_hash')!=K.digest({k:v for k,v in row.items() if k!='content_hash'}):raise ValueError('Changed metadata: '+str(path))
    return row


def sealed(row):return dict(row,content_hash=K.digest(row))


def write(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(row,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def plain(path):
    p=Path(path).absolute()
    if any(x.is_symlink() for x in (p,*p.parents)):raise ValueError('Artifact symlink forbidden')
    return p.resolve()


def owned(root,name):
    p=PurePosixPath(name)
    if not name or str(p)!=name or p.is_absolute() or '..' in p.parts or any(c in name for c in ('\\',':','\n')):raise ValueError('Noncanonical artifact path')
    root=plain(root);path=plain(root.joinpath(*p.parts))
    if not path.is_relative_to(root):raise ValueError('Artifact escape')
    return path


def inventory(root):
    row={}
    for path in plain(root).rglob('*'):
        if path.is_symlink():raise ValueError('Source symlink forbidden')
        if path.is_file():row[path.relative_to(root).as_posix()]=sha(path)
    if not row:raise ValueError('Empty source snapshot')
    return row


def same_interpreter(a,b):
    return Path(a).is_absolute() and Path(b).is_absolute() and Path(a).resolve(strict=True)==Path(b).resolve(strict=True)


def binding(root,launch,spec,b,manifest):
    if (launch.get('schema')!='part_ev_reciprocal_refinement_v2_sporc_v1' or launch.get('platform')!='sporc'
        or launch.get('output')!=str(root) or spec.get('authorizes_training') is not False
        or launch.get('source_sha256')!=K.digest(manifest)
        or spec.get('source_sha256')!=launch['source_sha256'] or b.get('source_sha256')!=launch['source_sha256']
        or spec.get('launch_sha256')!=launch['content_hash'] or b.get('launch_sha256')!=launch['content_hash']
        or b.get('campaign_sha256')!=spec['content_hash'] or b.get('science_sha256')!=spec.get('science_sha256')
        or spec.get('science_sha256')!=launch.get('science_sha256')
        or not isinstance(b.get('job_id'),str) or not b['job_id'].isdigit()):raise ValueError('Original v2 source/preparation/benchmark binding required')
    return bank_refs(b)


def bank_refs(b):
    proofs=b['checks']['independent']
    if [p['rank'] for p in proofs]!=[0,1]:raise ValueError('Both original rank banks required')
    refs={}
    for rank,p in enumerate(proofs):
        if (p.get('root')!=f'probes/local_rank{rank}' or p.get('world_size')!=2 or p.get('job_id')!=b['job_id']
            or p.get('source_package')!='part_ev_reciprocal_refinement_v2_source'
            or p.get('gpu')!=b['runtime']['gpu']):raise ValueError('Original rank/job identity changed')
        bank=p['checks']['active_amp']['force_bank'];q=bank['qualification_policy']
        if ([tuple(r['case']) for r in bank['cases']]!=list(K.CASES) or bank.get('device')!='cuda'
            or bank.get('case_count')!=80 or bank.get('policy')!='reciprocal_v2_core_autocast_scope_and_fixed_downscale_v1'
            or bank.get('loss_scale')!=2**-20 or q.get('loss_scale')!=2**-20
            or bank.get('dtype')!='torch.float16' or bank.get('replaces_original_gate') is not True
            or bank.get('authorizes_training') is not False):raise ValueError('Original complete adopted core bank required')
        for r in bank['cases']:
            ref=dict(r['raw'],file=f"probes/local_rank{rank}/"+r['raw']['file'])
            if ref['file'] in refs:raise ValueError('Repeated original packet path')
            refs[ref['file']]=ref
    return refs


def base(root):
    launch=checked(root/'launch.json');spec=checked(root/'campaign.json');b=checked(root/'benchmark.json');manifest=read(root/'source_manifest.json')
    refs=binding(root,launch,spec,b,manifest)
    if inventory(root/'source')!=manifest:raise ValueError('Original source changed')
    return launch,spec,b,manifest,refs


def verify_ref(root,ref):
    if set(ref)!={'file','bytes','sha256'} or type(ref['bytes']) is not int or ref['bytes']<0:raise ValueError('Exact packet descriptor required')
    path=owned(root,ref['file'])
    if not path.is_file() or path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:raise ValueError('Changed packet: '+ref['file'])
    return path


def overlay(repo):
    dirty=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','-z','--untracked-files=all'],text=True)
    if any((r[3:] if len(r)>2 and r[2]==' ' else r) in FILES for r in dirty.split('\0')):raise ValueError('Commit/synchronize diagnostic dependencies first')
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    data=subprocess.check_output(['git','-C',str(repo),'archive','--format=tar',commit,'--',*sorted(FILES)])
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:') as archive:
        members=archive.getmembers()
        if any(not m.isdir() and not m.isfile() or PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts for m in members):raise ValueError('Invalid source archive')
        files={m.name:archive.extractfile(m).read() for m in members if m.isfile()}
    if set(files)!=FILES:raise ValueError('Incomplete committed diagnostic source')
    return commit,files


def reserve(output,amount):
    parent=Path(output)
    while not parent.exists():parent=parent.parent
    if shutil.disk_usage(parent).free<K.RESERVE+amount:raise OSError('Insufficient diagnostic headroom; nothing deleted')


def prepare(original,output,repo):
    original=plain(original);output=plain(output)
    if output.exists():raise FileExistsError('Fresh diagnostic output required')
    if output.is_relative_to(original) or original.is_relative_to(output):raise ValueError('Separate diagnostic and campaign required')
    launch,spec,b,old,refs=base(original);commit,new=overlay(repo)
    if set(old)&set(new):raise ValueError('Only additive diagnostic source permitted')
    size=sum((original/'source'/n).stat().st_size for n in old)+sum(map(len,new.values()))
    inputs=sum(verify_ref(original,r).stat().st_size for r in refs.values())
    if size>K.SOURCE_LIMIT or inputs>K.INPUT_LIMIT:raise ValueError('Fixed source/input budget exceeded')
    reserve(output,size+inputs+K.RAW_LIMIT)
    output.mkdir(parents=True);(output/'logs').mkdir()
    def copy(src,name):
        dst=owned(output,name);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    for name in sorted(old):copy(original/'source'/name,'source/'+name)
    for name,data in new.items():
        dst=owned(output,'source/'+name);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data)
    for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'):copy(original/name,'base/'+name)
    for ref in refs.values():copy(verify_ref(original,ref),'inputs/'+ref['file'])
    manifest=inventory(output/'source');write(output/'source_manifest.json',manifest)
    request=dict(schema=K.SCHEMA,output=str(output),original=str(original),python=launch['python'],commit=commit,
        resources=K.RESOURCES,scope=K.SCOPE,powers=list(K.POWERS),reductions=list(K.REDUCTIONS),source_sha256=K.digest(manifest),
        overlay={n:sha(owned(output/'source',n)) for n in new},inputs=refs,
        base_metadata={n:sha(output/'base'/n) for n in ('launch.json','campaign.json','benchmark.json','source_manifest.json')})
    write(output/'request.json',sealed(request));load(output)
    if inventory(original/'source')!=old:raise ValueError('Original changed while copying')
    return request


def load(output):
    output=plain(output);r=checked(output/'request.json');manifest=read(output/'source_manifest.json')
    if (r.get('schema')!=K.SCHEMA or r.get('output')!=str(output) or r.get('scope')!=K.SCOPE
        or r.get('resources')!=K.RESOURCES or r.get('powers')!=list(K.POWERS) or r.get('reductions')!=list(K.REDUCTIONS)
        or inventory(output/'source')!=manifest or K.digest(manifest)!=r.get('source_sha256') or set(r['overlay'])!=FILES):raise ValueError('Fixed diagnostic snapshot changed')
    if set(r['base_metadata'])!={'launch.json','campaign.json','benchmark.json','source_manifest.json'}:raise ValueError('Complete original metadata required')
    for n,h in r['base_metadata'].items():
        if sha(owned(output,'base/'+n))!=h:raise ValueError('Original metadata changed')
    old=read(output/'base/source_manifest.json')
    if set(old)&set(r['overlay']) or manifest!=dict(old,**r['overlay']):raise ValueError('Additive source closure changed')
    launch=checked(output/'base/launch.json');spec=checked(output/'base/campaign.json');b=checked(output/'base/benchmark.json')
    refs=binding(Path(r['original']),launch,spec,b,old)
    if r['python']!=launch['python']:raise ValueError('Original interpreter binding changed')
    if refs!=r['inputs']:raise ValueError('Complete original copied packet inventory required')
    if sum(verify_ref(output/'inputs',v).stat().st_size for v in refs.values())>K.INPUT_LIMIT:raise ValueError('Copied input budget exceeded')
    if sum(owned(output/'source',n).stat().st_size for n in manifest)>K.SOURCE_LIMIT:raise ValueError('Source budget exceeded')
    return r,launch,spec,b


def save(output,name,row):
    import torch
    root=owned(output,'results');path=owned(root,name);path.parent.mkdir(parents=True,exist_ok=True)
    buffer=io.BytesIO();torch.save(row,buffer);data=buffer.getvalue()
    if len(data)>K.PACKET_LIMIT or sum(p.stat().st_size for p in root.rglob('*') if p.is_file())+len(data)>K.RAW_LIMIT:raise ValueError('Bounded raw diagnostic budget exceeded')
    reserve(output,len(data))
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    return dict(file=name,bytes=len(data),sha256=sha(path))


def tensor_load(root,ref):
    import torch
    path=verify_ref(root,ref)
    return torch.load(path,map_location='cpu',weights_only=False)
