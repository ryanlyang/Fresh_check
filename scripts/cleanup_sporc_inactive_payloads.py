#!/usr/bin/env python3
"""Retire unneeded checkpoint payloads, preserving live/shared dependencies.

Standard library only. No tensor/dataset loading, job/environment changes or
recursive directory deletion. A preview and fresh dependency audit precede
unlinking exact, unchanged files. Historical metadata and source stay intact.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess

SCHEMA='sporc_inactive_payload_cleanup_v4'
REPO=Path('/home/ryreu/atlas/Fresh_check')
# Whole families deliberately remain protected, including the failed fixtures
# required by diagnostics and all prospective sibling run names.
REQUIRED={
    'part_ev_scalar_vector','part_ev_scalar_vector_sporc',
    'part_ev_latent_forest','part_ev_latent_forest_sporc',
    'part_ev_particle_field','part_ev_particle_field_sporc',
    'part_ev_particle_field_stem','part_ev_particle_field_stem_classifier',
    'part_ev_relational_template','part_ev_relational_template_sporc','part_ev_relational_template_gh200',
    'part_ev_measurement_axial','part_ev_measurement_axial_sporc',
    'part_ev_sparse_code','part_ev_sparse_code_sporc',
    'part_ev_mixed_orthogonal','part_ev_mixed_orthogonal_sporc',
    'part_ev_reciprocal_refinement','part_ev_reciprocal_refinement_sporc',
    # The v2 failures are still under investigation, even with no live job.
    # Their raw core packets must not be retired by the older family sweep.
    'part_ev_reciprocal_refinement_v2','part_ev_reciprocal_refinement_v2_sporc',
    # Fresh independent ports need the same protection before they are queued.
    'part_ev_measurement_axial_half_sporc','part_ev_reciprocal_v2_fp32_sporc',
    'part_ev_relational_compiled_sporc',
    'part_ev_layerwise_ddp','part_ev_rejection_eval',
}
PAYLOADS={'.pt','.pth','.npz','.npy','.ckpt','.safetensors','.onnx','.pkl','.pickle'}
DEPENDENCY_TEXT={'.py','.sh','.json','.yaml','.yml','.toml','.ini','.cfg'}
SOURCE_DIRS={'source','frozen_source','source_snapshot','.git'}
PLANNED={
    'part_ev_measurement_axial_sporc':('axial_s101_v1','axial_s101_v2'),
    'part_ev_sparse_code_sporc':('sparse_s101_v1','sparse_s101_v2'),
    'part_ev_mixed_orthogonal_sporc':('mixed_s101_v1','mixed_s101_v2'),
    'part_ev_reciprocal_refinement_sporc':('reciprocal_s101_v1','reciprocal_s101_v2'),
}
REFERENCE_RUNS=(
    'part_ev_layerwise_ddp/layerwise_2g_20261029T162243Z',
    'part_ev_rejection_eval/rejection_launchfix_20261112T174214Z',
)
PATH_PATTERN=re.compile(r'(?<![A-Za-z0-9_])checkpoints/(part_[A-Za-z0-9_.-]+)((?:/[A-Za-z0-9_.$+{}*-]+)*)')
READERS={'load','trusted_load','load_campaign','load_model','read_json','read_text','read_bytes','open','checked','restore',
         'from_pretrained','glob','rglob','walk','scandir','listdir'}
MAX_TEXT=128*2**20
MAX_SCAN=2*2**30
MAX_REMOVAL=80*2**30

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seal(value):return dict(value,content_hash=digest(value))
def unseal(value):
    if value.get('content_hash')!=digest({k:v for k,v in value.items() if k!='content_hash'}):raise ValueError('Changed cleanup plan')
    return value

def identity(info):
    return [info.st_dev,info.st_ino,info.st_nlink,info.st_size,info.st_mtime_ns,info.st_ctime_ns,info.st_mode,info.st_uid]

def checked(path,root,*,directory=False):
    root=Path(root);path=Path(path)
    path.relative_to(root)
    if root.resolve(strict=True)!=root or path.resolve(strict=True)!=path:raise ValueError('Noncanonical/symlink path: '+str(path))
    info=path.lstat()
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):raise ValueError('Unexpected file type: '+str(path))
    if info.st_dev!=root.stat().st_dev:raise ValueError('Different filesystem: '+str(path))
    if hasattr(os,'getuid') and info.st_uid!=os.getuid():raise ValueError('Different owner: '+str(path))
    return info

def unique_json(items):
    row={}
    for k,v in items:
        if k in row:raise ValueError('Duplicate JSON key')
        row[k]=v
    return row

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique_json)

def queues():
    result=dict(complete=True,rows=[],errors=[],commands=[])
    for cluster in ('sporc','tigris'):
        argv=['squeue','--clusters='+cluster,'--me','--array','-h','-o','%i|%j|%T|%Z|%o']
        try:
            p=subprocess.run(argv,text=True,capture_output=True,timeout=30,check=False)
            result['commands'].append(dict(cluster=cluster,argv=argv,returncode=p.returncode,stderr=p.stderr))
            if p.returncode!=0 or p.stderr.strip():raise ValueError(p.stderr.strip() or 'squeue failed')
            for line in p.stdout.splitlines():
                if not line.strip():continue
                if line.startswith('CLUSTER:'):
                    if line.split(':',1)[1].strip()!=cluster:raise ValueError('Wrong controller')
                    continue
                fields=line.strip().split('|',4)
                if len(fields)!=5 or not all(fields) or not re.fullmatch(r'[0-9]+(?:_[0-9]+)?',fields[0]):raise ValueError('Unresolved queue row: '+line)
                result['rows'].append(dict(zip(('job_id','name','state','workdir','command'),fields),cluster=cluster))
        except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
            result['complete']=False;result['errors'].append(cluster+': '+str(exc))
    return result

def campaign_family(path,repo):
    try:parts=Path(path).relative_to(repo/'checkpoints').parts
    except ValueError:return None
    return parts[0] if parts and parts[0].startswith('part_') else None

def walk_files(root,repo):
    checked(root,repo,directory=True)
    for base,dirs,files in os.walk(root,followlinks=False):
        base=Path(base)
        for name in dirs:checked(base/name,repo,directory=True)
        for name in files:yield base/name

def stable_text(path,repo):
    # Read source/configuration only, never a checkpoint, prediction or ROOT file.
    for attempt in range(3):
        before=checked(path,repo)
        if before.st_size>MAX_TEXT:raise ValueError('Dependency text exceeds bound: '+str(path))
        with path.open('rb') as f:data=f.read(MAX_TEXT+1)
        if len(data)<=MAX_TEXT and identity(before)==identity(checked(path,repo)):
            return data.decode('utf-8',errors='strict'),len(data)
    raise ValueError('Unstable dependency text: '+str(path))

def campaign_root(path,repo):
    try:parts=Path(path).relative_to(repo/'checkpoints').parts
    except ValueError:return None
    if len(parts)<2 or not parts[0].startswith('part_'):return None
    return repo/'checkpoints'/parts[0]/parts[1]

def static_path(node,bindings,depth=0):
    """Limited non-executing path-expression decoding; unknowns stay symbolic."""
    if depth>12:return '__dynamic__'
    recurse=lambda x:static_path(x,bindings,depth+1)
    if isinstance(node,ast.Constant) and isinstance(node.value,str):return node.value
    if isinstance(node,ast.Name):return recurse(bindings[node.id]) if node.id in bindings else '__dynamic__'
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Div,ast.Add)):
        a,b=recurse(node.left),recurse(node.right)
        if a is not None and b is not None:return a+('/' if isinstance(node.op,ast.Div) else '')+b
    if isinstance(node,ast.JoinedStr):
        return ''.join(recurse(x.value) or '__dynamic__' if isinstance(x,ast.FormattedValue) else recurse(x) or '' for x in node.values)
    if isinstance(node,ast.Call):
        name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
        if name in ('Path','PurePath','PurePosixPath','join','joinpath'):
            parts=[recurse(x) or '__dynamic__' for x in node.args]
            if name=='joinpath' and isinstance(node.func,ast.Attribute):parts.insert(0,recurse(node.func.value) or '__dynamic__')
            return '/'.join(parts)
    return '__dynamic__'

def json_strings(value,context=''):
    if isinstance(value,str):yield value
    elif isinstance(value,list):
        for item in value:yield from json_strings(item,context)
    elif isinstance(value,dict):
        # Frozen source inventories describe retained code, not live checkpoint
        # inputs. A tensor-path hash map is NOT treated as a source inventory.
        if context in ('source','source_manifest','source_files') and value and all(
            isinstance(k,str) and Path(k).suffix in DEPENDENCY_TEXT|{'.md','.cpp','.h','.cu','.cuh'}
            and isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for k,v in value.items()):return
        for key,item in value.items():
            yield str(key)
            yield from json_strings(item,str(key))

def path_references(text,path,repo,families):
    """Only path-valued references create edges; imports/names never do."""
    if path.name=='source_manifest.json':return []
    strings=[]
    if path.suffix=='.json':
        value=json.loads(text,object_pairs_hook=unique_json);strings=[(s,False) for s in json_strings(value)]
        # Root + relative-file descriptors are common in authenticated records.
        if any(s.replace('\\','/').rstrip('/').endswith('/checkpoints') or s=='checkpoints' for s,_ in strings):
            strings.extend(('checkpoints/'+s,False) for s,_ in tuple(strings) if s.replace('\\','/').split('/')[0] in families)
    elif path.suffix=='.py':
        tree=ast.parse(text,filename=str(path));bindings={};docstrings=set()
        for node in ast.walk(tree):
            body=getattr(node,'body',None)
            if isinstance(body,list) and body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):docstrings.add(id(body[0].value))
        for node in tree.body:
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Name):bindings[target.id]=node.value
        for node in ast.walk(tree):
            if id(node) in docstrings:continue
            if isinstance(node,ast.Constant) and isinstance(node.value,str):strings.append((node.value,True))
            elif isinstance(node,(ast.BinOp,ast.JoinedStr)):strings.append((static_path(node,bindings),True))
            elif isinstance(node,ast.Call):
                name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
                if name in ('Path','PurePath','PurePosixPath','join','joinpath'):strings.append((static_path(node,bindings),True))
                if name in READERS:
                    strings.extend((static_path(x,bindings),False) for x in node.args)
                    if isinstance(node.func,ast.Attribute):strings.append((static_path(node.func.value,bindings),False))
    else:strings=[(text,False)]
    refs=set()
    for value,require_run in strings:
        normalized=value.replace('\\','/')
        for match in PATH_PATTERN.finditer(normalized):
            family=match.group(1);tail=match.group(2).strip('/')
            # A protocol's default output parent alone is not an input to old
            # runs. Readers/metadata/shell arguments still protect family roots.
            if family in families and (tail or not require_run):refs.add((family,tail))
        # Relative external tensor/source paths in metadata also need protection.
        if not require_run and normalized.startswith(('../','./')):
            bases={path.parent,repo};owner=campaign_root(path,repo)
            if owner is not None:bases.add(owner)
            for base in bases:
                resolved=(base/normalized).resolve();family=campaign_family(resolved,repo)
                if family in families:
                    parts=resolved.relative_to(repo/'checkpoints'/family).parts
                    refs.add((family,'/'.join(parts)))
        if not require_run and normalized.startswith('__dynamic__'):
            for family in families:
                match=re.search(r'(?:^|/)'+re.escape(family)+r'(?:/(.*))?$',normalized)
                if match:refs.add((family,match.group(1) or ''))
    return sorted(refs)

def dependency_files(root,repo,mode):
    if root.is_file():
        if root.suffix in DEPENDENCY_TEXT and (mode=='runtime' or root.suffix in {'.json','.yaml','.yml','.toml','.ini','.cfg'}):yield root
        return
    checked(root,repo,directory=True)
    for base,dirs,files in os.walk(root,followlinks=False):
        base=Path(base)
        if mode=='metadata':dirs[:]=[n for n in dirs if n not in SOURCE_DIRS]
        for name in dirs:checked(base/name,repo,directory=True)
        for name in files:
            path=base/name
            if path.name=='source_manifest.json':continue
            if path.suffix in DEPENDENCY_TEXT and (mode=='runtime' or path.suffix in {'.json','.yaml','.yml','.toml','.ini','.cfg'}):yield path

def dependencies(repo,queue):
    protected={name:['required candidate/reference family'] for name in REQUIRED}
    errors=list(queue.get('errors',[]));scans=[];roots={};scanned={};seen_files=set();edges=[];scanned_bytes=0
    if not queue.get('complete'):errors.append('Both live cluster queries are mandatory')
    try:
        checked(repo/'checkpoints',repo,directory=True)
        families={p.name for p in (repo/'checkpoints').iterdir() if p.name.startswith('part_') and p.is_dir()}
    except (OSError,ValueError) as exc:return protected,[],[],errors+[str(exc)],0
    def enqueue(path,mode):
        if not path.exists():return
        if mode=='runtime' or path not in roots:roots[path]=mode
    # Keeping a family intact does not make every historical sibling a live
    # program. Seed only actual queue roots, planned runs, and reference metadata.
    for family,names in PLANNED.items():
        for name in names:enqueue(repo/'checkpoints'/family/name,'runtime')
    for relative in REFERENCE_RUNS:enqueue(repo/'checkpoints'/relative,'metadata')
    for q in queue.get('rows',[]):
        try:
            # squeue %o is the submitted script path. Ambiguous wrappers must
            # receive a manual dependency audit, never guessed empty inputs.
            command=Path(q['command']);work=Path(q['workdir'])
            checked(command,repo)
            family=campaign_family(work,repo) or campaign_family(command,repo)
            if family:
                protected.setdefault(family,[]).append('live '+q['cluster']+' job '+q['job_id'])
                root=campaign_root(work,repo) or campaign_root(command,repo)
                if root is None:raise ValueError('Unscoped live campaign: '+q['job_id'])
                enqueue(root,'runtime')
            elif command.is_relative_to(repo/'diagnostics'):
                parts=command.relative_to(repo/'diagnostics').parts
                if len(parts)<2:raise ValueError('Unscoped diagnostic command')
                enqueue(repo/'diagnostics'/parts[0],'runtime')
            else:raise ValueError('Unresolved live job dependency: '+q['job_id']+' '+str(command))
        except (OSError,ValueError,KeyError) as exc:errors.append(str(exc))
    # Follow concrete input paths to exact campaigns, not entire family histories.
    # Upstream weights require their metadata, not execution of old unused code.
    while True:
        pending=sorted(path for path,mode in roots.items() if path not in scanned or scanned[path]=='metadata' and mode=='runtime')
        if not pending:break
        for root in pending:
            mode=roots[root];scanned[root]=mode
            try:
                for path in dependency_files(root,repo,mode):
                    if path in seen_files:continue
                    before=checked(path,repo)
                    if before.st_size>MAX_SCAN-scanned_bytes:
                        errors.append('Dependency scan exceeds two-GiB text bound at '+path.relative_to(repo).as_posix())
                        return protected,scans,edges,errors,scanned_bytes
                    text,size=stable_text(path,repo);scanned_bytes+=size
                    if scanned_bytes>MAX_SCAN:
                        errors.append('Dependency scan exceeds two-GiB text bound at '+path.relative_to(repo).as_posix())
                        return protected,scans,edges,errors,scanned_bytes
                    seen_files.add(path)
                    scans.append(path.relative_to(repo).as_posix())
                    if 'checkpoints' not in text and '../' not in text and '..\\' not in text:continue
                    for family,tail in path_references(text,path,repo,families):
                        if family not in protected:protected[family]=['runtime path in '+path.relative_to(repo).as_posix()]
                        edge=dict(family=family,target='checkpoints/'+family+('/'+tail if tail else ''),source=path.relative_to(repo).as_posix())
                        if edge not in edges:edges.append(edge)
                        base=repo/'checkpoints'/family
                        if not tail:
                            enqueue(base,'metadata');continue
                        first=tail.split('/')[0];target=base/first
                        if target.exists():
                            # Metadata recording an artifact's archived source is
                            # provenance, not another executing program. Its WHOLE
                            # family stays protected and its input metadata followed.
                            # Explicit source dependencies from executing code still
                            # receive a code audit (including metadata->runtime upgrades).
                            executable=mode=='runtime' and path.suffix in {'.py','.sh'} and any(x in SOURCE_DIRS for x in tail.split('/'))
                            enqueue(target,'runtime' if executable else 'metadata')
                        else:
                            # Dynamic/missing run names never license deletion of
                            # that family. Audit its metadata without old sources.
                            enqueue(base,'metadata')
            except (OSError,ValueError,UnicodeError,SyntaxError) as exc:
                errors.append('Dependency audit '+root.relative_to(repo).as_posix()+': '+str(exc))
                return protected,scans,edges,errors,scanned_bytes
    return protected,scans,edges,errors,scanned_bytes

def preview(repo,queue):
    repo=Path(repo);protected,scans,edges,errors,scanned_bytes=dependencies(repo,queue)
    files=[];kept=[];family_totals={}
    if not errors:
        for family in sorted((repo/'checkpoints').iterdir()):
            if not family.name.startswith('part_') or not family.is_dir():continue
            if family.name in protected:continue
            family_files=[]
            try:
                for path in walk_files(family,repo):
                    if path.suffix.lower() not in PAYLOADS:continue
                    if any(part in SOURCE_DIRS for part in path.relative_to(family).parts):continue
                    info=checked(path,repo)
                    if info.st_nlink!=1:
                        kept.append(dict(path=path.relative_to(repo).as_posix(),reason='multiply linked; no claimed space saving'));continue
                    family_files.append(dict(path=path.relative_to(repo).as_posix(),family=family.name,identity=identity(info),
                        bytes=info.st_size,allocated_bytes=getattr(info,'st_blocks',0)*512))
                files.extend(family_files)
                family_totals[family.name]=dict(files=len(family_files),logical_bytes=sum(x['bytes'] for x in family_files),
                    allocated_bytes=sum(x['allocated_bytes'] for x in family_files))
            except (OSError,ValueError) as exc:
                errors.append(str(exc))
    files.sort(key=lambda x:x['path'])
    total=sum(x['bytes'] for x in files)
    if total>MAX_REMOVAL:errors.append('Payload batch exceeds reviewed 80-GiB scope')
    return seal(dict(schema=SCHEMA,repo=str(repo),created_at=datetime.now(timezone.utc).isoformat(),queues=queue,
        protected=protected,dependency_edges=edges,dependency_files=scans,dependency_text_bytes=scanned_bytes,
        files=files,families=family_totals,logical_bytes=total,allocated_bytes=sum(x['allocated_bytes'] for x in files),
        kept=kept,blocking_errors=errors,ready_for_removal=bool(files) and not errors,
        consequence='Retires weights/resumes/predictions/exact replay for inactive experiments; metadata/source retained'))

def validate_file(repo,row,protected):
    path=repo/row['path'];parts=Path(row['path']).parts
    if (len(parts)<3 or parts[0]!='checkpoints' or parts[1]!=row['family'] or not parts[1].startswith('part_')
        or parts[1] in protected or parts[1] in REQUIRED or any(p in SOURCE_DIRS for p in parts[2:])
        or path.suffix.lower() not in PAYLOADS):raise ValueError('Target outside inactive payload scope')
    info=checked(path,repo)
    if info.st_nlink!=1 or identity(info)!=row['identity']:raise ValueError('Changed target: '+row['path'])
    return path

def remove_reviewed(repo,review,current,journal):
    repo=Path(repo);unseal(review);unseal(current)
    if (review.get('schema')!=SCHEMA or current.get('schema')!=SCHEMA or review.get('repo')!=str(repo)
        or current.get('repo')!=str(repo) or not review.get('ready_for_removal') or not current.get('ready_for_removal')):raise ValueError('Blocked/wrong cleanup authority')
    if review['files']!=current['files']:raise ValueError('Exact file set changed; create a fresh preview')
    for row in current['files']:validate_file(repo,row,current['protected'])
    if sum(x['bytes'] for x in current['files'])>MAX_REMOVAL:raise ValueError('Oversized removal')
    removed=0
    with Path(journal).open('x',encoding='utf-8') as log:
        log.write(json.dumps(dict(event='begin',preview=review['content_hash'],current=current['content_hash'],files=len(current['files'])))+'\n')
        log.flush();os.fsync(log.fileno())
        for index,row in enumerate(current['files']):
            path=validate_file(repo,row,current['protected']);path.unlink();removed+=row['bytes']
            log.write(json.dumps(dict(event='removed',path=row['path'],logical_bytes=row['bytes'],allocated_bytes=row['allocated_bytes']))+'\n');log.flush()
            if index%100==0:os.fsync(log.fileno())
        log.write(json.dumps(dict(event='complete',removed_logical_bytes=removed))+'\n');log.flush();os.fsync(log.fileno())
    return removed

def summary(value):
    return dict(schema=value['schema'],ready_for_removal=value['ready_for_removal'],logical_GiB=value['logical_bytes']/2**30,
        allocated_GiB=value['allocated_bytes']/2**30,eligible_families={k:dict(files=v['files'],GiB=v['allocated_bytes']/2**30) for k,v in value['families'].items() if v['files']},
        protected_families=sorted(value['protected']),dependency_edges=[e for e in value['dependency_edges'] if e['family'] not in REQUIRED],
        live_jobs=len(value['queues']['rows']),dependency_files_scanned=len(value['dependency_files']),dependency_text_MiB=value['dependency_text_bytes']/2**20,
        kept=value['kept'],blocking_errors=value['blocking_errors'],consequence=value['consequence'])

def cli_repo():
    repo=Path(__file__).resolve().parents[1]
    if os.name!='posix' or repo!=REPO:raise ValueError('Restricted to the named SPORC/shared Linux checkout')
    return repo

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--version',action='version',version=SCHEMA)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',type=Path);mode.add_argument('--apply-preview',type=Path)
    args=p.parse_args(argv);repo=cli_repo()
    report=(args.preview or args.apply_preview).absolute()
    report.relative_to(repo/'diagnostics')
    if report.parent.resolve(strict=True)!=report.parent or report.is_symlink():raise ValueError('Noncanonical report path')
    if args.preview and report.exists():raise FileExistsError('Preview already exists; choose a new filename before scanning: '+str(report))
    if args.apply_preview and report.with_suffix('.applied.jsonl').exists():raise FileExistsError('Deletion journal exists; inspect it before any further cleanup: '+str(report.with_suffix('.applied.jsonl')))
    current=preview(repo,queues());print(json.dumps(summary(current),indent=2),flush=True)
    if args.preview:
        with report.open('x',encoding='utf-8') as f:json.dump(current,f,sort_keys=True,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        print('Preview only. Nothing deleted. '+str(report))
        return 0 if current['ready_for_removal'] else 2
    checked(report,repo);review=unseal(read_json(report))
    removed=remove_reviewed(repo,review,current,report.with_suffix('.applied.jsonl'))
    print(json.dumps(dict(removed_logical_GiB=removed/2**30,free_GiB=shutil.disk_usage(repo).free/2**30,
        journal=str(report.with_suffix('.applied.jsonl'))),indent=2))
    return 0

if __name__=='__main__':raise SystemExit(main())
