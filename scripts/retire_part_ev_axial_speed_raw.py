#!/usr/bin/env python3
"""Retire only report-listed .pt readbacks from the superseded axial speed diagnostic.

Fresh queue/reference audits, a sealed exact-file preview and a durable unlink
journal are mandatory. Reports, JSON profiler traces, source, logs, newer raw
evidence, all campaigns and datasets stay. Hashes bytes without loading tensors.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cleanup_sporc_inactive_payloads as C
from scripts import retire_part_ev_superseded_probes as R
from part_ev_axial_speed import protocol as OLD, policy as OK
from part_ev_axial_memory import protocol as NEW, policy as NK

SCHEMA='part_ev_axial_speed_raw_retirement_v1'
TARGET='diagnostics/axial_checkpoint_health_a100_20261223_v1'
SUCCESSOR='diagnostics/axial_recompute_memory_a100_20261226_v2'
HALF='checkpoints/part_ev_measurement_axial_half_sporc/axial_half_s101_v1'
OLD_JOB='22258542'
NEW_JOB='22265945'
MAX_BYTES=4*2**30
MAX_FILES=512
CONSEQUENCE=('Permanently retires tensor replay of axial speed diagnostic 22258542. '
    'Its reports, JSON profiler traces, source and logs remain; newer memory/half '
    'evidence, all campaign admission/restart/selected files and datasets remain.')


def sha(path,repo):
    before=C.checked(path,repo);h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*2**20),b''):h.update(block)
    if C.identity(before)!=C.identity(C.checked(path,repo)):raise ValueError('File changed during hashing: '+str(path))
    return h.hexdigest()


def references(value):
    result={}
    def visit(row):
        if isinstance(row,dict):
            if isinstance(row.get('file'),str) and row['file'].endswith('.pt'):
                name=row['file'];part=PurePosixPath(name)
                if (set(row)!={'file','sha256','bytes'} or str(part)!=name or part.is_absolute()
                    or '..' in part.parts or any(c in name for c in ('\\',':','\n','\r'))
                    or any(p in C.SOURCE_DIRS for p in part.parts)
                    or type(row['bytes']) is not int or not 0<row['bytes']<=128*2**20
                    or not isinstance(row['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',row['sha256'])):
                    raise ValueError('Invalid report tensor reference')
                if name in result and result[name]!=row:raise ValueError('Conflicting report tensor references')
                result[name]=dict(row)
            for item in row.values():visit(item)
        elif isinstance(row,list):
            for item in row:visit(item)
    visit(value);return result


def raw_records(repo,root,refs):
    if not 0<len(refs)<=MAX_FILES or sum(r['bytes'] for r in refs.values())>MAX_BYTES:
        raise ValueError('Bounded nonempty raw report graph required')
    actual=set()
    for path in C.walk_files(root/'results',repo):
        C.checked(path,repo)
        if path.suffix.lower() in C.PAYLOADS:
            if path.suffix!='.pt':raise ValueError('Unexpected raw payload type')
            actual.add(path.relative_to(root/'results').as_posix())
    if actual!=set(refs):raise ValueError('Missing or unreported diagnostic tensor files')
    records=[]
    for name,ref in sorted(refs.items()):
        path=root/'results'/name;info=C.checked(path,repo)
        if info.st_nlink!=1 or info.st_size!=ref['bytes'] or sha(path,repo)!=ref['sha256']:
            raise ValueError('Changed or multiply linked diagnostic tensor: '+name)
        records.append(dict(path=path.relative_to(repo).as_posix(),identity=C.identity(info),
            bytes=info.st_size,allocated_bytes=getattr(info,'st_blocks',0)*512,sha256=ref['sha256']))
    return records


def diagnostic(repo,relative,reader,policy,job):
    root=repo/relative;C.checked(root,repo,directory=True)
    req,_,_,_=reader.load(root)  # Original stdlib reader authenticates copied source/base metadata.
    report,report_ref=R.metadata(root/'results/report.json',repo,sealed=True)
    submission,submission_ref=R.metadata(root/'submission.json',repo,sealed=True)
    manifest,manifest_ref=R.metadata(root/'source_manifest.json',repo)
    module='part_ev_axial_speed' if relative==TARGET else 'part_ev_axial_memory'
    if sha(Path(reader.__file__).resolve(),Path(reader.__file__).resolve().parents[1])!=manifest[module+'/protocol.py']:
        raise ValueError('Use the original diagnostic protocol reader')
    if (req.get('schema')!=policy.SCHEMA or req.get('authorizes_training') is not False
        or report.get('schema')!=policy.SCHEMA or report.get('job')!=job
        or report.get('complete') is not True or report.get('diagnostic_passed') is not True
        or report.get('authorizes_training') is not False or report.get('error')
        or report.get('request_sha256')!=req['content_hash'] or report.get('source_sha256')!=req['source_sha256']
        or submission.get('status')!='recorded' or submission.get('job')!=job
        or submission.get('diagnostic_sha256')!=req['content_hash']
        or submission.get('request_sha256')!=C.digest(submission.get('request'))
        or req.get('output')!=str(root)):
        raise ValueError('Complete source-bound diagnostic and recorded job required: '+relative)
    metadata=[R.metadata(root/'request.json',repo,sealed=True)[1],manifest_ref,report_ref,submission_ref]
    if relative==TARGET:refs=references(report)
    else:
        if report.get('selected')!='half':raise ValueError('Retained half qualification required')
        phases=report.get('phases',[]);names=[p['phase_id'] for p in phases]
        if (not names or len(names)!=len(set(names)) or any(not re.fullmatch('[A-Za-z0-9_]+',n) for n in names)
            or {p.name for p in (root/'results/phases').iterdir()}!=set(names)):
            raise ValueError('Retained diagnostic phase coverage changed')
        refs={}
        for name in names:
            paths=sorted(C.walk_files(root/'results/phases'/name,repo))
            if not paths:raise ValueError('Missing retained phase metadata')
            for path in paths:
                if path.suffix!='.json':continue
                row,ref=R.metadata(path,repo,sealed=True);metadata.append(ref)
                if (row.get('request_sha256')!=req['content_hash'] or row.get('source_sha256')!=req['source_sha256']
                    or row.get('job')!=job or row.get('phase_id')!=name):raise ValueError('Retained phase binding changed')
                for key,item in references(row).items():
                    if key in refs and refs[key]!=item:raise ValueError('Conflicting retained raw reference')
                    refs[key]=item
    records=raw_records(repo,root,refs)
    return dict(metadata=metadata,raw=records,base=req['base'],base_job=req['base_job'],base_source=req['base_source_sha256'])


def dependency_audit(repo,queue):
    _,scans,_,errors,size=C.dependencies(repo,queue)
    paths={repo/name for name in scans};paths.update((repo/'diagnostics').glob('*/request.json'))
    for relative in (HALF,SUCCESSOR):
        root=repo/relative
        if root.exists():paths.update(C.dependency_files(root,repo,'runtime'))
    root=repo/TARGET;tag=root.name;found=[];errors=list(errors)
    for path in sorted(paths):
        if root in path.parents:continue
        try:
            text,length=C.stable_text(path,repo);size+=length
            if size>C.MAX_SCAN:raise ValueError('Combined dependency text bound exceeded')
            if tag in text:found.append(path.relative_to(repo).as_posix())
        except (OSError,ValueError,UnicodeError) as exc:errors.append(str(exc))
    jobs=[q for q in queue.get('rows',[]) if any(str(root) in q[k] for k in ('command','workdir'))]
    return found,jobs,errors


def checked_target(repo,record):
    if set(record)!={'path','identity','bytes','allocated_bytes','sha256'}:raise ValueError('Exact retirement file required')
    name=record['path']
    if not isinstance(name,str):raise ValueError('String retirement path required')
    part=PurePosixPath(name)
    if (str(part)!=name or part.is_absolute() or '..' in part.parts
        or any(c in name for c in ('\\',':','\n','\r')) or not name.startswith(TARGET+'/results/')
        or part.suffix!='.pt' or any(p in C.SOURCE_DIRS for p in part.parts)):
        raise ValueError('File outside exact axial speed tensor scope')
    path=repo/name;info=C.checked(path,repo)
    if (info.st_nlink!=1 or C.identity(info)!=record['identity'] or info.st_size!=record['bytes']
        or getattr(info,'st_blocks',0)*512!=record['allocated_bytes']):raise ValueError('Retirement file changed: '+name)
    return path


def preview(repo,queue):
    repo=Path(repo);errors=[];old={};new={};markers=[]
    for name in ('production','production.json','production_submissions.json','manual_allocation','resume_submissions.json'):
        if (repo/TARGET/name).exists():markers.append(name)
    if markers:errors.append('Old diagnostic has production markers')
    try:
        old=diagnostic(repo,TARGET,OLD,OK,OLD_JOB);new=diagnostic(repo,SUCCESSOR,NEW,NK,NEW_JOB)
        if any(old[k]!=new[k] for k in ('base','base_job','base_source')):raise ValueError('Retained diagnostic parent differs')
        for record in old['raw']:checked_target(repo,record)
    except (OSError,ValueError,KeyError,TypeError) as exc:errors.append(str(exc))
    # Hashing multi-GiB raw banks can take time. Query current jobs/references
    # last, immediately before the returned preview is used for application.
    queue=queue() if callable(queue) else queue
    found,jobs,dependency_errors=dependency_audit(repo,queue);errors+=dependency_errors
    if found:errors.append('External diagnostic references require review')
    if jobs:errors.append('Old diagnostic has live jobs')
    files=old.get('raw',[])
    return C.seal(dict(schema=SCHEMA,repo=str(repo),created_at=datetime.now(timezone.utc).isoformat(),scope=[TARGET],
        successor=SUCCESSOR,ready_for_removal=bool(files) and not errors,blocking_errors=errors,
        files=files,old_binding=old,retained_binding=new,external_references=found,live_jobs=jobs,
        production_markers=markers,queues=queue,allocated_bytes=sum(r['allocated_bytes'] for r in files),consequence=CONSEQUENCE))


def apply(repo,review,current,journal):
    repo=Path(repo)
    for row in (review,current):
        C.unseal(row)
        if (row.get('schema')!=SCHEMA or row.get('repo')!=str(repo) or row.get('scope')!=[TARGET]
            or row.get('successor')!=SUCCESSOR or row.get('ready_for_removal') is not True or row.get('blocking_errors')
            or not 0<len(row.get('files',[]))<=MAX_FILES):raise ValueError('Blocked or wrong axial speed retirement authority')
        if len({r['path'] for r in row['files']})!=len(row['files']):raise ValueError('Duplicate retirement path')
    for key in ('files','old_binding','retained_binding'):
        if review[key]!=current[key]:raise ValueError('Retirement evidence changed: '+key)
    if current['files']!=current['old_binding']['raw'] or sum(r['bytes'] for r in current['files'])>MAX_BYTES:
        raise ValueError('Bounded report-listed raw graph required')
    for record in current['files']:checked_target(repo,record)
    removed=0
    with Path(journal).open('x',encoding='utf-8') as stream:
        def log(row):
            stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())
        log(dict(event='begin',preview=review['content_hash'],fresh=current['content_hash'],files=len(current['files'])))
        for record in current['files']:
            path=checked_target(repo,record);log(dict(event='unlink_intent',file=record))
            path.unlink();removed+=record['bytes'];log(dict(event='removed',path=record['path'],bytes=record['bytes']))
        log(dict(event='complete',removed_logical_bytes=removed))
    return removed


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--version',action='version',version=SCHEMA)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',type=Path);mode.add_argument('--apply-preview',type=Path)
    p.add_argument('--reviewed',action='store_true');a=p.parse_args(argv)
    if a.apply_preview and not a.reviewed:p.error('Apply requires --reviewed')
    repo=C.cli_repo();path=R.report_path(a.preview or a.apply_preview,repo);journal=path.with_suffix('.applied.jsonl')
    if a.preview and path.exists():raise FileExistsError('Preview exists; choose a new filename')
    if journal.exists():raise FileExistsError('Existing/partial retirement journal; inspect before further action')
    with R.lock(repo):
        review=None
        if a.apply_preview:
            review,_=R.metadata(path,repo,sealed=True)
            if review.get('schema')!=SCHEMA or review.get('scope')!=[TARGET] or review.get('ready_for_removal') is not True:
                raise ValueError('Ready axial speed retirement preview required')
        current=preview(repo,C.queues)
        print(json.dumps({k:current[k] for k in ('schema','scope','successor','ready_for_removal','blocking_errors',
            'external_references','live_jobs','production_markers','consequence')}|
            dict(files=len(current['files']),allocated_GiB=current['allocated_bytes']/2**30),indent=2),flush=True)
        if a.preview:
            with path.open('x',encoding='utf-8') as stream:
                json.dump(current,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
            print('Preview only. Nothing deleted. '+str(path));return 0 if current['ready_for_removal'] else 2
        removed=apply(repo,review,current,journal)
        print(json.dumps(dict(removed_logical_GiB=removed/2**30,free_GiB=shutil.disk_usage(repo).free/2**30,
            journal=str(journal)),indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
