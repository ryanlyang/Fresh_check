#!/usr/bin/env python3
"""Retire only the audited failed reciprocal FP32 v1/v2 probe payloads.

Preserves v3/v4, all diagnostics, source, metadata, logs and production files.
Uses metadata/attributes only; no tensor loading, recursive deletion or jobs.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cleanup_sporc_inactive_payloads as C
from scripts import audit_part_ev_superseded_probes as A
from scripts import retire_part_ev_superseded_probes as R

SCHEMA='part_ev_fp32_failed_probe_retirement_v1'
FAMILY='part_ev_reciprocal_v2_fp32_sporc'
EXPECTED={FAMILY+'/reciprocal_v2_fp32_s101_v1':479,FAMILY+'/reciprocal_v2_fp32_s101_v2':514}
RETAINED=FAMILY+'/reciprocal_v2_fp32_s101_v3'
PROSPECTIVE=FAMILY+'/reciprocal_v2_fp32_s101_v4'
MAX_BYTES=8*2**30
CONSEQUENCE=('Permanently retires exact replay of failed reciprocal FP32 v1/v2 benchmarks. '
    'Their source/metadata/logs, all v3/v4 evidence, diagnostics, production/restart/selected files and datasets remain.')


def checked_file(repo,record):
    if not isinstance(record,dict) or set(record)!={'path','identity','bytes','allocated_bytes'}:
        raise ValueError('Exact inventoried file required')
    name=record['path']
    if not isinstance(name,str):raise ValueError('String retirement path required')
    part=PurePosixPath(name)
    if (str(part)!=name or part.is_absolute() or '..' in part.parts or any(c in name for c in ('\\',':','\n','\r'))
        or len(part.parts)<5 or '/'.join(part.parts[:3]) not in {'checkpoints/'+r for r in EXPECTED}
        or part.parts[3]!='probes' or any(p in C.SOURCE_DIRS for p in part.parts[4:])
        or part.suffix.lower() not in C.PAYLOADS):raise ValueError('File outside exact FP32 v1/v2 probe scope')
    path=Path(repo)/name;info=C.checked(path,repo)
    if (info.st_nlink!=1 or C.identity(info)!=record['identity'] or info.st_size!=record['bytes']
        or getattr(info,'st_blocks',0)*512!=record['allocated_bytes']):raise ValueError('Retirement file changed: '+name)
    return path


def failed_binding(repo,relative):
    root=repo/'checkpoints'/relative;records=R.failed_benchmark(repo,relative);values={}
    for name in ('launch','campaign','benchmark'):
        values[name],ref=R.metadata(root/(name+'.json'),repo,sealed=True)
        if ref not in records:records.append(ref)
    launch,spec,bench=(values[n] for n in ('launch','campaign','benchmark'))
    if (any(v.get('schema')!=FAMILY+'_v1' for v in values.values())
        or spec.get('launch_sha256')!=launch['content_hash']
        or bench.get('launch_sha256')!=launch['content_hash'] or bench.get('campaign_sha256')!=spec['content_hash']
        or any(v.get('source_sha256')!=launch.get('source_sha256') for v in (spec,bench))
        or any(v.get('science_sha256')!=launch.get('science_sha256') for v in (spec,bench))
        or not launch.get('source_sha256') or not launch.get('science_sha256')
        or bench.get('complete') is not False or not bench.get('error')):
        raise ValueError('Bound incomplete failed FP32 benchmark required: '+relative)
    return records,values


def retained_binding(repo):
    """Preserve the later quota-failed investigation; this is not admission."""
    records,values=failed_binding(repo,RETAINED);root=repo/'checkpoints'/RETAINED
    if values['benchmark'].get('job_id')!='22270092':raise ValueError('Retained v3 benchmark job changed')
    manifest,ref=R.metadata(root/'source_manifest.json',repo);records.append(ref)
    if not isinstance(manifest,dict) or C.digest(manifest)!=values['launch']['source_sha256']:
        raise ValueError('Retained v3 source manifest changed')
    actual={}
    for path in C.walk_files(root/'source',repo):
        text,_=C.stable_text(path,repo)
        actual[path.relative_to(root/'source').as_posix()]=hashlib.sha256(text.encode()).hexdigest()
    if actual!=manifest:raise ValueError('Retained v3 source changed')
    raw=[]
    for path in C.walk_files(root/'probes',repo):
        info=C.checked(path,repo)
        if path.suffix.lower() in C.PAYLOADS:
            raw.append(dict(path=path.relative_to(repo).as_posix(),identity=C.identity(info)))
    if not raw:raise ValueError('Retained v3 probe evidence is missing')
    return dict(metadata=records,raw=sorted(raw,key=lambda r:r['path']))


def dependencies(repo,queue):
    _,scans,edges,errors,size=C.dependencies(repo,queue)
    extra,more,size=A.diagnostic_edges(repo,{FAMILY},size);edges+=extra;errors=list(errors)+more
    seen=set(scans)
    # Future retries must be inspected even before they appear in the queue.
    for root in (repo/'checkpoints'/RETAINED,repo/'checkpoints'/PROSPECTIVE,repo/FAMILY,
                 repo/'part_ev_reciprocal_v2_fp32_source'):
        if not root.exists():continue
        try:
            for path in C.dependency_files(root,repo,'runtime'):
                name=path.relative_to(repo).as_posix()
                if name in seen:continue
                seen.add(name);text,length=C.stable_text(path,repo);size+=length
                if size>C.MAX_SCAN:raise ValueError('Combined dependency text bound exceeded')
                for family,tail in C.path_references(text,path,repo,{FAMILY}):
                    edge=dict(family=family,target='checkpoints/'+family+('/'+tail if tail else ''),source=name)
                    if edge not in edges:edges.append(edge)
        except (OSError,ValueError,UnicodeError,SyntaxError) as exc:errors.append(str(exc))
    return edges,errors


def preview(repo,queue):
    repo=Path(repo);retained={};errors=[];metadata={};files=[];rows=[]
    try:retained=retained_binding(repo)
    except (OSError,ValueError,KeyError,TypeError) as exc:errors.append(str(exc))
    queue=queue() if callable(queue) else queue
    edges,more=dependencies(repo,queue);errors+=more
    for relative,count in EXPECTED.items():
        row=A.inspect_run(repo,relative,queue,edges);errors+=row['errors']
        if not row['exists']:errors.append('Missing audited run: '+relative)
        for field in ('live_jobs','production_markers','external_references','kept'):
            if row[field]:errors.append(relative+': '+field+' requires inspection')
        if len(row['files'])!=count:errors.append(relative+': audited file count changed')
        try:
            metadata[relative]=failed_binding(repo,relative)[0]
            for record in row['files']:checked_file(repo,record)
        except (OSError,ValueError,KeyError,TypeError) as exc:errors.append(str(exc))
        files+=row['files'];rows.append({k:row[k] for k in ('run','live_jobs','production_markers','external_references','kept')})
    if len({r['path'] for r in files})!=len(files):errors.append('Duplicate retirement path')
    if sum(r['bytes'] for r in files)>MAX_BYTES:errors.append('Eight-GiB retirement ceiling exceeded')
    return C.seal(dict(schema=SCHEMA,repo=str(repo),created_at=datetime.now(timezone.utc).isoformat(),
        scope=list(EXPECTED),expected_counts=EXPECTED,ready_for_removal=bool(files) and not errors,
        blocking_errors=errors,files=sorted(files,key=lambda r:r['path']),metadata=metadata,
        retained_v3=retained,runs=rows,queues=queue,allocated_bytes=sum(r['allocated_bytes'] for r in files),consequence=CONSEQUENCE))


def apply(repo,review,current,journal):
    repo=Path(repo)
    for row in (review,current):
        C.unseal(row)
        if (row.get('schema')!=SCHEMA or row.get('repo')!=str(repo) or row.get('scope')!=list(EXPECTED)
            or row.get('expected_counts')!=EXPECTED or row.get('ready_for_removal') is not True
            or row.get('blocking_errors')):raise ValueError('Blocked or wrong FP32 retirement authority')
        if len({r['path'] for r in row['files']})!=len(row['files']):raise ValueError('Duplicate retirement path')
        for relative,count in EXPECTED.items():
            if sum(r['path'].startswith('checkpoints/'+relative+'/probes/') for r in row['files'])!=count:
                raise ValueError('Exact per-run file counts required')
    for key in ('files','metadata','retained_v3'):
        if review[key]!=current[key]:raise ValueError('Retirement evidence changed: '+key)
    if sum(r['bytes'] for r in current['files'])>MAX_BYTES:raise ValueError('Eight-GiB retirement ceiling exceeded')
    for record in current['files']:checked_file(repo,record)
    removed=0
    with Path(journal).open('x',encoding='utf-8') as stream:
        def log(row):
            stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())
        log(dict(event='begin',preview=review['content_hash'],fresh=current['content_hash'],files=len(current['files'])))
        for record in current['files']:
            path=checked_file(repo,record);log(dict(event='unlink_intent',file=record))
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
            if review.get('schema')!=SCHEMA or review.get('scope')!=list(EXPECTED) or review.get('ready_for_removal') is not True:
                raise ValueError('Ready FP32 v1/v2 retirement preview required')
        current=preview(repo,C.queues)
        print(json.dumps({k:current[k] for k in ('schema','scope','ready_for_removal','blocking_errors','runs','consequence')}|
            dict(files=len(current['files']),allocated_GiB=current['allocated_bytes']/2**30),indent=2),flush=True)
        if a.preview:
            with path.open('x',encoding='utf-8') as stream:
                json.dump(current,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
            print('Preview only. Nothing deleted. '+str(path));return 0 if current['ready_for_removal'] else 2
        removed=apply(repo,review,current,journal)
        print(json.dumps(dict(removed_logical_GiB=removed/2**30,free_GiB=shutil.disk_usage(repo).free/2**30,
            journal=str(journal)),indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
