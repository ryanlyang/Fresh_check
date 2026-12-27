#!/usr/bin/env python3
"""Retire only the superseded mixed mass-v1 benchmark's exact probe payloads.

Standard library only. Fresh preview/application audits both queues and known
runtime/diagnostic references. No tensor loading, job operations, recursive
deletion, source changes, cache cleanup or production-file removal.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import audit_part_ev_superseded_probes as A
from scripts import cleanup_sporc_inactive_payloads as C
from scripts import retire_part_ev_superseded_probes as R

SCHEMA='part_ev_failed_mixed_probe_retirement_v1'
FAMILY='part_ev_mixed_orthogonal_sporc'
TARGET=FAMILY+'/mixed_s101_geometry_mass_v1'
SUCCESSOR=FAMILY+'/mixed_s101_geometry_mass_v2'
EXPECTED_FILES=181
MAX_BYTES=5*2**30
CONSEQUENCE=('Permanently retires exact replay of the failed mixed mass-v1 benchmark. '
    'Its logs/metadata/source and all mass-v2 admission/production/restart/selected files remain.')


def checked_file(repo,record):
    if not isinstance(record,dict) or set(record)!={'path','identity','bytes','allocated_bytes'}:
        raise ValueError('Exact probe-file record required')
    name=record['path']
    if not isinstance(name,str):raise ValueError('String probe path required')
    parts=Path(name).parts
    if ('\\' in name or Path(name).is_absolute() or '..' in parts or len(parts)<5
        or '/'.join(parts[:4])!='checkpoints/'+TARGET+'/probes'
        or any(p in C.SOURCE_DIRS for p in parts[4:]) or Path(name).suffix.lower() not in C.PAYLOADS):
        raise ValueError('File outside exact failed mixed probe scope')
    path=Path(repo)/name;info=C.checked(path,repo)
    if (info.st_nlink!=1 or C.identity(info)!=record['identity'] or info.st_size!=record['bytes']
        or getattr(info,'st_blocks',0)*512!=record['allocated_bytes']):
        raise ValueError('Probe file changed: '+name)
    return path


def successor_binding(repo):
    """Check retained successful metadata; never replay or change admission."""
    root=repo/'checkpoints'/SUCCESSOR;values={};records=[]
    for name in ('launch','campaign','benchmark','summary'):
        values[name],ref=R.metadata(root/(name+'.json'),repo,sealed=True);records.append(ref)
    launch,spec,bench,summary=(values[n] for n in ('launch','campaign','benchmark','summary'))
    if (any(v.get('schema')!=FAMILY+'_v1' for v in values.values())
        or launch.get('output')!=str(root) or launch.get('repo')!=str(repo) or launch.get('platform')!='sporc'
        or spec.get('launch_sha256')!=launch['content_hash']
        or bench.get('launch_sha256')!=launch['content_hash'] or bench.get('campaign_sha256')!=spec['content_hash']
        or any(v.get('source_sha256')!=launch.get('source_sha256') for v in (spec,bench))
        or any(v.get('science_sha256')!=launch.get('science_sha256') for v in (spec,bench))
        or not launch.get('source_sha256') or not launch.get('science_sha256')
        or bench.get('complete') is not True or bench.get('error')
        or summary.get('complete') is not True or summary.get('passed') is not True
        or summary.get('authorizes_training') is not True):
        raise ValueError('Retained successful mixed mass-v2 metadata binding required')
    return records


def preview(repo,queue):
    repo=Path(repo)
    _,scans,edges,errors,size=C.dependencies(repo,queue)
    extra,more_errors,size=A.diagnostic_edges(repo,{FAMILY},size)
    row=A.inspect_run(repo,TARGET,queue,edges+extra)
    errors=list(errors)+more_errors+row['errors'];metadata=[];successor=[]
    if not row['exists']:errors.append('Failed mixed run is missing')
    if row['live_jobs']:errors.append('Failed mixed run has live jobs')
    if row['production_markers']:errors.append('Failed mixed run has production markers')
    if row['external_references']:errors.append('Failed mixed run has external dependencies')
    if row['kept']:errors.append('Unexpected multiply linked payloads require inspection')
    try:
        metadata=R.failed_benchmark(repo,TARGET)
        successor=successor_binding(repo)
        for record in row['files']:checked_file(repo,record)
    except (OSError,ValueError,KeyError,TypeError) as exc:errors.append(str(exc))
    files=row['files']
    if len(files)!=EXPECTED_FILES:errors.append('Expected the 181 audited failed mixed probe files')
    if len({r['path'] for r in files})!=len(files):errors.append('Duplicate probe path')
    if sum(r['bytes'] for r in files)>MAX_BYTES:errors.append('Five-GiB retirement ceiling exceeded')
    return C.seal(dict(schema=SCHEMA,repo=str(repo),created_at=datetime.now(timezone.utc).isoformat(),
        scope=[TARGET],successor=SUCCESSOR,files=files,metadata=metadata,successor_binding=successor,
        ready_for_removal=bool(files) and not errors,blocking_errors=errors,queues=queue,
        external_references=row['external_references'],live_jobs=row['live_jobs'],
        production_markers=row['production_markers'],kept=row['kept'],
        dependency_files_scanned=len(scans),dependency_text_bytes=size,
        allocated_bytes=sum(r['allocated_bytes'] for r in files),consequence=CONSEQUENCE))


def apply(repo,review,current,journal):
    repo=Path(repo)
    for value in (review,current):
        C.unseal(value)
        if (value.get('schema')!=SCHEMA or value.get('repo')!=str(repo) or value.get('scope')!=[TARGET]
            or value.get('successor')!=SUCCESSOR or value.get('ready_for_removal') is not True
            or value.get('blocking_errors') or len(value.get('files',[]))!=EXPECTED_FILES):
            raise ValueError('Blocked or wrong failed mixed retirement authority')
        if len({r['path'] for r in value['files']})!=EXPECTED_FILES:raise ValueError('Duplicate probe path')
    for key in ('files','metadata','successor_binding'):
        if review[key]!=current[key]:raise ValueError('Retirement evidence changed: '+key)
    if sum(r['bytes'] for r in current['files'])>MAX_BYTES:raise ValueError('Five-GiB retirement ceiling exceeded')
    for record in current['files']:checked_file(repo,record)
    removed=0
    with Path(journal).open('x',encoding='utf-8') as stream:
        def log(row):
            stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())
        log(dict(event='begin',preview=review['content_hash'],fresh=current['content_hash'],files=EXPECTED_FILES))
        for record in current['files']:
            path=checked_file(repo,record);log(dict(event='unlink_intent',file=record))
            path.unlink();removed+=record['bytes']
            log(dict(event='removed',path=record['path'],bytes=record['bytes']))
        log(dict(event='complete',removed_logical_bytes=removed))
    return removed


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--version',action='version',version=SCHEMA)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',type=Path);mode.add_argument('--apply-preview',type=Path)
    p.add_argument('--reviewed',action='store_true')
    args=p.parse_args(argv)
    if args.apply_preview and not args.reviewed:p.error('Apply requires --reviewed')
    repo=C.cli_repo();path=R.report_path(args.preview or args.apply_preview,repo)
    journal=path.with_suffix('.applied.jsonl')
    if args.preview and path.exists():raise FileExistsError('Preview exists; choose a new filename')
    if journal.exists():raise FileExistsError('Existing/partial retirement journal; inspect before further action')
    with R.lock(repo):
        review=None
        if args.apply_preview:
            review,_=R.metadata(path,repo,sealed=True)
            if review.get('schema')!=SCHEMA or review.get('scope')!=[TARGET] or review.get('ready_for_removal') is not True:
                raise ValueError('Ready failed mixed retirement preview required')
        current=preview(repo,C.queues())
        print(json.dumps({k:current[k] for k in ('schema','ready_for_removal','scope','successor',
            'blocking_errors','external_references','live_jobs','production_markers','kept','consequence')}|
            dict(files=len(current['files']),allocated_GiB=current['allocated_bytes']/2**30),indent=2),flush=True)
        if args.preview:
            with path.open('x',encoding='utf-8') as stream:
                json.dump(current,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
            print('Preview only. Nothing deleted. '+str(path));return 0 if current['ready_for_removal'] else 2
        removed=apply(repo,review,current,journal)
        print(json.dumps(dict(removed_logical_GiB=removed/2**30,free_GiB=shutil.disk_usage(repo).free/2**30,
            journal=str(journal)),indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
