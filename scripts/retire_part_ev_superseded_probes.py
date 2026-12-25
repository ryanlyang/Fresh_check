#!/usr/bin/env python3
"""Retire exact probe payloads in the five inventoried, failed benchmark runs.

No recursive deletion, dataset access, tensor loading, job operations or source
changes. The geometry diagnostic's independent archive must verify before its
two parent runs can be retired. Preview and apply always repeat the live audit.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import audit_part_ev_superseded_probes as A
from scripts import cleanup_sporc_inactive_payloads as C

SCHEMA='part_ev_superseded_probe_retirement_v1'
DIAGNOSTIC='diagnostics/shared_geometry_a100_20261221_v1'
ARCHIVED={A.RUNS[3]:'sparse_code',A.RUNS[4]:'mixed_orthogonal'}
MAX_BYTES=24*2**30


def metadata(path,repo,*,sealed=False):
    text,_=C.stable_text(path,repo);row=json.loads(text,object_pairs_hook=C.unique_json)
    if sealed:C.unseal(row)
    return row,dict(path=path.relative_to(repo).as_posix(),sha256=hashlib.sha256(text.encode()).hexdigest())


def archive_binding(repo):
    """Authenticate copied inputs/readbacks without reading parent payloads."""
    from part_ev_geometry_diagnostic import protocol as P
    from part_ev_geometry_diagnostic.policy import METHODS,SCHEMA as S,SCOPE,ROLES,case_names
    root=repo/DIAGNOSTIC
    C.checked(root,repo,directory=True)
    request=P.load(root)  # Original reader hashes BOTH ranks' copied inputs/source.
    manifest=P.read(root/'source_manifest.json')
    if P.sha(Path(P.__file__))!=manifest['part_ev_geometry_diagnostic/protocol.py']:
        raise ValueError('Archived geometry reader differs; independent review required')
    session=P.checked(root/'results/session.json');report=P.checked(root/'results/report.json')
    if (session.get('schema')!=S or session.get('device')!='cuda' or session.get('scope')!=SCOPE
        or session.get('source_sha256')!=request['source_sha256'] or not str(session.get('job_id','')).isdigit()
        or report.get('schema')!=S or report.get('complete') is not True or report.get('device')!='cuda'
        or report.get('scope')!=SCOPE or report.get('source_sha256')!=request['source_sha256']
        or set(report.get('methods',{}))!=set(METHODS)):
        raise ValueError('Complete retained geometry diagnostic identity required')
    copies={};readbacks={};methods={}
    for relative,method in ARCHIVED.items():
        branch=request['methods'][method];parent=repo/'checkpoints'/relative
        if branch['original']!=str(parent):raise ValueError('Geometry archive parent differs')
        for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'):
            C.checked(parent/name,repo)
            if P.sha(parent/name)!=branch['metadata'][name]:raise ValueError('Geometry archive parent metadata changed')
        own=P.checked(root/'results'/method/'report.json');hw=own.get('hardware',{})
        if (own.get('schema')!=S or own.get('complete') is not True or own.get('method')!=method
            or own.get('scope')!=SCOPE or own.get('job_id')!=session['job_id']
            or own.get('diagnostic_source_sha256')!=request['source_sha256']
            or own.get('source_sha256')!=branch['source_sha256'] or own.get('roles')!=list(ROLES)
            or hw.get('device')!='actual_single_A100' or hw.get('environment_verified') is not True
            or set(own.get('cases',{}))!=set(case_names())
            or set(report['methods'][method].get('cases',{}))!=set(case_names())):
            raise ValueError('Complete retained geometry method readbacks required')
        for name in case_names():
            ref=own['cases'][name]['raw']
            if report['methods'][method]['cases'][name]['raw']!=ref:raise ValueError('Geometry readback references differ')
            path=P.verify_ref(root/'results',ref);C.checked(path,repo)
        copies[method]=branch['proofs'];readbacks[method]={n:own['cases'][n]['raw'] for n in case_names()}
        methods[method]=own['content_hash']
    return dict(path=DIAGNOSTIC,request=request['content_hash'],source=request['source_sha256'],
        session=session['content_hash'],report=report['content_hash'],methods=methods,
        copied_inputs=copies,readbacks=readbacks,
        note='Byte/source/identity preservation check, not a new numerical qualification. '
             'The frozen diagnostic reader uses its own inputs and bases, not parent probes.')


def failed_benchmark(repo,relative):
    root=repo/'checkpoints'/relative;family=relative.split('/')[0];records=[]
    launch,ref=metadata(root/'launch.json',repo,sealed=True);records.append(ref)
    summary,ref=metadata(root/'summary.json',repo,sealed=True);records.append(ref)
    if (launch.get('schema')!=family+'_v1' or launch.get('output')!=str(root)
        or launch.get('repo')!=str(repo) or launch.get('platform')!='sporc' or launch.get('auto_production') is not False
        or summary.get('schema')!=family+'_v1' or summary.get('passed') is not False
        or summary.get('authorizes_training') is not False):
        raise ValueError('Only failed, non-production benchmark runs may be retired: '+relative)
    journals=sorted(root.glob('*_submissions.json'))
    if not journals:raise ValueError('No recorded benchmark submission journal: '+relative)
    for path in journals:
        rows,ref=metadata(path,repo);records.append(ref)
        if not isinstance(rows,list) or not rows or any(not isinstance(r,dict)
            or r.get('status')!='recorded' or r.get('phase') not in ('prepare','benchmark','summary')
            or not str(r.get('job','')).isdigit() for r in rows):
            raise ValueError('Unknown, partial or production submission needs review: '+relative)
    return records


def checked_file(repo,record):
    if set(record)!={'path','identity','bytes','allocated_bytes'}:raise ValueError('Exact inventoried file record required')
    name=record['path'];parts=Path(name).parts
    if (not isinstance(name,str) or '\\' in name or '..' in parts or Path(name).is_absolute()
        or len(parts)<5 or '/'.join(parts[:3]) not in {'checkpoints/'+r for r in A.RUNS}
        or parts[3]!='probes' or any(p in C.SOURCE_DIRS for p in parts[4:])
        or Path(name).suffix.lower() not in C.PAYLOADS):raise ValueError('File outside exact five-run probe scope')
    path=repo/name;info=C.checked(path,repo)
    if (info.st_nlink!=1 or C.identity(info)!=record['identity'] or info.st_size!=record['bytes']
        or getattr(info,'st_blocks',0)*512!=record['allocated_bytes']):raise ValueError('Inventoried file changed: '+name)
    return path


def preview(repo,inventory_path,queue):
    repo=Path(repo);inventory_path=Path(inventory_path)
    inventory,inventory_ref=metadata(inventory_path,repo,sealed=True)
    if (inventory.get('schema')!=A.SCHEMA or inventory.get('repo')!=str(repo) or inventory.get('complete') is not True
        or inventory.get('scope')!=list(A.RUNS) or inventory.get('authorizes_deletion') is not False
        or [r['run'] for r in inventory.get('runs',[])]!=['checkpoints/'+r for r in A.RUNS]):
        raise ValueError('Complete original five-run inventory required')
    current=A.audit(repo,queue);errors=list(current['errors']);files=[];records={};archive=None
    for relative,old,row in zip(A.RUNS,inventory['runs'],current['runs']):
        try:
            if old['files']!=row['files'] or not old['exists'] or not row['exists']:
                raise ValueError('Exact probe inventory changed; inspect before retirement: '+relative)
            if row['live_jobs'] or row['production_markers'] or row['errors']:
                raise ValueError('Live job, production or failed inspection: '+relative)
            for edge in row['external_references']:
                if (relative not in ARCHIVED or edge!=dict(family=relative.split('/')[0],
                    target='checkpoints/'+relative,source=DIAGNOSTIC+'/request.json')):
                    raise ValueError('Unresolved external dependency: '+str(edge))
            records[relative]=failed_benchmark(repo,relative)
            for record in row['files']:checked_file(repo,record)
            files+=row['files']
        except (OSError,ValueError,KeyError,TypeError) as error:errors.append(str(error))
    try:archive=archive_binding(repo)
    except (OSError,ValueError,KeyError,TypeError) as error:errors.append('Retained geometry archive: '+str(error))
    if len({r['path'] for r in files})!=len(files):errors.append('Duplicate retirement target')
    if sum(r['bytes'] for r in files)>MAX_BYTES:errors.append('Retirement exceeds the 24-GiB scope')
    return C.seal(dict(schema=SCHEMA,repo=str(repo),created_at=datetime.now(timezone.utc).isoformat(),
        inventory=inventory_ref,scope=list(A.RUNS),ready_for_removal=bool(files) and not errors,
        blocking_errors=errors,files=sorted(files,key=lambda r:r['path']),metadata=records,
        archive=archive,queues=queue,allocated_bytes=sum(r['allocated_bytes'] for r in files),
        consequence='Permanently retires exact full replay of five superseded failed benchmarks. '
                    'Logs/metadata/source, archived geometry inputs/readbacks and all production/restart/selected weights remain.'))


def apply(repo,review,current,journal):
    repo=Path(repo);C.unseal(review);C.unseal(current)
    if (review.get('schema')!=SCHEMA or current.get('schema')!=SCHEMA or review.get('repo')!=str(repo)
        or current.get('repo')!=str(repo) or review.get('scope')!=list(A.RUNS) or current.get('scope')!=list(A.RUNS)
        or review.get('ready_for_removal') is not True or current.get('ready_for_removal') is not True):
        raise ValueError('Blocked or wrong retirement authority')
    for key in ('inventory','files','metadata','archive'):
        if review[key]!=current[key]:raise ValueError('Retirement evidence changed: '+key)
    if sum(r['bytes'] for r in current['files'])>MAX_BYTES:raise ValueError('Oversized retirement')
    for record in current['files']:checked_file(repo,record)
    removed=0
    # An existing or partial journal blocks a retry; no blind partial recovery.
    with Path(journal).open('x',encoding='utf-8') as stream:
        def log(row):
            stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())
        log(dict(event='begin',preview=review['content_hash'],fresh=current['content_hash'],files=len(current['files'])))
        for record in current['files']:
            path=checked_file(repo,record);log(dict(event='unlink_intent',file=record))
            path.unlink();removed+=record['bytes']
            log(dict(event='removed',path=record['path'],bytes=record['bytes']))
        log(dict(event='complete',removed_logical_bytes=removed))
    return removed


@contextmanager
def lock(repo):
    path=repo/'diagnostics/.superseded_probe_retirement.lock'
    with path.open('x',encoding='utf-8') as stream:
        stream.write(str(os.getpid()));stream.flush();os.fsync(stream.fileno());identity=C.identity(path.stat())
    try:yield
    finally:
        if C.identity(C.checked(path,repo))==identity:path.unlink()


def report_path(path,repo):
    path=Path(path).absolute();path.relative_to(repo/'diagnostics')
    if path.is_symlink() or path.parent.resolve(strict=True)!=path.parent:raise ValueError('Noncanonical retirement report path')
    return path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--version',action='version',version=SCHEMA)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',type=Path);mode.add_argument('--apply-preview',type=Path)
    p.add_argument('--inventory',type=Path);p.add_argument('--reviewed',action='store_true')
    args=p.parse_args(argv)
    if args.preview and args.inventory is None:p.error('Preview requires the original --inventory')
    if args.apply_preview and (not args.reviewed or args.inventory is not None):p.error('Apply requires --reviewed and uses the preview inventory')
    repo=C.cli_repo();path=report_path(args.preview or args.apply_preview,repo);journal=path.with_suffix('.applied.jsonl')
    if args.preview and path.exists():raise FileExistsError('Preview exists; keep it and choose a new filename')
    if args.apply_preview and journal.exists():raise FileExistsError('Existing/partial retirement journal; inspect before further action')
    with lock(repo):
        review=None
        if args.apply_preview:
            review,_=metadata(path,repo,sealed=True)
            if review.get('schema')!=SCHEMA or review.get('ready_for_removal') is not True:
                raise ValueError('Use a ready scoped retirement preview, not an inventory or general cleanup preview')
            inventory=repo/review['inventory']['path']
        else:inventory=report_path(args.inventory,repo)
        current=preview(repo,inventory,C.queues())
        print(json.dumps(dict(schema=SCHEMA,ready_for_removal=current['ready_for_removal'],
            files=len(current['files']),allocated_GiB=current['allocated_bytes']/2**30,
            scope=current['scope'],geometry_archive_verified=current['archive'] is not None,
            blocking_errors=current['blocking_errors'],consequence=current['consequence']),indent=2),flush=True)
        if args.preview:
            with path.open('x',encoding='utf-8') as stream:
                json.dump(current,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
            print('Preview only. Nothing deleted. '+str(path));return 0 if current['ready_for_removal'] else 2
        removed=apply(repo,review,current,journal)
        print(json.dumps(dict(removed_logical_GiB=removed/2**30,free_GiB=shutil.disk_usage(repo).free/2**30,
            journal=str(journal)),indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
