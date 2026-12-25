#!/usr/bin/env python3
"""Inventory five superseded probe directories. There is no deletion mode.

Reads bounded source/JSON metadata and file attributes, never tensor or dataset
contents. The report is a manual dependency-review aid, not cleanup authority.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cleanup_sporc_inactive_payloads as C

SCHEMA='part_ev_superseded_probe_inventory_v1'
RUNS=(
    'part_ev_measurement_axial_sporc/axial_s101_v1',
    'part_ev_measurement_axial_sporc/axial_s101_v2',
    'part_ev_sparse_code_sporc/sparse_s101_v1',
    'part_ev_sparse_code_sporc/sparse_s101_v2',
    'part_ev_mixed_orthogonal_sporc/mixed_s101_v2',
)


def diagnostic_edges(repo,families,already_read):
    """Completed, unqueued diagnostics may still require archived evidence."""
    edges=[];errors=[];total=already_read
    for path in sorted((repo/'diagnostics').glob('*/request.json')):
        try:
            if C.checked(path,repo).st_size>C.MAX_SCAN-total:
                raise ValueError('Combined dependency text bound exceeded')
            text,size=C.stable_text(path,repo);total+=size
            for family,tail in C.path_references(text,path,repo,families):
                edges.append(dict(family=family,target='checkpoints/'+family+('/'+tail if tail else ''),
                    source=path.relative_to(repo).as_posix()))
        except (OSError,ValueError,UnicodeError) as error:
            errors.append(str(error))
            break
    return edges,errors,total


def inspect_run(repo,relative,queue,edges):
    root=repo/'checkpoints'/relative;prefix='checkpoints/'+relative
    row=dict(run=prefix,exists=root.exists(),files=[],kept=[],external_references=[],
        live_jobs=[],production_markers=[],errors=[],logical_bytes=0,allocated_bytes=0)
    if not root.exists():return row
    try:
        C.checked(root,repo,directory=True)
        for job in queue.get('rows',[]):
            if any(str(root)==str(Path(job[key])) or root in Path(job[key]).parents
                    for key in ('command','workdir')):
                row['live_jobs'].append(dict(job_id=job['job_id'],cluster=job['cluster'],state=job['state']))
        for name in ('production','production.json','production_submissions.json','manual_allocation',
                     'resume_submissions.json','training_complete.json','evaluation_complete.json'):
            if (root/name).exists():row['production_markers'].append(name)
        family=relative.split('/')[0]
        for edge in edges:
            if edge['source'].startswith(prefix+'/'):continue
            if edge['target']==prefix or edge['target'].startswith(prefix+'/') or edge['target']=='checkpoints/'+family:
                if edge not in row['external_references']:row['external_references'].append(edge)
        probes=root/'probes'
        if not probes.exists():return row
        for path in C.walk_files(probes,repo):
            info=C.checked(path,repo);relative_file=path.relative_to(repo).as_posix()
            if path.suffix.lower() not in C.PAYLOADS or any(p in C.SOURCE_DIRS for p in path.relative_to(probes).parts):
                continue
            if info.st_nlink!=1:
                row['kept'].append(dict(path=relative_file,reason='multiple links; no reclaim estimate'))
                continue
            # These attributes support a later exact-file review. No hash reads
            # the payload and no cleanup helper accepts this inventory schema.
            row['files'].append(dict(path=relative_file,identity=C.identity(info),bytes=info.st_size,
                allocated_bytes=getattr(info,'st_blocks',0)*512))
        row['files'].sort(key=lambda r:r['path'])
        row['logical_bytes']=sum(r['bytes'] for r in row['files'])
        row['allocated_bytes']=sum(r['allocated_bytes'] for r in row['files'])
    except (OSError,ValueError) as error:row['errors'].append(str(error))
    return row


def audit(repo,queue):
    repo=Path(repo);protected,scans,edges,errors,size=C.dependencies(repo,queue)
    families={p.name for p in (repo/'checkpoints').iterdir() if p.name.startswith('part_') and p.is_dir()}
    extra,diagnostic_errors,size=diagnostic_edges(repo,families,size)
    edges+=extra;errors+=diagnostic_errors
    rows=[inspect_run(repo,name,queue,edges) for name in RUNS]
    errors+=sum((r['errors'] for r in rows),[])
    return C.seal(dict(schema=SCHEMA,repo=str(repo),created_at=datetime.now(timezone.utc).isoformat(),
        complete=not errors,authorizes_deletion=False,deletion_supported=False,
        scope=list(RUNS),queues=queue,dependency_files_scanned=len(scans),dependency_text_bytes=size,
        protected_families=sorted(protected),errors=errors,runs=rows,
        logical_bytes=sum(r['logical_bytes'] for r in rows),allocated_bytes=sum(r['allocated_bytes'] for r in rows),
        note='Inventory only. References are conservative review leads, not proof of a runtime dependency. '
             'No claim that listed files are removable. Dataset, production, metadata and frozen source are outside scope.'))


def summary(report):
    return dict(schema=report['schema'],complete=report['complete'],authorizes_deletion=False,
        deletion_supported=False,errors=report['errors'],
        inventoried_probe_allocated_GiB=report['allocated_bytes']/2**30,
        runs=[dict(run=r['run'],exists=r['exists'],probe_files=len(r['files']),
            probe_allocated_GiB=r['allocated_bytes']/2**30,live_jobs=r['live_jobs'],
            production_markers=r['production_markers'],external_reference_count=len(r['external_references']),
            external_reference_examples=r['external_references'][:4],kept=r['kept'],errors=r['errors'])
            for r in report['runs']],note=report['note'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--version',action='version',version=SCHEMA)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args(argv);repo=C.cli_repo();path=args.output.absolute()
    path.relative_to(repo/'diagnostics')
    if path.parent.resolve(strict=True)!=path.parent or path.is_symlink():raise ValueError('Noncanonical report path')
    if path.exists():raise FileExistsError('Use a new inventory filename; existing reports are retained')
    report=audit(repo,C.queues())
    with path.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
        stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(summary(report),report=str(path)),indent=2,allow_nan=False))
    return 0 if report['complete'] else 2


if __name__=='__main__':raise SystemExit(main())
