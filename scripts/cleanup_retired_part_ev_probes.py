#!/usr/bin/env python3
"""Preview/remove tensor fixtures only in 13 explicitly retired benchmark probes.

Standard library only. Does not load tensors, change jobs, remove directories,
or touch production runs, selected weights, metadata, source or environments.
Actual removal requires an unchanged saved preview and fresh queue checks on
both clusters. Removing fixtures retires exact replay of those old benchmarks.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess


SCHEMA = 'retired_part_ev_probe_cleanup_v1'
RECEIPT = 'scripts/cleanup_retired_part_ev_probes_receipt.json'
HISTORY = 'diagnostics/research_history_20261216_tigris_v2/history.json'
RETIRED = (
    'part_ev_scalar_vector/scalar_vector_s101_restartproof1',
    'part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_restartv3',
    'part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_logpathfix1',
    'part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_timingfix1',
    'part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_observerfix1',
    'part_ev_frontier_sporc/frames_20261207T205623Z',
    'part_ev_frontier_sporc/grammar_20261207T205623Z',
    'part_ev_frontier_sporc/manybody_20261207T205623Z',
    'part_ev_frontier_sporc/template_20261207T205623Z',
    'part_ev_particle_field_sporc/particle_field_2a100_s101_gradfix1',
    'part_ev_particle_field_sporc/particle_field_2a100_s101_logpathfix1',
    'part_ev_readouts_sporc/origin_20261208T041126Z',
    'part_ev_workspace/sporc_20261124T025121Z',
)
EXTENSIONS = {'.pt', '.pth', '.npz', '.npy'}
SOURCE_EXTENSIONS = {'.py', '.sh', '.json', '.yaml', '.yml', '.toml', '.cpp', '.cu', '.cuh', '.h'}
MAX_BYTES = 16 * 2**30


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_hash(value):
    return sha(json.dumps(value,sort_keys=True,separators=(',', ':'),allow_nan=False).encode())


def seal(value):
    return dict(value,content_hash=canonical_hash(value))


def unseal(value):
    if value.get('content_hash') != canonical_hash({k:v for k,v in value.items() if k!='content_hash'}):
        raise ValueError('JSON content hash mismatch')
    return value


def identity(info):
    return [info.st_dev,info.st_ino,info.st_nlink,info.st_size,
            info.st_mtime_ns,info.st_ctime_ns,info.st_mode]


def checked(path, repo, directory=False):
    path.relative_to(repo)
    if repo.resolve(strict=True)!=repo or path.resolve(strict=True)!=path:
        raise ValueError('Symlink/noncanonical path: '+str(path))
    info=path.lstat()
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise ValueError('Unexpected file type: '+str(path))
    if info.st_dev!=(repo/'checkpoints').stat().st_dev:
        raise ValueError('Unexpected filesystem: '+str(path))
    return info


def read_metadata(path,repo,limit=8*2**20):
    before=checked(path,repo)
    if before.st_size>limit:raise ValueError('Metadata too large: '+str(path))
    with path.open('rb') as handle:data=handle.read(limit+1)
    if len(data)>limit or identity(before)!=identity(checked(path,repo)):
        raise ValueError('Unstable metadata: '+str(path))
    return data,dict(path=path.relative_to(repo).as_posix(),identity=identity(before),sha256=sha(data))


def capture_queues():
    rows=[];errors=[];commands=[]
    for cluster in ('tigris','sporc'):
        argv=['squeue','--clusters='+cluster,'--me','-h','-o','%i|%j|%T|%Z|%o']
        try:
            result=subprocess.run(argv,capture_output=True,text=True,timeout=30,check=False)
            commands.append(dict(cluster=cluster,argv=argv,returncode=result.returncode,stderr=result.stderr))
            if result.returncode!=0 or result.stderr.strip():
                raise ValueError(result.stderr.strip() or 'Nonzero squeue return code')
            for line in result.stdout.splitlines():
                if not line.strip():continue
                if line.strip().startswith('CLUSTER:'):
                    if line.split(':',1)[1].strip()!=cluster:raise ValueError('Wrong cluster header')
                    continue
                fields=[v.strip() for v in line.split('|',4)]
                if len(fields)!=5 or not all(fields):raise ValueError('Incomplete queue row')
                rows.append(dict(zip(('job_id','name','state','workdir','command'),fields),cluster=cluster))
        except (OSError,ValueError,subprocess.TimeoutExpired) as error:
            errors.append(cluster+': '+str(error))
    return dict(complete=not errors,errors=errors,commands=commands,rows=rows)


def load_receipt(repo):
    data,record=read_metadata(repo/RECEIPT,repo)
    receipt=unseal(json.loads(data))
    if receipt['schema']!=SCHEMA or receipt['retired_campaigns']!=list(RETIRED):
        raise ValueError('Receipt differs from fixed cleanup scope')
    data,history_record=read_metadata(repo/HISTORY,repo,16*2**20)
    if sha(data)!=receipt['verified_backup_history_sha256']:
        raise ValueError('History differs from the locally verified backup')
    history=json.loads(data)
    if history.get('warnings') or not history.get('metadata_capture_complete_within_scope'):
        raise ValueError('Incomplete source metadata archive')
    records={r['path']:r['sha256'] for r in history['files']}
    for path,expected in receipt['retained_metadata_sha256'].items():
        if records.get(path)!=expected:raise ValueError('Receipt/archive file identity mismatch')
    return receipt,[record,history_record]


def source_references(repo,roots,targets):
    references=[];records=[]
    for relative in sorted(set(roots)):
        source=repo/relative/'source'
        if not source.exists():raise ValueError('Missing frozen source for protected campaign: '+relative)
        checked(source,repo,directory=True)
        for base,dirs,files in os.walk(source,followlinks=False):
            base=Path(base)
            for name in dirs:checked(base/name,repo,directory=True)
            for name in files:
                path=base/name
                if path.suffix not in SOURCE_EXTENSIONS:continue
                data,record=read_metadata(path,repo,4*2**20);records.append(record)
                text=data.decode('utf-8',errors='replace')
                for target in targets:
                    if Path(target).name in text:
                        references.append(dict(campaign=target,source=record['path']))
    return references,records


def plan(repo,receipt,queues,initial_records=()):
    repo=Path(repo).absolute();checked(repo/'checkpoints',repo,directory=True)
    protected=set(receipt['protected_paths']);source_roots=set()
    errors=list(queues.get('errors',[]));kept=[];files=[];records=list(initial_records)
    if not queues.get('complete'):errors.append('Both current cluster queues are required before removal')
    for q in queues.get('rows',[]):
        work=q['workdir'].replace('\\','/');command=q['command'].replace('\\','/')
        prefix=repo.as_posix()+'/'
        if work.startswith(prefix+'checkpoints/'):
            relative=work.removeprefix(prefix)
            protected.add(relative);source_roots.add(relative)
        elif work==repo.as_posix() and '/diagnostics/' not in command:
            errors.append('Unreviewed repository-wide job: '+q['job_id']+' '+command)
    # The pending diagnostic also depends on this frozen relational source.
    source_roots.add('checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1')
    try:
        refs,source_records=source_references(repo,source_roots,RETIRED)
        records.extend(source_records)
    except (OSError,ValueError) as error:
        refs=[];errors.append('Source dependency review: '+str(error))
    for target in RETIRED:
        relative='checkpoints/'+target;campaign=repo/relative;probe=campaign/'probes'
        reason=None
        if any(relative==p or relative.startswith(p+'/') or p.startswith(relative+'/') for p in protected):
            reason='Protected/current campaign'
        if any(target in q.get('workdir','').replace('\\','/') or target in q.get('command','').replace('\\','/') for q in queues.get('rows',[])):
            reason='Current queue reference'
        if any(r['campaign']==target for r in refs):reason='Frozen source mentions retired campaign; review required'
        if not campaign.exists() or not probe.exists():reason='Probe directory absent'
        if reason:
            kept.append(dict(campaign=relative,reason=reason));continue
        try:
            checked(probe,repo,directory=True)
            meta={p:h for p,h in receipt['retained_metadata_sha256'].items() if p.startswith(relative+'/')}
            if not meta:raise ValueError('No archived metadata for campaign')
            for path,expected in meta.items():
                data,record=read_metadata(repo/path,repo,128*2**20)
                if sha(data)!=expected:raise ValueError('Retained metadata changed: '+path)
                records.append(record)
            candidate=[]
            for base,dirs,names in os.walk(probe,followlinks=False):
                base=Path(base)
                for name in dirs:checked(base/name,repo,directory=True)
                for name in names:
                    path=base/name
                    if path.suffix not in EXTENSIONS:continue
                    info=checked(path,repo)
                    if info.st_nlink!=1:raise ValueError('Multiply linked fixture: '+str(path))
                    if hasattr(os,'getuid') and info.st_uid!=os.getuid():
                        raise ValueError('Fixture belongs to another user: '+str(path))
                    candidate.append(dict(path=path.relative_to(repo).as_posix(),campaign=relative,
                        identity=identity(info),bytes=info.st_size,
                        allocated_bytes=getattr(info,'st_blocks',0)*512))
            files.extend(candidate)
        except (OSError,ValueError) as error:
            kept.append(dict(campaign=relative,reason=str(error)))
    files.sort(key=lambda r:r['path']);records.sort(key=lambda r:r['path'])
    if sum(r['bytes'] for r in files)>MAX_BYTES:errors.append('Batch exceeds 16 GiB; narrower review required')
    return seal(dict(schema=SCHEMA,repo=str(repo),created_at=datetime.now(timezone.utc).isoformat(),
        files=files,logical_bytes=sum(r['bytes'] for r in files),
        allocated_bytes=sum(r['allocated_bytes'] for r in files),kept=kept,
        preserved_metadata=records,source_references=refs,queues=queues,blocking_errors=errors,
        ready_for_removal=not errors and bool(files),scope='retired probes tensor/array files only; no directories removed'))


def validate_file(row,repo):
    path=repo/row['path'];relative=Path(row['path'])
    if len(relative.parts)<5 or relative.parts[0]!='checkpoints' or relative.parts[3]!='probes':
        raise ValueError('Not an allowlisted probe file')
    if '/'.join(relative.parts[1:3]) not in RETIRED or path.suffix not in EXTENSIONS:
        raise ValueError('Not an allowlisted tensor fixture')
    if identity(checked(path,repo))!=row['identity']:raise ValueError('Fixture changed: '+str(path))


def validate_preserved(records,repo):
    for row in records:
        if identity(checked(repo/row['path'],repo))!=row['identity']:
            raise ValueError('Preserved source/metadata changed: '+row['path'])


def remove_reviewed(repo,review,current,journal):
    unseal(review);unseal(current)
    if review['schema']!=SCHEMA or review['repo']!=str(repo) or current['repo']!=str(repo):
        raise ValueError('Wrong review/repository identity')
    if not current['ready_for_removal']:raise ValueError('Current gates block removal: '+str(current['blocking_errors']))
    if not review['ready_for_removal'] or review['files']!=current['files']:
        raise ValueError('Preview is blocked or fixtures changed; create a fresh preview')
    validate_preserved(current['preserved_metadata'],repo)
    for row in current['files']:validate_file(row,repo)
    # Exclusive creation before removal; interruption leaves an explicit journal.
    with journal.open('x',encoding='utf-8') as log:
        log.write(json.dumps(dict(event='begin',preview_sha256=review['content_hash'],files=len(current['files'])))+'\n')
        log.flush();os.fsync(log.fileno())
        removed=0
        for row in current['files']:
            validate_file(row,repo)
            (repo/row['path']).unlink();removed+=row['bytes']
            log.write(json.dumps(dict(event='removed',path=row['path'],bytes=row['bytes']))+'\n');log.flush()
        log.write(json.dumps(dict(event='complete',removed_logical_bytes=removed))+'\n')
        log.flush();os.fsync(log.fileno())
    return removed


def print_summary(value):
    totals={}
    for row in value['files']:
        r=totals.setdefault(row['campaign'],dict(files=0,logical_bytes=0,allocated_bytes=0))
        r['files']+=1;r['logical_bytes']+=row['bytes'];r['allocated_bytes']+=row['allocated_bytes']
    print(json.dumps(dict(eligible_campaigns=totals,logical_GiB=value['logical_bytes']/2**30,
        allocated_GiB=value['allocated_bytes']/2**30,kept=value['kept'],
        source_references=value['source_references'],blocking_errors=value['blocking_errors'],
        ready_for_removal=value['ready_for_removal']),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',type=Path,help='Create this new JSON preview under repo/diagnostics')
    mode.add_argument('--apply-preview',type=Path,help='Remove only files from an unchanged saved preview')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    if str(repo)!='/home/ryreu/atlas/Fresh_check' or os.name!='posix':
        raise ValueError('CLI is restricted to the named Linux repository')
    report=(args.preview or args.apply_preview).absolute()
    report.relative_to(repo/'diagnostics')
    if report.parent.resolve(strict=True)!=report.parent:raise ValueError('Report parent must be canonical')
    receipt,records=load_receipt(repo)
    current=plan(repo,receipt,capture_queues(),records)
    print_summary(current)
    if args.preview:
        with report.open('x',encoding='utf-8') as handle:json.dump(current,handle,indent=2,sort_keys=True);handle.write('\n')
        print('PREVIEW ONLY; nothing deleted. Saved '+str(report))
    else:
        data,_=read_metadata(report,repo,32*2**20);review=unseal(json.loads(data))
        removed=remove_reviewed(repo,review,current,report.with_suffix('.applied.jsonl'))
        print(f'Removed {removed/2**30:.3f} GiB logical fixture bytes. Exact retired-benchmark replay is no longer available.')
        print(f'Filesystem free: {shutil.disk_usage(repo).free/2**30:.3f} GiB')


if __name__=='__main__':main()
