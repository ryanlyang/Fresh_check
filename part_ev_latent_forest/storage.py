"""Read-only quota evidence; filesystem free space alone need not be user headroom."""
import os
from pathlib import Path
import shutil
import subprocess

def ceph_quota(path):
    getter=getattr(os,'getxattr',None)
    if getter is None:return None
    records=[]
    for parent in (path,*path.parents):
        try:limit=int(getter(parent,'ceph.quota.max_bytes'))
        except OSError:continue
        if limit<=0:continue
        try:used=int(getter(parent,'ceph.dir.rbytes'))
        except OSError as exc:raise OSError('Configured Ceph quota usage is unavailable') from exc
        if used<0:raise ValueError('Invalid Ceph quota usage')
        records.append(dict(path=str(parent),limit_bytes=limit,used_bytes=used,available_bytes=limit-used))
    if not records:return None
    return dict(verified=True,source='ceph_quota_xattrs',path=str(path),records=records,
                available_bytes=min(r['available_bytes'] for r in records))

def parse_quota(text,filesystem):
    # quota -w -v -p: non-human 1-KiB block counts, one filesystem per line.
    rows=[]
    for line in text.splitlines():
        fields=line.split()
        if not fields or fields[0]!=filesystem:continue
        if len(fields)<4:raise ValueError('Incomplete quota row')
        numbers=[int(v.rstrip('*')) for v in fields[1:4]]
        if any(v<0 for v in numbers):raise ValueError('Negative quota accounting')
        used,soft,hard=numbers;limits=[v for v in (soft,hard) if v>0]
        rows.append(dict(filesystem=filesystem,used_bytes=used*1024,
                         limit_bytes=min(limits)*1024 if limits else None))
    if len(rows)!=1:raise ValueError('No unique current-user quota row for the output filesystem')
    result=rows[0]
    return dict(verified=True,source='quota_blocks_1024',records=rows,
        available_bytes=None if result['limit_bytes'] is None else result['limit_bytes']-result['used_bytes'])

def snapshot(path):
    path=Path(path).resolve(strict=True)
    ceph=ceph_quota(path)
    if ceph is not None:return ceph
    if not shutil.which('quota') or not shutil.which('df'):
        raise OSError('Cannot verify actual output quota: Ceph quota xattrs or current-user quota/df evidence is required before submission')
    disk=subprocess.run(['df','-P',str(path)],text=True,capture_output=True,timeout=15)
    if disk.returncode!=0 or len(disk.stdout.splitlines())!=2:raise OSError('Cannot identify output filesystem for quota verification')
    filesystem=disk.stdout.splitlines()[1].split()[0]
    quota=subprocess.run(['quota','-w','-v','-p'],text=True,capture_output=True,timeout=15)
    if quota.returncode not in (0,1):raise OSError('Current-user quota query failed: '+quota.stderr.strip())
    result=parse_quota(quota.stdout,filesystem);result['path']=str(path)
    return result

def validate(row):
    if row.get('verified') is not True or row.get('source') not in ('ceph_quota_xattrs','quota_blocks_1024'):
        raise ValueError('Unverified quota evidence')
    records=row['records']
    if not isinstance(records,list) or not records:raise ValueError('Missing quota records')
    available=[]
    for r in records:
        limit,used=r['limit_bytes'],r['used_bytes']
        if type(used) is not int or used<0 or limit is not None and (type(limit) is not int or limit<=0):
            raise ValueError('Invalid quota byte accounting')
        if row['source']=='ceph_quota_xattrs':
            if limit is None or r.get('available_bytes')!=limit-used:raise ValueError('Ceph quota residual changed')
        elif not isinstance(r.get('filesystem'),str) or not r['filesystem']:raise ValueError('Quota filesystem identity missing')
        if limit is not None:available.append(limit-used)
    if row['source']=='quota_blocks_1024' and len(records)!=1:raise ValueError('Ambiguous user quota evidence')
    expected=min(available) if available else None
    if row['available_bytes']!=expected:raise ValueError('Quota headroom not reconstructed from records')
    return True
