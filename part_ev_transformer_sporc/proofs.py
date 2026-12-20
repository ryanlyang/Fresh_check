"""Bounded immutable raw distributed witnesses, authenticated on every review."""
from pathlib import Path
import re
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
from part_ev_fullscale.protocol import file_sha256

def save(root,name,value,*,limit=128*2**20):
    from .context import context
    P=context().protocol
    if not re.fullmatch(r'probes/distributed/[A-Za-z0-9_./-]+\.pt',name):raise ValueError('Raw proof namespace')
    path=P.owned(root,name)
    if path.exists():raise FileExistsError('Immutable raw witness already exists: '+name)
    if sum(1 for _ in (Path(root)/'probes/distributed').glob('restart_*.pt'))>=context().C.POLICY['raw_state_packets']:
        raise ValueError('Raw proof count exceeded reserved bound')
    if context().protocol.used_bytes(Path(root)/'probes')+limit>context().C.POLICY['benchmark_bytes']:raise ValueError('Combined proof reservation exceeded')
    P.check_write_reserve(root,limit)
    atomic_torch_save(context().restart.cpu_copy(value),path)
    if path.stat().st_size>limit:raise ValueError('Raw proof exceeded reviewed per-packet bound')
    ref=dict(file=name,sha256=file_sha256(path),bytes=path.stat().st_size)
    index=Path(root)/'distributed_write_index.json'
    with P.file_lock(Path(root)/'.distributed_write_index.lock'):
        row=P.checked(index) if index.exists() else dict(schema=context().C.SCHEMA,files={})
        if row['schema']!=context().C.SCHEMA:raise ValueError('Distributed write ledger authority changed')
        row=dict(row['files']);row[name]=ref
        P.write(index,P.hashed(dict(schema=context().C.SCHEMA,files=row)))
    return ref

def load(root,ref):
    from .context import context
    if set(ref)!={'file','sha256','bytes'} or not ref['file'].startswith('probes/distributed/'):raise ValueError('Raw proof identity')
    path=context().protocol.owned(root,ref['file'])
    if (not path.is_file() or ref['bytes']!=path.stat().st_size or not 0<ref['bytes']<=128*2**20
            or file_sha256(path)!=ref['sha256']):raise ValueError('Raw distributed witness bytes changed')
    return trusted_load(path)
