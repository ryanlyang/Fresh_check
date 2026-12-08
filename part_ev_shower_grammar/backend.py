"""Frozen C++ build and actual runtime dependency closure; no worker rebuilds."""
from contextvars import ContextVar
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from part_ev_fullscale.protocol import file_sha256 as sha,digest,read_json,write_json
from .config import BUILD_FLAGS
from .abi import Library
from .packing import pack

ACTIVE_BACKEND=ContextVar('admitted_shower_backend',default=None)

def dependencies(binary):
    text=subprocess.check_output(['ldd',str(binary)],text=True)
    if 'not found' in text:raise ValueError('Missing backend dependency')
    result={}
    for line in text.splitlines():
        match=re.search(r'(?:=>\s*)?(/[^\s]+)',line)
        if match:
            p=Path(match.group(1)).resolve(strict=True);result[str(p)]=sha(p)
    if not any('libc.so' in p for p in result) or not any('libstdc++' in p for p in result):
        raise ValueError('Incomplete C/C++ backend dependency closure')
    return dict(sorted(result.items()))

def loaded_paths():
    result=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        parts=line.split()
        if len(parts)>=6 and parts[-1].startswith('/'):
            p=Path(parts[-1])
            if p.exists():result.add(str(p.resolve()))
    return result

class Backend:
    def __init__(self,path,identity):
        self.library=Library(path);self.identity=identity

    def build(self,vectors,mask):
        import time
        from .native_packing import pack_native
        start=time.monotonic()
        output=self.library.arrays(vectors,mask,4)
        built=time.monotonic();result=pack_native(output,self.library)
        result.host_stats['native_call_seconds']=built-start
        return result

    def activate(self):ACTIVE_BACKEND.set(self);return self


class OracleBackend:
    """Explicit local diagnostic adapter. Never admitted for production."""
    identity={'diagnostic_only':'python_full_distance_oracle'}
    def build(self,vectors,mask):
        from .geometry import build_reference
        return pack([build_reference(v,m) for v,m in zip(vectors.tolist(),mask.tolist())])


def prepare(output):
    from .native_packing import VERSION
    output=Path(output);root=Path(__file__).parent;directory=output/'backend'
    directory.mkdir(parents=True,exist_ok=False)
    source=root/'csrc/shower_tree_v1.cpp';header=root/'csrc/shower_tree_v1.h';binary=directory/'libshower_tree_v1.so'
    compiler=shutil.which('c++')
    if not compiler:raise ValueError('Preparation needs an existing C++17 compiler; do not install in workers')
    compiler=str(Path(compiler).resolve(strict=True));command=[compiler,*BUILD_FLAGS,'-shared','-fPIC',str(source),'-o',str(binary)]
    subprocess.run(command,check=True,timeout=300)
    record=dict(abi=1,packing=VERSION,machine=platform.machine(),source_sha256=sha(source),header_sha256=sha(header),
        binary_sha256=sha(binary),dependencies=dependencies(binary),flags=BUILD_FLAGS,
        compiler=dict(path=compiler,sha256=sha(compiler),banner=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]),command=command,
        binary='backend/libshower_tree_v1.so')
    write_json(directory/'manifest.json',dict(record,content_hash=digest(record)))
    backend=verify(output)
    from .native_smoke import run
    from .packing_verification import run as packing_probe
    evidence=run(binary);evidence['packing']=packing_probe(backend.library)
    write_json(directory/'smoke.json',evidence)
    return backend,evidence


def verify(output,expected=None):
    from .native_packing import VERSION
    output=Path(output);manifest=read_json(output/'backend/manifest.json');root=Path(__file__).parent
    if manifest.get('content_hash')!=digest({k:v for k,v in manifest.items() if k!='content_hash'}):raise ValueError('Backend manifest changed')
    if expected is not None and manifest['content_hash']!=expected:raise ValueError('Backend admission identity changed')
    binary=output/'backend/libshower_tree_v1.so'
    if (manifest['abi']!=1 or manifest.get('packing')!=VERSION or manifest['machine']!=platform.machine() or manifest['flags']!=BUILD_FLAGS
            or manifest['source_sha256']!=sha(root/'csrc/shower_tree_v1.cpp')
            or manifest['header_sha256']!=sha(root/'csrc/shower_tree_v1.h') or manifest['binary_sha256']!=sha(binary)
            or manifest['dependencies']!=dependencies(binary)):
        raise ValueError('Backend source/binary/machine/dependency closure changed')
    backend=Backend(binary,manifest)
    # C++ thread runtime may be merged into libc; do not require OpenMP or a
    # separate libpthread. Check actual resolved loaded objects, not compiler banner.
    if not set(manifest['dependencies'])<=loaded_paths():raise ValueError('Recorded runtime libraries were not actually loaded')
    probe=backend.library.lists([[[1.,0,0,2.]]*3],[[1,1,1]],1)[0]
    if probe.root!=3 or probe.children[3]!=[0,1,2] or probe.schedule.vertices!=1:raise ValueError('Loaded backend smoke output changed')
    return backend.activate()
