"""Bounded, pickle-free full-state evidence. Torch is imported only on use."""
from collections import OrderedDict
import base64
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile
from part_ev_fullscale.protocol import digest, file_sha256 as sha
from .protocol import owned

def require(ok,message):
    if not ok:raise ValueError(message)
from .restart_policy import PROFILE,VERSION

def strict_json(data):
    def pairs(items):
        row={}
        for k,v in items:
            require(k not in row,'Duplicate restart JSON key');row[k]=v
        return row
    def invalid(value):raise ValueError('Nonfinite restart JSON constant: '+value)
    return json.loads(data,object_pairs_hook=pairs,parse_constant=invalid)

def pack(value,arrays=None):
    """Preserve scalar/container/array types, including integer optimizer keys."""
    import numpy as np
    import torch
    if value is None or type(value) in (str,bool,int):return value
    if type(value) is float:
        require(math.isfinite(value),'Nonfinite raw restart scalar');return value
    if isinstance(value,(torch.Tensor,np.ndarray)):
        tensor=isinstance(value,torch.Tensor)
        a=value.detach().cpu().numpy().copy() if tensor else value.copy()
        require(a.dtype.kind in 'biuf' and a.size>0,'Unsupported restart array dtype/empty array')
        require(np.isfinite(a).all(),'Nonfinite raw restart state array')
        row=dict(kind='tensor' if tensor else 'ndarray',dtype=a.dtype.str,shape=list(a.shape))
        if arrays is None:
            require(a.nbytes<=65536,'Oversize inline restart array')
            row['data']=base64.b64encode(a.tobytes()).decode()
        else:
            name=f'a{len(arrays):04d}';arrays[name]=np.ascontiguousarray(a).reshape(a.shape);row['array']=name
        return row
    if isinstance(value,dict):return dict(kind='dict',items=[[pack(k,arrays),pack(v,arrays)] for k,v in value.items()])
    if type(value) in (list,tuple):return dict(kind='tuple' if type(value) is tuple else 'list',items=[pack(v,arrays) for v in value])
    raise ValueError('Unsupported raw restart type: '+str(type(value)))

def unpack(row,arrays=None,depth=0):
    import numpy as np
    import torch
    require(depth<40,'Restart tree depth exceeded')
    if row is None or type(row) in (str,bool,int):return row
    if type(row) is float:require(math.isfinite(row),'Nonfinite raw restart scalar');return row
    require(isinstance(row,dict) and 'kind' in row,'Invalid typed restart tree')
    kind=row['kind']
    if kind in ('dict','list','tuple'):
        require(set(row)=={'kind','items'} and isinstance(row['items'],list),'Restart container layout')
        if kind=='dict':
            result={}
            for pair in row['items']:
                require(isinstance(pair,list) and len(pair)==2,'Restart dictionary entry')
                key=unpack(pair[0],arrays,depth+1)
                require(type(key) in (str,int) and key not in result,'Duplicate/invalid restart key')
                result[key]=unpack(pair[1],arrays,depth+1)
            return result
        values=[unpack(x,arrays,depth+1) for x in row['items']]
        return tuple(values) if kind=='tuple' else values
    require(kind in ('tensor','ndarray'),'Unknown restart type')
    slot='array' if arrays is not None else 'data'
    require(set(row)=={'kind','dtype','shape',slot},'Restart array layout')
    dtype=np.dtype(row['dtype']);shape=row['shape']
    require(dtype.kind in 'biuf' and len(shape)<=8 and all(type(v) is int and v>0 for v in shape),'Restart array type/shape')
    size=math.prod(shape)*dtype.itemsize
    if arrays is None:
        require(size<=65536 and isinstance(row['data'],str) and len(row['data'])<=90000,'Oversize inline restart state')
        data=base64.b64decode(row['data'],validate=True)
        require(len(data)==size,'Restart inline byte length')
        a=np.frombuffer(data,dtype=dtype).reshape(shape).copy()
    else:
        name=row['array'];require(name in arrays,'Missing raw numerical array')
        a=arrays[name]
        require(a.dtype==dtype and a.shape==tuple(shape) and a.nbytes==size,'Restart raw array dtype/shape')
    require(np.isfinite(a).all(),'Nonfinite raw restart array')
    return torch.from_numpy(a.copy()) if kind=='tensor' else a.copy()

def numerical_digest(tree,arrays):
    import hashlib
    h=hashlib.sha256(digest(tree).encode())
    for key,a in arrays.items():
        h.update(key.encode());h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def array_references(tree):
    if not isinstance(tree,dict):return []
    if tree.get('kind') in ('tensor','ndarray'):return [tree.get('array')]
    items=tree.get('items',[])
    if tree.get('kind')=='dict':return [n for pair in items for item in pair for n in array_references(item)]
    return [n for item in items for n in array_references(item)]

def binding(spec,job_id,gpu):
    require(spec.get('policy',{}).get('restart_probe')==PROFILE,'Missing approved relational restart authority')
    require(str(job_id).isdigit() and int(job_id)>0 and 'GH200' in gpu['name'],'Actual GH200 job identity')
    return dict(profile=VERSION,platform='tigris',execution='actual_GH200_local',world_size=2,
        job_id=str(job_id),campaign_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
        science_sha256=spec['science_sha256'],environment_sha256=digest(spec['environment']),gpu=gpu,
        scaler_enabled=True)


def local_binding(world,enabled,*,fp16=False):
    return dict(profile=VERSION,platform='cpu_test',world_size=world,
        execution='cpu_fp16_emulation' if fp16 else 'cpu_fp32',scaler_enabled=enabled,authorizes_training=False)


def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
        if os.name!='nt':
            d=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(d)
            finally:os.close(d)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

class Store:
    def __init__(self,root,identity):
        require(not Path(root).is_symlink(),'Restart proof root symlink')
        self.root=Path(root).resolve();self.identity=identity;self.cache=OrderedDict()
    def descriptor(self,path):return dict(file=path.relative_to(self.root).as_posix(),sha256=sha(path),bytes=path.stat().st_size)
    def write(self,value):
        import numpy as np
        arrays={};tree=pack(value,arrays);key=numerical_digest(tree,arrays)
        path=owned(self.root,'states/'+key+'.npz')
        if path.exists():
            descriptor=self.descriptor(path);self.read(descriptor);return descriptor
        files=list((self.root/'states').glob('*.npz'))
        require(len(files)<PROFILE['max_unique_states'],'Restart distinct-state allowance exceeded')
        require(sum(p.stat().st_size for p in files)+sum(a.nbytes for a in arrays.values())+2**20<=PROFILE['max_state_total_bytes'],'Restart numeric storage ceiling')
        header=dict(schema=VERSION,binding=self.identity,tree=tree,numerical_sha256=key)
        arrays['header']=np.frombuffer(json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),dtype=np.uint8)
        path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
            require(Path(tmp).stat().st_size<=PROFILE['max_state_bytes'],'Restart numeric packet too large')
            os.link(tmp,path)
            if os.name!='nt':
                d=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(d)
                finally:os.close(d)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        return self.descriptor(path)
    def read(self,record):
        import numpy as np
        require(set(record)=={'file','sha256','bytes'},'Restart raw packet descriptor')
        path=owned(self.root,record['file'])
        require(path.parent==self.root.resolve()/'states' and path.suffix=='.npz' and len(path.stem)==64
            and all(c in '0123456789abcdef' for c in path.stem),'Restart numeric path')
        require(type(record['bytes']) is int and 0<record['bytes']<=PROFILE['max_state_bytes'] and path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],'Missing/changed restart numerical packet')
        key=(record['file'],record['sha256'])
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        with zipfile.ZipFile(path) as archive:
            rows=archive.infolist()
            require(len({r.filename for r in rows})==len(rows) and len(rows)<4096 and
                all(r.compress_type==zipfile.ZIP_STORED and r.file_size>0 for r in rows) and
                sum(r.file_size for r in rows)<=PROFILE['max_state_bytes'],'Unbounded/duplicate restart archive')
            # Bound declared NPY shapes before np.load can allocate from them.
            for r in rows:
                with archive.open(r) as stream:
                    version=np.lib.format.read_magic(stream)
                    require(version in ((1,0),(2,0)),'Unsupported restart NPY version')
                    reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                    shape,fortran,dtype=reader(stream,max_header_size=10000)
                    require(len(shape)<=8 and all(type(n) is int and n>0 for n in shape) and
                        dtype.kind in 'biuf' and not dtype.hasobject and not fortran and
                        math.prod(shape)*dtype.itemsize==r.file_size-stream.tell(),
                        'Unbounded or malformed restart NPY shape/bytes')
        with np.load(path,allow_pickle=False) as raw:
            h=raw['header'];require(h.dtype==np.uint8 and h.ndim==1 and h.size<2**20,'Restart numeric header')
            header=strict_json(h.tobytes())
            require(set(header)=={'schema','binding','tree','numerical_sha256'} and header['schema']==VERSION and header['binding']==self.identity and header['numerical_sha256']==path.stem,'Restart packet source/science/job identity')
            names=[f'a{i:04d}' for i in range(len(raw.files)-1)]
            require(set(raw.files)==set(names)|{'header'},'Restart raw array inventory')
            require(array_references(header['tree'])==names,'Complete unique numerical array references')
            arrays={k:raw[k] for k in names}
            require(numerical_digest(header['tree'],arrays)==path.stem,'Changed restart numeric content')
            value=unpack(header['tree'],arrays)
            require(set(value)=={'model','optimizer'},'Complete model and Ranger banks required')
        self.cache[key]=value
        while len(self.cache)>3:self.cache.popitem(last=False)
        return value
    def point(self,snapshot,descriptor):
        names={p['name'] for p in snapshot['shared']['inventory']}
        metadata=dict(snapshot,shared={k:v for k,v in snapshot['shared'].items() if k not in ('model','optimizer')})
        metadata['shared']['forward_buffers']={k:v for k,v in snapshot['shared']['model'].items() if k not in names}
        return dict(numeric=descriptor,metadata=pack(metadata))
    def snapshot(self,point):
        require(set(point)=={'numeric','metadata'},'Restart point coverage')
        row=unpack(point['metadata']);value=self.read(point['numeric'])
        shared=dict(row['shared']);buffers=shared.pop('forward_buffers')
        require(not {'model','optimizer'}&set(shared),'Numeric restart state shadowed')
        names={p['name'] for p in shared['inventory']}
        require(set(value['model'])==names and not names&set(buffers),'Complete separate parameter/buffer coverage')
        return dict(row,shared=dict(shared,model=dict(value['model'],**buffers),optimizer=value['optimizer']))
    def checkpoint(self,name):
        path=owned(self.root,name)
        require(name in ('initial.pt','middle.pt') and 0<path.stat().st_size<=PROFILE['max_checkpoint_bytes'],'Restart checkpoint size/path')
        return self.descriptor(path)
    def transcript(self,row,rank):
        path=owned(self.root,f'rank_{rank}.json')
        data=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        require(len(data)<=PROFILE['max_transcript_bytes'],'Restart transcript size ceiling')
        atomic(path,data);return self.descriptor(path)

def read_transcript(root,record,identity,rank):
    path=owned(root,f'rank_{rank}.json')
    require(set(record)=={'file','sha256','bytes'} and record['file']==f'rank_{rank}.json' and
        type(record['bytes']) is int and 0<record['bytes']<=PROFILE['max_transcript_bytes'] and
        path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],'Missing/changed raw restart transcript')
    row=strict_json(path.read_text(encoding='utf-8'))
    require(row.get('profile')==PROFILE and row.get('binding')==identity and row.get('rank')==rank and row.get('complete') is True,'Incomplete/wrong restart transcript authority')
    return row

def compare_points(comparator,actual,reference,actual_point,reference_point,errors):
    # The same authenticated content-addressed packet is an exact equality
    # witness for every model/Ranger array AND primitive. Still compare all
    # remaining RNG/scaler/counters/modes and independently validate health.
    if actual_point['numeric']==reference_point['numeric']:
        def metadata(row):
            names={p['name'] for p in row['shared']['inventory']}
            shared={k:v for k,v in row['shared'].items() if k not in ('model','optimizer')}
            shared['forward_buffers']={k:v for k,v in row['shared']['model'].items() if k not in names}
            return dict(row,shared=shared)
        comparator(metadata(actual),metadata(reference),errors=errors)
        errors['max_tolerance_ratio']=max(errors.get('max_tolerance_ratio',0.),0.)
    else:comparator(actual,reference,errors=errors)


def canonical_errors(errors):
    # Health groups contain sets. Across worker/reader processes their iteration
    # order can differ; retain every witness and value with a stable ordering.
    from copy import deepcopy
    value=deepcopy(errors)
    for record in value.get('health_differences',[]):
        record['differences']=sorted(record['differences'],key=lambda row:json.dumps(row,sort_keys=True,allow_nan=False))
    return value
