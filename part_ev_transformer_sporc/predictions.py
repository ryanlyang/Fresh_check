"""Finite selected-weight/prediction helpers, independent of architecture."""
from pathlib import Path
import os
import re
import time
import numpy as np
from part_ev_fullscale.protocol import file_sha256 as sha,read_json as read
from part_ev_transformer_sporc.metrics import classification_metrics

# File inventory order is alphabetical; the locked YAML's classifier order
# starts with QCD and also orders the two WW families differently.
FILE_LABELS={'ZJetsToNuNu':0,'HToBB':1,'HToCC':2,'HToGG':3,'HToWW4Q':4,
    'HToWW2Q1L':5,'ZToQQ':6,'WToQQ':7,'TTBar':8,'TTBarLep':9}
def load_selected(model,saved):
    import torch
    expected=model.state_dict()
    if saved.keys()!=expected.keys() or any(saved[n].shape!=v.shape or saved[n].dtype!=v.dtype for n,v in expected.items()):raise ValueError('Selected whole-model tensor layout differs')
    model.load_state_dict(saved,strict=True)
    if hasattr(model,'validate_buffers'):model.validate_buffers()
class P:
    sha=staticmethod(sha)
    @staticmethod
    def owned(root,relative):
        root=Path(root).resolve();path=root/relative
        if not path.resolve().is_relative_to(root) or path.is_symlink():raise ValueError('Prediction path escaped owned output')
        return path
    @staticmethod
    def sync_directory(path):
        if os.name!='nt':
            fd=os.open(str(path),os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
    @staticmethod
    def checked(path):
        from part_ev_fullscale.protocol import digest
        row=read(path)
        if row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):raise ValueError('Chunk sidecar identity')
        return row
def read_chunk(directory,index,record,contract):
    side=P.checked(Path(directory)/f'file_{index:02d}.json');path=Path(directory)/f'file_{index:02d}.npz'
    if (side['contract']!=dict(contract,file=record) or side['sha256']!=P.sha(path) or side.get('events')!=record['num_entries']
            or side.get('logits_shape')!=[record['num_entries'],10] or side.get('logits_dtype')!='float32'
            or side.get('labels_dtype')!='int64'):raise ValueError('Evaluation chunk identity changed')
    with np.load(path,allow_pickle=False) as saved:a,y=saved['logits'],saved['labels']
    if (a.shape!=(record['num_entries'],10) or a.dtype!=np.float32 or y.shape!=(len(a),)
            or y.dtype!=np.int64 or not np.isfinite(a).all() or np.any(y<0) or np.any(y>=10)):
        raise ValueError('Invalid evaluation predictions')
    return a,y

def reclaim_prediction_temporaries(directory):
    directory=Path(directory)
    for path in directory.glob('file_*.tmp'):
        if not re.fullmatch(r'file_(?:[0-4][0-9])\.npz\.[a-z0-9_]{8}\.tmp',path.name):continue
        if path.is_symlink():raise ValueError('Owned prediction temporary symlink forbidden')
        if path.is_file():P.owned(directory,path.name).unlink()
    if directory.exists():P.sync_directory(directory)

def evaluation_metrics(directory,records,contract):
    from part_ev_fullscale.data import CLASSES,SPLITS
    expected={f'{name}_{i:03d}.root' for name in CLASSES for i in SPLITS['val'][1]}
    if len(records)!=50 or {r['name'] for r in records}!=expected or any(r['num_entries']!=100000 for r in records):raise ValueError('Exactly fifty official full validation files required')
    scores=[];labels=[]
    for i,record in enumerate(records):
        a,y=read_chunk(directory,i,record,contract)
        if not np.all(y==FILE_LABELS[record['name'].rsplit('_',1)[0]]):raise ValueError('Prediction labels disagree with file class identity')
        scores.append(a);labels.append(y)
    a,y=np.concatenate(scores),np.concatenate(labels)
    if len(y)!=5000000 or not np.array_equal(np.bincount(y,minlength=10),np.full(10,500000)):
        raise ValueError('Need the complete balanced 5M validation population')
    return classification_metrics(a,y,rejection=True)


def _evaluation_metric_child(directory,records,contract,channel):
    """Fresh CPU address space, including its own chunk authentication."""
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        from part_ev_frontier_sporc.diagnostics import memory
        from part_ev_transformer_sporc.diagnostics import process_peak
        start=time.monotonic();metrics=evaluation_metrics(directory,records,contract)
        observed=memory()
        if process_peak(observed)>8*2**30:raise ValueError('Final metric child exceeds 8-GiB allowance')
        channel.put(dict(passed=True,metrics=metrics,host=observed,seconds=time.monotonic()-start,
            isolated_cpu_process=True,checkpoint_sha256=contract['checkpoint_sha256']))
    except BaseException as error:channel.put(dict(passed=False,error=f'{type(error).__name__}: {error}'))


def _metric_probe_child(events,result_queue):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        from part_ev_transformer_sporc.diagnostics import memory
        start=time.monotonic();rng=np.random.default_rng(771)
        scores=rng.standard_normal((events,10),dtype=np.float32);labels=np.arange(events,dtype=np.int64)%10
        result=classification_metrics(scores,labels,rejection=True)
        if result['events']!=events:raise ValueError('Metric reducer fixture incomplete')
        result_queue.put(dict(passed=True,events=events,seconds=time.monotonic()-start,host=memory(),
            isolated_cpu_process=True,fixture='synthetic_logits_only_no_independent_test_access'))
    except BaseException as exc:result_queue.put(dict(passed=False,error=f'{type(exc).__name__}: {exc}'))
