"""Frozen validation slices and paired accuracy, never independent-test tuning."""
from pathlib import Path
import numpy as np
import torch
from .config import SCIENCE

def event_slices(values):
    mask=values[3][:,0].bool()
    transverse=values[2][:,:2].float().masked_fill(~mask[:,None],0).sum(-1)
    pt=transverse.square().sum(-1).sqrt()
    return pt.cpu().numpy(),mask.sum(-1).cpu().numpy().astype(np.int16)

def sliced_accuracy(logits,labels,pt,multiplicity):
    if any(len(x)!=len(labels) for x in (logits,pt,multiplicity)) or not np.isfinite(pt).all():
        raise ValueError('Malformed slice coverage')
    result={}
    for name,array in [('jet_pt',pt),('multiplicity',multiplicity)]:
        edges=SCIENCE['evaluation_slices'][name+'_edges'];rows=[]
        for lo,hi in zip(edges,edges[1:]):
            selected=(array>=lo)&(array<(float('inf') if hi is None else hi))
            y=labels[selected];p=logits[selected].argmax(-1)
            matrix=np.bincount(y.astype(np.int64)*10+p,minlength=100).reshape(10,10)
            totals=matrix.sum(1)
            rows.append(dict(lower=lo,upper=hi,events=len(y),correct=int((y==p).sum()),
                accuracy=None if not len(y) else float((y==p).mean()),confusion_counts=matrix.tolist(),
                per_class_accuracy=[None if n==0 else float(k/n) for k,n in zip(matrix.diagonal(),totals)]))
        if sum(r['events'] for r in rows)!=len(labels):raise ValueError('Slice edges do not cover evaluation')
        result[name]=rows
    return dict(definition=SCIENCE['evaluation_slices'],slices=result,
        note='Frozen descriptive validation slices; no per-slice model/threshold selection.')

def paired_accuracy(control_run,candidate_run):
    correct=[]
    for run in (control_run,candidate_run):
        rows=[]
        for path in sorted((Path(run)/'full_validation').glob('file_*.npz')):
            with np.load(path,allow_pickle=False) as data:rows.append(data['logits'].argmax(-1)==data['labels'])
        correct.append(np.concatenate(rows))
    a,b=correct
    if a.shape!=b.shape or len(a)!=5_000_000:raise ValueError('Paired population differs')
    wins=int((b&~a).sum());losses=int((a&~b).sum());n=len(a)
    return dict(events=n,candidate_only_correct=wins,control_only_correct=losses,
        both_correct=int((a&b).sum()),both_wrong=int((~a&~b).sum()),
        accuracy_delta_pp=100*(wins-losses)/n,
        note='Same events; discordant counts expose correlation. Not a seed/systematic uncertainty or independent-test claim.')

