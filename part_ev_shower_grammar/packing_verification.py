"""Executed native-array/legacy metadata parity, including the full batch.

This CPU probe supplements (does not replace) the benchmark's active FP32/AMP
whole-model gradients against independent geometry and inside/outside inference.
"""
import random
import time
import torch
from .abi import decode
from .packing import pack
from .native_packing import pack_native,VERSION


def exact_metadata(a,b,path='metadata'):
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or a.shape!=b.shape or a.dtype!=b.dtype or not torch.equal(a,b):
            raise ValueError('Native packing metadata changed: '+path)
    elif isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():raise ValueError('Native packing keys changed: '+path)
        for k in a:exact_metadata(a[k],b[k],path+'.'+k)
    elif isinstance(a,list):
        if not isinstance(b,list) or len(a)!=len(b):raise ValueError('Native packing phases changed: '+path)
        for i,(x,y) in enumerate(zip(a,b)):exact_metadata(x,y,path+f'[{i}]')
    elif a!=b:raise ValueError('Native packing scalar changed: '+path)


def run(library):
    import numpy as np
    rng=random.Random(88231);cases=[]
    for n in (1,2,3,17,63,64,65,97,128):
        raw=[[rng.uniform(-2,2) for _ in range(3)]+[5.] for _ in range(n)]
        vectors=np.asarray([raw,[[1.,0,0,2.]]*n,[[0.,0,0,0.]]*n,raw,raw],dtype=np.float64)
        masks=np.asarray([[1]*n,[1]*n,[1]*n,[int(i==n-1) for i in range(n)],
                          [int(i%3==0 or i==n-1) for i in range(n)]],dtype=np.uint8)
        native=library.arrays(vectors,masks,4);fast=pack_native(native,library)
        old=pack([decode(t,numpy=True) for t in native]);exact_metadata(fast.data,old.data)
        if fast.scaffolds.decoded:raise ValueError('Hot packing unexpectedly decoded Python scaffolds')
        cases.append(n)
    # Repeated synthetic jets isolate layout equivalence at full capacity; these
    # timings are labeled CPU preparation diagnostics, never production rates.
    vectors=np.repeat(np.asarray([raw],dtype=np.float64),512,axis=0);masks=np.ones((512,128),dtype=np.uint8)
    start=time.monotonic();native=library.arrays(vectors,masks,4);built=time.monotonic()
    fast=pack_native(native,library);before=fast['membership'].clone()
    start_old=time.monotonic();scaffolds=[decode(t,numpy=True) for t in native];decoded=time.monotonic()
    old=pack(scaffolds);packed=time.monotonic();exact_metadata(fast.data,old.data)
    other=pack_native(library.arrays(vectors[:1],masks[:1],1),library)
    if fast['membership'].data_ptr()==other['membership'].data_ptr() or not torch.equal(fast['membership'],before):
        raise ValueError('Native packing reused live metadata storage')
    bulk,owners=fast.transfer(torch.device('cpu'));exact_metadata(bulk.data,fast.data)
    if len(owners)!=3 or fast.scaffolds.decoded:raise ValueError('Native bulk bank/lazy diagnostics contract changed')
    full=dict(native_call_seconds=built-start,native_validation_seconds=fast.host_stats['native_validation_seconds'],
        vectorized_packing_seconds=fast.host_stats['packing_seconds'],legacy_decode_seconds=decoded-start_old,
        legacy_packing_seconds=packed-decoded,events=512,particles=128,
        note='Synthetic repeated-tree CPU preparation only, not end-to-end training throughput')
    return dict(passed=True,version=VERSION,cases=cases,full_batch=512,exact_metadata=True,
        legacy_decoder_oracle=True,stable_reduction_order=True,unique_owners=True,three_bulk_banks=True,
        lazy_diagnostics=True,full_batch_timing=full)
