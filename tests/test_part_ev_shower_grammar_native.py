"""Opt-in compiled Linux backend -> actual NumPy decoder/packer integration."""
import base64
import ctypes as C
import json
import os
from pathlib import Path
import random
import subprocess
import numpy as np
import pytest
import torch
from part_ev_shower_grammar.abi import Tree,decode
from part_ev_shower_grammar.geometry import build_reference
from part_ev_shower_grammar.packing import pack
from part_ev_shower_grammar.inference import infer


@pytest.mark.skipif(not os.environ.get('EVSG_TEST_WSL_LIB'),reason='Explicit existing WSL compiled library required; no automatic compile/install')
@pytest.mark.parametrize('n',[3,17,128])
def test_real_native_abi_numpy_packing_matches_python_oracle(n):
    rng=random.Random(881);raw=[[[rng.uniform(-2,2) for _ in range(3)]+[5.] for _ in range(n)],
        [[1.,0,0,2.]]*n,[[0.,0,0,0.]]*n,[[1.,.01*i,0.,2.] for i in range(n)]]
    mask=[[1]*n,[1]*n,[1]*n,[int(i==n-1 or i%3==0) for i in range(n)]]
    root=Path(__file__).resolve().parents[1];linux='/mnt/'+root.drive[0].lower()+root.as_posix()[2:]
    argv=['wsl','-d','Ubuntu','--cd',linux,'--exec','python3','-B','-m','part_ev_shower_grammar.native_smoke',
        os.environ['EVSG_TEST_WSL_LIB'],'--emit-fixture']
    result=subprocess.run(argv,input=json.dumps(dict(vectors=raw,mask=mask)),text=True,capture_output=True,check=True)
    data=base64.b64decode(result.stdout.strip());batch=(Tree*4).from_buffer_copy(data)
    native=pack([decode(t,numpy=True) for t in batch]);reference=pack([build_reference(v,m) for v,m in zip(raw,mask)])
    def compare(a,b):
        if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=3e-7,atol=3e-7)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:compare(a[k],b[k])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for x,y in zip(a,b):compare(x,y)
        else:assert a==b
    compare(native.data,reference.data)
    torch.manual_seed(78);U=torch.randn(native['V'],3,dtype=torch.double);G=torch.randn(native['I'],3,2,dtype=torch.double)
    E=torch.randn(native['E'],2,3,dtype=torch.double)
    a=infer(U,G,E,native);b=infer(U,G,E,reference)
    for key in ('logZ','logq','lognu','logeta','logxi'):torch.testing.assert_close(getattr(a,key),getattr(b,key),rtol=1e-9,atol=1e-10)
    bulk,owners=native.transfer(torch.device('cpu'));compare(bulk.data,native.data)
    assert len(owners)==3 and bulk['membership'].data_ptr()!=native['membership'].data_ptr()


def test_decoder_rejects_invalid_header_before_arrays():
    with pytest.raises(ValueError):decode(Tree(),numpy=True)
