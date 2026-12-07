from types import SimpleNamespace
import pytest
import torch
from part_ev_shower_grammar.device_probe import measure

def test_resident_probe_restores_real_executor_after_exception(monkeypatch):
    class Handle:
        closed=False
        def join(self):return {'B':1,'N':2}
        def close(self):self.closed=True
    handle=Handle();original=SimpleNamespace(start=lambda *a:handle)
    class Model:
        training=False
        mod=SimpleNamespace(geometry_executor=original)
        def __call__(self,*_):raise RuntimeError('injected inference failure')
    model=Model();xs=[None,None,torch.zeros(1,4,2),torch.ones(1,1,2,dtype=torch.bool)]
    with torch.no_grad(),pytest.raises(RuntimeError,match='injected'):
        measure(model,xs,torch.device('cuda'),1,1)
    assert model.mod.geometry_executor is original and handle.closed

def test_resident_probe_refuses_cpu_or_training():
    model=SimpleNamespace(training=True)
    with pytest.raises(ValueError,match='actual CUDA'):measure(model,[],torch.device('cpu'),1,1)
    with pytest.raises(ValueError,match='no-grad'):measure(model,[],torch.device('cuda'),1,1)
