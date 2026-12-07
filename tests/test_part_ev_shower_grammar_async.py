import pytest
import torch
from part_ev_shower_grammar.async_tree import GeometryExecutor
from part_ev_shower_grammar.backend import OracleBackend

def inputs():
    v=torch.tensor([[[1.,1.,1.],[0.,.1,.2],[0.,0.,0.],[2.,2.,2.]]]);m=torch.ones(1,1,3,dtype=torch.bool)
    return v,m

def test_handle_bound_future_failure_cleanup_and_retry():
    class Broken:
        def build(self,*_):raise ValueError('injected native failure')
    executor=GeometryExecutor(Broken());h=executor.start(*inputs())
    with pytest.raises(RuntimeError,match='One scaffold'):executor.start(*inputs())
    with pytest.raises(ValueError,match='injected'):h.join()
    with pytest.raises(ValueError,match='injected'):h.close()
    assert executor.active is None and sorted(executor.available)==[0,1]
    executor.drain();executor.backend=OracleBackend();good=executor.start(*inputs());tree=good.join();good.close()
    assert tree['V']==5 and executor.started==executor.completed==2
    executor.shutdown()
    with pytest.raises(RuntimeError,match='shut down'):executor.start(*inputs())

def test_two_cpu_handles_keep_metadata_immutable_and_fingerprint_exact():
    executor=GeometryExecutor(OracleBackend());executor.audit_fingerprint=True
    first=executor.start(*inputs());a=first.join();first.close();before=a['membership'].clone();fingerprint=executor.last_fingerprint
    second=executor.start(*inputs());b=second.join();second.close()
    assert a['membership'].data_ptr()!=b['membership'].data_ptr() and torch.equal(a['membership'],before)
    assert executor.last_fingerprint==fingerprint and len(fingerprint)==64
    executor.shutdown()

@pytest.mark.skipif(not torch.cuda.is_available(),reason='Remote-only CUDA copy/overlap execution')
def test_cuda_bulk_transfer_lifetime_and_sync_reference():
    # Explicit diagnostic oracle backend isolates DMA/lifetimes; the mandatory
    # remote benchmark additionally compares the same compiled C++ binary.
    xs=tuple(x.cuda() for x in inputs());rows=[]
    for sync in (True,False):
        executor=GeometryExecutor(OracleBackend(),synchronous=sync);executor.audit_fingerprint=True
        handle=executor.start(*xs);a=handle.join();handle.close();saved=a['membership'].clone()
        handle=executor.start(*xs);b=handle.join();handle.close()
        assert a['membership'].data_ptr()!=b['membership'].data_ptr()
        torch.testing.assert_close(a['membership'],saved);rows.append((executor.last_fingerprint,a['physical'].cpu()))
        assert executor.last_stats['d2h_seconds']>=0 and executor.last_stats['h2d_seconds']>=0
        executor.shutdown()
    assert rows[0][0]==rows[1][0];torch.testing.assert_close(rows[0][1],rows[1][1])
