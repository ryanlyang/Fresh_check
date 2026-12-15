"""Executed CPU forest trace and strict bucket metadata; not A100 evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_latent_forest_sporc.context import Context
from part_ev_latent_forest_sporc import precision as A
from part_ev_latent_forest import runtime as native

torch.set_num_threads(2)


@pytest.fixture(scope='module')
def trace():
    ctx=Context();R=ctx.runtime
    base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    ctx.verification.activate(base)
    xs,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    return R.step(base,model,opt,scaler,xs,y,0,1,audit=True,amp=False)['precision']


def test_actual_cpu_forward_backward_recompute_and_fp64_factor_solve(trace):
    A.validate(trace,'torch.float32',candidate=True,backward=True)
    assert all(trace['kernels'][key] for key in ('forward','backward','recompute'))
    assert trace['gradient_buckets']==[]  # Explicit local non-DDP case.
    for phase in ('forward','recompute'):
        assert all(trace['sensitive'][phase][k]==['torch.float64'] for k in A.RECOMPUTE)
        assert any('cholesky_solve' in k for k in trace['factor_operations'][phase])


@pytest.mark.parametrize('fault',['factor','solve','joint','kernel','dtype','shape','backward','bucket_sum','bucket_operator','bucket_layout'])
def test_observation_tampering_fails_without_weakening_core_bound(trace,fault):
    row=deepcopy(trace)
    if fault in ('factor','solve'):
        label='linalg_cholesky_ex' if fault=='factor' else 'cholesky_solve'
        row['factor_operations']['recompute']={k:v for k,v in row['factor_operations']['recompute'].items() if label not in k}
    if fault in ('joint','kernel'):row['sensitive']['recompute'].pop(fault)
    if fault=='dtype':row['sensitive']['forward']['matrix']=['torch.float32']
    if fault=='shape':row['shapes']['forward']['joint_features']=[[4,32,32]]
    if fault=='backward':row['kernels'].pop('backward')
    if fault=='bucket_sum':row['gradient_buckets']=[1]
    if fault=='bucket_operator':
        row['gradient_buckets']=[2383690];row['gradient_storage']={'backward':{'aten.mm.default:2383690':1}}
    if fault=='bucket_layout':
        row['gradient_buckets']=[2383690];row['largest']['recompute']=dict(elements=2383690,shape=[2383690],dtype='torch.float32',operator='aten.empty.memory_format')
    with pytest.raises((ValueError,KeyError)):A.validate(row,'torch.float32',candidate=True,backward=True)


def test_bucket_log_sizes_and_closed_flat_fp32_storage_only():
    total=2383690
    assert A.bucket_sizes({'bucket_sizes':str(total*4)},total)==(total,)
    assert A.bucket_sizes({'bucket_sizes':str(total*4),'rebuilt_bucket_sizes':'400, '+str((total-100)*4)},total)==(100,total-100)
    for log in ({},{'bucket_sizes':'4'},{'bucket_sizes':str(total*4-1)},{'bucket_sizes':'0, '+str(total*4)}):
        with pytest.raises(ValueError):A.bucket_sizes(log,total)
    for shape,dtype,operator,expected in [((100,),torch.float32,'aten.empty.memory_format',True),
            ((10,10),torch.float32,'aten.empty.memory_format',False),((100,),torch.float64,'aten.empty.memory_format',False),
            ((100,),torch.float32,'aten.mm.default',False)]:
        assert A.gradient_storage(torch.empty(shape,dtype=dtype),operator,(100,)) is expected


def test_context_factories_and_stop_state_do_not_mutate_tigris(monkeypatch):
    from part_ev_latent_forest import model as M,precision as P
    before=(M.build_model,native.step,P.audit_precision,native.STOP,native.ATTEMPT_LIMIT)
    ctx=Context()
    for name in ('runtime','restart','engine','benchmark'):getattr(ctx,name)
    ctx.runtime.STOP=not native.STOP;ctx.runtime.ATTEMPT_LIMIT=17
    assert (M.build_model,native.step,P.audit_precision,native.STOP,native.ATTEMPT_LIMIT)==before
