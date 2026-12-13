"""Actual CPU audit plus labelled DDP storage-accounting logic fixtures."""
from copy import deepcopy
import pytest
import torch
from part_ev_relational_template_sporc import precision as P
from part_ev_relational_template_sporc.context import Context
from part_ev_relational_template_sporc.evidence import precision as admission_precision

torch.set_num_threads(1)

@pytest.fixture(scope='module')
def audited():
    ctx=Context();base,model,opt,scaler=ctx.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
    xs,y=ctx.runtime.tensors(ctx.runtime.fixed_batch(2,7),torch.device('cpu'))
    row=ctx.runtime.step(base,model,opt,scaler,xs,y,0,1,audit=True,amp=False)
    assert row['precision']['gradient_buckets']==[]
    return row['precision']

def test_local_actual_audit_is_not_a_two_rank_admission_witness(audited):
    P.validate(audited,'torch.float32',candidate=True,backward=True)
    spec={'linear_inventories':{'candidate':set(audited['observed_activations']['forward'])}}
    with pytest.raises(ValueError,match='DDP gradient-bucket'):
        admission_precision(audited,'torch.float32','candidate',spec,backward=True)

def test_only_actual_ddp_can_supply_bucket_inventory():
    with pytest.raises(ValueError,match='Actual DDP'):P.bucket_inventory(torch.nn.Linear(2,2),2)
    assert P.bucket_inventory(torch.nn.Linear(2,2),1)==()

@pytest.mark.parametrize('fault',['missing','sum','unaligned','negative','topology'])
def test_bucket_metadata_coverage_is_closed(fault):
    # Arithmetic fixture only; not an executed DDP model or GPU proof.
    log={'bucket_sizes':str(2358233*4)};total=2358233
    assert P.bucket_sizes(log,total)==(2358233,)
    if fault=='missing':log={}
    if fault=='sum':log['bucket_sizes']=str(2358232*4)
    if fault=='unaligned':log['bucket_sizes']='3,'+str(2358233*4-3)
    if fault=='negative':log['bucket_sizes']='-4,'+str(2358234*4)
    if fault=='topology':total-=1
    with pytest.raises(ValueError):P.bucket_sizes(log,total)

def test_flat_storage_accounting_cannot_mask_large_activations_or_wrong_precision(audited):
    total=2358233;view=torch.empty(total,dtype=torch.float32)
    assert P.gradient_storage(view,torch.ops.aten.view.default,(total,))
    assert not P.gradient_storage(view.half(),torch.ops.aten.view.default,(total,))
    assert not P.gradient_storage(view.reshape(1,total),torch.ops.aten.view.default,(total,))
    assert not P.gradient_storage(view,torch.ops.aten.sin.default,(total,))
    row=deepcopy(audited);row['gradient_buckets']=[total]
    row['gradient_storage']={'backward':{'aten.view.default:'+str(total):1}}
    row['whole_model_largest']['backward']=dict(elements=total,shape=[total],operator='aten.view.default',dtype='torch.float32')
    P.validate(row,'torch.float32',candidate=True,backward=True)
    bad=deepcopy(row);bad['largest']['backward']={'elements':2*7*264*512,'shape':[2,7,264,512],'operator':'aten.zeros.default','dtype':'torch.float32'}
    with pytest.raises(ValueError,match='replicated'):P.validate(bad,'torch.float32',candidate=True,backward=True)
    for key in ('aten.sin.default:'+str(total),'aten.view.default:1'):
        bad=deepcopy(row);bad['gradient_storage']['backward']={key:1}
        with pytest.raises(ValueError,match='Unaccounted'):P.validate(bad,'torch.float32',candidate=True,backward=True)
