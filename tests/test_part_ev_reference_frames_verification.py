import pytest
import torch
from part_ev_reference_frames import verification as V,runtime as R
from part_ev_reference_frames.precision import audit_precision,validate
from part_ev_reference_frames.config import SENSITIVE,FP32_OUTPUTS

torch.set_num_threads(2)

@pytest.mark.parametrize('fn',[V.math_checks,V.identity,V.active_parity,V.chunk_equivalence,V.attention_semantics,V.boundaries,V.failures])
def test_executed_cpu_gates(fn):
    row=fn(torch.device('cpu'));assert row['passed']

def test_precision_actual_all_native_new_and_both_dtypes():
    model,opt,scaler=R.fresh('frames',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'));row=R.step(model,opt,scaler,xs,y,0,audit=True,amp=False)
    trace=row['precision'];validate(trace,'torch.float32',candidate=True)
    assert set(trace['observed_activations'])=={n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))}
    assert trace['sensitive']=={k:[v] for k,v in SENSITIVE.items()} and len(FP32_OUTPUTS)==8
    assert row['physical_counts']['jets']==4 and row['physical_counts']['unsupported']==0

@pytest.mark.skipif(not torch.cuda.is_available(),reason='Remote-only actual CUDA/FP16 evidence')
def test_actual_amp_attention_and_precision():
    assert V.attention_semantics(torch.device('cuda'),amp=True)['passed']
    model,opt,scaler=R.fresh('frames',torch.device('cuda'),trim=False)
    xs,y=R.tensors(R.fixed_batch(4,67),torch.device('cuda'));row=R.step(model,opt,scaler,xs,y,0,audit=True)
    validate(row['precision'],'torch.float16',candidate=True)
