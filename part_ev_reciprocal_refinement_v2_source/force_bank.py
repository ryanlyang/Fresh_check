"""Adopted 80-case v2 bank, bounded raw packets and independent reconstruction."""
from contextvars import ContextVar
import torch
from part_ev_reciprocal_refinement_v2 import core_probe as C
from . import packets as Q

REQUIRE_CUDA=ContextVar('reciprocal_v2_core_requires_cuda',default=True)


def checks(device,*,packet_root):
    rows=[]
    for i,case in enumerate(C.cases()):
        raw=C.run_case(case,device)
        ref=Q.save(packet_root,f'probes/math/qualified_core_{i:02d}.pt',raw,limit=32*2**20)
        C.require_passed(C.comparisons(Q.load(packet_root,ref)),str(case))
        rows.append(dict(case=list(case),raw=ref))
    return dict(policy=C.POLICY,qualification_policy=C.QUALIFICATION,loss_scale=C.LOSS_SCALE,
        case_count=len(rows),cases=rows,dtype='torch.float16',device=device.type,
        replaces_original_gate=True,authorizes_training=False,passed=True)


def reconstruct(row,root):
    return C.reconstruct_bank(row,root,actual=REQUIRE_CUDA.get())
