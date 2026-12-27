"""Both fixed scales, all 80 cases, independently reconstructed on every rank."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from part_ev_reciprocal_fp32_core import compute as C,policy as diagnostic
from . import packets as Q
from .policy import CORE_PRECISION,CORE_QUALIFICATION_POLICY,require_policy

REQUIRE_CUDA=ContextVar('reciprocal_fp32_bank_requires_cuda',default=True)
BINDING=ContextVar('reciprocal_fp32_bank_binding',default=None)

@contextmanager
def binding(identity):
    token=BINDING.set(identity)
    try:yield
    finally:BINDING.reset(token)

def checks(device,*,packet_root):
    require_policy();identity=BINDING.get()
    if not isinstance(identity,dict):raise ValueError('Source/job/rank core binding required')
    def save(name,packet):
        return Q.save(packet_root,'probes/math/fp32_core/'+name,
            dict(packet,core_precision=CORE_PRECISION,binding=identity,device=device.type),limit=32*2**20)
    records=C.collect_bank(device,save)
    summary=C.bank_inventory(records)
    if not summary['passed']:raise ValueError('Adopted FP32 core bank failed: '+str(summary['failed']))
    return dict(policy=CORE_QUALIFICATION_POLICY,core_precision=CORE_PRECISION,binding=identity,
        case_count=80,packet_count=160,cases=[{k:r[k] for k in ('case','power','raw')} for r in records],
        device=device.type,passed=True,authorizes_training=False)

def reconstruct(row,root):
    require_policy();identity=BINDING.get()
    if (not isinstance(identity,dict) or row.get('binding')!=identity
        or row.get('policy')!=CORE_QUALIFICATION_POLICY or row.get('core_precision')!=CORE_PRECISION
        or row.get('case_count')!=80 or row.get('packet_count')!=160
        or row.get('device')!=('cuda' if REQUIRE_CUDA.get() else 'cpu')):
        raise ValueError('Bound actual CUDA adopted FP32 bank required')
    expected=[(tuple(c),p) for c in diagnostic.CASES for p in diagnostic.POWERS]
    if [(tuple(r['case']),r['power']) for r in row['cases']]!=expected:
        raise ValueError('Every ordered original case at both fixed scales required')
    references={};previous={};records=[]
    for record in row['cases']:
        case=tuple(record['case']);power=record['power'];packet=Q.load(root,record['raw'])
        if (tuple(packet['case'])!=case or packet['power']!=power or packet.get('binding')!=identity
            or packet.get('core_precision')!=CORE_PRECISION or packet.get('device')!=row['device']):
            raise ValueError('Core packet identity changed')
        if case not in references:
            references[case]=[C.unscaled(C.evaluate(case,torch.device('cpu'),scalar=True,dtype=dtype)[0],0)
                for dtype in (torch.float32,torch.float64)]
        compared=C.bank_checks(packet,*references[case])
        if case in previous:
            compared['scale_invariance']={name:C.comparisons(C.unscaled(value,power),C.unscaled(previous[case][name],0))
                for name,value in packet['roles'].items()}
            if any(not torch.equal(value[k],previous[case][name][k])
                for name,value in packet['roles'].items() for k in ('force','output')):
                raise ValueError('Objective scaling changed a forward value')
        else:previous[case]=packet['roles']
        records.append(dict(record,checks=compared))
    summary=C.bank_inventory(records)
    if not summary['passed']:raise ValueError('Independent FP32 core reconstruction failed: '+str(summary['failed']))
    return summary
