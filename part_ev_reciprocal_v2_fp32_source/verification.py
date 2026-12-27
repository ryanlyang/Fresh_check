"""All v2 numerical proofs, using adopted factories and the both-scale core bank."""
from copy import deepcopy as _copy
from types import SimpleNamespace
from part_ev_reciprocal_v2_fp32_sporc.binding import bind,rebind
bind(__name__,'verification',globals())
from part_ev_reciprocal_refinement_v2_source import verification as approved
from part_ev_reciprocal_refinement_v2 import verification as original_roles
from part_ev_reciprocal_refinement_v2.policy import FP16_PROBE_LOSS_SCALE
from .policy import CORE_QUALIFICATION_POLICY,CORE_PRECISION
from .execution import describe
from .config import AMP_GRADIENT_POLICY as POLICY
from . import force_bank

W=SimpleNamespace(**{k:v for k,v in vars(original_roles).items() if not k.startswith('__')})
W.run_role=rebind(original_roles.run_role,dict(original_roles.__dict__,build_model=build_model))
forward_bank=rebind(approved.forward_bank,globals())
_active=rebind(approved.active,globals())
_execution=execution
_extend=Q.extend_numerical_state

def active(device,*,amp=False,packet_root=None,identity=None,_cpu_amp_emulation=False,geometry_policy=None):
    with force_bank.binding(identity):
        return _active(device,amp=amp,packet_root=packet_root,identity=identity,
            _cpu_amp_emulation=_cpu_amp_emulation,geometry_policy=geometry_policy)

def execution(device,*,packet_root=None,shared_ref=None):
    models=[]
    def fresh(*args,**kwargs):
        model=build_model(*args,**kwargs);models.append(model);return model
    def copied(model):
        other=_copy(model);models.append(other);return other
    def extend(root,ref,payload):
        if len(models)!=2:raise ValueError('Actual checkpoint/eager models required')
        return _extend(root,ref,dict(payload,core_precision=_copy(CORE_PRECISION),
            role_execution=[describe(model) for model in models]))
    packets=SimpleNamespace(**{k:v for k,v in vars(Q).items() if not k.startswith('__')})
    packets.extend_numerical_state=extend
    run=rebind(_execution,dict(globals(),build_model=fresh,deepcopy=copied,Q=packets))
    row=run(device,packet_root=packet_root,shared_ref=shared_ref)
    row['core_precision']=_copy(CORE_PRECISION);return row
