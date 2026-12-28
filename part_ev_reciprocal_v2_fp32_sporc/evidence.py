"""All original admission gates and the strengthened v2 ROOT reconstructions."""
from .binding import bind,rebind
bind(__name__,'evidence',globals())
from part_ev_reciprocal_refinement_v2_sporc import evidence as approved
_native_validate_checks=validate_checks
_native_validate_loader_evidence=validate_loader_evidence
validate_root_v2=rebind(approved.validate_root_v2,globals())
validate_checks=rebind(approved.validate_checks,globals())
validate_loader_evidence=rebind(approved.validate_loader_evidence,globals())
_approved_validate_checks=validate_checks

def validate_inference_precheck(rows,spec):
    ranks(rows)
    for row in rows:
        proof=row.get('inference_precision_precheck',{})
        require(proof.get('passed') is True and proof.get('scope')=='rank0_helper_thread'
            and proof.get('world_size')==2 and proof.get('device_type')=='cuda'
            and proof.get('events')==4 and proof.get('particles')==17 and proof.get('forwards')==2,
            'Actual root helper-thread inference precision precheck required')
        precision(proof['precision'],'torch.float32','candidate',spec,forwards=2)
    require(rows[0]['inference_precision_precheck']==rows[1]['inference_precision_precheck'],
        'Both ranks must retain the same root inference precheck')

def validate_checks(checks,spec,*,packet_root=None,job_id=None,gpu=None):
    validate_inference_precheck(checks['profile'],spec)
    return _approved_validate_checks(checks,spec,packet_root=packet_root,job_id=job_id,gpu=gpu)
