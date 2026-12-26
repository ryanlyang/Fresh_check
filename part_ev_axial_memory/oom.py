"""Diagnostic-local typed OOM evidence, recorded before collective conversion."""
import os
import sys
import torch
from . import policy as K,protocol as P

ORIGINS=('before_distributed_error_conversion','direct_worker_exception')


def guarded_all_call(original,on_oom):
    """Keep the original successful call/gather; intercept only local CUDA OOM.

    The production wrapper catches Exception and serializes its text. The
    handler must persist raw evidence and terminate this rank before that
    conversion or another collective. It never returns in actual execution.
    """
    def call(action,world):
        def guarded():
            try:return action()
            except torch.cuda.OutOfMemoryError as error:
                on_oom(error)
                # A returning/misconfigured handler must not resume model work.
                raise RuntimeError('CUDA OOM handler returned without terminating the isolated child') from error
        return original(guarded,world)
    return call


def validate_record(row):
    """CPU reconstruction: a string mentioning OOM is insufficient evidence."""
    if (row.get('status')!='cuda_oom' or row.get('oom_evidence_policy')!=K.OOM_EVIDENCE_POLICY
        or row.get('error_type')!='torch.cuda.OutOfMemoryError' or row.get('origin') not in ORIGINS
        or type(row.get('rank')) is not int or row['rank'] not in (0,1)
        or type(row.get('local_device_index')) is not int or row['local_device_index']!=row['rank']):
        raise ValueError('Missing typed local CUDA OOM provenance')
    peaks=row.get('peaks',{})
    total=row['gpu']['total_memory']
    if (type(total) is not int or total<=0 or set(peaks)!=set(('allocated','reserved','allocation_retries','ooms'))
        or any(type(v) is not int or v<0 for v in peaks.values()) or peaks['ooms']<=0
        or not 0<=peaks['allocated']<=peaks['reserved']<=total):
        raise ValueError('Missing actual positive allocator OOM counter or invalid memory readback')
    return row


def terminate(error,*,directory,header,device,origin):
    """Persist evidence before cleanup or exit; never enter a post-OOM collective."""
    from .measure import peaks
    try:
        if not isinstance(error,torch.cuda.OutOfMemoryError) or device.type!='cuda':
            raise ValueError('Only an actual typed CUDA OOM may use this handler')
        row=dict(header,status='cuda_oom',error_type='torch.cuda.OutOfMemoryError',
            error=str(error)[:2000],peaks=peaks(device),origin=origin,
            local_device_index=device.index,oom_evidence_policy=K.OOM_EVIDENCE_POLICY)
        validate_record(row)
        P.write(directory/f"error_rank{header['rank']}.json",P.sealed(row))
    except Exception as failure:
        # Missing/failed evidence is fatal, never an allowed memory exclusion.
        print('Cannot authenticate/persist local CUDA OOM: '+type(failure).__name__+': '+str(failure),file=sys.stderr,flush=True)
        os._exit(1)
    # torchrun retires peers and the coordinator waits for this process group
    # before creating another isolated schedule. Avoid finally/DDP teardown.
    os._exit(42)
