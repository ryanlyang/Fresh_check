"""Exception-safe non-reentrant checkpoint boundaries, without global patches."""
from contextlib import contextmanager,nullcontext
from torch.utils.checkpoint import checkpoint

def pure_checkpoint(function,*args):
    # Some deployed torch versions leave the generator's saved-tensor hooks
    # entered until a failed function's traceback is collected. Finish its
    # ordinary post-forward protocol before re-raising. Recompute exceptions
    # (including torch's private early-stop sentinel) must pass through untouched.
    phase={'forward':False};errors=[]
    @contextmanager
    def original_context():
        phase['forward']=True
        try:yield
        finally:phase['forward']=False
    def guarded(*values):
        if not phase['forward']:return function(*values)
        try:return function(*values)
        except BaseException as exc:
            errors.append(exc)
            return None
    result=checkpoint(guarded,*args,use_reentrant=False,preserve_rng_state=False,
        context_fn=lambda:(original_context(),nullcontext()))
    if errors:raise errors[0]
    return result

