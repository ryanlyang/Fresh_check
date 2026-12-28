"""Same observed FP32-core/AMP boundary in serial and distributed execution."""
from contextlib import contextmanager
from .binding import bind
bind(__name__,'precision',globals())
@contextmanager
def audit_precision(model,*,expected_dtype=torch.float32,gradient_buckets=()):
    native=source()
    with native.audit_precision(model,expected_dtype=expected_dtype) as row:
        row['gradient_buckets']=list(gradient_buckets)
        yield row
    macros=getattr(getattr(model,'mod',None),'macros',())
    recomputed=bool(candidate(model) and model.training and macros
        and all(m.checkpointed for m in macros) and row['backward_boundary_thread'] is not None)
    validate(row,str(expected_dtype),inventory=inventory(model),candidate=candidate(model),backward=recomputed,forwards=row['forward_calls'])
