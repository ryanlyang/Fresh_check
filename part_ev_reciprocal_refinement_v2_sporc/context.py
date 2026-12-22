from part_ev_transformer_sporc.context import Context
_CONTEXT=None

def context():
    global _CONTEXT
    if _CONTEXT is None:_CONTEXT=Context(__package__)
    return _CONTEXT
