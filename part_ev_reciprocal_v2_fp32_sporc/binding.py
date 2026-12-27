"""Explicit templates and private function namespaces; no upstream mutation."""
from pathlib import Path
from types import FunctionType
PORT='part_ev_reciprocal_v2_fp32_sporc'
SOURCE='part_ev_reciprocal_v2_fp32_source'
PORT_TEMPLATES={'benchmark','continuation','engine','evidence','loaders','loader_evidence',
    'memory_evidence','population','precision','proofs','protocol','restart','retention',
    'runtime','status','submission','verification'}
SOURCE_TEMPLATES={'controls','evidence','protocol','restart','runtime','verification'}

def bind(name,template,namespace):
    package=name.rsplit('.',1)[0]
    if package==PORT and template in PORT_TEMPLATES:upstream='part_ev_transformer_sporc'
    elif package==SOURCE and template in SOURCE_TEMPLATES:upstream='part_ev_reciprocal_refinement'
    else:raise ValueError('Explicit reciprocal FP32 namespace/template required')
    path=Path(__file__).resolve().parents[1]/upstream/(template+'.py')
    if path.is_symlink() or not path.is_file():raise ValueError('Missing frozen upstream template')
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),namespace)

def rebind(function,namespace):
    copy=FunctionType(function.__code__,namespace,name=function.__name__,
        argdefs=function.__defaults__,closure=function.__closure__)
    copy.__kwdefaults__=dict(function.__kwdefaults__ or {})
    return copy
