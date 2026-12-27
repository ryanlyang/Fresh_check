"""Allowlisted templates executed only in independent half namespaces."""
from pathlib import Path

PORT='part_ev_measurement_axial_half_sporc'
SOURCE='part_ev_measurement_axial_half_source'
PORT_TEMPLATES={'benchmark','continuation','engine','evidence','loaders','loader_evidence',
    'memory_evidence','population','precision','proofs','protocol','restart','retention',
    'runtime','status','submission','verification'}
SOURCE_TEMPLATES={'runtime','protocol','evidence','verification','restart','continuation',
    'audit_probe','restart_probe','overflow_probe','stream_probe'}

def bind(name,template,namespace):
    package=name.rsplit('.',1)[0]
    if package==PORT and template in PORT_TEMPLATES:upstream='part_ev_transformer_sporc'
    elif package==SOURCE and template in SOURCE_TEMPLATES:upstream='part_ev_measurement_axial'
    else:raise ValueError('Explicit half execution namespace/template required')
    path=Path(__file__).resolve().parents[1]/upstream/(template+'.py')
    if path.is_symlink() or not path.is_file():raise ValueError('Missing reviewed upstream template')
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),namespace)
