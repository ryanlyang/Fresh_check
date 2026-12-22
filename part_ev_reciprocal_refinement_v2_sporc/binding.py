"""Execute allowlisted upstream templates only in independent v2 namespaces."""
from pathlib import Path

PORT='part_ev_reciprocal_refinement_v2_sporc'
SOURCE='part_ev_reciprocal_refinement_v2_source'
PORT_TEMPLATES={'benchmark','continuation','engine','evidence','loaders','loader_evidence',
    'memory_evidence','population','precision','proofs','protocol','restart','retention',
    'runtime','status','submission','verification'}
SOURCE_TEMPLATES={'config','controls','evidence','protocol','restart','runtime','verification'}

def bind(name,template,namespace):
    package=name.rsplit('.',1)[0]
    if package==PORT and template in PORT_TEMPLATES:upstream='part_ev_transformer_sporc'
    elif package==SOURCE and template in SOURCE_TEMPLATES:upstream='part_ev_reciprocal_refinement'
    else:raise ValueError('Explicit reciprocal v2 template/namespace required')
    path=Path(__file__).resolve().parents[1]/upstream/(template+'.py')
    if path.is_symlink() or not path.is_file():raise ValueError('Missing reviewed upstream template')
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),namespace)
