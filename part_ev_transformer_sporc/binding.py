"""Bind reviewed common sources into independent port module namespaces."""
from pathlib import Path

def bind(name,template,namespace):
    if not name.startswith(('part_ev_measurement_axial_sporc.','part_ev_sparse_code_sporc.',
                            'part_ev_mixed_orthogonal_sporc.','part_ev_reciprocal_refinement_sporc.')):
        raise ValueError('An explicit independent transformer port is required')
    path=Path(__file__).with_name(template+'.py')
    if path.is_symlink() or not path.is_file():raise ValueError('Missing reviewed shared execution source')
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),namespace)
