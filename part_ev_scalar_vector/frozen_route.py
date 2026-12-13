"""Authenticate a route to frozen workers without migrating their rules."""
from pathlib import Path
import re
from . import protocol as P

def load(output,*,platform):
    # This is routing authority only. The recorded worker rechecks its own
    # complete scientific contract, environment and operation authorization.
    if platform=='tigris':from .config import PLATFORM as resources
    elif platform=='sporc':from part_ev_scalar_vector_sporc.config import PLATFORM as resources
    else:raise ValueError('Unknown scalar/vector platform')
    package='part_ev_scalar_vector'+('_sporc' if platform=='sporc' else '')
    output=Path(output).resolve(strict=True);row=P.checked(output/'launch.json')
    expected=dict(output=str(output),platform=platform,resources=resources,
        source_sha256=P.verify_snapshot(output),storage_policy='owned_remaining_plus_reserve_v1')
    schemas=[package+'_v1',package+'_v2']+([package+'_v3'] if platform=='sporc' else [])
    if (row.get('schema') not in schemas
            or any(row.get(k)!=v for k,v in expected.items())
            or output.parent!=Path(row['repo'])/'checkpoints'/package
            or Path(row['python']).resolve()!=Path(resources['python']).resolve()
            or not re.fullmatch(r'[A-Za-z0-9_.-]+',row['account'])
            or not (output/'source/scripts'/('run_'+package+'.py')).is_file()):
        raise ValueError('Frozen scalar/vector routing identity changed')
    return row
