"""Authenticate a route to frozen workers without migrating their rules."""
from pathlib import Path
import re
from . import protocol as P

def load(output,*,platform):
    # This is routing authority only. The recorded worker rechecks its own
    # complete scientific contract, environment and operation authorization.
    if platform!='tigris':raise ValueError('This independent setup targets Tigris only')
    from .config import PLATFORM as resources,SCHEMA
    package='part_ev_sparse_code'
    output=Path(output).resolve(strict=True);row=P.checked(output/'launch.json')
    expected=dict(output=str(output),platform=platform,resources=resources,
        source_sha256=P.verify_snapshot(output),storage_policy='owned_remaining_plus_reserve_v1')
    # Earlier campaigns must still route to their own immutable v1 workers.
    schemas=[package+'_v1',SCHEMA]
    if (row.get('schema') not in schemas
            or any(row.get(k)!=v for k,v in expected.items())
            or output.parent!=Path(row['repo'])/'checkpoints'/package
            or Path(row['python']).resolve()!=Path(resources['python']).resolve()
            or not re.fullmatch(r'[A-Za-z0-9_.-]+',row['account'])
            or not (output/'source/scripts'/('run_'+package+'.py')).is_file()):
        raise ValueError('Frozen competitive sparse-code routing identity changed')
    return row
