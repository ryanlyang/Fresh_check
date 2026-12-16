"""Route old/new campaigns to their own frozen workers without migrating rules."""
from pathlib import Path
import re
from . import protocol as P
from .precision_policy import PROFILE

def load(output,*,platform):
    if platform=='tigris':from .config import PLATFORM as resources
    else:raise ValueError('Unknown particle-field platform')
    package='part_ev_particle_field_stem_classifier'
    output=Path(output).resolve(strict=True);row=P.checked(output/'launch.json')
    expected=dict(output=str(output),platform=platform,resources=resources,
        source_sha256=P.verify_snapshot(output),storage_policy='owned_remaining_plus_reserve_v1')
    if (row.get('schema')!=package+'_v1' or row.get('training_precision_profile')!=PROFILE
            or any(row.get(k)!=v for k,v in expected.items())
            or output.parent!=Path(row['repo'])/'checkpoints'/package
            or Path(row['python']).resolve()!=Path(resources['python']).resolve()
            or not re.fullmatch(r'[A-Za-z0-9_.-]+',row['account'])
            or not (output/'source/scripts'/('run_'+package+'.py')).is_file()):
        raise ValueError('Frozen particle-field routing identity changed')
    return row
