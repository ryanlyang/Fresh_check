#!/usr/bin/env python3
"""Freeze an additive v2 diagnostic snapshot. Never submits jobs or modifies v1."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
from part_ev_reciprocal_refinement_v2 import protocol as P
from part_ev_reciprocal_refinement_v2.policy import REQUEST_SCHEMA,VARIANT,RESOURCES,RAW_LIMIT,SOURCE_LIMIT,CORE_QUALIFICATION_POLICY

def prepare(campaign,output):
    campaign=P.plain(campaign);output=P.plain(output)
    if output.exists():raise FileExistsError('Use a fresh independent v2 diagnostic directory')
    if output.is_relative_to(campaign) or campaign.is_relative_to(output):raise ValueError('Keep the v2 diagnostic separate from original v1')
    launch=P.checked(campaign/'launch.json');prepared=P.checked(campaign/'campaign.json');base=P.read(campaign/'source_manifest.json')
    P.validate_base(launch,prepared,base)
    if launch.get('output')!=str(campaign) or P.inventory(campaign/'source')!=base:raise ValueError('Original v1 snapshot changed')
    if not P.same_interpreter(sys.executable,launch['python']):raise ValueError('Run preparation with the original existing interpreter')
    names={p.relative_to(ROOT).as_posix() for p in (ROOT/'part_ev_reciprocal_refinement_v2').glob('*.py')}
    names|={'part_ev_reciprocal_refinement_v2/README.md','part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md',
        'scripts/run_part_ev_reciprocal_v2_diagnostic.py','scripts/prepare_part_ev_reciprocal_v2_diagnostic.py'}
    if names&set(base):raise ValueError('V2 must be an additive namespace; refusing to overwrite base source')
    if any(not (ROOT/name).is_file() or (ROOT/name).is_symlink() for name in names):raise ValueError('Complete ordinary v2 source files required')
    overlay={name:P.sha(ROOT/name) for name in sorted(names)}
    source_bytes=sum((campaign/'source'/name).stat().st_size for name in base)+sum((ROOT/name).stat().st_size for name in names)
    if source_bytes>SOURCE_LIMIT:raise ValueError('Frozen source exceeds 256 MiB bound')
    parent=output.parent
    while not parent.exists():parent=parent.parent
    if shutil.disk_usage(parent).free<RAW_LIMIT+source_bytes+2**30:raise OSError('Need full 2-GiB diagnostic allowance, frozen source and 1-GiB reserve; nothing deleted')
    output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    for name in sorted(base):
        target=P.owned(output,'source/'+name);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(campaign/'source'/name,target)
    for name in sorted(overlay):
        target=P.owned(output,'source/'+name);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    for old,new in (('launch.json','base_launch.json'),('campaign.json','base_campaign.json'),('source_manifest.json','base_source_manifest.json')):
        shutil.copyfile(campaign/old,output/new)
    manifest=dict(base,**overlay)
    if P.inventory(output/'source')!=manifest or P.inventory(campaign/'source')!=base:raise ValueError('Source changed during snapshot copy; no jobs submitted')
    P.write(output/'source_manifest.json',manifest)
    request=dict(schema=REQUEST_SCHEMA,authorizes_training=False,variant=VARIANT,resources=RESOURCES,
        core_qualification_policy=CORE_QUALIFICATION_POLICY,
        output=str(output),python=launch['python'],base_campaign=str(campaign),source_sha256=P.digest(manifest),overlay=overlay,
        metadata={name:P.sha(output/name) for name in ('base_launch.json','base_campaign.json','base_source_manifest.json')})
    P.write(output/'request.json',P.sealed(request));P.load(output)
    return dict(output=str(output),source_sha256=request['source_sha256'],variant=VARIANT,
        worker=str(output/'source/scripts/run_part_ev_reciprocal_v2_diagnostic.py'),resources=RESOURCES,authorizes_training=False)

def main(argv=None):
    import json
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args(argv);print(json.dumps(prepare(a.campaign,a.output),indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
