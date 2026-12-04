#!/usr/bin/env python3
"""Revalidate a retry capsule before executing the original frozen worker."""
import argparse
import json
from pathlib import Path
import platform
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from part_ev_rts_eval_recovery import protocol as P,submission as S


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('dispatch','review','evaluate','report'),required=True)
    parser.add_argument('--output',type=Path,required=True);a=parser.parse_args(argv)
    if platform.system()!='Linux' or platform.machine()!='aarch64':raise ValueError('Tigris ARM only')
    launch=P.load(a.output)
    if ROOT!=a.output/'source' or Path(sys.executable).resolve()!=Path(launch['python']).resolve():raise ValueError('Use frozen controller and original interpreter')
    current=P.inspect(launch['campaign']);P.verify_evidence(launch,current)
    if a.phase=='dispatch':print(json.dumps(S.dispatch(a.output,launch),indent=2));return 0
    if a.phase=='review':print(json.dumps(current,indent=2));return 0
    if a.phase not in launch['phases'] or P.read(S.owner_path(launch))!=S.owner(launch):raise ValueError('Wrong recovery owner/phase')
    original=Path(launch['campaign'])
    # A cold process runs the existing hash-checked original worker. It retains
    # its original environment, model, selection, prediction checks and deadline.
    import os
    os.execv('/usr/bin/bash',['bash',str(original/'source/sbatch/run_part_ev_rts_tigris.sh'),str(original),a.phase])


if __name__=='__main__':raise SystemExit(main())
