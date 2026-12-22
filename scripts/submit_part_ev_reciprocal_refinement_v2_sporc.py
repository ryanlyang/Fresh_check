#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_transformer_sporc.cli import submit
if __name__=='__main__':raise SystemExit(submit('part_ev_reciprocal_refinement_v2_sporc'))
