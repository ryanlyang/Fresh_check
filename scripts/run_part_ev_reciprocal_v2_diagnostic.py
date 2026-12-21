#!/usr/bin/env python3
"""Run only the independent reciprocal-v2 numerical diagnostic."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_reciprocal_refinement_v2.diagnostic import main
if __name__=='__main__':raise SystemExit(main())
