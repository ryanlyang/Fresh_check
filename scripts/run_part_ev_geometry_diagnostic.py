#!/usr/bin/env python3
"""Run only the frozen geometry diagnostic; no training or scheduler interface."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_geometry_diagnostic.runner import main
if __name__=='__main__':raise SystemExit(main())
