#!/usr/bin/env python3
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_measurement_axial_half_sporc.controller import worker
if __name__=='__main__':raise SystemExit(worker())
