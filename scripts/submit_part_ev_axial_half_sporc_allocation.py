from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_axial_half_sporc_allocation.cli import control
if __name__=='__main__':raise SystemExit(control())
