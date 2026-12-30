from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from part_ev_reciprocal_v2_fp32_sporc_allocation.cli import control
if __name__=='__main__':raise SystemExit(control())
