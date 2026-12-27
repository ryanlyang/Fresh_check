#!/usr/bin/env python3
"""Manage the separate synthetic FP32-core investigation; no production modes."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part_ev_reciprocal_fp32_core.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
