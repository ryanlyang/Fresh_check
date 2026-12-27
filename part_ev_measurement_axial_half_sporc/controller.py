"""Public benchmark-only controller; production scheduling is outside this request."""
import argparse
import sys
from part_ev_transformer_sporc import cli as shared

PACKAGE='part_ev_measurement_axial_half_sporc'
MODES=('plan','benchmark','review','status','reconcile','repair')
PHASES=('inspect','prepare','benchmark','summary','review','status','reconcile','repair')

def _allow(argv,flag,choices):
    parser=argparse.ArgumentParser(description='Fresh two-A100 axial half benchmark only',allow_abbrev=False)
    parser.add_argument(flag,required=True,choices=choices)
    parser.parse_known_args(argv)

def submit(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    _allow(argv,'--mode',MODES)
    return shared.submit(PACKAGE,argv)

def worker(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    _allow(argv,'--phase',PHASES)
    return shared.worker(PACKAGE,argv)
