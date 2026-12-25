from pathlib import Path
import argparse
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--phase',choices=('coordinator','timing','math','qualification','continuation'),default='coordinator')
    p.add_argument('--mode');p.add_argument('--repeat',type=int)
    a=p.parse_args()
    if a.phase=='coordinator':
        if a.mode is not None or a.repeat is not None:p.error('Child arguments on coordinator')
        from part_ev_axial_memory.coordinator import run
        run(a.output)
    else:
        from part_ev_axial_memory.worker import run
        run(a.output,a.phase,a.mode,a.repeat)
