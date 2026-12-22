#!/usr/bin/env python3
"""CPU-only independent coordinate qualification of already retained A100 packets."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']=''


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--diagnostic',type=Path,required=True)
    p.add_argument('--report',type=Path,help='Optional NEW report outside the archived diagnostic; never overwritten')
    a=p.parse_args(argv)
    if a.report is not None:
        if a.report.exists():raise FileExistsError('Fresh independent review report required')
        if a.report.resolve().is_relative_to(a.diagnostic.resolve()):raise ValueError('Do not modify the archived diagnostic')
        if not a.report.parent.is_dir():raise ValueError('Existing independent report directory required')
    import torch
    torch.set_num_threads(2)
    from part_ev_native_geometry.review import review
    row=review(a.diagnostic);data=json.dumps(row,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if len(data.encode())>2*2**20:raise ValueError('Bounded review report exceeded')
    if a.report is not None:
        with a.report.open('x',encoding='utf-8',newline='\n') as f:f.write(data);f.flush();os.fsync(f.fileno())
    summary={k:v for k,v in row.items() if k not in ('methods','verifier_sources')}
    summary['methods']={k:{n:v for n,v in r.items() if n not in ('records',)} for k,r in row['methods'].items()}
    print(json.dumps(summary,indent=2,allow_nan=False))
    return 0 if row['qualification_passed'] else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print(json.dumps(dict(complete=False,qualification_passed=False,authorizes_training=False,
            error=type(error).__name__+': '+str(error))),file=sys.stderr)
        raise
