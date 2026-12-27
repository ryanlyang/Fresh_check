#!/usr/bin/env python3
"""Read-only prerequisite in a cold interpreter; no submission or source mutation."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--diagnostic', required=True, type=Path)
    p.add_argument('--derivative-report', required=True, type=Path)
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('_fp32_core_readiness', root / 'part_ev_reciprocal_fp32_core/readiness.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    I = helper.module('_fp32_readiness_archive_bootstrap', root / 'scripts/investigate_part_ev_reciprocal_core_derivatives.py')
    req = I.A.authenticate_source(args.diagnostic)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    if Path(sys.executable).resolve() != Path(req['python']).resolve(strict=True):
        return subprocess.run([req['python'], '-B', str(Path(__file__).resolve()),
            *(sys.argv[1:] if argv is None else argv)], env=env, check=False).returncode
    os.environ.update({k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONNOUSERSITE', 'PYTHONDONTWRITEBYTECODE')})
    result = helper.run(args.diagnostic, args.derivative_report)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
