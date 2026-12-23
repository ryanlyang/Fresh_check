"""Read-only saved-proof analysis. This is not an admission-policy implementation."""
import argparse
from functools import lru_cache
import hashlib
import inspect
from itertools import permutations
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from part_ev_native_geometry import scalar as S

PACKAGES=('part_ev_measurement_axial_sporc','part_ev_reciprocal_refinement_v2_sporc',
    'part_ev_sparse_code_sporc','part_ev_mixed_orthogonal_sporc')


@lru_cache(maxsize=65536)
def mass_options(left,right):
    """Exact FP32 rounding of materialized squares and all three-term sum orders.

    This tests the declared eager expression only, not an arbitrary FMA kernel.
    The one-step log enclosure is the existing declared empirical primitive
    allowance, not a universal CUDA accuracy guarantee or production authority.
    """
    if len(left)!=4 or len(right)!=4 or any(not math.isfinite(x) or S.value(S.bits(x))!=x
            for x in (*left,*right)):raise ValueError('Finite binary32 four-vectors required')
    total=[S.rn(S.exact(a)+S.exact(b)) for a,b in zip(left,right)]
    squares=[S.rn(S.exact(x)**2) for x in total];values=set()
    for i,j,k in permutations(range(3)):
        spatial=S.rn(S.exact(S.rn(S.exact(squares[i])+S.exact(squares[j])))+S.exact(squares[k]))
        values.add(S.rn(S.exact(squares[3])-S.exact(spatial)))
    floor=S.value(S.bits(1e-8))
    return tuple((m,*S.transcend(S.exact(max(m,floor)),'ln',1)) for m in sorted(values))


def review_case(row):
    mismatches=[];legacy_failures=0;worst=0.
    for pair in row['pairs']:
        actual=pair['saved'];reference=pair['cpu_fp32']
        if not math.isfinite(actual) or not math.isfinite(reference):raise ValueError('Finite native log mass required')
        ratio=abs(actual-reference)/(2e-6+2e-5*abs(reference));worst=max(worst,ratio)
        legacy_failures+=ratio>1
        options=mass_options(tuple(pair['left']),tuple(pair['right']))
        if not any(lo<=actual<=hi for _,lo,hi in options):
            mismatches.append(dict(pair=pair['index'],saved=actual,options=options))
    return dict(case=row['case'],rank=row['rank'],pairs=len(row['pairs']),
        legacy_direct_failures=legacy_failures,maximum_legacy_ratio=worst,
        finite_program_matches=not mismatches,unmatched_pairs=len(mismatches),examples=mismatches[:8])


# A fresh subprocess loads each archived source. It never imports this checkout
# into that namespace, constructs a classifier, or opens a JetClass data file.
READER=r'''
import hashlib,inspect,json,sys
from importlib import import_module
from pathlib import Path
r=Path(sys.argv[2]).resolve();sys.path.insert(0,str(r/'source'))
import torch
torch.set_num_threads(2)
c=import_module(sys.argv[1]+'.context').context();P=c.protocol
source=P.verify_snapshot(r);b=P.checked(r/'benchmark.json')
V=c.source('verification');Q=c.source('packets')
from weaver.nn.model import ParticleTransformer as N
native={n:hashlib.sha256(inspect.getsource(getattr(N,n)).encode()).hexdigest()
        for n in ('to_m2','pairwise_lv_fts')}
records=[]
proofs=b['checks']['independent']
assert len(proofs)==2 and {p['rank'] for p in proofs}=={0,1}
for proof in proofs:
    raw=Q.load(r/proof['root'],proof['checks']['failures']['packet'])
    for name,x in V.fixtures.structural_cases().items():
        v=x[2];g=raw[name]['geometry']
        if isinstance(g,(tuple,list)):
            e=V.PairEncoder.geometry(v,x[3][:,0]);a=g[0][:,3];expected=e[0][:,3]
            assert g[2]==e[2] and len(g[1])==len(e[1])==3
            assert all(torch.equal(z,y) for z,y in zip(g[1],e[1]))
            batch,i,j=g[1]
        else:
            e=V.geometry(v);a=g[:,3].flatten();expected=e[:,3].flatten()
            ii,jj=torch.tril_indices(v.shape[-1],v.shape[-1])
            batch=torch.arange(len(v)).repeat_interleave(len(ii));i=ii.repeat(len(v));j=jj.repeat(len(v))
        left=v[batch,:,i];right=v[batch,:,j]
        assert len(a)==len(left)==len(right)==len(expected) and bool(left.isfinite().all()) and bool(right.isfinite().all())
        records.append(dict(case=name,rank=proof['rank'],pairs=[dict(index=[int(batch[k]),int(i[k]),int(j[k])],
            left=left[k].tolist(),right=right[k].tolist(),saved=float(a[k]),cpu_fp32=float(expected[k])) for k in range(len(a))]))
print(json.dumps(dict(source_sha256=source,job_id=b['job_id'],native_sources=native,records=records),allow_nan=False))
'''


def review_run(package,path):
    if package not in PACKAGES:raise ValueError('Declared archived SPORC package required')
    root=Path(path).resolve(strict=True)
    result=subprocess.run([sys.executable,'-B','-c',READER,package,str(root)],cwd=root,
        capture_output=True,text=True,check=False)
    if result.returncode:raise ValueError('Archived read-only extraction failed:\n'+result.stderr[-12000:])
    try:raw=json.loads(result.stdout)
    except ValueError as error:raise ValueError('Expected only one archived numerical JSON result') from error
    from weaver.nn.model import ParticleTransformer as N
    expected={n:hashlib.sha256(inspect.getsource(getattr(N,n)).encode()).hexdigest()
        for n in ('to_m2','pairwise_lv_fts')}
    if raw['native_sources']!=expected:raise ValueError('Native eager mass expression changed')
    cases=[review_case(row) for row in raw['records']]
    return dict(package=package,output=str(root),source_sha256=raw['source_sha256'],job_id=raw['job_id'],
        native_sources=expected,cases=cases,finite_program_matches=all(c['finite_program_matches'] for c in cases))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='append',required=True,metavar='PACKAGE=ARCHIVED_RUN')
    args=parser.parse_args(argv);rows=[]
    for argument in args.run:
        package,separator,path=argument.partition('=')
        if not separator:parser.error('--run requires PACKAGE=ARCHIVED_RUN')
        rows.append(review_run(package,path))
    print(json.dumps(dict(schema='native_structural_mass_review_v1',complete=True,
        authorizes_training=False,changes_existing_admission=False,
        arithmetic='exact_binary32_materialized_squares_all_three_term_reduction_orders',
        log_allowance='existing_declared_one_representable_step_empirical_not_universal',runs=rows),indent=2,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
