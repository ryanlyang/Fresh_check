#!/usr/bin/env python3
"""CPU-only, order-independent analysis of authenticated saved core traces.

One standalone analyzer plus the existing frozen diagnostic are the complete
dependencies. The frozen reviewer still reconstructs all six banks and four
traces. This file changes no frozen computation, comparison or admission gate.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import importlib
import json
import os
from pathlib import Path,PurePosixPath
import subprocess
import sys

sys.dont_write_bytecode=True
SCHEMA='reciprocal_saved_trace_exact_operands_analysis_v1'
DIAGNOSTIC_SCHEMA='reciprocal_v2_a100_core_precision_investigation_v1'
REPORT_LIMIT=2*2**20
MAX_EVENTS=128
CAUTION=(
    'Exact matches identify the same numerical matrix problem, not the identity of an autograd node. '
    'Recorded CPU/GPU event indices are separate execution orders, not a shared causal order. '
    'Duplicate groups are unresolved. Unmatched operands do not establish an arithmetic cause. '
    'Saved CPU clones do not establish the original device strides or kernel algorithm. '
    'FP64 products of recorded rounded operands are descriptive references, not new error bounds '
    'or a higher-precision reference for the complete scalar derivative. '
    'Agreement in a matched subset does not qualify the complete program.')


def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(8*2**20),b''):h.update(part)
    return h.hexdigest()


def plain(path):
    p=Path(path).absolute()
    if any(v.is_symlink() for v in (p,*p.parents)):raise ValueError('Symlink artifact path forbidden')
    return p.resolve()


def read(path):
    def unique(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate metadata key')
            result[key]=value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON metadata')))


def checked(path):
    row=read(path)
    if not isinstance(row,dict) or row.get('content_hash')!=digest({k:v for k,v in row.items() if k!='content_hash'}):
        raise ValueError('Changed metadata: '+str(path))
    return row


def authenticate_source(directory):
    """Check code bytes before importing anything from the saved snapshot."""
    directory=plain(directory);req=checked(directory/'request.json');manifest=read(directory/'source_manifest.json')
    if (req.get('schema')!=DIAGNOSTIC_SCHEMA or req.get('output')!=str(directory)
        or not isinstance(manifest,dict) or not manifest or digest(manifest)!=req.get('source_sha256')):
        raise ValueError('Exact reciprocal core diagnostic source identity required')
    root=directory/'source';actual={};size=0
    for name in manifest:
        part=PurePosixPath(name)
        if (not name or str(part)!=name or part.is_absolute() or '..' in part.parts
            or any(c in name for c in ('\\',':','\n','\r'))):raise ValueError('Noncanonical source manifest path')
        path=plain(root.joinpath(*part.parts))
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('Missing frozen source file')
        size+=path.stat().st_size
        if size>256*2**20:raise ValueError('Original source budget exceeded')
        actual[name]=sha(path)
    files={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if any(p.is_symlink() for p in root.rglob('*')) or files!=set(manifest) or actual!=manifest:
        raise ValueError('Complete frozen source bytes changed')
    if not isinstance(req.get('python'),str) or not Path(req['python']).is_absolute():raise ValueError('Original absolute interpreter required')
    return req


def tensor_bytes(tensor):
    import torch
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def tensor_id(tensor):
    return dict(dtype=str(tensor.dtype),shape=list(tensor.shape),sha256=hashlib.sha256(tensor_bytes(tensor)).hexdigest())


def same_bits(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and tensor_bytes(a)==tensor_bytes(b)


def signature(row):
    return dict(op=row['op'],phase=row['phase'],a=dict(dtype=str(row['a'].dtype),shape=list(row['a'].shape)),
        b=dict(dtype=str(row['b'].dtype),shape=list(row['b'].shape)),out=dict(dtype=str(row['out'].dtype),shape=list(row['out'].shape)))


def validate_event(row):
    import torch
    if (not isinstance(row,dict) or set(row)!=set(('op','phase','a','b','out'))
        or row['op'] not in ('aten.mm.default','aten.bmm.default')
        or row['phase'] not in ('forward_and_internal_force_backward','outer_backward')):
        raise ValueError('Exact saved matrix event required')
    a,b,out=(row[k] for k in ('a','b','out'))
    if (any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or not t.numel()
            or not bool(t.isfinite().all()) for t in (a,b,out))
        or a.dtype!=b.dtype or a.dtype!=out.dtype or a.dtype not in (torch.float16,torch.float32)):
        raise ValueError('Finite CPU-loaded FP16/FP32 operands/output required')
    rank=2 if row['op']=='aten.mm.default' else 3
    if (a.ndim!=rank or b.ndim!=rank or out.ndim!=rank or a.shape[-1]!=b.shape[-2]
        or rank==3 and a.shape[0]!=b.shape[0]
        or list(out.shape)!=list(a.shape[:-1])+[b.shape[-1]]):raise ValueError('Matrix operator dimensions changed')


def wide_statistics(row):
    """Descriptive matrix-level reference, never a new acceptance threshold."""
    import torch
    with torch.no_grad():
        a,b,out=(row[k] for k in ('a','b','out'));wide=a.double()@b.double()
        delta=out.double()-wide;rounded=wide.to(out.dtype);tiny=torch.finfo(out.dtype).tiny
        return dict(max_abs_error_to_fp64_product=float(delta.abs().max()),l2_error_to_fp64_product=float(delta.norm()),
            differs_from_fp64_product_rounded=int((out!=rounded).sum()),
            nonzero_fp64_product_to_zero_output=int(((wide!=0)&(out==0)).sum()),
            input_subnormals=[int(((v.abs()>0)&(v.abs()<tiny)).sum()) for v in (a,b)])


def match_events(cpu,cuda):
    """Group exact operand problems; compare only unique one-to-one groups."""
    import torch
    if any(not isinstance(rows,list) or not 0<len(rows)<=MAX_EVENTS for rows in (cpu,cuda)):
        raise ValueError('Complete bounded nonempty event lists required')
    groups=defaultdict(lambda:dict(cpu=[],cuda=[]));events={}
    for role,rows in (('cpu',cpu),('cuda',cuda)):
        events[role]=[]
        for index,row in enumerate(rows):
            validate_event(row);sig=signature(row);aid,bid=tensor_id(row['a']),tensor_id(row['b'])
            key=digest(dict(signature=sig,a=aid,b=bid))
            groups[key][role].append(index)
            events[role].append(dict(index=index,signature=sig,operand_group_sha256=key,
                a=aid,b=bid,out=tensor_id(row['out']),wide_reference=wide_statistics(row)))
    records=[];counts=Counter();accounted={'cpu':[],'cuda':[]}
    for key,indices in sorted(groups.items()):
        members=[(role,i) for role in ('cpu','cuda') for i in indices[role]]
        first_role,first_index=members[0];first=(cpu if first_role=='cpu' else cuda)[first_index]
        # Digests are lookup aids. Confirm the complete bits before comparison.
        for role,index in members:
            row=(cpu if role=='cpu' else cuda)[index]
            if signature(row)!=signature(first) or not all(same_bits(row[k],first[k]) for k in ('a','b')):
                raise ValueError('Operand fingerprint bucket does not contain identical problems')
            accounted[role].append(index)
        record=dict(operand_group_sha256=key,signature=signature(first),cpu_indices=indices['cpu'],cuda_indices=indices['cuda'],
            output_variants={role:len({events[role][i]['out']['sha256'] for i in indices[role]}) for role in ('cpu','cuda')})
        if len(indices['cpu'])==len(indices['cuda'])==1:
            left,right=cpu[indices['cpu'][0]]['out'],cuda[indices['cuda'][0]]['out'];delta=left.double()-right.double()
            equal=same_bits(left,right)
            record.update(status='unique_exact_operand_pair',comparison=dict(bitwise_equal=equal,
                numerically_equal=bool(torch.equal(left,right)),l2_difference=float(delta.norm()),max_abs_difference=float(delta.abs().max())))
            counts['unique_pairs']+=1;counts['bitwise_equal_pairs' if equal else 'bitwise_different_pairs']+=1
        elif indices['cpu'] and indices['cuda']:
            record['status']='ambiguous_repeated_operands';counts['ambiguous_groups']+=1
            counts['ambiguous_cpu_events']+=len(indices['cpu']);counts['ambiguous_cuda_events']+=len(indices['cuda'])
        else:
            role='cpu' if indices['cpu'] else 'cuda';record['status']='unmatched_'+role
            counts['unmatched_'+role+'_events']+=len(indices[role])
        records.append(record)
    if any(sorted(accounted[role])!=list(range(len(rows))) for role,rows in (('cpu',cpu),('cuda',cuda))):
        raise ValueError('Incomplete/duplicate event accounting')
    names=('unique_pairs','bitwise_equal_pairs','bitwise_different_pairs','ambiguous_groups',
        'ambiguous_cpu_events','ambiguous_cuda_events','unmatched_cpu_events','unmatched_cuda_events')
    counts={name:counts[name] for name in names}
    return dict(cpu_events=len(cpu),cuda_events=len(cuda),counts=counts,
        comparison_scope='unique_exact_operand_subset' if counts['unique_pairs'] else 'no_unambiguous_comparisons',
        groups=records,events=events,interpretation=CAUTION)


def analyze_archive(directory,P,C,core,reviewed,*,reviewed_report_sha256):
    """Use frozen validators and independently rebuilt review; never producer green flags."""
    directory=plain(directory);req,_,_,_=P.load(directory);path=directory/'results/report.json'
    before=P.sha(path);report=P.checked(path)
    if before!=reviewed_report_sha256:raise ValueError('Analysis report differs from independently reviewed bytes')
    if (reviewed.get('schema')!=DIAGNOSTIC_SCHEMA or reviewed.get('complete') is not True
        or reviewed.get('source_sha256')!=req['source_sha256'] or reviewed['allocation']['job']!=report['job']
        or any(reviewed.get(k) is not False for k in ('authorizes_training','changes_admission','adopts_alternative'))):
        raise ValueError('Complete independently rebuilt frozen diagnostic review required')
    C.summary(report['raw']);traces=[];used=[]
    for row in report['raw']['traces']:
        packet=P.tensor_load(directory/'results',row['raw']);used.append(row['raw'])
        if packet['case']!=row['case'] or packet['reduction'] is not row['reduction']:raise ValueError('Trace packet identity changed')
        old=C.trace_checks(packet)  # Includes bitwise traced/untraced program parity.
        match=match_events(packet['cpu']['matrices'],packet['cuda']['matrices'])
        traces.append(dict(case=row['case'],reduction=row['reduction'],packet=row['raw'],
            original_positional_alignment=old['aligned_sequence'],analysis=match))
    persistent=[];index=core.NAMES.index('t_raw')
    for row in report['raw']['banks']:
        if tuple(row['case'])!=(65,4291,0.):continue
        packet=P.tensor_load(directory/'results',row['raw']);used.append(row['raw'])
        if (packet['case']!=row['case'] or packet['power']!=row['power'] or packet['reduction'] is not row['reduction']):
            raise ValueError('Persistent-case packet identity changed')
        checks=C.case_checks(core,packet);scale=2.**row['power']
        persistent.append(dict(case=row['case'],reduction=row['reduction'],power=row['power'],packet=row['raw'],
            t_raw={role:float(value['scaled_gradients'][index]/scale) for role,value in packet['roles'].items()},
            analytic_scalar=checks['analytic_scalar']['t_raw'],cpu_replay=checks['cpu_replay']['t_raw'],
            anchor_cpu_replay=checks['cpu_replay']['anchor']))
    if [(v['reduction'],v['power']) for v in persistent]!=[(r,p) for r in (True,False) for p in (-20,-19,-18)]:
        raise ValueError('All six persistent-case arms required')
    P.load(directory)
    if P.sha(path)!=before:raise ValueError('Diagnostic report changed during analysis')
    for ref in used:P.verify_ref(directory/'results',ref)
    return dict(schema=SCHEMA,analysis_complete=True,authorizes_training=False,changes_admission=False,adopts_alternative=False,
        diagnostic=str(directory),diagnostic_source_sha256=req['source_sha256'],request_sha256=req['content_hash'],
        diagnostic_report_sha256=before,analyzer_source_sha256=sha(Path(__file__)),allocation=reviewed['allocation'],
        independent_frozen_review_summary=reviewed['summary'],traces=traces,persistent_case=persistent,
        interpretation=CAUTION,higher_precision_derivative_reference='not_run; matrix-level FP64 products do not replace it')


def report_path(directory,name,request):
    target=plain(name)
    if (target.parent!=directory.parent or target.is_relative_to(directory)
        or target.is_relative_to(plain(request['original'])) or target.exists()):
        raise ValueError('Use a fresh report file immediately beside the diagnostic, outside all campaign inputs')
    return target


def write_report(path,row):
    sealed=dict(row,content_hash=digest(row));data=json.dumps(sealed,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if len(data.encode())>REPORT_LIMIT:raise ValueError('Bounded 2-MiB analysis report exceeded')
    with Path(path).open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())


def summary(row):
    return dict(schema=SCHEMA,analysis_complete=row['analysis_complete'],authorizes_training=False,changes_admission=False,
        adopts_alternative=False,allocation=row['allocation'],
        arm_failed_cases=[dict(reduction=v['reduction'],power=v['power'],cases=v['cases'],failed_cases=len(v['failures']))
            for v in row['independent_frozen_review_summary']['arms']],
        traces=[dict(case=v['case'],reduction=v['reduction'],original_positional_alignment=v['original_positional_alignment'],
            cpu_events=v['analysis']['cpu_events'],cuda_events=v['analysis']['cuda_events'],counts=v['analysis']['counts'],
            comparison_scope=v['analysis']['comparison_scope'],
            different_output_pairs=[dict(cpu_index=g['cpu_indices'][0],cuda_index=g['cuda_indices'][0],
                op=g['signature']['op'],phase=g['signature']['phase'],dtype=g['signature']['a']['dtype'],**g['comparison'])
                for g in v['analysis']['groups'] if g.get('comparison',{}).get('bitwise_equal') is False]) for v in row['traces']],
        persistent_case=[dict(reduction=v['reduction'],power=v['power'],t_raw=v['t_raw'],
            cpu_replay_t_raw_ratio=v['cpu_replay']['maximum_tolerance_ratio'],
            analytic_scalar_t_raw_ratio=v['analytic_scalar']['maximum_tolerance_ratio'],
            anchor_cpu_replay_ratio=v['anchor_cpu_replay']['maximum_tolerance_ratio']) for v in row['persistent_case']],
        higher_precision_derivative_reference=row['higher_precision_derivative_reference'],interpretation=CAUTION)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--diagnostic',required=True,type=Path);parser.add_argument('--report',type=Path)
    parser.add_argument('--expected-job');args=parser.parse_args(argv);directory=plain(args.diagnostic)
    req=authenticate_source(directory)
    target=report_path(directory,args.report,req) if args.report is not None else None
    python=Path(req['python']).resolve(strict=True)
    if Path(sys.executable).resolve()!=python:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
        return subprocess.run([req['python'],'-B',str(Path(__file__).resolve()),*(sys.argv[1:] if argv is None else argv)],env=env,check=False).returncode
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
    root=directory/'source';sys.path.insert(0,str(root))
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(root):raise ValueError('Project import escaped frozen diagnostic source')
    import torch
    torch.set_num_threads(2)
    P=importlib.import_module('part_ev_reciprocal_core_precision.protocol')
    C=importlib.import_module('part_ev_reciprocal_core_precision.compute')
    cli=importlib.import_module('part_ev_reciprocal_core_precision.cli')
    print('Reconstructing the authenticated six-arm diagnostic on CPU; no CUDA work or jobs.',file=sys.stderr,flush=True)
    reviewed_report_sha=P.sha(directory/'results/report.json');analyzer_sha=sha(Path(__file__))
    reviewed=cli.review(directory)
    if args.expected_job is not None and reviewed['allocation']['job']!=args.expected_job:raise ValueError('Unexpected diagnostic allocation')
    core=importlib.import_module('part_ev_reciprocal_refinement_v2.core_probe')
    row=analyze_archive(directory,P,C,core,reviewed,reviewed_report_sha256=reviewed_report_sha);authenticate_source(directory)
    if sha(Path(__file__))!=analyzer_sha:raise ValueError('Analyzer source changed during execution')
    if target is not None:write_report(target,row)
    print(json.dumps(dict(summary(row),report=None if target is None else str(target)),indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
