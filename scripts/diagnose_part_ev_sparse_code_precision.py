#!/usr/bin/env python3
"""Matched synthetic sparse/native precision diagnostic. Never trains or admits."""
from contextlib import contextmanager, nullcontext
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'sparse_native_precision_diagnostic_v1'
CASES = ((3, 618), (7, 1770), (128, 4291))
ARMS = ('candidate', 'control')
ROLES = ('fp16', 'fp32', 'fp64')
TARGET = 'mod.pair_embed.reference.embed.heads.0.0.weight'
FAILED_FILE = 'probes/gradients/n3_s618.pt'
RAW_LIMIT = 512 * 2**20
PACKET_LIMIT = 96 * 2**20


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b''): h.update(chunk)
    return h.hexdigest()


def digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    def unique(items):
        out = {}
        for key, value in items:
            if key in out: raise ValueError('Duplicate JSON key')
            out[key] = value
        return out
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique)


def checked(path):
    row = read(path)
    if row.get('content_hash') != digest({k: v for k, v in row.items() if k != 'content_hash'}):
        raise ValueError('Changed JSON authority: ' + str(path))
    return row


def no_links(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)): raise ValueError('Symlink path forbidden')
    return path.resolve()


def owned(root, name):
    p = PurePosixPath(name)
    if not name or '\\' in name or ':' in name or '\n' in name or p.is_absolute() or '..' in p.parts:
        raise ValueError('Invalid owned relative path')
    root = no_links(root); target = no_links(root.joinpath(*p.parts))
    if not target.is_relative_to(root): raise ValueError('Owned path escape')
    return target


def source_inventory(source):
    source = no_links(source); result = {}
    for p in sorted(source.rglob('*')):
        if p.is_symlink(): raise ValueError('Source symlink forbidden')
        if p.is_file(): result[p.relative_to(source).as_posix()] = sha(p)
    if not result: raise ValueError('Empty source snapshot')
    return result


def authenticate(campaign):
    campaign = no_links(campaign)
    manifest = read(campaign / 'source_manifest.json')
    if any(PurePosixPath(name).suffix not in ('.py','.md','.yaml','.sh') for name in manifest):
        raise ValueError('Original source must contain source/configuration only')
    if source_inventory(campaign / 'source') != manifest: raise ValueError('Original source manifest mismatch')
    launch, prepared = checked(campaign / 'launch.json'), checked(campaign / 'campaign.json')
    if (launch.get('schema') != 'part_ev_sparse_code_v2' or prepared.get('schema') != launch['schema']
            or launch.get('source_sha256') != digest(manifest) or prepared.get('source_sha256') != digest(manifest)
            or prepared.get('launch_sha256') != launch['content_hash']
            or prepared.get('science_sha256') != launch.get('science_sha256')
            or launch.get('output') != str(campaign) or prepared.get('authorizes_training') is not False):
        raise ValueError('Prepared scientific-v2 campaign authority required')
    index = checked(campaign / 'owned_write_index.json'); ref = index['files'][FAILED_FILE]
    verify_ref(campaign, ref)
    if ref['file'] != FAILED_FILE or ref['bytes'] > 48 * 2**20: raise ValueError('Bounded original failed fixture required')
    return dict(campaign=str(campaign), source_manifest=manifest, launch=launch, prepared=prepared,
                failed_ref=ref, launch_sha256=sha(campaign / 'launch.json'),
                prepared_sha256=sha(campaign / 'campaign.json'), manifest_sha256=sha(campaign / 'source_manifest.json'))


def verify_ref(root, ref):
    if set(ref) != {'file', 'sha256', 'bytes'}: raise ValueError('Artifact reference fields')
    path = owned(root, ref['file'])
    if path.stat().st_size != ref['bytes'] or sha(path) != ref['sha256']: raise ValueError('Changed raw artifact')
    return path


def write_json(path, row):
    path = no_links(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): raise FileExistsError('Refuse overwrite: ' + str(path))
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(row, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    sync_directory(path.parent)


def sync_directory(path):
    if os.name!='nt':
        fd=os.open(str(path),os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)


def modules(source, manifest_sha=None):
    source = no_links(source); manifest = source.parent / 'source_manifest.json'
    if manifest_sha is not None:
        if sha(manifest) != manifest_sha or source_inventory(source) != read(manifest): raise ValueError('Diagnostic frozen source changed')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    for name, module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_', 'part_layerwise_')) and getattr(module, '__file__', None):
            if not Path(module.__file__).resolve().is_relative_to(source): raise ValueError('Project already imported from another source')
    package = 'part_ev_sparse_code.'
    cfg, models, verify, packets = [importlib.import_module(package + n) for n in ('config', 'model', 'verification', 'packets')]
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None):
            if not Path(module.__file__).resolve().is_relative_to(source):raise ValueError('Imported project dependency escaped frozen source')
    if (cfg.SCIENCE['version'] != 'competitive_sparse_code_state_ev_v2'
            or cfg.AMP_GRADIENT_POLICY['fp16_probe_loss_scale'] != 256
            or tuple(map(tuple, cfg.AMP_GRADIENT_POLICY['gradient_cases'])) != CASES
            or (cfg.PARITY['amp_gradient_rtol'], cfg.PARITY['amp_gradient_atol']) != (.01, .001)):
        raise ValueError('Frozen scientific-v2 diagnostic definition differs')
    return cfg, models, verify, packets


def verify_diagnostic_files(output):
    expected={'diagnose.py','worker.sh','request.json','source_manifest.json','original_launch.json','original_campaign.json','original_failed_fixture.pt'}
    lines=(output/'diagnostic.sha256').read_text().splitlines();seen=set()
    for line in lines:
        h,name=line.split('  ',1)
        if name not in expected or name in seen or sha(owned(output,name))!=h:raise ValueError('Frozen diagnostic files changed')
        seen.add(name)
    if seen!=expected:raise ValueError('Incomplete diagnostic file manifest')


def compare(a, b, *, amp):
    import torch
    row = dict(passed=False, rtol=.01 if amp else 2e-4, atol=.001 if amp else 2e-5,
               rule='tensor_L2' if amp else 'componentwise')
    if a is None or b is None: return dict(row, reason='missing_gradient')
    if a.shape != b.shape or not a.numel(): return dict(row, reason='shape_or_empty')
    x, y = a.detach().double(), b.detach().double()
    if not bool(x.isfinite().all() & y.isfinite().all()): return dict(row, reason='nonfinite')
    error = x - y; ref = float(y.norm()); l2 = float(error.norm())
    limit = row['atol'] + row['rtol'] * ref
    ratio = l2 / limit if amp else float((error.abs() / (row['atol'] + row['rtol'] * y.abs())).max())
    return dict(row, passed=ratio <= 1, elements=x.numel(), maximum_tolerance_ratio=ratio,
                l2_error=l2, reference_l2=ref, allowed_l2=limit if amp else None, max_abs_error=float(error.abs().max()))


def gradient_report(actual, reference, units, *, amp):
    if actual.keys() != reference.keys(): raise ValueError('Gradient inventory changed between roles')
    rows = {}
    for name, value in actual.items():
        other = units(name, reference[name])
        for key, x in units(name, value).items(): rows[key] = compare(x, other[key], amp=amp)
    failed = [name for name, row in rows.items() if not row['passed']]
    finite = [(name, row['maximum_tolerance_ratio']) for name, row in rows.items() if 'maximum_tolerance_ratio' in row]
    worst = max(finite, key=lambda x: x[1]) if finite else None
    return dict(units=rows, unit_count=len(rows), failed_units=failed, failed_count=len(failed), worst=worst)


def discrepancy(a, b):
    import torch
    if a.shape != b.shape: return dict(reason='different_shape')
    x, y = a.double(), b.double()
    if not bool(x.isfinite().all() & y.isfinite().all()): return dict(reason='nonfinite')
    return dict(error_l2=float((x-y).norm()), reference_l2=float(y.norm()), max_abs_error=float((x-y).abs().max()))


@contextmanager
def trace(model, scale):
    """Detached observation hooks only; no output replacement or modified backward."""
    import torch
    rows, handles, tensor_hooks = {}, [], []
    selected = {'embedding_output': model.mod.embed,
                'head0_conv': model.mod.pair_embed.reference.embed.heads[0][0],
                'head0_output': model.mod.pair_embed.reference.embed.heads[0]}
    for k, block in enumerate(model.mod.blocks):
        selected[f'block{k}_pre_ffn'] = block.pre_fc_norm
        selected[f'block{k}_output'] = block
    def capture(name, conv=False):
        def hook(module, args, output):
            if name in rows: raise ValueError('Duplicate trace publication')
            row = dict(output=output.detach().cpu().clone()); rows[name] = row
            if conv: row['input'] = args[0].detach().cpu().clone()
            if output.requires_grad:
                def backward(g): row['cotangent'] = g.detach().cpu().to(dtype=torch.float64 if g.dtype==torch.float64 else torch.float32).clone()/scale
                tensor_hooks.append(output.register_hook(backward))
        return hook
    try:
        for name, module in selected.items(): handles.append(module.register_forward_hook(capture(name, name=='head0_conv')))
        def bias_hook(module, args):
            bias = module._bias
            row = dict(output=bias.detach().cpu().clone()); rows['head0_attention_bias'] = row
            def backward(g): row['cotangent'] = g.detach().cpu().to(dtype=torch.float64 if g.dtype==torch.float64 else torch.float32).clone()/scale
            tensor_hooks.append(bias.register_hook(backward))
        handles.append(model.mod.blocks[0].attn.register_forward_pre_hook(bias_hook))
        yield rows
    finally:
        for h in (*handles, *tensor_hooks): h.remove()


def conv_vjp(x, g):
    import torch
    return torch.einsum('bot,bit->oi', g.double(), x.double()).unsqueeze(-1)


def decomposition(actual, reference):
    import torch
    a, b = actual['traces']['head0_conv'], reference['traces']['head0_conv']
    x, y, g, h = a['input'].double(), b['input'].double(), a['cotangent'].double(), b['cotangent'].double()
    wa, wb = actual['gradients'][TARGET].double(), reference['gradients'][TARGET].double()
    if not all(bool(t.isfinite().all()) for t in (x,y,g,h,wa,wb)):return dict(reason='nonfinite_operands')
    activation = conv_vjp(x-y, g)
    cotangent = conv_vjp(y, g-h)
    local = (wa-conv_vjp(x,g))-(wb-conv_vjp(y,h))
    residual = wa-wb-activation-cotangent-local
    return dict(activation_term_l2=float(activation.norm()), cotangent_term_l2=float(cotangent.norm()),
                local_backward_term_l2=float(local.norm()), total_error_l2=float((wa-wb).norm()),
                identity_residual_l2=float(residual.norm()),
                component_inner_products=dict(activation_cotangent=float((activation*cotangent).sum()),
                    activation_local=float((activation*local).sum()), cotangent_local=float((cotangent*local).sum())),
                note='Exact algebraic decomposition of captured 1x1 Conv VJP. Terms can cancel; not independent causal percentages.')


def summarize_packet(raw, units):
    expected = 293 if raw['arm']=='candidate' else 285
    if set(raw['roles']) != set(ROLES): raise ValueError('All precision roles required')
    for role in ROLES:
        r = raw['roles'][role]
        if len(r['gradients']) != expected or len(r['scaled_gradients']) != expected: raise ValueError('All named master gradients required')
        scale = 256. if role=='fp16' else 1.
        if r['scale'] != scale: raise ValueError('Fixed diagnostic scale changed')
        import torch
        expected_dtype=torch.float64 if role=='fp64' else torch.float32
        if any(g.dtype!=expected_dtype for g in r['gradients'].values()):raise ValueError('Master gradient precision differs')
        if r['traces']['head0_conv']['output'].dtype!=(torch.float16 if role=='fp16' else expected_dtype):raise ValueError('Actual pair Conv precision differs')
        for name, g in r['gradients'].items():
            if not torch.allclose(g,r['scaled_gradients'][name]/scale,rtol=0,atol=0,equal_nan=True): raise ValueError('Incorrect exact probe unscale')
    result = {}
    for a,b in (('fp32','fp64'),('fp16','fp32'),('fp16','fp64')):
        x,y=raw['roles'][a],raw['roles'][b]
        grad=gradient_report(x['gradients'],y['gradients'],units,amp=a=='fp16')
        if grad['unit_count'] != (467 if raw['arm']=='candidate' else 443): raise ValueError('Complete tensor/head/QKV/step unit coverage')
        result[a+'_vs_'+b]=dict(gradients=grad,head0_decomposition=decomposition(x,y),
            logits=discrepancy(x['logits'],y['logits']),
            traces={name:{field:discrepancy(value,y['traces'][name][field]) for field,value in row.items()}
                    for name,row in x['traces'].items()})
    return result


def summarize_fidelity(raw,units):
    import torch
    if (raw['n'],raw['seed'])!=(3,618):
        if raw.get('trace_fidelity'):raise ValueError('Unexpected fidelity fixture')
        return None
    if set(raw.get('trace_fidelity',{}))!=set(ROLES):raise ValueError('All traced/plain fidelity roles required')
    result={}
    for role,plain in raw['trace_fidelity'].items():
        observed=raw['roles'][role]
        if plain['traces']:raise ValueError('Plain execution was instrumented')
        comparison=gradient_report(observed['gradients'],plain['gradients'],units,amp=role=='fp16')
        nonfinite=[name for name,r in comparison['units'].items() if r.get('reason')=='nonfinite']
        result[role]=dict(gradient_comparison=comparison,
            logits_exact=torch.equal(observed['logits'],plain['logits']),
            gradients_exact=all(torch.equal(g,plain['gradients'][name]) for name,g in observed['gradients'].items()),
            nonfinite_units=nonfinite,numerical_fidelity_assessable=not nonfinite)
        # A nonfinite gradient is already a failed numerical observation, not
        # evidence that the hooks caused it. Retain it and inspect later cases.
        if any(not r['passed'] and r.get('reason')!='nonfinite' for r in comparison['units'].values()):
            raise ValueError('Tracing changed gradients beyond the frozen comparison bound')
    return result


def retained_initialization(models,seed):
    import torch
    a=models.nonzero_clone(models.build_model('candidate',trim=False,checkpointed=False),seed).state_dict()
    b=models.nonzero_clone(models.build_model('control',trim=False,checkpointed=False),seed).state_dict()
    common=sorted(a.keys()&b.keys())
    if any(not torch.equal(a[k],b[k]) for k in common):raise ValueError('Retained native candidate/control initialization differs')
    for i in range(8):
        if not torch.equal(a[f'mod.blocks.{i}.coding.raw_dictionary'],b[f'mod.blocks.{i}.fc1.weight']):raise ValueError('Initial dictionary/native analysis mismatch')
    return dict(common_tensors=len(common),mapped_dictionaries=8,exact=True)


def run_role(models, verify, arm, n, seed, role, values, geometry, device, *, instrument=True):
    import torch
    model = models.nonzero_clone(models.build_model(arm,trim=False,checkpointed=False),seed).eval()
    initial = verify.weights(model)
    initial_sha = state_hash(initial)
    model = model.to(device)
    if role=='fp64': model=model.double()
    xs=[v.detach().to(device=device,dtype=torch.bool if k==3 else torch.float64 if role=='fp64' else torch.float32).clone() for k,v in enumerate(values)]
    # Match the original probe exactly: public inputs do not request gradients.
    scale=256. if role=='fp16' else 1.
    before={name:b.detach().cpu().clone() for name,b in model.named_buffers()}
    native=model.mod.use_amp; model.mod.use_amp=role=='fp16' and device.type=='cuda'
    start=time.monotonic()
    try:
        with trace(model,scale) if instrument else nullcontext({}) as observed:
            with verify.fixed_geometry(model,geometry),torch.autocast(device.type,dtype=torch.float16,enabled=role=='fp16'):
                logits=model(*xs)
                loss=(logits*torch.arange(1,11,device=device,dtype=torch.float64 if role=='fp64' else torch.float32)/10).sum()
            (loss*scale).backward()
        if device.type=='cuda':torch.cuda.synchronize(device)
        scaled={name:p.grad.detach().cpu().clone() if p.grad is not None else None for name,p in model.named_parameters()}
        if any(g is None for g in scaled.values()):raise ValueError('Missing named gradient')
        if any(not torch.equal(b.detach().cpu(),before[name]) for name,b in model.named_buffers()):raise ValueError('Diagnostic mutated frozen BN buffers')
        after=verify.weights(model)
        if any(not torch.equal(v,after[k].to(v.dtype)) for k,v in initial.items()):raise ValueError('Diagnostic mutated parameters/buffers')
        row=dict(logits=logits.detach().cpu(),gradients=scaled if scale==1 else {k:g/scale for k,g in scaled.items()},scaled_gradients=scaled,
            scale=scale,traces=observed,
            initial_parameter_sha256=initial_sha,seconds=time.monotonic()-start,
            parameter_count=sum(p.numel() for p in model.parameters()),tensor_count=len(scaled))
        return row
    finally:
        model.mod.use_amp=native


def state_hash(state):
    h=hashlib.sha256()
    for name,v in state.items():
        a=v.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()


def save_packet(output, name, raw):
    import torch
    path=owned(output,name);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError('Diagnostic raw packet exists')
    temporary=path.with_suffix('.tmp')
    try:
        with temporary.open('xb') as stream:torch.save(raw,stream);stream.flush();os.fsync(stream.fileno())
        if temporary.stat().st_size>PACKET_LIMIT:raise ValueError('Diagnostic packet exceeds96MiB')
        used=sum(p.stat().st_size for p in (output/'raw').glob('*.pt'))
        if used+temporary.stat().st_size>RAW_LIMIT:raise ValueError('Diagnostic raw evidence exceeds512MiB')
        os.replace(temporary,path)
        sync_directory(path.parent)
    finally:
        if temporary.exists():temporary.unlink()
    return dict(file=name,sha256=sha(path),bytes=path.stat().st_size)


@contextmanager
def backend(torch,threads):
    previous=(torch.get_num_threads(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,torch.backends.cudnn.benchmark)
    try:
        torch.set_num_threads(threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not True:raise ValueError('Native reduced-precision reduction policy changed')
        yield
    finally:
        torch.set_num_threads(previous[0]);torch.backends.cuda.matmul.allow_tf32=previous[1];torch.backends.cudnn.allow_tf32=previous[2];torch.backends.cudnn.benchmark=previous[3]


def execute(source,output,*,device_name='cpu',manifest_sha=None,case_bank=CASES):
    import torch
    cfg,models,verify,packets=modules(source,manifest_sha)
    output=no_links(output)
    if any(p.casefold() in ('checkpoints','source') for p in output.parts) or output.is_relative_to(no_links(source)):
        raise ValueError('Diagnostic output must be outside campaigns and model source')
    if (output/'request.json').exists():
        verify_diagnostic_files(output)
        request=checked(output/'request.json');original=checked(output/'original_campaign.json');launch=checked(output/'original_launch.json')
        if (request['science_sha256']!=cfg.science_hash() or original['source_sha256']!=digest(read(output/'source_manifest.json'))
                or sha(output/'original_failed_fixture.pt')!=request['original_failure']['sha256']):raise ValueError('Diagnostic authority/science differs')
        protocol=importlib.import_module('part_ev_sparse_code.protocol')
        if original['environment']!=protocol.runtime_environment():raise ValueError('Original installed environment/native sources changed')
        if device_name=='cuda' and Path(sys.executable).resolve()!=Path(launch['python']).resolve():raise ValueError('Original Tigris interpreter required')
    elif device_name=='cuda':raise ValueError('Actual CUDA diagnostic requires an authenticated frozen diagnostic request')
    if (output/'report.json').exists():raise FileExistsError('Diagnostic report exists')
    device=torch.device(device_name)
    if device.type=='cuda':
        if platform.system()!='Linux' or platform.machine()!='aarch64' or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('One Tigris GH200 required')
        torch.cuda.set_device(0)
        if 'GH200' not in torch.cuda.get_device_name(0):raise ValueError('Wrong GPU')
        if (os.environ.get('SLURM_JOB_NAME')!='evsparsecode_precision_diag'
                or os.environ.get('SLURM_JOB_PARTITION')!='tigris'
                or not os.environ.get('SLURM_JOB_ID','').isdigit()):raise ValueError('Use the independent queued diagnostic allocation')
    report=dict(schema=SCHEMA,diagnostic_only=True,authorizes_training=False,admission_eligible=False,complete=False,
        execution='actual_cuda_GH200' if device.type=='cuda' else 'CPU_FP16_diagnostic_not_GPU_evidence',
        source_manifest_sha256=manifest_sha,science_sha256=cfg.science_hash(),case_bank=[list(c) for c in case_bank],
        policy=dict(objective='sum(logits*arange(1,11)/10)',fp16_backward_scale=256.,reference_backward_scale=1.,
                    optimizer_steps=0,training_data_events=0,dropout=False,BN='eval_frozen',trimming=False,
                    checkpointed=False,seed=101,State_clone='private_seed_case_plus9000',amp_rtol=.01,amp_atol=.001),
        runtime=dict(torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),machine=platform.machine(),
            gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,visible_gpus=torch.cuda.device_count() if device.type=='cuda' else 0,
            cudnn_enabled=torch.backends.cudnn.enabled,cudnn_deterministic=torch.backends.cudnn.deterministic,
            job_id=os.environ.get('SLURM_JOB_ID'),job_name=os.environ.get('SLURM_JOB_NAME'),partition=os.environ.get('SLURM_JOB_PARTITION'),
            batch=2,threads=4,tf32=False,cudnn_benchmark=False,fp16_reduced_precision_reduction=True),cases=[])
    started=time.monotonic()
    failed=None
    original=output/'original_failed_fixture.pt'
    if original.exists():failed=torch.load(original,map_location='cpu',weights_only=False)
    try:
        with backend(torch,4):
            for n,seed in case_bank:
                initial_match=retained_initialization(models,seed)
                raw=verify.fixtures.batch(2,n,seed=seed);values=verify.values(raw,torch.device('cpu'))
                geo=verify.geometry(verify.values(raw,device)[2]).cpu();origin='current_native_geometry'
                if failed is not None and (n,seed)==(3,618):
                    if any(not torch.equal(a,b) for a,b in zip(values,failed['inputs'])):raise ValueError('Original failed fixture input mismatch')
                    geo=failed['geometry'];origin='authenticated_original_failed_geometry'
                    report['original_failure']=failed.get('failure')
                for arm in ARMS:
                    data=dict(arm=arm,n=n,seed=seed,inputs=values,geometry=geo,geometry_origin=origin,roles={},initial_match=initial_match)
                    for role in ROLES:data['roles'][role]=run_role(models,verify,arm,n,seed,role,values,geo,device)
                    if (n,seed)==(3,618):
                        data['trace_fidelity']={role:run_role(models,verify,arm,n,seed,role,values,geo,device,instrument=False) for role in ROLES}
                    if len({r['initial_parameter_sha256'] for r in data['roles'].values()})!=1:raise ValueError('Different master initialization across precision roles')
                    summary=summarize_packet(data,packets.gradient_units)
                    fidelity=summarize_fidelity(data,packets.gradient_units)
                    if failed is not None and (n,seed,arm)==(3,618,'candidate'):
                        summary['replay_vs_original']={role:gradient_report(data['roles'][role]['gradients'],failed['gradients'][role],packets.gradient_units,amp=role=='fp16') for role in ROLES}
                    ref=save_packet(output,f'raw/{arm}_n{n}_s{seed}.pt',data)
                    report['cases'].append(dict(arm=arm,n=n,seed=seed,packet=ref,comparisons=summary,trace_fidelity=fidelity))
                    print(json.dumps(dict(stage='diagnostic_case',arm=arm,n=n,seed=seed,
                        failures={k:v['gradients']['failed_count'] for k,v in summary.items() if k!='replay_vs_original'})),flush=True)
        report['complete']=True
    except BaseException as error:
        report['error']=type(error).__name__+': '+str(error)
        raise
    finally:
        report['seconds']=time.monotonic()-started
        write_json(output/'report.json',dict(report,content_hash=digest(report)))
    return report


def _review(output):
    import torch
    output=no_links(output);row=checked(output/'report.json')
    verify_diagnostic_files(output)
    if (row.get('schema')!=SCHEMA or row.get('diagnostic_only') is not True or row.get('authorizes_training') is not False
            or row.get('admission_eligible') is not False or row.get('complete') is not True):raise ValueError('Incomplete/non-diagnostic report')
    _,models,verify,packets=modules(output/'source',row['source_manifest_sha256'])
    if row['case_bank']!=[list(c) for c in CASES] or [(r['n'],r['seed'],r['arm']) for r in row['cases']]!=[(n,s,a) for n,s in CASES for a in ARMS]:raise ValueError('Complete matched case bank required')
    result=[]
    original=torch.load(output/'original_failed_fixture.pt',map_location='cpu',weights_only=False)
    for item in row['cases']:
        raw=torch.load(verify_ref(output,item['packet']),map_location='cpu',weights_only=False)
        if (raw['n'],raw['seed'],raw['arm'])!=(item['n'],item['seed'],item['arm']):raise ValueError('Raw case identity differs')
        expected=verify.values(verify.fixtures.batch(2,item['n'],seed=item['seed']),torch.device('cpu'))
        if any(not torch.equal(a,b) for a,b in zip(raw['inputs'],expected)):raise ValueError('Synthetic fixture bytes differ')
        computed=summarize_packet(raw,packets.gradient_units)
        fidelity=summarize_fidelity(raw,packets.gradient_units)
        if digest(fidelity)!=digest(item['trace_fidelity']):raise ValueError('Trace fidelity does not reconstruct')
        reported={k:v for k,v in item['comparisons'].items() if k!='replay_vs_original'}
        if digest(computed)!=digest(reported):raise ValueError('Raw diagnostic comparisons do not reconstruct')
        replay=item['comparisons'].get('replay_vs_original')
        if (item['n'],item['seed'],item['arm'])==(3,618,'candidate'):
            expected_replay={role:gradient_report(raw['roles'][role]['gradients'],original['gradients'][role],packets.gradient_units,amp=role=='fp16') for role in ROLES}
            if digest(replay)!=digest(expected_replay):raise ValueError('Original-failure replay does not reconstruct')
        elif replay is not None:raise ValueError('Unexpected original-failure replay comparison')
        result.append(dict(arm=item['arm'],n=item['n'],seed=item['seed'],
            failures={k:v['gradients']['failed_count'] for k,v in computed.items()},
            worst={k:v['gradients']['worst'] for k,v in computed.items()},
            head0_fp16_vs_fp32=dict(parameter=computed['fp16_vs_fp32']['gradients']['units'][TARGET],
                                   decomposition=computed['fp16_vs_fp32']['head0_decomposition']),
            trace_fidelity_exact=all(v['logits_exact'] and v['gradients_exact'] for v in fidelity.values()) if fidelity else None))
    return dict(diagnostic_complete=True,authorizes_training=False,admission_eligible=False,cases=result)


def review(output):
    import torch
    with backend(torch,4):return _review(output)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('run','review'),required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--expected-manifest-sha256')
    args=parser.parse_args(argv)
    if args.mode=='review':os.environ['CUDA_VISIBLE_DEVICES']='';row=review(args.output)
    else:
        if args.source is None:parser.error('--source required for run')
        if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
        row=execute(args.source,args.output,device_name=args.device,manifest_sha=args.expected_manifest_sha256)
        row=dict(complete=row['complete'],diagnostic_only=True,authorizes_training=False,report=str(args.output/'report.json'))
    print(json.dumps(row,indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(main())
