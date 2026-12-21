#!/usr/bin/env python3
"""Locate propagated-state versus local force rounding; never changes admission."""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time

HELPER=Path(__file__).with_name('diagnose_part_ev_transformer_sporc_precision.py')
spec=importlib.util.spec_from_file_location('_reciprocal_precision_helper',HELPER)
D=importlib.util.module_from_spec(spec);spec.loader.exec_module(D)

def decomposition(actual,same_input_reference,full_reference):
    """Exact additive error split, not independent causal percentages."""
    import torch
    a,s,r=(t.detach().double() for t in (actual,same_input_reference,full_reference))
    if a.shape!=s.shape or s.shape!=r.shape or a.ndim<2:raise ValueError('Matching batched force tensors required')
    if not all(bool(t.isfinite().all()) for t in (a,s,r)):raise ValueError('Nonfinite decomposition')
    local=a-s;propagated=s-r;total=a-r
    limit=.002+.002*r.flatten(1).norm(dim=1)
    rows=[]
    for jet in range(len(a)):
        rows.append(dict(jet=jet,total_l2=float(total[jet].norm()),local_l2=float(local[jet].norm()),
            propagated_l2=float(propagated[jet].norm()),allowed_l2=float(limit[jet]),
            total_ratio=float(total[jet].norm()/limit[jet]),local_ratio=float(local[jet].norm()/limit[jet]),
            propagated_ratio=float(propagated[jet].norm()/limit[jet]),
            local_propagated_inner_product=float((local[jet]*propagated[jet]).sum()),
            additive_identity_residual_l2=float((total[jet]-local[jet]-propagated[jet]).norm())))
    return rows

def collect_case(M,V,Obs,device,n,seed):
    import torch
    raw=V.fixtures.batch(2,n,seed=seed);geo=V.geometry(V.values(raw,device)[2]);roles={}
    for role in ('fp16','fp32','fp64'):
        m=M.build_model(trim=False,checkpointed=False).eval().to(device)
        if role=='fp64':m=m.double()
        before=D.state_hash(m.state_dict());xs=V.values(raw,device,torch.float64 if role=='fp64' else torch.float32)
        native=m.mod.use_amp;m.mod.use_amp=role=='fp16' and device.type=='cuda'
        try:
            with torch.no_grad(),Obs.collect() as seen,V.fixed_geometry(m,geo),torch.autocast(device.type,dtype=torch.float16,enabled=role=='fp16'):
                logits=m(*xs)
        finally:m.mod.use_amp=native
        if D.state_hash(m.state_dict())!=before:raise ValueError('Diagnostic changed parameters/BN')
        roles[role]=dict(logits=logits.detach().cpu(),blocks=seen['blocks'],initial_sha256=before)
    if roles['fp16']['initial_sha256']!=roles['fp32']['initial_sha256']:raise ValueError('Forward roles have different initial state')
    return dict(n=n,seed=seed,inputs=raw,geometry=geo.cpu(),roles=roles)

def oracle(F,sample,step,device,dtype,*,amp):
    import torch
    x=sample['input'] if step==0 else sample['steps'][step-1]['output']
    def cast(t):return t.detach().to(device=device,dtype=dtype)
    p=sample['parameters']
    with torch.no_grad(),torch.autocast(device.type,dtype=torch.float16,enabled=amp):
        value,details=F.force(cast(x),cast(sample['anchor']),cast(sample['bias']),sample['valid'].to(device),
            cast(p['P']),cast(p['T']),cast(p['t_raw']),cast(p['q_raw']),details=True)
    kept={k:v.detach().cpu() for k,v in details.items() if k in ('separating','direction','anchoring','rms_state_min','rms_projection_min','rms_direction_min')}
    return value.detach().cpu(),kept

def analyze_case(F,raw,device):
    import torch
    results=[];oracles=[]
    for block in range(3):
        amp=raw['roles']['fp16']['blocks'][str(block)];ref=raw['roles']['fp64']['blocks'][str(block)]
        for step in range(2):
            actual=amp['steps'][step]['force'];reference=ref['steps'][step]['force']
            same64,terms64=oracle(F,amp,step,device,torch.float64,amp=False)
            same32,terms32=oracle(F,amp,step,device,torch.float32,amp=False)
            replay,terms_amp=oracle(F,amp,step,device,torch.float32,amp=True)
            ref_replay,terms_ref=oracle(F,ref,step,device,torch.float64,amp=False)
            jets=decomposition(actual,same64,reference)
            row=dict(block=block,step=step,jets=jets,
                same_input_local=[D.compare(a,b,rtol=.002,atol=.002,norm=True) for a,b in zip(actual,same64)],
                fp32_same_input=[D.compare(a,b,rtol=2e-4,atol=2e-5) for a,b in zip(same32,same64)],
                amp_replay=D.compare(replay,actual,rtol=2e-5,atol=2e-6),
                fp64_replay=D.compare(ref_replay,reference,rtol=1e-8,atol=1e-10),
                rms={name:{k:float(v) for k,v in term.items() if k.startswith('rms_')} for name,term in
                    (('actual_amp',terms_amp),('same_input_fp64',terms64),('full_reference',terms_ref))})
            results.append(row)
            oracles.append(dict(block=block,step=step,same_input_fp64=same64,same_input_fp32=same32,
                amp_replay=replay,fp64_replay=ref_replay,terms_amp=terms_amp,terms_same64=terms64,terms_same32=terms32,terms_reference=terms_ref))
    return results,oracles

def summarize(results):
    jets=[r for step in results for r in step['jets']]
    return dict(full_path_failed=sum(r['total_ratio']>1 for r in jets),
        worst_total_ratio=max(r['total_ratio'] for r in jets),worst_local_ratio=max(r['local_ratio'] for r in jets),
        worst_propagated_ratio=max(r['propagated_ratio'] for r in jets),
        same_input_local_failed=sum(not r['passed'] for s in results for r in s['same_input_local']),
        fp32_same_input_failed=sum(not r['passed'] for s in results for r in s['fp32_same_input']),
        replay_failed=sum(not s[k]['passed'] for s in results for k in ('amp_replay','fp64_replay')),
        identity_residual_max=max(r['additive_identity_residual_l2'] for r in jets))

def original_bank_checks(raw):
    """The original full-trajectory gates, with explicit force/logit/CE labels."""
    import torch
    roles=raw['roles'];rows=[]
    def add(kind,a,b,rtol,atol,norm=False,**context):
        rows.append(dict(kind=kind,context=context,comparison=D.compare(a,b,rtol=rtol,atol=atol,norm=norm)))
    for block in range(3):
        for step in range(2):
            forces={r:v['blocks'][str(block)]['steps'][step]['force'] for r,v in roles.items()}
            add('force',forces['fp32'],forces['fp64'],2e-4,2e-5,block=block,step=step,pair='fp32_vs_fp64')
            for reference in ('fp32','fp64'):
                for jet,(a,b) in enumerate(zip(forces['fp16'],forces[reference])):
                    add('force',a,b,.002,.002,True,block=block,step=step,jet=jet,pair='fp16_vs_'+reference)
    add('logits',roles['fp32']['logits'],roles['fp64']['logits'],2e-5,2e-6,pair='fp32_vs_fp64')
    labels=raw['inputs'][1]['_label_']
    for reference in ('fp32','fp64'):
        for jet,(a,b) in enumerate(zip(roles['fp16']['logits'],roles[reference]['logits'])):
            add('logits',a,b,.002,.002,True,jet=jet,pair='fp16_vs_'+reference)
        add('CE',torch.nn.functional.cross_entropy(roles['fp16']['logits'].double(),labels),
            torch.nn.functional.cross_entropy(roles[reference]['logits'].double(),labels),.002,.002,pair='fp16_vs_'+reference)
    return rows

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args(argv);campaign=D.plain(args.campaign);output=D.plain(args.output)
    method,launch,prepared,manifest=D.authenticate(campaign)
    if method!='reciprocal_refinement':raise ValueError('Original reciprocal SPORC campaign required')
    if output.is_relative_to(campaign) or campaign.is_relative_to(output):raise ValueError('Keep diagnostic separate from original campaign')
    if output.exists():raise FileExistsError('Fresh diagnostic output required')
    source=campaign/'source';sys.dont_write_bytecode=True;sys.path.insert(0,str(source))
    def isolated():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None) and not Path(module.__file__).resolve().is_relative_to(source):raise ValueError('Project import escaped frozen source')
    isolated()
    M,V,F,Obs,C=[importlib.import_module('part_ev_reciprocal_refinement.'+name) for name in ('model','verification','refinement','observations','config')]
    import torch
    torch.set_num_threads(2);device=torch.device(args.device)
    if device.type=='cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability()!=(8,0):raise ValueError('Exactly one visible A100 required')
        if Path(sys.executable).resolve()!=Path(launch['python']).resolve():raise ValueError('Original existing interpreter required')
        P=importlib.import_module('part_ev_reciprocal_refinement_sporc.protocol')
        if P.runtime_environment()!=prepared['environment']:raise ValueError('Original installed environment changed')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction:raise ValueError('Original reduction policy required')
    output.mkdir(parents=True,exist_ok=False)
    metadata=dict(schema='reciprocal_force_error_decomposition_v1',authorizes_training=False,
        campaign=str(campaign),source_sha256=D.digest(manifest),launch_sha256=launch['content_hash'],
        script_sha256=D.sha(__file__),helper_sha256=D.sha(HELPER),
        device='actual_rank_local_A100' if device.type=='cuda' else 'CPU_FP16_EMULATION_NOT_GPU_ADMISSION',
        torch=torch.__version__,gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
        production_precision_changed=False,qualification_bounds_changed=False,data='synthetic_only')
    D.write(output/'request.json',metadata);D.write(output/'source_manifest.json',manifest)
    (output/'diagnose.py').write_bytes(Path(__file__).read_bytes());(output/HELPER.name).write_bytes(HELPER.read_bytes())
    cases={};start=time.monotonic()
    for seed in C.AMP_GRADIENT_POLICY['forward_seeds']:
        for n in C.AMP_GRADIENT_POLICY['forward_lengths']:
            raw=collect_case(M,V,Obs,device,n,seed);results,oracles=analyze_case(F,raw,device)
            key=f'n{n}_s{seed}';summary=summarize(results);checks=original_bank_checks(raw)
            summary['original_failed_by_kind']={kind:sum(not r['comparison']['passed'] for r in checks if r['kind']==kind) for kind in ('force','logits','CE')}
            ref=D.save_raw(output,key+'.pt',dict(raw=raw,oracles=oracles))
            cases[key]=dict(raw=ref,summary=summary,steps=results,original_bank_checks=checks)
            D.write(output/(key+'.json'),cases[key])
            print(json.dumps(dict(case=key,authorizes_training=False,**summary),allow_nan=False),flush=True)
    isolated()
    if D.authenticate(campaign)[3]!=manifest or D.sha(__file__)!=metadata['script_sha256'] or D.sha(HELPER)!=metadata['helper_sha256']:raise ValueError('Original source or diagnostic changed during execution')
    D.write(output/'report.json',dict(metadata,complete=True,seconds=time.monotonic()-start,cases=cases,
        interpretation='Additive terms can cancel. Same-input oracle comparisons do not replace the original full-trajectory force gate.'))
    return 0

if __name__=='__main__':raise SystemExit(main())
