#!/usr/bin/env python3
"""Replay exact saved stem-qualification inputs; all outcomes are non-admitting."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import torch
import numpy as np

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).parent))
import diagnose_part_ev_particle_field_precision_isolation as I
P=I.sibling('part_ev_particle_field_stem_replay_policy.py','_pf_stem_replay_policy')


def raw_inputs(bundle,policy,*,platform='tigris'):
    spec=bundle['spec'];benchmark=bundle['benchmark'];linears=spec['linear_inventories']['candidate']
    identity=policy.binding(spec,platform=platform,rank=0,job_id=str(benchmark['job_id']),gpu=benchmark['runtime']['gpu'])
    values={};saved={}
    for case in bundle['summary']['cases']:
        actual=policy.reconstruct(bundle['campaign'],case['packet'],identity,case['fixture'],linears)
        P.require(actual==case,'Saved numerical summary disagrees with raw qualification packet')
        key=(case['fixture']['n'],case['fixture']['seed'])
        with np.load(bundle['campaign']/case['packet']['file'],allow_pickle=False) as raw:
            values[key]=tuple(torch.from_numpy(raw['input_'+name].copy()) for name in ('ordinary','momentum','valid'))
            saved[key]={role:torch.from_numpy(raw['logits_'+role].copy()) for role in ('amp','fp32')}
    P.require(tuple(values)==P.CASES,'Full fixed replay population required')
    return values,saved


def run(campaign,*,device='cpu',expected_evidence_sha256=None,case_sink=None,progress=None):
    started=time.monotonic()
    bundle=P.evidence(campaign)
    if expected_evidence_sha256 is not None:P.require(bundle['evidence_sha256']==expected_evidence_sha256,'Saved replay evidence changed since submission')
    I.D.source_modules(bundle['source'],expected_manifest_sha256=bundle['source_manifest_sha256'])
    policy=importlib.import_module('part_ev_particle_field_stem.forward_policy')
    models=importlib.import_module('part_ev_particle_field_stem.model')
    precision=importlib.import_module('part_ev_particle_field_stem.precision')
    # All project dependencies must come from the same old source, including
    # the native persistent stem factory used to verify the temporary scope.
    for name,module in tuple(sys.modules.items()):
        file=getattr(module,'__file__',None)
        if name.startswith(('part_ev_','part_layerwise_')) and file:
            P.require(Path(file).resolve().is_relative_to(bundle['source']),'Replay dependency escaped original frozen source: '+name)
    inputs,saved=raw_inputs(bundle,policy)
    target=I.hardware(device);native=models.build_model(seed=101,trim=False,checkpointed=False).to(target).eval()
    initial=I.D.parameter_digest(native)
    P.require(initial==bundle['spec']['initial_parameter_sha256']['candidate'],'Persistent replay initialization changed')
    def compare_persistent(row):
        key=(row['n'],row['seed']);xs=tuple(v.to(target) for v in inputs[key])
        with precision.audit_precision(native,expected_dtype=torch.float16) as observed:
            with torch.enable_grad(),torch.autocast(target.type,dtype=torch.float16):
                value=native.forward_core(*xs).detach().cpu()
        temporary=torch.tensor(row['profiles']['stem_fp32']['raw_logits'],dtype=torch.float16)
        equivalent=torch.equal(value,temporary)
        saved_exact=torch.equal(value,saved[key]['amp'])
        row.update(approved_stem_temporary_matches_persistent=equivalent,
            approved_stem_persistent_matches_saved_native=saved_exact,
            persistent_stem_precision=observed,
            persistent_to_saved_native=I.D.comparison(value,saved[key]['amp'],.002,.002),
            current_fp32_to_saved_fp32=I.D.comparison(torch.tensor(row['fp32_logits'],dtype=torch.float32),saved[key]['fp32'],2e-5,2e-6))
        if not equivalent:row['errors']['persistent_stem_equivalence']='Temporary diagnostic scope did not reproduce the approved persistent profile exactly'
        if target.type=='cuda' and not saved_exact:row['errors']['saved_native_reproduction']='Actual GH200 approved stem output did not reproduce saved native logits exactly'
        if not row['current_fp32_to_saved_fp32']['passed']:row['errors']['saved_fp32_reference']='Current and saved FP32 references disagree'
        for name,entry in row['profiles'].items():
            entry['is_current_approved_profile']=name=='stem_fp32'
            entry['beyond_current_approved_precision']=name!='stem_fp32'
            entry['counterfactual_precision_exception']=name!='stem_fp32'
            entry['changes_original_all_amp_precision']=name!='current_amp'
        P.require(I.D.parameter_digest(native)==initial and all(v.grad is None for v in native.parameters()),
            'Persistent replay changed state or populated gradients')
    def collect(row):
        row.update(approved_stem_temporary_matches_persistent=False,approved_stem_persistent_matches_saved_native=False)
        try:compare_persistent(row)
        except Exception as error:row['errors']['persistent_replay']=type(error).__name__+': '+str(error)
        if case_sink:case_sink(row)
    report=I.run(bundle['source'],device=device,cases=P.CASES,replay_inputs=inputs,
        expected_manifest_sha256=bundle['source_manifest_sha256'],case_sink=collect,progress=progress)
    report.update(schema=P.SCHEMA,replay_declaration=P.DECLARATION,evidence_sha256=bundle['evidence_sha256'],
        evidence_files_sha256=bundle['evidence_files_sha256'],original_benchmark_job=bundle['benchmark']['job_id'],
        current_approved_training_profile=bundle['spec']['training_precision_profile'],
        replay_driver_sha256=P.sha(__file__),replay_policy_sha256=P.sha(P.__file__),
        total_diagnostic_seconds=time.monotonic()-started,
        approved_diagnostic_profile='stem_fp32',qualification_role='development_diagnosis_only_not_new_prospective_qualification',
        approved_stem_equivalence_all=all(c['approved_stem_temporary_matches_persistent'] for c in report['cases']),
        approved_stem_saved_repeat_all=all(c['approved_stem_persistent_matches_saved_native'] for c in report['cases']))
    P.require(P.evidence(campaign)['evidence_sha256']==bundle['evidence_sha256'],'Old source/evidence changed during replay')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--expected-evidence-sha256');args=parser.parse_args(argv)
    output=I.D.safe_output(args.output,args.campaign/'source')
    P.require(output.name=='report.json' and not output.exists() and not (output.parent/'summary.json').exists(),'Use fresh report.json diagnostics output')
    P.require(1<=args.threads<=4,'Use one to four CPU threads')
    output.parent.mkdir(parents=True,exist_ok=True);cases=output.parent/'cases';cases.mkdir(exist_ok=False)
    before=torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        report=run(args.campaign,device=args.device,expected_evidence_sha256=args.expected_evidence_sha256,
            case_sink=lambda r:I.write_new_json(cases/f"n{r['n']}_s{r['seed']}.json",r),
            progress=lambda r:print(json.dumps(r),flush=True))
    finally:torch.set_num_threads(before)
    I.write_new_json(output,report)
    brief=dict(I.brief(report),approved_diagnostic_profile='stem_fp32',
        approved_stem_equivalence_all=report['approved_stem_equivalence_all'],
        approved_stem_saved_repeat_all=report['approved_stem_saved_repeat_all'],evidence_sha256=report['evidence_sha256'],
        original_benchmark_job=report['original_benchmark_job'],replay_declaration=P.DECLARATION,
        report_sha256=P.sha(output),output=str(output))
    I.write_new_json(output.parent/'summary.json',brief);print(json.dumps(brief,indent=2,allow_nan=False),flush=True)
    return 0 if report['diagnostic_complete'] else 1


if __name__=='__main__':raise SystemExit(main())
