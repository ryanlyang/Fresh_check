#!/usr/bin/env python3
"""Read existing precision reports; diagnose logit errors without changing a gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def probabilities(logits):
    maximum=max(logits);values=[math.exp(v-maximum) for v in logits];total=math.fsum(values)
    return [v/total for v in values]


def cross_entropy(logits,target):
    maximum=max(logits)
    return maximum+math.log(math.fsum(math.exp(v-maximum) for v in logits))-logits[target]


def logit_analysis(actual,reference):
    if len(actual)!=2 or len(reference)!=2 or any(len(row)!=10 for row in actual+reference):
        raise ValueError('Both fixed-fixture 2x10 logit arrays are required')
    if not all(math.isfinite(v) for row in actual+reference for v in row):
        raise ValueError('Finite logits are required')
    rows=[]
    for index,(a,b,target) in enumerate(zip(actual,reference,[0,9])):
        delta=[x-y for x,y in zip(a,b)];offset=math.fsum(delta)/10
        error_squared=math.fsum(v*v for v in delta)
        pa,pb=probabilities(a),probabilities(b)
        order=sorted(range(10),key=lambda j:b[j],reverse=True);first,second=order[:2]
        rows.append(dict(jet=index,target=target,
            original_forward_maximum_tolerance_ratio=max(abs(d)/(.002+.002*abs(r)) for d,r in zip(delta,b)),
            maximum_absolute_logit_error=max(abs(d) for d in delta),mean_logit_offset=offset,
            common_offset_fraction_of_squared_error=10*offset*offset/error_squared if error_squared else 0.,
            maximum_absolute_centered_error=max(abs(d-offset) for d in delta),
            maximum_pairwise_logit_gap_error=max(delta)-min(delta),
            maximum_probability_error=max(abs(x-y) for x,y in zip(pa,pb)),
            fp32_argmax=first,amp_argmax=max(range(10),key=lambda j:a[j]),
            fp32_top_two_gap=b[first]-b[second],amp_gap_for_same_classes=a[first]-a[second],
            cross_entropy_delta=cross_entropy(a,target)-cross_entropy(b,target)))
    return rows


def analyze(report):
    if report.get('schema')!='particle_field_precision_diagnostic_v1':
        raise ValueError('Expected the original focused precision diagnostic schema')
    cases=[]
    for case in report['cases']:
        original=case['profiles']['current_amp'];layers=original['layers_to_fp32']
        observed=[(name,row['maximum_tolerance_ratio']) for name,row in layers.items() if 'maximum_tolerance_ratio' in row]
        first=next(((name,ratio) for name,ratio in observed if ratio>1),None)
        blocks=[(f'blocks.{i}',layers[f'blocks.{i}']['maximum_tolerance_ratio']) for i in range(12) if f'blocks.{i}' in layers]
        cases.append(dict(n=case['n'],seed=case['seed'],errors=case.get('errors',{}),
            jets=logit_analysis(original['logits'],case['fp32_logits']),
            first_internal_observation_above_logit_scale=first,
            largest_internal_ratios=sorted(observed,key=lambda item:item[1],reverse=True)[:8],
            residual_block_ratios=blocks,
            layer_note='These use the existing report\'s logit-scale heuristic, not layer admission gates or causal attribution.'))
    return dict(schema='particle_field_forward_analysis_v1',diagnostic_only=True,authorizes_training=False,
        input_report_identities_are_not_reauthenticated=True,
        execution=report.get('execution'),gpu_name=report.get('gpu_name'),
        source_manifest_sha256=report.get('source_manifest_sha256'),diagnostic_sha256=report.get('diagnostic_sha256'),
        note='Centered logits, probabilities and gap statistics are descriptive only; the original logit gate remains unchanged.',cases=cases)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args(argv)
    raw=args.report.read_bytes();report=json.loads(raw)
    result=analyze(report);result['input_report_sha256']=hashlib.sha256(raw).hexdigest()
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
