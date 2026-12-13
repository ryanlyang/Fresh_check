"""Read-only logit decomposition is descriptive and never changes acceptance."""
import json
import pytest
from scripts import analyze_part_ev_particle_field_forward as A


def test_common_offset_is_removed_only_for_description_not_original_gate():
    ref=[[float(i)/10 for i in range(10)]]*2
    actual=[[v+.01 for v in row] for row in ref]
    rows=A.logit_analysis(actual,ref)
    for row in rows:
        assert row['original_forward_maximum_tolerance_ratio']>1
        assert row['common_offset_fraction_of_squared_error']==pytest.approx(1.)
        assert row['maximum_absolute_centered_error']<1e-15
        assert row['maximum_probability_error']<1e-15
        assert row['maximum_pairwise_logit_gap_error']<1e-15


def test_class_specific_error_changes_gaps_and_probabilities():
    ref=[[0.]*10 for _ in range(2)];actual=[row.copy() for row in ref];actual[0][1]=.004
    row=A.logit_analysis(actual,ref)[0]
    assert row['original_forward_maximum_tolerance_ratio']==2.
    assert row['common_offset_fraction_of_squared_error']==pytest.approx(.1)
    assert row['maximum_pairwise_logit_gap_error']==.004 and row['maximum_probability_error']>0
    assert row['fp32_argmax']==0 and row['amp_argmax']==1


def test_finite_large_logits_do_not_require_nonzero_target_probabilities():
    ref=[[0.]*10 for _ in range(2)];actual=[row.copy() for row in ref]
    ref[0][1]=10000.;actual[0][1]=10000.5
    assert A.logit_analysis(actual,ref)[0]['cross_entropy_delta']==.5


@pytest.mark.parametrize('kind',['shape','nan'])
def test_malformed_arrays_are_rejected(kind):
    ref=[[0.]*10 for _ in range(2)];actual=[row.copy() for row in ref]
    if kind=='shape':actual.pop()
    else:actual[0][0]=float('nan')
    with pytest.raises(ValueError):A.logit_analysis(actual,ref)


def test_read_only_cli_never_reauthenticates_report_or_authorizes_training(tmp_path,capsys):
    original=[[float(i)/10 for i in range(10)]]*2
    report=dict(schema='particle_field_precision_diagnostic_v1',execution='labelled_fixture',
        cases=[dict(n=3,seed=618,fp32_logits=original,profiles={'current_amp':dict(logits=original,
            layers_to_fp32={'blocks.0':dict(maximum_tolerance_ratio=.4),'blocks.1.norm1':dict(maximum_tolerance_ratio=1.2)})})])
    path=tmp_path/'report.json';path.write_text(json.dumps(report));before=path.read_bytes()
    assert A.main(['--report',str(path)])==0 and path.read_bytes()==before
    row=json.loads(capsys.readouterr().out)
    assert row['diagnostic_only'] and not row['authorizes_training'] and row['input_report_identities_are_not_reauthenticated']
    assert row['cases'][0]['first_internal_observation_above_logit_scale']==['blocks.1.norm1',1.2]
    assert list(tmp_path.iterdir())==[path]
