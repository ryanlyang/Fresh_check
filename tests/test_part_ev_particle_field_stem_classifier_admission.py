"""Inherited substantive baseline checks, applied to the independent stem variant."""
"""Resealed or green incomplete proof cannot stand in for mathematical evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_particle_field_stem_classifier import evidence as E,verification as V,protocol as P,precision

torch.set_num_threads(1)

@pytest.fixture(scope='module')
def mathematical():return V.math_checks()

def test_independent_mathematical_proof_reconstruction(mathematical):
    E.validate_math(mathematical)
    assert len(mathematical['cases'])==54 and len(mathematical['kernel'])==4

@pytest.mark.parametrize('fault',['case','gradient','coefficient','phase','kernel','sign','tolerance','derivative','coupling','constant_count','cancellation'])
def test_missing_or_semantically_forged_field_mathematics_fails(mathematical,fault):
    bad=deepcopy(mathematical)
    if fault=='case':bad['cases'].pop()
    if fault=='gradient':bad['cases'][0]['gradients'].pop('theta_I')
    if fault=='coefficient':bad['cases'][0]['intermediates'].pop('coefficients')
    if fault=='phase':bad['phases']['conditional_shifts'].pop()
    if fault=='kernel':bad['kernel'].pop()
    if fault=='sign':bad['phases']['imaginary_sign_flip_difference']=0
    if fault=='tolerance':bad['cases'][0]['value']['atol']=1.
    if fault=='derivative':bad['derivatives']['directional'][0]['estimate']+=1.
    if fault=='coupling':bad['coupling']['early_field_to_later_coefficients']=0
    if fault=='constant_count':bad['sets']['duplicate_count_increment']=0
    if fault=='cancellation':bad['cancellation'][0]['limit']*=2
    with pytest.raises((ValueError,KeyError)):E.validate_math(bad)

@pytest.mark.parametrize('fault',['nan','ratio','operand','tolerance','empty','missing'])
def test_numeric_witness_cannot_hide_a_failed_comparison(fault):
    row=V.comparison(torch.tensor([1.]),torch.tensor([1.]),1e-8,1e-10)
    E.numeric(row)
    if fault=='nan':row['reference']=float('nan')
    if fault=='ratio':row['maximum_tolerance_ratio']=1.01
    if fault=='operand':row['actual']+=.1
    if fault=='tolerance':row['atol']=1.
    if fault=='empty':row['elements']=0
    if fault=='missing':row.pop('reference')
    with pytest.raises((ValueError,KeyError)):E.numeric(row)

@pytest.mark.parametrize('family',sorted(E.CHECKS))
def test_every_missing_remote_proof_family_blocks_production(family):
    flags={k:dict(passed=True,fixture='negative_missing_only_not_hardware_proof') for k in E.CHECKS};flags.pop(family)
    with pytest.raises(ValueError,match='Complete substantive'):E.validate_checks(flags,{})

def test_a_green_saved_summary_and_slurm_success_are_not_admission(tmp_path,monkeypatch):
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,complete=True)))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(P,'load',lambda *a,**kw:{})
    with pytest.raises(FileNotFoundError):P.production_spec(tmp_path)
    assert P.review(tmp_path)['passed'] is False
    for row in ({},dict(complete=True,content_hash='fake')):assert not E.summarize(row,{},dict(max_train_hours=480,max_evaluate_hours=24))['passed']

def test_observed_precision_rejects_missing_recompute_dtype_or_hidden_broadcast():
    _,_,_,learned=V.learning(torch.device('cpu'));row=learned['history'][0]['precision']
    precision.validate(row,'torch.float32',candidate=True,backward=True)
    for kind in ('recompute','sensitive','input64','shape','gelu','broadcast'):
        bad=deepcopy(row)
        if kind=='recompute':bad['kernels'].pop('recompute')
        if kind=='sensitive':bad['sensitive']['recompute'].pop('field_return')
        if kind=='input64':bad['sensitive']['forward']['input_asinh']=['torch.float32']
        if kind=='shape':bad['shapes']['forward'].pop('coefficients')
        if kind=='gelu':bad['gelus']['forward'].pop('blocks.11.up')
        if kind=='broadcast':bad['largest']['forward']['elements']=512*128*264*32
        with pytest.raises(ValueError):precision.validate(bad,'torch.float32',candidate=True,backward=True)
