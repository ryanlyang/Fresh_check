"""Local proof arithmetic and negative admission; never synthetic GPU proof."""
from copy import deepcopy
import pytest
import torch
from part_ev_scalar_vector import evidence as E,verification as V,precision,protocol as P

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def mathematical():return V.math_checks(small=True)


def test_complete_cpu_proof_has_independent_inputs_states_and_coupling(mathematical):
    E.validate_math(mathematical,small=True)
    assert all(len(c['input_gradients'])==2 and len(c['intermediates'])==2 for c in mathematical['cases'])
    assert mathematical['coupling']['tail_without_vector_readout']==0


@pytest.mark.parametrize('kind',['case','derivative','operand','tolerance','intermediate','input_gradient','transform','coupling','duplicate'])
def test_missing_or_forged_math_cannot_be_admitted(mathematical,kind):
    row=deepcopy(mathematical)
    if kind=='case':row['cases'].pop()
    if kind=='derivative':row['cases'][0]['gradients'].pop(next(iter(row['cases'][0]['gradients'])))
    if kind=='operand':row['cases'][0]['value']['actual']+=1
    if kind=='tolerance':row['cases'][0]['value']['atol']=1.
    if kind=='intermediate':row['cases'][0]['intermediates'].pop()
    if kind=='input_gradient':row['cases'][0]['input_gradients'].pop('momentum')
    if kind=='transform':row['transformations']['cases'].pop()
    if kind=='coupling':row['coupling']['final_vector_tail_gradient']=0.
    if kind=='duplicate':row['sets'].pop('duplicate_mean')
    with pytest.raises((KeyError,ValueError)):E.validate_math(row,small=True)


@pytest.mark.parametrize('missing',sorted(E.CHECKS))
def test_every_missing_remote_check_family_blocks_admission_before_any_hardware_claim(missing):
    flags={name:dict(passed=True,fixture='negative_incomplete_record_not_hardware_evidence') for name in E.CHECKS}
    flags.pop(missing)
    with pytest.raises(ValueError,match='Complete substantive'):E.validate_checks(flags,{})


def test_saved_green_summary_and_scheduler_success_are_insufficient(tmp_path,monkeypatch):
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,complete=True)))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(P,'load',lambda *a,**kw:{})
    with pytest.raises(FileNotFoundError):P.production_spec(tmp_path)
    assert P.review(tmp_path)['passed'] is False
    for value in ({},dict(complete=True,content_hash='fake')):
        assert not E.summarize(value,{},dict(max_train_hours=480,max_evaluate_hours=24))['passed']


def test_comparison_witness_reconstructs_actual_operands():
    row=V.comparison(torch.tensor([1.,2.]),torch.tensor([1.,2.]),1e-8,1e-10)
    E.witness(row)
    row['actual']=3.
    with pytest.raises(ValueError,match='Reconstructed'):E.witness(row)


def test_actual_cpu_backward_recompute_trace_rejects_dtype_and_coverage_tampering():
    _,_,_,learned=V.learning(torch.device('cpu'));row=learned['history'][0]['precision']
    precision.validate(row,'torch.float32',candidate=True,backward=True)
    for kind in ('backward','recompute','sensitive','input64','activation','inventory'):
        bad=deepcopy(row)
        if kind in ('backward','recompute'):bad['kernels'].pop(kind)
        if kind=='sensitive':bad['sensitive']['recompute'].pop('gate')
        if kind=='input64':bad['sensitive']['forward']['input_scale']=['torch.float32']
        if kind=='activation':bad['observed_activations']['forward']['embed1']='torch.float16'
        if kind=='inventory':bad['observed_activations']['forward'].pop('embed1')
        with pytest.raises(ValueError):precision.validate(bad,'torch.float32',candidate=True,
            inventory=row['observed_activations']['forward'],backward=True)
    with pytest.raises(ValueError):precision.validate(row,'torch.float16',candidate=True,backward=True)


def test_attempt_history_checks_successful_lookahead_and_actual_scaler_overflow():
    rows=[dict(attempt=i+1,loss=2.,skipped=int(i==1),scale=32768. if i else 65536.,
        learning_rate=.001,growth_tracker=1 if i==0 else max(0,i-1),
        gradient_norm=None if i==1 else 1.,lookahead=(i+1-int(i>=1))%6) for i in range(8)]
    assert E.history(rows,8,0,65536.)==(1,1,32768.)
    for key,value in [('attempt',999),('scale',1.),('lookahead',5),('learning_rate',.01),('gradient_norm',float('nan'))]:
        bad=deepcopy(rows);bad[2][key]=value
        with pytest.raises(ValueError):E.history(bad,8,0,65536.)


def test_child_memory_is_separate_from_shared_cgroup_high_water():
    row=dict(process_tree_hwm_sum=2**30,process_tree_rss=2**29,
             **{'memory.max':128*2**30,'memory.peak':40*2**30,'memory.events':{'oom':0}})
    assert E.process_peak(row)==2**30 and E.host_peak([row])==40*2**30
    row['memory.events']['oom']=1
    with pytest.raises(ValueError,match='OOM'):E.host_peak([row])


def test_timing_reviewer_reconstructs_windows_counters_and_scale_growth(monkeypatch):
    # Pure accounting fixture. Precision is tested separately using actual CPU
    # operators; no synthetic CUDA/environment record is created here.
    monkeypatch.setattr(E,'precision',lambda *a,**kw:None)
    def attempt(i):return dict(attempt=i,loss=2.,skipped=0,scale=65536.,growth_tracker=i,
        gradient_norm=1.,learning_rate=.001,lookahead=i%6)
    row=dict(warmup=2,measured_steps=4,global_batch=512,warmup_history=[attempt(i) for i in (1,2)],
        attempts=[attempt(i) for i in (3,4,5,6)],initial_lookahead=0,initial_scale=65536.,initial_growth_tracker=0,
        measured_initial_lookahead=2,measured_initial_scale=65536.,measured_initial_growth_tracker=2,
        final_lookahead=0,final_scale=65536.,skips=0,windows=[dict(steps=2,seconds=1.),dict(steps=2,seconds=2.)],
        seconds=3.,first_batch_sha256='a'*64,first_fetch_seconds=.1,precision=None)
    E.timed(row,warmup=2,steps=4,windows=[2,2],arm='candidate',spec={})
    for kind in ('window','attempt','growth','counter','scale','seconds'):
        bad=deepcopy(row)
        if kind=='window':bad['windows'].pop()
        if kind=='attempt':bad['attempts'].pop()
        if kind=='growth':bad['attempts'][0]['growth_tracker']=0
        if kind=='counter':bad['attempts'][1]['lookahead']=0
        if kind=='scale':bad['attempts'][0]['scale']*=2
        if kind=='seconds':bad['seconds']=1.
        with pytest.raises(ValueError):E.timed(bad,warmup=2,steps=4,windows=[2,2],arm='candidate',spec={})
