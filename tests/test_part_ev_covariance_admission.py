"""Controller tests over labeled synthetic records, NOT GPU/Slurm evidence.

Admission arithmetic, quality checks, hashes and durable journals run for real.
Only external dataset/host checks and the scheduler are replaced.
"""
from copy import deepcopy
from types import SimpleNamespace
import sys
import pytest
from part_ev_covariance import protocol as P,evidence as E,submission as S
from scripts import run_part_ev_covariance as DRIVER
from tests._covariance_fixture import complete_admission_fixture


@pytest.fixture(scope='module')
def base():return complete_admission_fixture()


def seal(row):return P.hashed({k:v for k,v in row.items() if k!='content_hash'})


def test_complete_synthetic_records_exercise_real_admission_without_production_authority(base):
    row,spec,launch=deepcopy(base);result=E.summarize(row,spec,launch)
    assert result['passed'],result['failures']
    assert not result['authorizes_training'] and result['recommendation']['parameters']==2450769
    assert result['recommendation']['write_seconds']==1102*.2+51*.1


@pytest.mark.parametrize('missing',sorted(E.CHECKS))
def test_every_missing_family_blocks_even_when_resealed(base,missing):
    row,spec,launch=deepcopy(base);row['checks'].pop(missing)
    result=E.summarize(seal(row),spec,launch)
    assert not result['passed'] and result['failures'] and result['recommendation'] is None


@pytest.mark.parametrize('fault',[
    'pre_repair_nan','empty_input','yaml_changed','quality_missing','quality_unbound','cpu_gradient',
    'raw_hash','source_changed','wrong_gpu','inactive_new_head','native_state_missing',
    'forward_failure_accepted','collision_erased','diagonal_control_leak','gradient_bad','boundary_missing',
    'restart_inexact','restart_loss','cursor_wrong','private_rng_missing','memory_growth',
    'runtime_over_budget','evaluation_over_budget','host_oom','missing_amp_precision',
    'serialization_oversize','timing_incomplete','wrong_success_schedule','invalid_root',
    'missing_covariance_health','adversarial_skip','adversarial_memory','collapsed_not_gated','metrics_too_large','profile_missing'])
def test_substantive_failures_block_despite_green_flags(base,fault):
    row,spec,launch=deepcopy(base);c=row['checks'];m=row['models']['covariance']
    if fault=='pre_repair_nan':spec['input_quality']['fetches'][0]['before_repair']['part_px']['nan']=1
    if fault=='empty_input':spec['input_quality']['fetches'][0]['processed']['empty_jets']=1
    if fault=='yaml_changed':spec['data_config_sha256']='0'*64
    if fault=='quality_missing':spec['input_quality']={'passed':True}
    if fault=='quality_unbound':row['input_quality_sha256']='0'*64
    if fault=='cpu_gradient':spec['cpu_math']['maximum_gradient_tolerance_ratio']=2.
    if fault=='raw_hash':row['content_hash']='0'*64
    if fault=='source_changed':row['source_sha256']='0'*64
    if fault=='wrong_gpu':row['runtime']['gpu']['name']='A100'
    if fault=='inactive_new_head':c['active_amp']['active_parameters'].pop()
    if fault=='native_state_missing':c['active_fp32']['native_state_parameters'].pop()
    if fault=='forward_failure_accepted':c['failure_detection']['optimizer_not_advanced']=False
    if fault=='collision_erased':c['math']['collision']['sign_difference']=0.
    if fault=='diagonal_control_leak':c['math']['collision']['control_diagonalizes_before_shrinkage']=False
    if fault=='gradient_bad':c['math']['maximum_gradient_tolerance_ratio']=2.
    if fault=='boundary_missing':c['boundaries_amp']['multiplicities'].pop()
    if fault=='restart_inexact':c['restart']['trials'][2]['exact_restore']=False
    if fault=='restart_loss':c['restart']['trials'][3]['updates'][4]['loss']+=.1
    if fault=='cursor_wrong':c['stream_replay']['model_continuation']['first_input_sha256']='0'*64
    if fault=='private_rng_missing':c['stream_replay']['splits']['val']['private_generator_exact']=False
    if fault=='memory_growth':m['memory']['settled_live_allocated'][-1]+=128*2**20
    if fault=='runtime_over_budget':launch['max_train_hours']=1
    if fault=='evaluation_over_budget':m['finite_file']['processing_seconds']=3600.
    if fault=='host_oom':m['memory']['host']['memory.events']={'oom_kill':1}
    if fault=='missing_amp_precision':m['training']['precision']['sensitive'].pop('matrix')
    if fault=='serialization_oversize':m['io']['restart_bytes']=10**12
    if fault=='timing_incomplete':m['training']['attempts'].pop()
    if fault=='wrong_success_schedule':m['training']['attempts'][0]['lookahead']=5
    if fault=='invalid_root':m['training']['attempts'][0]['covariance_health']['root_residual_max']=.1
    if fault=='missing_covariance_health':m['validation'].pop('covariance_health')
    if fault=='adversarial_skip':c['adversarial_stress']['cases'][0]['skipped']=1
    if fault=='adversarial_memory':c['adversarial_stress']['cases'][0]['memory']['reserved']=10**12
    if fault=='collapsed_not_gated':c['adversarial_stress']['cases'][2]['covariance_health']['active']=1
    if fault=='metrics_too_large':c['metrics']['host']['process_tree_rss']=9*2**30
    if fault=='profile_missing':c['profile']['stages'].pop('covariance.root_segment_3')
    result=E.summarize(row if fault=='raw_hash' else seal(row),spec,launch)
    assert not result['passed'] and result['failures'] and not result['authorizes_training']


@pytest.mark.parametrize('fault',['ns_stage_missing','converged_root','frechet','spectrum',
    'offdiagonal_inactive','coupled_residual','mass_floor','shrinkage','entropy',
    'worst_write_ignored','write_measurements_missing','native_bias_missing','only_variances','composed_frechet'])
def test_matrix_specific_evidence_cannot_be_replaced_with_green_flags(base,fault):
    row,spec,launch=deepcopy(base);c=row['checks'];m=row['models']['covariance']
    if fault=='ns_stage_missing':c['math']['every_iteration_reference']=False
    if fault=='converged_root':c['math']['converged_relative_error']=1e-3
    if fault=='frechet':c['math']['frechet_tolerance_ratio']=2.
    if fault=='spectrum':c['math']['normalized_eigenvalue_min']=1e-8
    if fault=='offdiagonal_inactive':m['stress']['attempts'][0]['covariance_health']['offdiagonal']=0
    if fault=='coupled_residual':c['math']['cases'][0]['coupled_residual']=1e-3
    if fault=='mass_floor':m['stress']['attempts'][0]['covariance_health']['floor_slack_min']=-.1
    if fault=='shrinkage':m['validation']['covariance_health']['alpha_max']=.99
    if fault=='entropy':m['validation']['covariance_health']['entropy_max']=2.
    if fault=='worst_write_ignored':m['io']['restart_seconds']=.18
    if fault=='write_measurements_missing':m['io']['weights_write_samples'].pop()
    if fault=='native_bias_missing':c['active_amp']['native_bias_parameters'].pop()
    if fault=='only_variances':c['math']['collision']['magnitude_difference']=0.
    if fault=='composed_frechet':c['math']['converged_directional_references'][0]+=1.
    result=E.summarize(seal(row),spec,launch)
    assert not result['passed'] and result['failures'] and result['recommendation'] is None


@pytest.fixture
def saved(base,monkeypatch,tmp_path):
    raw,spec,launch=deepcopy(base)
    P.write(tmp_path/'input_quality.json',P.hashed(spec['input_quality']))
    spec['input_quality_sha256']=P.sha(tmp_path/'input_quality.json');spec=seal(spec)
    raw.update(campaign_sha256=spec['content_hash'],input_quality_sha256=spec['input_quality_sha256'])
    P.write(tmp_path/'campaign.json',spec);P.write(tmp_path/'benchmark.json',seal(raw))
    launch.update(output=str(tmp_path),auto_production=True,resources=raw['runtime']['resources'],
                  python=sys.executable,account='unit_account')
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'runtime_environment',lambda:spec['environment'])
    monkeypatch.setattr(P,'verify_data',lambda *a,**kw:None)  # Explicitly fake external paths.
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    calls=[];ids=iter(map(str,range(601,1000)))
    monkeypatch.setattr(S,'scheduler_user',lambda:'unit_user')
    def scheduler(argv,**kw):
        if argv[0]=='sacct':
            assert '--starttime=1970-01-01' in argv
            if any(v.startswith('--format=JobIDRaw%32,JobName') for v in argv):
                return ('601|evcovariance_tigris_prepare|unit_user|unit_account|tigris|COMPLETED|cpu=8\n'
                        '602|evcovariance_tigris_benchmark|unit_user|unit_account|tigris|COMPLETED|'
                        'cpu=12,gres/gpu=1,gres/gpu:gh200=1')
            return '601|COMPLETED\n602|COMPLETED'
        assert argv[0]=='sbatch';calls.append(argv);return next(ids)
    monkeypatch.setattr(S,'command',scheduler)
    previous=None
    for phase in ('prepare','benchmark','summary','dispatch'):
        dep=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
        previous=S.submit_one(tmp_path,launch,phase,prefix='pipeline',dependency=dep)
    calls.clear()
    return tmp_path,spec,launch,calls


def test_actual_prepared_load_summary_and_exactly_one_candidate_dispatch(saved):
    root,spec,launch,calls=saved
    assert P.load(root)==spec
    assert DRIVER.main(SimpleNamespace(phase='summary',output=root))==0
    assert P.checked(root/'summary.json')['passed']
    result=S.dispatch(root)
    assert result['jobs']==dict(train='605',evaluate='606',report='607') and len(calls)==3
    assert '--dependency=afterok:605' in calls[1] and '--dependency=afterok:606' in calls[2]
    production=P.checked(root/'production.json')
    assert production['tasks']==[P.TASK] and production['input_quality_sha256']==spec['input_quality_sha256']
    assert production['benchmark_jobs']['prepare_job']=='601' and production['benchmark_jobs']['benchmark_job']=='602'
    assert production['benchmark_jobs']['states']=={'601':'COMPLETED','602':'COMPLETED'}
    assert len(production['benchmark_jobs']['allocation_sha256'])==64
    assert P.load_production(root)==production
    assert S.dispatch(root)['status']=='already_submitted' and len(calls)==3


def test_preparation_payload_tamper_cannot_use_saved_green_summary(saved):
    root,spec,launch,calls=saved
    P.write(root/'summary.json',P.hashed(dict(passed=True,authorizes_training=True)))
    row=P.checked(root/'input_quality.json');row['arbitrary_edit']=True
    P.write(root/'input_quality.json',seal(row))
    with pytest.raises(ValueError):S.dispatch(root)
    assert not calls and not (root/'production.json').exists()


def test_dispatch_independently_rechecks_raw_not_saved_summary(saved):
    root,spec,launch,calls=saved
    assert DRIVER.main(SimpleNamespace(phase='summary',output=root))==0
    raw=P.checked(root/'benchmark.json');raw['checks'].pop('restart');P.write(root/'benchmark.json',seal(raw))
    with pytest.raises(ValueError,match='not admitted'):S.dispatch(root)
    assert not calls and not (root/'production.json').exists()


@pytest.mark.parametrize('fault',['wrong_raw_job','incomplete_job','lost_accounting','wrong_dependency',
                                'unknown_submission','missing_dispatch','wrong_authority'])
def test_raw_gates_are_insufficient_without_owned_completed_allocation(saved,monkeypatch,fault):
    root,spec,launch,calls=saved
    assert P.review(root)['passed']
    raw=P.checked(root/'benchmark.json');path=root/'pipeline_submissions.json';rows=P.read(path)
    if fault=='wrong_raw_job':raw['job_id']='999';P.write(root/'benchmark.json',seal(raw))
    if fault=='incomplete_job':monkeypatch.setattr(S,'job_states',lambda *a:{'601':'COMPLETED','602':'FAILED'})
    if fault=='lost_accounting':monkeypatch.setattr(S,'command',lambda *a,**kw:'')
    if fault=='wrong_dependency':
        rows[2]['request']=S.request(root,launch,'summary',dependency='afterok:602')
        rows[2]['intent_sha256']=P.digest({k:rows[2][k] for k in ('phase','request','cluster','launch_sha256')})
    if fault=='unknown_submission':rows[-1]['status']='unknown'
    if fault=='missing_dispatch':rows.pop()
    if fault=='wrong_authority':rows[1]['launch_sha256']='0'*64
    P.write(path,rows)
    with pytest.raises(ValueError):S.dispatch(root)
    assert not calls and not (root/'production.json').exists()


@pytest.mark.parametrize('before,after',[
    ('unit_user','other_user'),('unit_account','other_account'),('|tigris|','|tier3|'),
    ('evcovariance_tigris_benchmark','another_benchmark'),
    ('gres/gpu=1,gres/gpu:gh200=1','gres/gpu=2,gres/gpu:gh200=2'),
    ('gres/gpu=1,gres/gpu:gh200=1','gres/gpu=1,gres/gpu:a100=1')])
def test_completed_foreign_or_wrong_allocation_is_not_admission(saved,monkeypatch,before,after):
    root,spec,launch,calls=saved;original=S.command
    def changed(argv,**kw):
        answer=original(argv,**kw)
        return answer.replace(before,after) if argv[0]=='sacct' else answer
    monkeypatch.setattr(S,'command',changed)
    with pytest.raises(ValueError):S.dispatch(root)
    assert not calls and not (root/'production.json').exists()


def test_status_displays_dispatch_and_separates_recorded_summary_from_admission(saved,monkeypatch):
    from part_ev_covariance import status
    root,spec,launch,calls=saved
    monkeypatch.setattr(status.subprocess,'check_output',lambda *a,**kw:'604|PENDING|dispatch|0|30|Dependency')
    before={p.relative_to(root):P.sha(p) for p in root.rglob('*') if p.is_file()}
    result=status.display(root)
    assert result['pipeline']['benchmark_complete'] is True
    assert result['pipeline']['saved_summary_passed'] is None
    assert result['pipeline']['dispatcher_job']=='604' and result['pipeline']['production_jobs']=={}
    assert result['pipeline']['prepare_job']=='601' and result['pipeline']['summary_job']=='603'
    assert result['attempts']==dict(last_observed=0,target=1000000,percent=0)
    assert result['validations']==dict(committed=0,target=50)
    assert result['progress']['percent_to_boundary']==0
    assert before=={p.relative_to(root):P.sha(p) for p in root.rglob('*') if p.is_file()}


def test_reporting_preserves_authenticated_matrix_diagnostics_and_evidence_hash(saved):
    from part_ev_covariance.engine import numerical_evidence
    root,spec,launch,calls=saved
    production=P.production_spec(root);proof=numerical_evidence(root,production)
    assert proof['benchmark_sha256']==P.sha(root/'benchmark.json')
    assert proof['mathematical']['collision']['control_diagonalizes_before_shrinkage'] is True
    assert proof['serialization']['restart_seconds']==max(proof['serialization']['restart_write_samples'])
    raw=P.checked(root/'benchmark.json');raw['checks']['math']['passed']=False
    P.write(root/'benchmark.json',seal(raw))
    with pytest.raises(ValueError,match='evidence changed'):numerical_evidence(root,production)
