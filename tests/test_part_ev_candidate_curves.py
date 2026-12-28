"""Synthetic metadata-only fixtures; no trainer, checkpoint or jet data imports."""
import json
from pathlib import Path
import shutil
import pytest
from scripts import show_part_ev_candidate_curves as V


def write(path,row,*,seal=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    if seal:row=dict(row,content_hash=V.digest(row))
    path.write_text(json.dumps(row))
    return V.read(path)[1]


@pytest.fixture
def data(tmp_path):
    base=tmp_path/'checkpoints';reference=base/V.REFERENCE
    task=dict(architecture='state_layerwise',run_id='EV_STATE_LAYERWISE_RANGER',seed=101,recipe='ranger_full_v1')
    write(reference/'campaign.json',dict(task=task,tasks=[task],parameters={'state_layerwise':2327462},recipes={'ranger_full_v1':V.RECIPE}))
    run=reference/'runs'/task['run_id']/'seed_101'
    for i,a in enumerate((.80,.81,.82),1):write(run/f'validation/check_{i:02d}.json',dict(check=i,step=20000*i,events=1280000,accuracy=a),seal=False)
    candidates=[]
    for family,job,values in (
        ('part_ev_scalar_vector_sporc','22231778',(.801,.812)),
        ('part_ev_particle_field_sporc','22231987',(.795,)),
        ('part_ev_latent_forest_sporc','22232013',(.803,.811)),
        ('part_ev_sparse_code_sporc','22257027',(.802,)),
        ('part_ev_mixed_orthogonal_sporc','22265799',(.804,)),
        ('part_ev_measurement_axial_half_sporc','22267144',(.805,)),
        ('part_ev_relational_compiled_sporc','22267877',(.806,)),
    ):
        campaign=base/family/('fixture_'+job)
        journal='production_submissions.json'
        if family=='part_ev_mixed_orthogonal_sporc':
            # The original allocation expired before starting. The eight-day
            # retry has a separate journal in the same campaign directory.
            write(campaign/journal,[dict(phase='train',status='recorded',job='22262951')],seal=False)
            journal='resume_001_submissions.json'
        phase='train_000' if family=='part_ev_relational_compiled_sporc' else 'train'
        write(campaign/journal,[dict(phase=phase,status='recorded',job=job)],seal=False)
        task=dict(architecture='candidate',run_id='RUN_'+job,seed=101,recipe='ranger_full_v1')
        write(campaign/'production.json',dict(tasks=[task],recipes={'ranger_full_v1':V.RECIPE}))
        spec,_=V.read(campaign/'production.json');run=campaign/'production/runs'/task['run_id']/'seed_101';refs=[]
        for i,a in enumerate(values,1):
            path=run/f'validation/check_{i:02d}.json'
            sha=write(path,dict(check=i,step=20000*i,events=1280000,accuracy=a,task=task,production_sha256=spec['content_hash']))
            refs.append(dict(file=f'validation/check_{i:02d}.json',sha256=sha))
        write(run/'restart_index.json',dict(campaign=spec['content_hash'],latest={'state':dict(checks=refs,validated_checks=len(refs))}))
        (run/'payload.pt').write_text('never open this model payload')
        candidates.append((job,campaign,run))
    return base,reference,candidates


def test_same_check_deltas_common_cutoff_and_read_only_json_only(data,monkeypatch):
    base,reference,candidates=data
    files={p:p.read_bytes() for p in base.rglob('*') if p.is_file()}
    original=Path.read_bytes
    def metadata_only(path,*a,**kw):
        assert path.suffix=='.json'
        return original(path,*a,**kw)
    with monkeypatch.context() as patch:
        patch.setattr(Path,'read_bytes',metadata_only)
        report=V.report(base,[r[0] for r in candidates],reference)
    assert '+0.1000' in report and '-0.5000' in report
    assert 'Sparse-code: job 22257027, 1/50 committed checks' in report
    assert 'Sparse-code: 80.2000% (+0.2000 pp)' in report
    assert 'Mixed-ortho: job 22265799, 1/50 committed checks' in report
    assert 'Mixed-ortho: 80.4000% (+0.4000 pp)' in report
    assert 'Axial-half: job 22267144, 1/50 committed checks' in report
    assert 'Rel-compiled: job 22267877, 1/50 committed checks' in report
    assert 'common completed check 1' in report and 'Scalar/vector: 80.1000%' in report
    assert '\n    3 ' not in report and 'not a full dataset epoch' in report
    assert files=={p:p.read_bytes() for p in base.rglob('*') if p.is_file()}


def test_orphan_validation_is_not_a_committed_result(data):
    base,reference,candidates=data;job,campaign,run=candidates[1]
    write(run/'validation/check_02.json',dict(check=2,step=40000,events=1280000,accuracy=.99))
    rows,_=V.candidate_curve(campaign)
    assert list(rows)==[1] and '99.0000' not in V.report(base,[job],reference)


def test_duplicate_or_unknown_job_cannot_select_a_different_campaign(data):
    base,reference,candidates=data;job,campaign,run=candidates[0]
    with pytest.raises(ValueError,match='found 0'):V.locate(base,['999999'])
    other=campaign.parent/'duplicate';other.mkdir()
    shutil.copyfile(campaign/'production_submissions.json',other/'production_submissions.json')
    with pytest.raises(ValueError,match='found 2'):V.locate(base,[job])


def test_changed_committed_json_is_rejected(data):
    base,reference,candidates=data;job,campaign,run=candidates[0]
    path=run/'validation/check_01.json';row,_=V.read(path);row.pop('content_hash');row['accuracy']=.99;write(path,row)
    with pytest.raises(ValueError,match='identity/hash mismatch'):V.candidate_curve(campaign)


@pytest.mark.parametrize('fault',['seed','interval','population','reference_variant'])
def test_incompatible_comparisons_are_rejected(data,fault):
    base,reference,candidates=data
    if fault=='population':
        path=reference/'runs/EV_STATE_LAYERWISE_RANGER/seed_101/validation/check_01.json';r,_=V.read(path);r['events']=5000000
    else:
        path=reference/'campaign.json';r,_=V.read(path);r.pop('content_hash')
        if fault=='seed':r['task']['seed']=202
        elif fault=='interval':r['recipes']['ranger_full_v1']['steps_per_epoch']=10000
        else:r['parameters']={'state_layerwise':123}
    write(path,r)
    with pytest.raises(ValueError):V.reference_curve(reference)
