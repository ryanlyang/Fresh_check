"""New forest pipelines request full walltime; no legacy-short default."""
from copy import deepcopy
import pytest
from scripts import submit_part_ev_latent_forest_sporc as CLI
from part_ev_latent_forest_sporc import protocol as P,submission as S,continuation as C
from part_ev_latent_forest_sporc.config import TASK
from tests.test_part_ev_latent_forest_sporc_continuation import measured


def test_default_requests_whole_recommended_training_with_margin_and_recovery():
    launch=dict(max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=480)
    rec=C.recommend(*measured(1.),launch,audit_seconds=3.)
    assert rec['segments']==1 and rec['continuation_attempt_boundaries']==[0,1000000]
    assert rec['margin']==1.3 and rec['train_allocations_minutes'][0]>120*60
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    request=S.request('/owned',dict(launch,account='fixture'),'train',plan=plan)
    assert '--time='+str(rec['train_allocations_minutes'][0]) in request
    assert '--no-requeue' in request and '--signal=B:TERM@900' in request
    assert C.production_order(plan)==['train','complete','evaluate','report']
    with pytest.raises(ValueError,match='one reviewed allocation'):
        C.recommend(*measured(1.),dict(launch,allocation_limit_hours=120),audit_seconds=3.)
    explicit=C.recommend(*measured(1.),dict(launch,allocation_limit_hours=120,single_training_allocation=False),audit_seconds=3.)
    assert explicit['segments']>1


@pytest.mark.parametrize('fault',['segments','boundaries','missing_minutes','split_minutes','short_phase'])
def test_full_allocation_rejects_segmented_or_incomplete_request(fault):
    rec=C.recommend(*measured(),dict(max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=480),audit_seconds=3.)
    phase='train'
    if fault=='segments':rec['segments']=2
    if fault=='boundaries':rec['continuation_attempt_boundaries']=[0,250000]
    if fault=='missing_minutes':rec.pop('train_allocations_minutes')
    if fault=='split_minutes':rec['train_allocations_minutes']*=2
    if fault=='short_phase':phase='train_000'
    with pytest.raises(ValueError):S.request('/owned',dict(account='fixture'),phase,plan=dict(authorizes_training=True,tasks=[TASK],recommendation=rec))


def test_default_resolves_actual_live_limit_without_claiming_full_feasibility(monkeypatch):
    for maximum,expected in [('20-00:00:00',480),('10-00:00:00',240),('UNLIMITED',480)]:
        monkeypatch.setattr(S,'command',lambda *a,m=maximum,**kw:'PartitionName=tier3 State=UP MaxTime='+m)
        assert S.allocation_limit(dict(allocation_limit_hours=None,max_train_hours=480))==expected
    assert S.allocation_limit(dict(allocation_limit_hours=600,max_train_hours=480))==600
    args=CLI.parse(['--mode','plan','--output','x'])
    assert not args.allow_bounded_continuation and args.allocation_hours is None
    for mode in ('resume','dispatch'):
        with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--reviewed','--output','x','--allow-bounded-continuation'])


def test_scontrol_tres_keys_and_owned_log_patterns_are_not_wildcards(tmp_path):
    row=S.parse_scontrol('JobId=123 TRES=cpu=8 TresPerNode=gres/gpu:a100:2 TRESPerTask=cpu=8 StdOut=/owned/logs/%x_%j.out SubmitLine=sbatch --time=330')
    assert row['TresPerNode']=='gres/gpu:a100:2' and row['SubmitLine']=='sbatch --time=330'
    with pytest.raises(ValueError):S.parse_scontrol('JobId=123 JobId=124')
    args=['--output='+str(tmp_path/'logs/%x_%j.out'),'--error='+str(tmp_path/'logs/%x_%j.err')]
    for out,err in [(str(tmp_path/'logs/%x_%j.out'),str(tmp_path/'logs/%x_%j.err')),
            (str(tmp_path/'logs/name_123.out'),str(tmp_path/'logs/name_123.err'))]:
        S.verify_log_paths(tmp_path,'name','123',args,out,err)
    with pytest.raises(ValueError):S.verify_log_paths(tmp_path,'name','123',args,str(tmp_path/'logs/*123.out'),str(tmp_path/'logs/name_123.err'))


def test_actual_target_quota_is_required_without_remote_queries(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from part_ev_latent_forest import storage as Q
    monkeypatch.setattr(P.platform,'system',lambda:'Linux');monkeypatch.setattr(P.platform,'machine',lambda:'x86_64')
    monkeypatch.setattr(P.shutil,'disk_usage',lambda p:SimpleNamespace(free=100*2**30))
    monkeypatch.setattr(Q,'snapshot',lambda p:dict(verified=True,source='quota_blocks_1024',available_bytes=1,
        records=[dict(filesystem='fixture',limit_bytes=100,used_bytes=99)]))
    with pytest.raises(OSError,match='headroom'):P.check_storage(dict(output=str(tmp_path),auto_production=False))
