import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_rts_eval_recovery import protocol as P,submission as S
from scripts import submit_part_ev_rts_eval_recovery as CLI,run_part_ev_rts_eval_recovery as W


@pytest.fixture
def retry(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();(repo/'.gitignore').write_text('checkpoints/\n')
    for name in ('part_ev_rts_eval_recovery/protocol.py','scripts/run_part_ev_rts_eval_recovery.py','sbatch/run_part_ev_rts_eval_recovery.sh'):
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# frozen\n')
    for args in (['init',str(repo)],['-C',str(repo),'add','.'],['-C',str(repo),'-c','user.name=Test','-c','user.email=test@invalid','commit','-m','fixture']):
        subprocess.run(['git',*args],capture_output=True,check=True)
    campaign=repo/'checkpoints/part_ev_rts_tigris/support';campaign.mkdir(parents=True);(campaign/'original').write_text('immutable')
    output=repo/'checkpoints/part_ev_rts_eval_recovery/retry'
    evidence=dict(fixed=dict(campaign=str(campaign),repo=str(repo),python=sys.executable,account='fixture',
        production_sha256='plan',checkpoint_sha256='best',files={'selected':'sha'},jobs=dict(train='100',evaluate='101',report='102'),max_evaluate_hours=24),
        cache={'committed.npz':'unchanged'},completed_files=45,total_files=50,evaluation_complete=False,report_complete=False)
    launch=S.freeze(repo,output,dict(schema=P.SCHEMA,repo=str(repo),campaign=str(campaign),output=str(output),
        python=sys.executable,hours=4,phases=['evaluate','report'],reviewed=True,evidence=evidence))
    monkeypatch.setattr(P,'inspect',lambda *a:copy.deepcopy(evidence))
    flags=dict(live=False,ambiguous=False,test_fail=False);calls=[];original=S.command
    def command(argv,**kw):
        if argv[0]=='sacct':return '\n'.join(f'{j}|'+('RUNNING' if flags['live'] else 'COMPLETED' if j=='100' else 'CANCELLED')+'|0:0' for j in ('100','101','102'))
        if argv[0]=='scontrol':return 'State=UP MaxTime=20-00:00:00'
        if argv[0]=='squeue':return ''
        if argv[0]=='sbatch':
            if '--test-only' in argv:
                if flags['test_fail']:raise subprocess.CalledProcessError(1,argv)
                return 'valid'
            calls.append(argv);return 'ambiguous' if flags['ambiguous'] else str(200+len(calls))+';tigris'
        return original(argv,**kw)
    monkeypatch.setattr(S,'command',command)
    monkeypatch.setattr(S.shutil,'which',lambda n:'/fake/'+n);monkeypatch.setattr(S.shutil,'disk_usage',lambda *a:SimpleNamespace(free=100*2**30))
    return repo,campaign,output,launch,evidence,calls,flags


def test_only_evaluation_and_report_reuse_original_campaign(retry):
    _,campaign,output,launch,evidence,calls,_=retry;before={n.name:P.sha(n) for n in campaign.iterdir()}
    result=S.dispatch(output,launch)
    assert result['completed_files_reused']==45 and len(calls)==2 and set(result['jobs'])=={'evaluate','report'}
    assert '--time=240' in calls[0] and '--gres=gpu:gh200:1' in calls[0] and '--mem=128G' in calls[0]
    assert '--dependency=afterok:201' in calls[1] and '--time=60' in calls[1]
    assert not any(a.startswith(('--gres=','--signal=')) for a in calls[1])
    assert before=={n.name:P.sha(n) for n in campaign.iterdir()} and not list(campaign.glob('*recovery*'))
    assert P.load(output)==launch and S.dispatch(output,launch)['status']=='already_submitted' and len(calls)==2
    for phase in ('train','benchmark','prepare'):
        with pytest.raises(ValueError):S.request(output,launch,phase)


@pytest.mark.parametrize('kind',['live','accounting','preflight','ambiguous','owner'])
def test_duplicate_and_uncertain_retry_conditions_block(retry,monkeypatch,kind):
    _,_,output,launch,_,calls,flags=retry
    if kind=='live':flags['live']=True
    elif kind=='accounting':monkeypatch.setattr(S,'states',lambda *a:(_ for _ in ()).throw(ValueError('incomplete accounting')))
    elif kind=='preflight':flags['test_fail']=True
    elif kind=='ambiguous':flags['ambiguous']=True
    else:P.write(S.owner_path(launch),{'output':'another recovery'})
    with pytest.raises((ValueError,subprocess.CalledProcessError)):S.dispatch(output,launch)
    if kind=='ambiguous':
        assert len(calls)==1
        with pytest.raises(ValueError):S.dispatch(output,launch)
        assert len(calls)==1
    else:assert not calls


def test_evidence_allows_additional_committed_chunks_but_never_changed_ones(retry):
    _,_,_,launch,current,_,_=retry
    more=copy.deepcopy(current);more['cache']['next.npz']='new';more['completed_files']=46
    P.verify_evidence(launch,more)
    for change in ('checkpoint','chunk','progress'):
        bad=copy.deepcopy(current)
        if change=='checkpoint':bad['fixed']['checkpoint_sha256']='other'
        elif change=='chunk':bad['cache']['committed.npz']='other'
        else:bad['completed_files']=44
        with pytest.raises(ValueError):P.verify_evidence(launch,bad)


def test_already_evaluated_support_queues_only_cpu_report(retry):
    _,_,output,launch,evidence,calls,_=retry
    evidence.update(completed_files=50,evaluation_complete=True)
    changed=dict(launch);changed.pop('content_hash');changed['phases']=['report'];changed['evidence']=evidence
    changed=P.hashed(changed);P.write(output/'launch.json',changed)
    assert P.load(output)['phases']==['report']
    result=S.dispatch(output,changed)
    assert set(result['jobs'])=={'report'} and len(calls)==1
    assert not any(a.startswith(('--gres=','--signal=')) for a in calls[0])


def test_frozen_worker_executes_original_worker_not_new_science(retry,monkeypatch):
    _,campaign,output,launch,_,_,_=retry;S.dispatch(output,launch)
    monkeypatch.setattr(W,'ROOT',output/'source');monkeypatch.setattr(W,'platform',SimpleNamespace(system=lambda:'Linux',machine=lambda:'aarch64'))
    calls=[];monkeypatch.setattr('os.execv',lambda path,argv:calls.append((path,argv)))
    W.main(['--phase','evaluate','--output',str(output)])
    assert calls==[('/usr/bin/bash',['bash',str(campaign/'source/sbatch/run_part_ev_rts_tigris.sh'),str(campaign),'evaluate'])]
    with pytest.raises(SystemExit):W.main(['--phase','train','--output',str(output)])


def test_cli_requires_explicit_review_and_canonical_disjoint_paths(retry,monkeypatch):
    repo,campaign,output,_,_,_,_=retry;monkeypatch.setattr(CLI,'ROOT',repo)
    args=['--mode','submit','--campaign',str(campaign),'--output',str(output.parent/'fresh')]
    with pytest.raises(SystemExit):CLI.parse(args)
    assert CLI.parse(args+['--reviewed']).evaluate_hours==4
    with pytest.raises(SystemExit):CLI.parse(args[:-1]+[str(campaign),'--reviewed'])
    with pytest.raises(SystemExit):CLI.parse(args+['--reviewed','--evaluate-hours','25'])


def test_controller_authority_and_source_tampering_are_rejected(retry):
    _,_,output,launch,_,_,_=retry
    changed=dict(launch);changed.pop('content_hash');changed['phases']=['train','evaluate','report']
    P.write(output/'launch.json',P.hashed(changed))
    with pytest.raises(ValueError):P.load(output)
    P.write(output/'launch.json',launch)
    (output/'source/part_ev_rts_eval_recovery/protocol.py').write_text('changed')
    with pytest.raises(ValueError,match='controller'):P.load(output)


def test_cold_inspector_validates_cached_npz_and_selection_without_donor_writes(tmp_path,monkeypatch):
    import numpy as np
    root=tmp_path/'original';source=root/'source/part_ev_rts_tigris';source.mkdir(parents=True)
    (source/'__init__.py').write_text('')
    # Only the original protocol/engine are stubbed: execute the REAL cold
    # inspector algorithm against real NPZ/sidecar/checkpoint files.
    (source/'protocol.py').write_text('''import json,hashlib
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(r):return hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def launch_config(r):return read(r/'launch.json')
def load_production(r):return read(r/'production.json')
def check_storage(*a,**kw):return 0
def run_directory(r,p):return r/'runs/SUPPORT/seed_101'
''')
    (source/'submission.py').write_text("def ledger(*a):return dict(train='100',evaluate='101',report='102')\n")
    (source/'production.py').write_text("from . import protocol as P\ndef audit_training(root,plan):return dict(checkpoint_sha256=P.sha(root/'runs/SUPPORT/seed_101/best_model_val.pt'))\n")
    launch=P.hashed(dict(model_kind='support',repo=str(tmp_path),python=sys.executable,account='fixture',source={'stub':'source'},
        admission={'donor':{'content_hash':'donor'}},max_evaluate_hours=24))
    task={'run_id':'SUPPORT','seed':101};records=[dict(name=f'{i:03d}.root',num_entries=100000) for i in range(50)]
    plan=dict(content_hash='prod',task=task,inventory={'splits':{'val':{'files':records}}})
    run=root/'production/runs/SUPPORT/seed_101';run.mkdir(parents=True)
    (run/'best_model_val.pt').write_bytes(b'checkpoint');checksum=P.sha(run/'best_model_val.pt')
    for name,row in [('launch.json',launch),('production.json',plan),('production/campaign.json',plan),('campaign.json',{}),('benchmark.json',{}),
        ('summary.json',{}),('production_intent.json',dict(status='recorded',phase='report',job='102')),
        ('production/selection/locked_checkpoints.json',dict(campaign_sha256='prod',checkpoints=[dict(task=task,checkpoint=str((run/'best_model_val.pt').resolve()),sha256=checksum)])),
        ('production/runs/SUPPORT/seed_101/training_complete.json',{}),('production/runs/SUPPORT/seed_101/optimizer.json',{})]:P.write(root/name,row)
    (root/'production_job_ids.tsv').write_text('train\t100\nevaluate\t101\nreport\t102\n')
    owner=root.parent/(P.digest(dict(model='support',donor='donor'))+'.production-owner.json');P.write(owner,dict(output=str(root),campaign_sha256='prod'))
    directory=run/'full_validation';directory.mkdir()
    path=directory/'file_000.npz';np.savez(path,logits=np.zeros((100000,10),np.float32),labels=np.arange(100000)%10)
    P.write(path.with_suffix('.json'),dict(contract=dict(campaign_sha256='prod',checkpoint_sha256=checksum,file=records[0],entry_start=0,entry_stop=100000),sha256=P.sha(path)))
    monkeypatch.setattr(P,'PYTHON',sys.executable)
    before={str(p.relative_to(root)):P.sha(p) for p in root.rglob('*') if p.is_file()}
    result=P.inspect(root)
    assert result['completed_files']==1 and not result['evaluation_complete'] and len(result['cache'])==2
    assert before=={str(p.relative_to(root)):P.sha(p) for p in root.rglob('*') if p.is_file()}
    good=P.read(path.with_suffix('.json'));path.with_suffix('.json').write_text('{}')
    with pytest.raises(subprocess.CalledProcessError):P.inspect(root)
    P.write(path.with_suffix('.json'),good)
    P.write(directory/'metrics.json',dict(campaign_sha256='prod',checkpoint_sha256=checksum,task=task,metrics={'events':5000000}))
    with pytest.raises(subprocess.CalledProcessError):P.inspect(root)  # One committed file cannot claim 5M completion.
