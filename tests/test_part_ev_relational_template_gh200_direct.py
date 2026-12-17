"""Direct-route controller fixtures; no Slurm, remote host or jet payloads are used."""
import json
import shlex
import time
from types import SimpleNamespace
from pathlib import Path
import pytest
from scripts import submit_part_ev_relational_template_gh200 as cli
from part_ev_relational_template_gh200 import direct as D,protocol as P,submission as S,config as C


def test_opt_in_is_fresh_explicit_and_cannot_authorize_an_ordinary_output(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'ROOT',tmp_path)
    output=tmp_path/'checkpoints/part_ev_relational_template_gh200/direct'
    args=cli.parse(['--mode','plan','--output',str(output),'--skip-benchmark'])
    launch=cli.proposal(args,inspect_environment=False)
    assert D.enabled(launch) and launch['auto_production'] and D.phases(launch)==['prepare','dispatch']
    assert D.preview(launch,C.MINUTES)['phases_minutes']['train']==28800
    assert not output.exists()
    with pytest.raises(SystemExit):cli.parse(['--mode','pipeline','--output',str(output),'--skip-benchmark'])
    with pytest.raises(SystemExit):cli.parse(['--mode','dispatch','--output',str(output),'--skip-benchmark','--reviewed'])
    with pytest.raises(SystemExit):cli.parse(['--mode','plan','--output',str(output),'--skip'])
    ordinary=cli.proposal(cli.parse(['--mode','plan','--output',str(output)]),inspect_environment=False)
    assert not D.enabled(ordinary) and D.phases(ordinary)==['prepare','benchmark','summary','dispatch']
    with pytest.raises(ValueError):S.request(output,ordinary,'train',plan=D.preflight_plan(launch))
    with pytest.raises(ValueError):S.request(output,launch,'benchmark')
    bad=dict(launch,direct_training=dict(D.policy(),benchmark_admitted=True))
    with pytest.raises(ValueError):D.enabled(bad)


@pytest.fixture
def run(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'ROOT',tmp_path)
    output=tmp_path/'checkpoints/part_ev_relational_template_gh200/direct';output.mkdir(parents=True)
    args=cli.parse(['--mode','pipeline','--output',str(output),'--skip-benchmark','--reviewed'])
    launch=cli.proposal(args,inspect_environment=False)
    launch.update(source_sha256='frozen',environment={'fixture':'not a remote environment'})
    P.write(output/'launch.json',P.hashed(launch))
    monkeypatch.setattr(P,'verify_snapshot',lambda *a:'frozen')
    load_launch=P.load_launch
    monkeypatch.setattr(P,'load_launch',lambda path,**kw:load_launch(path))
    launch=P.load_launch(output)
    spec=P.hashed(dict(schema=C.SCHEMA,science=C.SCIENCE,science_sha256=C.science_hash(),
        launch_sha256=launch['content_hash'],source_sha256='frozen',tasks=[C.TASK],parameters=C.COUNTS,
        environment=launch['environment'],inventory={},data_contents_sha256='data',data_config_sha256='yaml',
        model_inventories={},initial_parameter_sha256={},recipes={},identity_policy=C.IDENTITY_POLICY,
        input_quality_sha256='quality',authorizes_training=False,direct_training=D.policy()))
    monkeypatch.setattr(P,'load',lambda *a,**kw:spec)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:{})
    monkeypatch.setattr(S,'scheduler_user',lambda:'owner')
    monkeypatch.setattr(S.shutil,'which',lambda x:x)
    sim=SimpleNamespace(output=output,launch=launch,spec=spec,calls=[],previews=[],prepare_state='COMPLETED',
        limit='20-00:00:00',unknown=None,corrupt=None)
    def command(argv,**kw):
        if argv[0]=='squeue' or argv[:3]==['scontrol','show','reservation']:return ''
        if argv[:3]==['scontrol','show','partition']:return 'State=UP MaxTime='+sim.limit
        if argv[:2]==['sbatch','--test-only']:sim.previews.append(argv);return ''
        if argv[0]=='sbatch':
            sim.calls.append(argv)
            return 'ambiguous' if argv[-1]==sim.unknown else str(1000+len(sim.calls))
        assert argv[0]=='sacct'
        ids=next(a.split('=',1)[1] for a in argv if a.startswith('--jobs=')).split(',');lines=[]
        for job in ids:
            request=sim.calls[int(job)-1001];phase=request[-1]
            flags=dict(a[2:].split('=',1) for a in request if a.startswith('--') and '=' in a)
            state=sim.prepare_state if phase=='prepare' else 'RUNNING'
            if 'JobName' not in argv[-1]:lines.append(job+'|'+state);continue
            nodes=int(flags['nodes']);memory=nodes*int(flags['mem'][:-1]);cpu=nodes*int(flags['cpus-per-task'])
            tres=f'node={nodes},cpu={cpu},mem={memory}G'
            if 'gres' in flags:tres+=f',gres/gpu:gh200={nodes}'
            row=[job,flags['job-name'],'owner',args.account,'tigris',state,tres,'0:0',shlex.join(request),flags['output'],flags['error']]
            if sim.corrupt is not None:sim.corrupt(row)
            lines.append('|'.join(row))
        return '\n'.join(lines)
    monkeypatch.setattr(S,'command',command)
    monkeypatch.setenv('SLURM_JOB_ID','1002')
    return sim


def queue(run):
    assert S.finish_pipeline(run.output,run.launch)['jobs']=={'prepare':'1001','dispatch':'1002'}
    assert [a[-1] for a in run.calls]==['prepare','dispatch']
    assert '--dependency=afterok:1001' in run.calls[1]
    assert len(run.previews)==3 and '--time=28800' in run.previews[-1]
    assert '--nodes=2' in run.previews[-1] and all('--test-only' in a for a in run.previews)


def test_direct_dispatch_is_automatic_twenty_days_and_never_claims_admission(run):
    queue(run)
    assert S.finish_pipeline(run.output,run.launch)['status']=='already_queued'
    result=S.dispatch(run.output)
    assert list(result['jobs'])==['train','complete','evaluate','report']
    assert [a[-1] for a in run.calls]==['prepare','dispatch','train','complete','evaluate','report']
    assert {'--time=28800','--nodes=2','--gres=gpu:gh200:1'}<=set(run.calls[2])
    assert '--dependency=afterany:1003' in run.calls[3] and '--dependency=afterok:1004' in run.calls[4]
    assert not any((run.output/name).exists() for name in ('benchmark.json','summary.json','production.json'))
    review=P.review(run.output)
    assert review['preparation_verified'] and not review['passed'] and not review['benchmark_admitted']
    assert S.dispatch(run.output)['status']=='already_submitted' and len(run.calls)==6


def test_public_cli_queues_only_prepare_and_dispatch_with_matching_preflight_launcher(run,monkeypatch):
    args=cli.parse(['--mode','pipeline','--output',str(run.output),'--skip-benchmark','--reviewed'])
    original=S.command
    def command(argv,**kw):return 'fixture-commit' if argv[0]=='git' else original(argv,**kw)
    monkeypatch.setattr(S,'command',command)
    monkeypatch.setattr(cli,'proposal',lambda *a,**kw:dict(run.launch))
    monkeypatch.setattr(S,'freeze',lambda *a:run.launch)
    cli.launch(args)
    assert [a[-1] for a in run.calls]==['prepare','dispatch']
    assert len(run.previews)==6
    assert all(a[-3]==run.previews[0][-3] for a in run.previews[:3])
    assert all(a[-3]==run.previews[3][-3] for a in run.previews[3:])
    assert all('--time=28800' in run.previews[i] for i in (2,5))


def test_separate_direct_outputs_may_both_submit_production_without_cross_run_selection(run,monkeypatch):
    queue(run);S.dispatch(run.output);original=(run.output/'direct_request.json').read_bytes()
    second=run.output.parent/'second_independent_output';second.mkdir()
    launch=dict(run.launch);launch.pop('content_hash');launch['output']=str(second)
    launch=P.hashed(launch);P.write(second/'launch.json',launch)
    spec=dict(run.spec);spec.pop('content_hash');spec['launch_sha256']=launch['content_hash'];spec=P.hashed(spec)
    monkeypatch.setattr(P,'load',lambda out,**kw:spec if Path(out)==second else run.spec)
    result=S.finish_pipeline(second,launch);monkeypatch.setenv('SLURM_JOB_ID',result['jobs']['dispatch'])
    assert list(S.dispatch(second)['jobs'])==['train','complete','evaluate','report']
    assert len([a for a in run.calls if a[-1]=='train'])==2
    assert (run.output/'direct_request.json').read_bytes()==original


@pytest.mark.parametrize('fault',['prepare_failed','wrong_owner','wrong_resources','wrong_command','wrong_dependency'])
def test_bad_preparation_or_dispatch_identity_blocks_direct_training(run,fault):
    queue(run)
    if fault=='prepare_failed':run.prepare_state='FAILED'
    else:
        def corrupt(row):
            if fault=='wrong_owner':row[2]='someone_else'
            elif fault=='wrong_resources':row[6]='node=1,cpu=1,mem=1G'
            elif fault=='wrong_command':row[8]+=' --extra'
            elif fault=='wrong_dependency':row[8]=row[8].replace('afterok:1001','afterok:9999')
        run.corrupt=corrupt
    with pytest.raises(ValueError):S.dispatch(run.output)
    assert len(run.calls)==2


def test_unknown_acknowledgement_cannot_duplicate_the_owned_production(run):
    queue(run);run.unknown='train'
    with pytest.raises(ValueError):S.dispatch(run.output)
    with pytest.raises(ValueError):S.dispatch(run.output,reviewed=True)
    assert len(run.calls)==3


def test_failed_benchmark_from_another_output_has_no_dependency_on_direct_route(run):
    foreign=run.output.parent/'separate_benchmarked_output';foreign.mkdir()
    (foreign/'benchmark.json').write_text('{"complete":false,"error":"retained original failure"}')
    before=(foreign/'benchmark.json').read_bytes()
    queue(run);S.dispatch(run.output)
    assert (foreign/'benchmark.json').read_bytes()==before
    assert all(str(foreign) not in ' '.join(a) for a in run.calls)


def test_worker_binds_actual_owned_runtime_before_training_and_keeps_completion_gate(run,monkeypatch):
    from scripts import run_part_ev_relational_template_gh200 as worker
    from part_ev_relational_template_gh200.context import context
    from part_ev_relational_template_gh200 import execution,verification
    queue(run);S.dispatch(run.output);ctx=context();R=ctx.runtime;calls=[]
    gpu=dict(name='fixture GH200',capability=[9,0],driver='fixture',total_memory=80*2**30,cuda_rng_state_bytes=1024)
    monkeypatch.setattr(execution,'configure',lambda *a:None)
    class Session:
        def __init__(self,*a):self.phase='fixture'
        def __enter__(self):return self
        def __exit__(self,*a):pass
    monkeypatch.setattr(execution,'Session',Session)
    monkeypatch.setattr(R,'setup',lambda l,training=True:(0,2 if training else 1,'device',gpu))
    monkeypatch.setattr(R,'gather',lambda value,w:[value]*w)
    monkeypatch.setattr(R,'root_call',lambda action,*a:action())
    monkeypatch.setattr(verification,'compiler_checks',lambda *a,**kw:calls.append('normal_startup_compiler_checks'))
    monkeypatch.setattr(ctx.engine,'train',lambda out,spec,*a:calls.append(spec))
    monkeypatch.setenv('SLURM_PROCID','0');monkeypatch.setenv('SLURM_NTASKS','2')
    monkeypatch.setenv('SLURM_JOB_ID','1003');monkeypatch.setenv('EVRELATIONAL_GH200_STARTED_AT',str(time.time()-1))
    monkeypatch.setenv('SLURM_JOB_END_TIME',str(time.time()+20*86400))
    assert worker.main(worker.parse(['--phase','train','--output',str(run.output)]))==0
    plan=P.load_production(run.output)
    assert calls==['normal_startup_compiler_checks',plan] and R.ATTEMPT_LIMIT==1000000
    assert plan['benchmark_admitted'] is False and plan['runtime']['world_size']==2
    assert plan['runtime']['local_batch']==256 and plan['original_train_job']=='1003'
    assert worker.main(worker.parse(['--phase','review','--output',str(run.output)]))==0
    assert P.review(run.output)['passed'] is False
    with pytest.raises(FileNotFoundError):worker.main(worker.parse(['--phase','complete','--output',str(run.output)]))
    pointer=P.run_directory(run.output)/'restart_index.json';P.write(pointer,{'fixture':'progress'})
    with pytest.raises(ValueError,match='progress'):worker.main(worker.parse(['--phase','train','--output',str(run.output)]))
    changed=dict(plan['runtime'],gpu=dict(gpu,driver='changed'))
    with pytest.raises(ValueError,match='Runtime differs'):D.bind_runtime(S,run.output,P.checked(run.output/'direct_request.json'),changed)
    P.write(run.output/'resume_001_origin.json',P.hashed(dict(production_sha256=plan['content_hash'],
        reviewed=True,first_phase='train',restart_index_sha256=P.sha(pointer))))
    job=S.submit_one(run.output,run.launch,'train',prefix='resume_001',plan=plan)
    monkeypatch.setenv('SLURM_JOB_ID',job)
    assert worker.main(worker.parse(['--phase','train','--output',str(run.output)]))==0
    assert calls[-1]==plan and '--time=28800' in run.calls[-1]


def test_live_shorter_limit_rejects_without_submitting(run):
    run.limit='19-23:59:59'
    with pytest.raises(ValueError):S.preflight(run.output,run.launch,[S.request(run.output,run.launch,'prepare')])
    assert not run.calls
