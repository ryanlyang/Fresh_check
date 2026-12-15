"""Fake Slurm only: exact unstarted-chain replacement and failure boundaries."""
from copy import deepcopy
from pathlib import Path
import shlex
import pytest
from scripts import replace_part_ev_tigris_unstarted_pipelines as R


@pytest.fixture
def controller(tmp_path,monkeypatch):
    monkeypatch.setattr(R,'ROOT',tmp_path)
    monkeypatch.setattr(R.os,'getuid',lambda:12345,raising=False)
    models={};events=[];states={};fields={};next_job=[900]
    for index,model in enumerate(R.PREFIXES):
        P,S,CLI=R.components(model);cfg=__import__('part_ev_'+model+'.config',fromlist=['config'])
        monkeypatch.setattr(CLI,'ROOT',tmp_path)
        campaign=tmp_path/'checkpoints'/('part_ev_'+model)/'original';source=campaign/'source'
        worker=source/'scripts'/('run_part_ev_'+model+'.py');worker.parent.mkdir(parents=True)
        worker.write_text('# Synthetic worker, never executed.\n')
        P.write(campaign/'source_manifest.json',P.inventory(source))
        launch=dict(schema=cfg.SCHEMA,science_sha256=cfg.science_hash(),output=str(campaign),repo=str(tmp_path),
            platform='tigris',resources=cfg.PLATFORM,policy=cfg.POLICY,tasks=[cfg.TASK],source_sha256=P.verify_snapshot(campaign),
            storage_policy='owned_remaining_plus_reserve_v1',auto_production=True,max_train_hours=480,max_evaluate_hours=24,
            data=str(tmp_path/'no_dataset_is_opened'),account='fixture',python=cfg.PLATFORM['python'],allocation_limit_hours=120)
        if model=='latent_forest':launch.update(single_training_allocation=True,allocation_limit_hours=480)
        launch=P.hashed(launch);P.write(campaign/'launch.json',launch)
        rows=[]
        for offset,phase in enumerate(R.ORDER):
            job=str(100+index*10+offset)
            dep=None if not offset else ('afterany:' if phase=='summary' else 'afterok:')+rows[-1]['job']
            request=S.request(campaign,launch,phase,dependency=dep)
            row=dict(status='recorded',phase=phase,job=job,request=request,cluster='tigris',launch_sha256=launch['content_hash'])
            row['intent_sha256']=P.digest({k:row[k] for k in ('phase','request','cluster','launch_sha256')});rows.append(row)
            states[job]='COMPLETED' if phase=='prepare' else 'PENDING'
            fields[job]=dict(JobId=job,JobName=R.PREFIXES[model]+phase,Partition='tigris',UserId='fixture(12345)',Account='fixture',
                JobState=states[job],RunTime='00:00:01' if phase=='prepare' else '00:00:00',Restarts='0',Priority='100',Reason='Priority',
                SubmitLine=shlex.join(request),StdOut=str(campaign/'logs/%x_%j.out'),StdErr=str(campaign/'logs/%x_%j.err'))
        P.write(campaign/'pipeline_submissions.json',rows)
        models[model]=dict(P=P,S=S,CLI=CLI,cfg=cfg,campaign=campaign,launch=launch,rows=rows,benchmark=rows[1]['job'])
        original=CLI.proposal
        def proposal(args,origin=original):
            launch=origin(args,inspect_environment=False);launch['environment']={'fixture':'SYNTHETIC_ONLY'};return launch
        monkeypatch.setattr(CLI,'proposal',proposal)
        monkeypatch.setattr(S,'dirty_relevant',lambda *a:[])
        monkeypatch.setattr(P,'check_storage',lambda *a,**kw:dict(required_bytes=1,available_bytes=100))
        monkeypatch.setattr(S,'preflight',lambda *a,m=model:events.append(('preflight',m)))
        def freeze(root,output,proposal,P=P,m=model):
            events.append(('freeze',m));output.mkdir(parents=True);(output/'logs').mkdir()
            launch=P.hashed(dict(proposal,source_sha256='b'*64,commit='c'*40));P.write(output/'launch.json',launch)
            return launch
        monkeypatch.setattr(S,'freeze',freeze)
        def command(argv,m=model,**kwargs):
            if argv[:3]==['scontrol','show','job']:
                # Real parser boundaries, with SubmitLine deliberately last.
                f=fields[argv[3]]
                return ' '.join(k+'='+str(v) for k,v in f.items() if k!='SubmitLine')+' SubmitLine='+f['SubmitLine']
            if argv[:3]==['scontrol','show','partition']:return 'PartitionName=tigris State=UP MaxTime=20-00:00:00'
            if argv[:2]==['scontrol','hold']:
                events.append(('hold',m,tuple(argv[2:])))
                for job in argv[2:]:fields[job]['Priority']='0';fields[job]['Reason']='JobHeldUser'
                return ''
            if argv[0]=='scancel':
                events.append(('cancel',m,tuple(argv[1:])))
                for job in argv[1:]:states[job]='CANCELLED';fields[job]['JobState']='CANCELLED'
                return ''
            if argv[0]=='sacct':
                jobs=next(v.split('=',1)[1].split(',') for v in argv if v.startswith('--jobs='))
                return '\n'.join(j+'|'+states[j] for j in jobs)
            if argv[0]=='sbatch':
                events.append(('submit',m,tuple(argv)));next_job[0]+=1;return str(next_job[0])
            raise AssertionError('Unexpected fake command '+repr(argv))
        monkeypatch.setattr(S,'command',command)
    return dict(models=models,events=events,states=states,fields=fields,
        targets=[(m,row['benchmark']) for m,row in models.items()])


def test_readonly_preview_authenticates_all_four_and_keeps_forest(controller):
    c=controller;before=deepcopy(c['states']);rows=R.preview(c['targets'],'fullwalltime1')
    assert [r['action'] for r in rows]==['replace_pending_pipeline']*3+['keep_already_full_walltime']
    assert all(len(r['targets'])==3 for r in rows[:3]) and rows[-1]['targets']==[]
    assert c['states']==before and c['events']==[]
    assert not any(Path(r['replacement']).exists() for r in rows)


def test_replacement_freezes_before_holds_confirms_cancellation_then_queues_one_chain_each(controller):
    c=controller;result=R.replace(c['targets'],'fullwalltime1');events=c['events']
    assert result['status']=='replaced' and len(result['cancelled'])==9 and len(result['submitted'])==3 and len(result['kept'])==1
    assert max(i for i,e in enumerate(events) if e[0]=='freeze')<min(i for i,e in enumerate(events) if e[0]=='hold')
    assert max(i for i,e in enumerate(events) if e[0]=='cancel')<min(i for i,e in enumerate(events) if e[0]=='submit')
    assert all(c['states'][j]=='CANCELLED' for j in result['cancelled'])
    for model in ('scalar_vector','particle_field','relational_template'):
        expected={r['job'] for r in c['models'][model]['rows'][1:]}
        assert set(next(e[2] for e in events if e[:2]==('cancel',model)))==expected
        requests=[e[2] for e in events if e[:2]==('submit',model)]
        assert [r[-1] for r in requests]==R.ORDER and any(v.startswith('--dependency=afterok:') for v in requests[-1])
        assert not any(r[-1].startswith('train') for r in requests)
        P=c['models'][model]['P'];new=P.checked(Path(next(r['output'] for r in result['submitted'] if r['model']==model))/'launch.json')
        assert new['single_training_allocation'] is True and new['allocation_limit_hours']==480
        assert (new['data'],new['account'],new['max_train_hours'],new['max_evaluate_hours'])==(c['models'][model]['launch']['data'],'fixture',480,24)
        assert P.checked(c['models'][model]['campaign']/'launch.json')==c['models'][model]['launch']
    assert not any(e[1]=='latent_forest' for e in events)
    with pytest.raises((FileExistsError,ValueError)):R.replace(c['targets'],'fullwalltime1')
    assert len([e for e in events if e[0]=='submit'])==12


@pytest.mark.parametrize('fault',['owner','name','partition','account','running','elapsed','restart','command','log','source','journal',
    'production','recovery','benchmark_evidence','summary_evidence','prepare_failed','existing_replacement'])
def test_any_changed_scope_or_started_evidence_blocks_all_mutations(controller,fault):
    c=controller;m=c['models']['scalar_vector'];job=m['benchmark'];f=c['fields'][job]
    if fault=='owner':f['UserId']='other(999)'
    if fault=='name':f['JobName']='evreg_tigris_evaluate'
    if fault=='partition':f['Partition']='tier3'
    if fault=='account':f['Account']='other'
    if fault=='running':f['JobState']='RUNNING';c['states'][job]='RUNNING'
    if fault=='elapsed':f['RunTime']='00:00:01'
    if fault=='restart':f['Restarts']='1'
    if fault=='command':f['SubmitLine']+=' extra'
    if fault=='log':f['StdOut']='/foreign/log.out'
    if fault=='source':(m['campaign']/'source/scripts/run_part_ev_scalar_vector.py').write_text('# altered source')
    if fault=='journal':m['P'].write(m['campaign']/'pipeline_submissions.json',m['rows'][:-1])
    if fault=='production':(m['campaign']/'production').mkdir()
    if fault=='recovery':m['P'].write(m['campaign']/'resume_001_submissions.json',[])
    if fault=='benchmark_evidence':m['P'].write(m['campaign']/'benchmark.json',{})
    if fault=='summary_evidence':m['P'].write(m['campaign']/'summary.json',{})
    if fault=='prepare_failed':c['states'][m['rows'][0]['job']]='FAILED'
    if fault=='existing_replacement':(m['campaign'].parent/'scalar_vector_s101_fullwalltime1').mkdir()
    with pytest.raises((ValueError,FileExistsError)):R.replace(c['targets'],'fullwalltime1')
    assert c['events']==[]


def test_preflight_failure_leaves_old_jobs_and_no_new_sources(controller,monkeypatch):
    c=controller
    def fail(*a):raise ValueError('Live request infeasible')
    monkeypatch.setattr(c['models']['particle_field']['S'],'preflight',fail)
    with pytest.raises(ValueError,match='infeasible'):R.replace(c['targets'],'fullwalltime1')
    assert not any(e[0] in ('freeze','hold','cancel','submit') for e in c['events'])


def test_scheduling_race_after_hold_never_cancels_running_work_or_submits(controller,monkeypatch):
    c=controller;S=c['models']['scalar_vector']['S'];original=S.command
    def race(argv,**kwargs):
        result=original(argv,**kwargs)
        if argv[:2]==['scontrol','hold']:
            job=c['models']['scalar_vector']['benchmark'];c['states'][job]='RUNNING';c['fields'][job]['JobState']='RUNNING'
        return result
    monkeypatch.setattr(S,'command',race)
    with pytest.raises(RuntimeError,match='no automatic retry or hold release'):R.replace(c['targets'],'fullwalltime1')
    assert any(e[0]=='hold' for e in c['events']) and not any(e[0] in ('cancel','submit') for e in c['events'])


def test_unconfirmed_cancellation_prevents_any_replacement_submission(controller,monkeypatch):
    c=controller;S=c['models']['scalar_vector']['S'];original=S.command
    monkeypatch.setattr(R.time,'sleep',lambda _:None)
    monkeypatch.setattr(S,'command',lambda argv,**kwargs:'' if argv[0]=='scancel' else original(argv,**kwargs))
    with pytest.raises(RuntimeError,match='no automatic retry'):R.replace(c['targets'],'fullwalltime1')
    assert not any(e[0]=='submit' for e in c['events'])


def test_partial_or_unknown_new_submission_is_durable_and_never_blindly_retried(controller,monkeypatch):
    c=controller;S=c['models']['scalar_vector']['S'];original=S.command
    def ambiguous(argv,**kwargs):return 'unparsed job acknowledgement' if argv[0]=='sbatch' else original(argv,**kwargs)
    monkeypatch.setattr(S,'command',ambiguous)
    with pytest.raises(RuntimeError,match='no automatic retry'):R.replace(c['targets'],'fullwalltime1')
    output=c['models']['scalar_vector']['campaign'].parent/'scalar_vector_s101_fullwalltime1'
    rows=c['models']['scalar_vector']['P'].read(output/'pipeline_submissions.json')
    assert len(rows)==1 and rows[0]['status']=='unknown'
    with pytest.raises((ValueError,FileExistsError)):R.replace(c['targets'],'fullwalltime1')


def test_cli_refuses_mutation_without_review_and_duplicate_or_foreign_targets():
    for args in (['--target','scalar_vector:101','--tag','x','--replace'],
            ['--target','scalar_vector:101','--target','scalar_vector:102','--tag','x'],
            ['--target','modes:101','--tag','x'],['--target','scalar_vector:101','--tag','../outside']):
        with pytest.raises(SystemExit):R.main(args)
