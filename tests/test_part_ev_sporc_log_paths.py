"""Labelled fake Slurm records exercise identity gates; no scheduler is called."""
from copy import deepcopy
import importlib
import shlex
from types import SimpleNamespace
import pytest


@pytest.fixture(params=['scalar_vector','particle_field','relational_template'])
def campaign(request,tmp_path,monkeypatch):
    package='part_ev_'+request.param+'_sporc'
    S=importlib.import_module(package+'.submission');P=importlib.import_module(package+'.protocol')
    launch=dict(content_hash='a'*64,account='reu-aisocial',output=str(tmp_path),
        python='/existing/python',auto_production=True)
    calls=[]
    def fake_submit(argv,**kwargs):
        calls.append(argv);return str(22226678+len(calls))
    monkeypatch.setattr(S,'command',fake_submit)
    previous=None
    for phase in ('prepare','benchmark','summary','dispatch'):
        dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
        previous=S.submit_one(tmp_path,launch,phase,prefix='pipeline',dependency=dependency)
    monkeypatch.setattr(S,'scheduler_user',lambda:'fixture_user')
    rows={r['phase']:r for r in S.journal(tmp_path,'pipeline')}
    return SimpleNamespace(S=S,P=P,output=tmp_path,launch=launch,rows=rows,monkeypatch=monkeypatch)


def paths(c,phase,representation):
    row=c.rows[phase];argv=row['request'];name=next(v.split('=',1)[1] for v in argv if v.startswith('--job-name='))
    pattern=[next(v.split('=',1)[1] for v in argv if v.startswith(option)) for option in ('--output=','--error=')]
    expanded=[str(c.output/f'logs/{name}_{row["job"]}.{suffix}') for suffix in ('out','err')]
    return pattern if representation=='pattern' else expanded if representation=='expanded' else [pattern[0],expanded[1]]


def accounting(c,phase,state,representation):
    row=c.rows[phase];name=next(v.split('=',1)[1] for v in row['request'] if v.startswith('--job-name='))
    tres={'benchmark':'cpu=8,node=1,mem=128G,gres/gpu=2,gres/gpu:a100=2',
        'prepare':'cpu=8,node=1,mem=64G','dispatch':'cpu=2,node=1,mem=4G'}[phase]
    return [row['job'],name,'fixture_user',c.launch['account'],'tier3',state,tres,'0:0',
        shlex.join(row['request']),*paths(c,phase,representation)]


@pytest.mark.parametrize('representation',['pattern','expanded','mixed'])
@pytest.mark.parametrize('phase,state',[('prepare','COMPLETED'),('benchmark','RUNNING'),
    ('benchmark','COMPLETED'),('dispatch','RUNNING')])
def test_exact_submitted_or_expanded_paths_at_every_identity_gate(campaign,representation,phase,state):
    c=campaign;fields=accounting(c,phase,state,representation)
    c.monkeypatch.setattr(c.S,'command',lambda *a,**kw:'|'.join(fields))
    if phase=='dispatch':
        c.monkeypatch.setenv('SLURM_JOB_ID',fields[0]);result=c.S.authenticate_dispatch(c.output,c.launch)
    else:result=c.S.allocation_identity({fields[0]:phase},c.launch,required_state=state)
    assert result[fields[0]]['stdout']==fields[9] and result[fields[0]]['stderr']==fields[10]


@pytest.mark.parametrize('stream',[9,10])
@pytest.mark.parametrize('fault',['empty','wrong_campaign','wrong_job','wrong_name','wrong_suffix',
    'other_token','partial_expansion','truncated','traversal','wildcard'])
def test_path_mismatches_still_reject_accounting(campaign,stream,fault):
    c=campaign;fields=accounting(c,'benchmark','RUNNING','pattern');original=fields[stream]
    if fault=='empty':bad=''
    elif fault=='wrong_campaign':bad=str(c.output.parent/'other_campaign'/('logs/%x_%j.'+('out' if stream==9 else 'err')))
    elif fault=='wrong_job':bad=paths(c,'benchmark','expanded')[stream-9].replace(fields[0],'99999999')
    elif fault=='wrong_name':bad=paths(c,'benchmark','expanded')[stream-9].replace(fields[1],fields[1]+'_other')
    elif fault=='wrong_suffix':bad=original.rsplit('.',1)[0]+('.err' if stream==9 else '.out')
    elif fault=='other_token':bad=original.replace('%j','%J')
    elif fault=='partial_expansion':bad=original.replace('%j',fields[0])
    elif fault=='truncated':bad=original[:-1]+'+'
    elif fault=='traversal':bad=str(c.output/'logs'/'..'/'logs'/('%x_%j.'+('out' if stream==9 else 'err')))
    else:bad=original.replace('%x','*')
    fields[stream]=bad
    c.monkeypatch.setattr(c.S,'command',lambda *a,**kw:'|'.join(fields))
    with pytest.raises(ValueError,match='Actual allocation output paths changed'):
        c.S.allocation_identity({fields[0]:'benchmark'},c.launch,required_state='RUNNING')


@pytest.mark.parametrize('fault',['owner','account','name','partition','state','exit','cpu','memory','gpu',
    'dependency','command','job','duplicate_row','missing_row'])
def test_pattern_representation_does_not_bypass_other_allocation_gates(campaign,fault):
    c=campaign;fields=accounting(c,'benchmark','RUNNING','pattern');job=fields[0]
    replacements={'owner':(2,'other'),'account':(3,'other'),'name':(1,fields[1]+'_other'),
        'partition':(4,'other'),'state':(5,'FAILED'),'exit':(7,'1:0'),
        'cpu':(6,fields[6].replace('cpu=8','cpu=4')),'memory':(6,fields[6].replace('128G','64G')),
        'gpu':(6,fields[6].replace('a100','gh200')),
        'dependency':(8,fields[8].replace('afterok:','afterany:')),
        'command':(8,fields[8]+' --other-option'),'job':(0,'99999999')}
    if fault in replacements:index,value=replacements[fault];fields[index]=value
    text='|'.join(fields)
    if fault=='duplicate_row':text+='\n'+text
    if fault=='missing_row':text=''
    c.monkeypatch.setattr(c.S,'command',lambda *a,**kw:text)
    with pytest.raises(ValueError):c.S.allocation_identity({job:'benchmark'},c.launch,required_state='RUNNING')


@pytest.mark.parametrize('fault',['missing','duplicate','different_pattern'])
def test_log_authority_requires_exact_unique_submitted_flags(campaign,fault):
    c=campaign;fields=accounting(c,'benchmark','RUNNING','pattern');argv=deepcopy(c.rows['benchmark']['request'])
    flag=next(v for v in argv if v.startswith('--output='))
    if fault=='missing':argv.remove(flag)
    elif fault=='duplicate':argv.append(flag)
    else:argv[argv.index(flag)]=flag.replace('%j','%J')
    with pytest.raises(ValueError,match='Actual allocation output paths changed'):
        c.S.verify_log_paths(c.output,fields[1],fields[0],argv,*fields[9:])


@pytest.mark.parametrize('representation',['pattern','expanded','mixed'])
def test_unknown_intent_reconciliation_accepts_only_the_same_owned_log_paths(campaign,representation):
    c=campaign;row=c.rows['prepare'];row.update(status='unknown');row.pop('job')
    c.P.write(c.output/'pipeline_submissions.json',[row])
    c.monkeypatch.setattr(c.P,'load_launch',lambda *a,**kw:c.launch)
    c.monkeypatch.setattr(c.S.os,'getuid',lambda:123,raising=False)
    # Use the unchanged recorded request, but this deliberately unknown intent
    # has no recorded job until the matching live scontrol record is checked.
    job='22226679';name=next(v.split('=',1)[1] for v in row['request'] if v.startswith('--job-name='))
    patterns=[next(v.split('=',1)[1] for v in row['request'] if v.startswith(option)) for option in ('--output=','--error=')]
    expanded=[str(c.output/f'logs/{name}_{job}.{suffix}') for suffix in ('out','err')]
    stdout,stderr=patterns if representation=='pattern' else expanded if representation=='expanded' else [patterns[0],expanded[1]]
    text=(f'JobId={job} JobName={name} UserId=fixture_user(123) Account={c.launch["account"]} '
        f'StdOut={stdout} StdErr={stderr} SubmitLine='+shlex.join(row['request']))
    c.monkeypatch.setattr(c.S,'command',lambda *a,**kw:text.replace(stdout,stdout+'.other'))
    with pytest.raises(ValueError):c.S.reconcile(c.output,'pipeline','prepare',job)
    c.monkeypatch.setattr(c.S,'command',lambda *a,**kw:text)
    assert c.S.reconcile(c.output,'pipeline','prepare',job)['status']=='intent_reconciled'


def test_failed_benchmark_remains_ineligible_even_when_paths_match(campaign):
    c=campaign;row=c.rows['benchmark'];states={r['job']:'COMPLETED' for r in c.rows.values()}
    states[row['job']]='FAILED'
    c.monkeypatch.setattr(c.S,'job_states',lambda jobs:{job:states[job] for job in jobs})
    with pytest.raises(ValueError,match='not authenticated COMPLETED'):
        c.S.authenticate_benchmark(c.output,dict(job_id=row['job']),c.launch)
