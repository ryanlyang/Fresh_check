"""Fake Slurm controller records only; never GH200 or production evidence."""
import shlex
import pytest
from part_ev_scalar_vector import submission as SV
from part_ev_relational_template import submission as REL


@pytest.fixture(params=[(REL,'evreltemplate_tigris_'),(SV,'evscalarvector_tigris_')],ids=['relational','scalar_vector'])
def family(request):return request.param


def accounting(family,tmp_path,monkeypatch,phase='benchmark',state='COMPLETED',literal=True):
    controller,prefix=family;job='123';name=prefix+phase
    launch=dict(account='controller_fixture',output=str(tmp_path),python='/existing/python')
    argv=controller.request(tmp_path,launch,phase,dependency='afterok:122')
    cpus,mem=(12,128) if phase=='benchmark' else (2,4) if phase=='dispatch' else (8,64)
    tres=f'cpu={cpus},node=1,mem={mem}G'+(',gres/gpu=1,gres/gpu:gh200=1' if phase=='benchmark' else '')
    paths=[str(tmp_path/f'logs/%x_%j.{s}' if literal else tmp_path/f'logs/{name}_{job}.{s}') for s in ('out','err')]
    fields=[job,name,'fake_owner',launch['account'],'tigris',state,tres,'0:0',shlex.join(argv),*paths]
    monkeypatch.setattr(controller,'journal',lambda *a:[dict(phase=phase,request=argv)])
    monkeypatch.setattr(controller,'scheduler_user',lambda:'fake_owner')
    monkeypatch.setattr(controller,'command',lambda *a,**kw:'|'.join(fields))
    return controller,launch,fields,argv


@pytest.mark.parametrize('phase,state',[('prepare','COMPLETED'),('benchmark','RUNNING'),('benchmark','COMPLETED'),('dispatch','RUNNING')])
@pytest.mark.parametrize('literal',[True,False])
def test_owned_allocation_authenticates_exact_submitted_pattern_or_expansion(family,tmp_path,monkeypatch,phase,state,literal):
    controller,launch,fields,_=accounting(family,tmp_path,monkeypatch,phase,state,literal)
    row=controller.allocation_identity({'123':phase},launch,required_state=state)['123']
    assert row['stdout']==fields[9] and row['stderr']==fields[10] and row['state']==state


@pytest.mark.parametrize('fault',['owner','name','account','partition','state','exit','cpu','node','mem','gpu','command','path'])
def test_literal_paths_do_not_waive_any_other_allocation_check(family,tmp_path,monkeypatch,fault):
    controller,launch,fields,argv=accounting(family,tmp_path,monkeypatch)
    changes={'owner':(2,'other'),'name':(1,'foreign_job'),'account':(3,'foreign'),
        'partition':(4,'other'),'state':(5,'FAILED'),'exit':(7,'1:0'),
        'cpu':(6,fields[6].replace('cpu=12','cpu=4')),'node':(6,fields[6].replace('node=1','node=2')),
        'mem':(6,fields[6].replace('mem=128G','mem=64G')),
        'gpu':(6,fields[6].replace('gres/gpu:gh200=1','gres/gpu:a100=1')),
        'command':(8,shlex.join(argv).replace('afterok:122','afterany:122')),
        'path':(9,str(tmp_path/'foreign/%x_%j.out'))}
    index,value=changes[fault];fields[index]=value
    with pytest.raises(ValueError):controller.allocation_identity({'123':'benchmark'},launch)


@pytest.mark.parametrize('fault',['wildcard','other_tokens','wrong_job','wrong_name','parent','foreign','suffix','missing_flag','duplicate_flag'])
def test_log_paths_are_not_globs_or_normalized_aliases(family,tmp_path,fault):
    controller,prefix=family;name=prefix+'benchmark';argv=controller.request(tmp_path,{'account':'fixture'},'benchmark')
    stdout=str(tmp_path/'logs/%x_%j.out');stderr=str(tmp_path/'logs/%x_%j.err')
    if fault=='wildcard':stdout=str(tmp_path/'logs/*123.out')
    elif fault=='other_tokens':stdout=str(tmp_path/'logs/%A_%a.out')
    elif fault=='wrong_job':stdout=str(tmp_path/f'logs/{name}_124.out')
    elif fault=='wrong_name':stdout=str(tmp_path/'logs/foreign_123.out')
    elif fault=='parent':stdout=str(tmp_path/'logs/../logs/%x_%j.out')
    elif fault=='foreign':stdout='/foreign/logs/%x_%j.out'
    elif fault=='suffix':stdout=stderr
    elif fault=='missing_flag':argv=[v for v in argv if not v.startswith('--output=')]
    else:argv.append('--output='+stdout)
    with pytest.raises(ValueError):controller.verify_log_paths(tmp_path,name,'123',argv,stdout,stderr)


@pytest.mark.parametrize('literal',[True,False])
def test_reconciliation_uses_same_exact_path_authority(family,tmp_path,monkeypatch,literal):
    controller,prefix=family;P=controller.P
    launch=dict(content_hash='a'*64,account='fixture',python='/existing/python',auto_production=True,output=str(tmp_path))
    monkeypatch.setattr(controller,'command',lambda *a,**kw:'ambiguous')
    with pytest.raises(ValueError):controller.submit_one(tmp_path,launch,'prepare',prefix='pipeline')
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(controller.os,'getuid',lambda:7,raising=False)
    argv=P.read(tmp_path/'pipeline_submissions.json')[0]['request'];name=prefix+'prepare'
    stdout=str(tmp_path/'logs/%x_%j.out' if literal else tmp_path/f'logs/{name}_123.out')
    stderr=str(tmp_path/'logs/%x_%j.err' if literal else tmp_path/f'logs/{name}_123.err')
    text=f'JobId=123 JobName={name} UserId=owner(7) Account=fixture AllocNode:Sid=login:8 CPUs/Task=8 StdOut={stdout} StdErr={stderr} SubmitLine='+shlex.join(argv)
    monkeypatch.setattr(controller,'command',lambda *a,**kw:text)
    assert controller.reconcile(tmp_path,'pipeline','prepare','123')['job']=='123'


def test_scontrol_duplicate_and_nonword_fields_are_not_ambiguous(family):
    controller,_=family
    text='JobId=123 Partition=tigris AllocNode:Sid=login:8 CPUs/Task=12 SubmitLine=sbatch --time=330 script'
    fields=controller.parse_scontrol(text)
    assert fields['Partition']=='tigris' and fields['AllocNode:Sid']=='login:8' and fields['CPUs/Task']=='12'
    assert fields['SubmitLine']=='sbatch --time=330 script'
    with pytest.raises(ValueError):controller.parse_scontrol(text+' JobId=124')
