"""Reconstruct fixed coverage, memory exclusions, selection and raw proofs."""
import math
from pathlib import Path
from . import policy as K,protocol as P,oom as O

def header(row,item,req,base,job):
    if (row.get('schema')!=K.SCHEMA or row.get('request_sha256')!=req['content_hash']
        or row.get('source_sha256')!=req['source_sha256'] or row.get('job')!=job
        or row.get('phase_id')!=item['phase_id'] or row.get('phase')!=item['phase'] or row.get('mode')!=item['mode']
        or row.get('repeat')!=item['repeat'] or row.get('authorizes_training') is not False
        or row.get('world_size')!=2 or row.get('rank') not in (0,1)
        or row.get('backend')!=dict(tf32=False,cudnn_tf32=False,cudnn_benchmark=False,fp16_reduced_precision_reduction=True)
        or row.get('gpu')!=base['runtime']['gpu'] or row.get('peers')!=[base['runtime']['gpu']]*2):
        raise ValueError('Actual child phase/source/job/rank/GPU identity changed')

def phase_result(output,item,req,base,job):
    identifier=K.phase_id(item['phase'],item['mode'],item['repeat'])
    if identifier!=item['phase_id']:raise ValueError('Changed phase descriptor')
    directory=P.owned(output,'results/phases/'+identifier)
    intent=P.checked(directory/'intent.json');end=P.checked(directory/'exit.json')
    from .worker import command
    expected=command(output,req['python'],item['phase'],item['mode'],item['repeat'])
    for row in (intent,end):
        if row.get('request_sha256')!=req['content_hash'] or row.get('job')!=job or row.get('source_sha256')!=req['source_sha256'] or row.get('phase_id')!=identifier:
            raise ValueError('Child intent/exit authority changed')
    if intent.get('command')!=expected or type(end.get('returncode')) is not int or type(end.get('timeout')) is not bool:raise ValueError('Exact observed child command/exit required')
    started=P.checked(directory/'started.json');header(started,item,req,base,job)
    if started.get('rank')!=0 or started.get('status')!='phase_started':raise ValueError('Owned once-only child startup required')
    if (directory/'result.json').exists():
        result=P.checked(directory/'result.json');header(result,item,req,base,job)
        if result['status']=='complete':
            if end['returncode']!=0 or end['timeout']:raise ValueError('Incomplete/failed child cannot claim complete')
            return result
        if result['status']!='memory_limit' or item['phase']!='timing' or end['returncode']==0:raise ValueError('Unexpected child status')
        rows=result['memory'];total=base['runtime']['gpu']['total_memory']
        if (len(rows)!=2 or any(not 0<p['allocated']<=p['reserved']<=total or type(p['ooms']) is not int or p['ooms']<0 for p in rows)
            or not any(p['reserved']>=K.POLICY['capacity_fraction']*total or p['ooms'] for p in rows)):raise ValueError('Missing raw over-capacity evidence')
        return result
    errors=[]
    for rank in (0,1):
        path=directory/f'error_rank{rank}.json'
        if path.exists():
            row=P.checked(path);header(row,item,req,base,job)
            if row['rank']!=rank:raise ValueError('Error rank mismatch')
            errors.append(row)
    oom=[]
    for row in errors:
        if row.get('status')=='cuda_oom':
            try:oom.append(O.validate_record(row))
            except (ValueError,KeyError,TypeError) as error:
                raise ValueError('Unexplained failed/incomplete child: '+identifier+' invalid OOM evidence: '+str(error)) from error
    def collateral(row):
        text=row.get('error','').lower()
        return row.get('error_type') in ('DistBackendError','RuntimeError') and any(s in text for s in ('connection closed by peer','connection closed by remote peer','ncclremoteerror','remote process exited','communicator was aborted'))
    if item['phase']=='timing' and end['returncode']!=0 and oom and all(r.get('status')=='cuda_oom' or collateral(r) for r in errors):
        return dict(status='cuda_oom',evidence=errors)
    raise ValueError('Unexplained failed/incomplete child: '+identifier+' '+str(errors))

def timing(row,mode,base):
    rows=row['timings'];total=base['runtime']['gpu']['total_memory'];rates={};memory={};health=[]
    if len(rows)!=2:raise ValueError('Both timing ranks required')
    for rank,values in enumerate(rows):
        if [v['particles'] for v in values]!=K.POLICY['shapes']:raise ValueError('Both declared timing shapes required')
        for value in values:
            n=value['particles'];history=value['history'];windows=value['windows'];p=value['peaks']
            if (value['rank']!=rank or value['mode']!=mode or value['health']!='legacy'
                or value['global_batch']!=512 or value['local_batch']!=256 or value['world_size']!=2
                or value['profiled'] is not False or value['actual_ROOT_loading'] is not False
                or value['includes_transfer'] is not True or value['includes_Ranger'] is not True
                or value['warmup']!=10 or value['steps']!=40 or [w['steps'] for w in windows]!=[20,20]
                or [r['attempt'] for r in history]!=list(range(11,51))
                or value['initial_parameter_sha256']!=base['models']['candidate']['initial_parameter_sha256']
                or value['input_shapes']!=[[256,c,n] for c in (2,17,4,1)]
                or any(not 0<w['seconds']<math.inf for w in windows)
                or not 0<p['allocated']<=p['reserved']<.9*total or p['ooms']!=0):raise ValueError('Complete full-capacity unprofiled timing/memory required')
            if value['skips']!=sum(r['skipped'] for r in history) or value['skips']/40>=.05:health.append((rank,n))
            rates[n]=max(rates.get(n,0),*(w['seconds']/w['steps'] for w in windows))
            memory[n]=dict(allocated=max(memory.get(n,{}).get('allocated',0),p['allocated']),reserved=max(memory.get(n,{}).get('reserved',0),p['reserved']))
    return dict(rates=rates,memory=memory,health_failures=health)

def screen(output,phases,req,base,job,c=None):
    timing_rows=[p for p in phases if p['phase']=='timing'];cursor=0;excluded={};results={};failures=[]
    for repeat,mode in K.schedule():
        if mode in excluded:continue
        if cursor>=len(timing_rows):raise ValueError('Missing mandatory timing phase')
        row=timing_rows[cursor];cursor+=1
        if (row['mode'],row['repeat'])!=(mode,repeat):raise ValueError('Timing order changed')
        value=phase_result(output,row,req,base,job)
        if value['status'] in ('memory_limit','cuda_oom'):excluded[mode]=value['status'];continue
        if c is not None:
            for i in range(len(K.POLICY['shapes'])):c.port('evidence').host([rank[i]['host'] for rank in value['timings']])
        check=timing(value,mode,base);results.setdefault(mode,[]).append(check)
        if check['health_failures']:failures.append(dict(mode=mode,repeat=repeat,reason='AMP skip gate',cases=check['health_failures']))
    if cursor!=len(timing_rows):raise ValueError('Unexpected/duplicate timing phase')
    scores={m:max(r['rates'][128] for r in rows) for m,rows in results.items()
        if m not in excluded and len(rows)==2 and not any(r['health_failures'] for r in rows)}
    selected=min(scores,key=lambda m:(scores[m],list(K.MODES).index(m))) if scores else None
    return dict(selected=selected,scores=scores,memory_excluded=excluded,failures=failures,
        measurements={m:dict(conservative_seconds_per_attempt={str(n):max(r['rates'][n] for r in rows) for n in K.POLICY['shapes']},
            allocated_GiB=max(r['memory'][128]['allocated'] for r in rows)/2**30,
            reserved_GiB=max(r['memory'][128]['reserved'] for r in rows)/2**30) for m,rows in results.items() if m not in excluded})

def review_raw(output,report,c):
    from . import proofs as V
    from .runtime import ExecutionContext,validate_precision
    req,_,_,base=P.load(output);job=report['job']
    if (report.get('schema')!=K.SCHEMA or report.get('complete') is not True or report.get('authorizes_training') is not False
        or report.get('request_sha256')!=req['content_hash'] or report.get('source_sha256')!=req['source_sha256']):raise ValueError('Complete source-bound diagnostic required')
    phases=report['phases'];selection=screen(output,phases,req,base,job,c);selected=selection['selected']
    actual={p.name for p in (Path(output)/'results/phases').iterdir()}
    if actual!={p['phase_id'] for p in phases} or len(phases)!=len(actual):raise ValueError('Unreported/duplicate actual child phase')
    if selected!=report['selected']:raise ValueError('Selected execution differs from reconstructed timing')
    tail=[p for p in phases if p['phase']!='timing']
    if selected is None:
        if tail:raise ValueError('No eligible target may create qualification phases')
        if any((Path(output)/'results').rglob('*.pt')):raise ValueError('Unreported tensor evidence without eligible target')
        return dict(passed=False,authorizes_training=False,status='screening_complete_no_eligible_execution',screen=selection,
            numerical_qualification='not_run',policy='No production or automatic fallback')
    if [(p['phase'],p['mode'],p['repeat']) for p in tail]!=[(p,selected,None) for p in ('math','qualification','continuation')]:raise ValueError('Exact selected-only proof coverage required')
    if phases!=[p for p in phases if p['phase']=='timing']+tail:raise ValueError('Qualification preceded complete screening')
    used=set()
    def load(ref):used.add(ref['file']);return P.tensor_load(output,ref)
    math_row=phase_result(output,tail[0],req,base,job)
    math_check=V.validate_math(load(math_row['math']['raw']),c)
    raw=phase_result(output,tail[1],req,base,job)['cases'];failures=list(selection['failures']);active=set();seen=set()
    if len(raw)!=2:raise ValueError('Both numerical ranks required')
    model=c.model.build_model(trim=False);inventory=c.source('precision').inventory(model);c.model.close(model)
    expected={(rank,amp,n,seed) for rank in (0,1) for amp in (False,True) for n,seed in K.POLICY['parity_cases']}
    for rank,records in enumerate(raw):
        for record in records:
            key=(rank,record['amp'],record['n'],record['seed'])
            if key not in expected or key in seen or record['rank']!=rank or record['mode']!=selected:raise ValueError('Numerical bank identity/coverage')
            seen.add(key);value=load(record['raw'])
            if any(value[k]!=record[k] for k in ('mode','amp','n','seed')):raise ValueError('Numerical raw case changed')
            dtype='torch.float16' if record['amp'] else 'torch.float32'
            try:
                for role,mode in (('actual',selected),('reference',K.REFERENCE)):validate_precision(c,value[role]['precision'],dtype,inventory,mode)
                V.validate_parity(value,c)
            except (ValueError,RuntimeError,KeyError,TypeError) as error:failures.append(dict(case=str(key),error=type(error).__name__+': '+str(error)))
            active.update(n for n,g in value['actual']['gradients'].items() if bool(g.isfinite().all()) and bool(g.ne(0).any()))
    if seen!=expected:raise ValueError('Missing all original four numerical fixtures/precisions/ranks')
    if len(active)!=595:failures.append(dict(reason='Inactive parameter routes',count=len(active)))
    rows=phase_result(output,tail[2],req,base,job)['continuation']
    if len(rows)!=2 or any(rows[0][k]!=rows[1][k] for k in ('split','uninterrupted','immediate','restored')):raise ValueError('Consistent both-rank complete restart references required')
    proof=rows[0];x=ExecutionContext(c,selected,request_sha256=req['content_hash']);model=x.model.build_model(trim=False)
    try:
        split=load(proof['split']);reference=load(proof['uninterrupted'])
        for value in (split,reference):x.restart.validate_payload(value,model,x.authority,cuda_bytes=base['runtime']['gpu']['cuda_rng_state_bytes'],world=2)
        if split['state']['successful_updates']!=19 or reference['state']['successful_updates']!=28 or reference['state']['amp_skipped_steps']<=split['state']['amp_skipped_steps']:raise ValueError('Populated learning/overflow/restart clocks')
        for row in rows:
            for name,start,stop in (('learning_history',0,split['state']['step']),('tail_history',split['state']['step'],reference['state']['step'])):
                if [v['attempt'] for v in row[name]]!=list(range(start+1,stop+1)) or any(not math.isfinite(v['loss']) for v in row[name]):raise ValueError('Complete finite continuation transcripts required')
        if len(proof['immediate'])!=2 or len(proof['restored'])!=2:raise ValueError('Two exact disk restores and bounded tails required')
        if len({r['file'] for r in (proof['split'],proof['uninterrupted'],*proof['immediate'],*proof['restored'])})!=6:raise ValueError('Six distinct complete-state witnesses required')
        for ref in proof['immediate']:
            value=load(ref);x.restart.validate_payload(value,model,x.authority,cuda_bytes=base['runtime']['gpu']['cuda_rng_state_bytes'],world=2);c.restart.compare(value,split,exact=True)
        for ref in proof['restored']:
            value=load(ref);x.restart.validate_payload(value,model,x.authority,cuda_bytes=base['runtime']['gpu']['cuda_rng_state_bytes'],world=2);c.restart.compare(value,reference)
            for a,b in zip(value['rank_states'],reference['rank_states']):
                for key in ('rng','modes','scaler','loader_generators','streams'):c.restart.compare(a[key],b[key],exact=True)
    finally:c.model.close(model)
    if {p.relative_to(Path(output)/'results').as_posix() for p in (Path(output)/'results').rglob('*.pt')}!=used:raise ValueError('Unreported or unchecked raw tensor artifact')
    return dict(passed=not failures,authorizes_training=False,selected_for_diagnostic_qualification_only=selected,
        screen=selection,math=math_check,failures=failures,
        retained_raw_bytes=sum(p.stat().st_size for p in (Path(output)/'results').rglob('*') if p.is_file()),
        policy='No production adoption; fresh complete benchmark required. ROOT loading and full validation/I/O are not timed here.')
