"""Bounded isolated children; no job submission or production path here."""
from pathlib import Path
import json
import os
import signal
import subprocess
import threading
import time
from . import policy as K,protocol as P
from .worker import command

def stop_process(process):
    if process.poll() is not None:return
    if os.name=='posix':os.killpg(process.pid,signal.SIGTERM)
    else:process.terminate()
    try:process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name=='posix':os.killpg(process.pid,signal.SIGKILL)
        else:process.kill()
        process.wait(timeout=10)

def execute(output,args,identifier,*,deadline,alive):
    """Pipe-drain threads keep child logs bounded without a pipe deadlock."""
    output=Path(output);lock=threading.Lock();overflow=threading.Event()
    logroot=output/'logs/children';logroot.mkdir(parents=True,exist_ok=True)
    state={'used':sum(p.stat().st_size for p in logroot.glob('*') if p.is_file()),'io_error':None}
    process=subprocess.Popen(args,cwd=output,env=os.environ.copy(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=os.name=='posix')
    def drain(stream,path):
        try:
            with path.open('xb') as f:
                while True:
                    data=stream.read(8192)
                    if not data:break
                    with lock:
                        if state['used']+len(data)>K.POLICY['log_limit']:overflow.set();continue
                        state['used']+=len(data);f.write(data)
        except BaseException as error:state['io_error']=repr(error);overflow.set()
    threads=[threading.Thread(target=drain,args=(pipe,logroot/(identifier+'.'+suffix)),daemon=True)
        for pipe,suffix in ((process.stdout,'out'),(process.stderr,'err'))]
    for thread in threads:thread.start()
    start=time.monotonic();timeout=False;last=start
    try:
        while process.poll() is None:
            alive()
            if overflow.is_set():raise ValueError('Bounded child log budget exceeded or writer failed: '+str(state['io_error']))
            now=time.monotonic()
            if now>=deadline or now-start>K.POLICY['child_seconds']:
                timeout=True;stop_process(process);break
            if now-last>=30:print(json.dumps(dict(phase=identifier,seconds=now-start,authorizes_training=False)),flush=True);last=now
            try:process.wait(timeout=.5)
            except subprocess.TimeoutExpired:pass
    except BaseException:
        stop_process(process);raise
    finally:
        for thread in threads:thread.join(timeout=10)
        if any(t.is_alive() for t in threads):stop_process(process);raise RuntimeError('Child log drain did not retire')
    if overflow.is_set():raise ValueError('Bounded child log budget exceeded or writer failed: '+str(state['io_error']))
    return dict(returncode=process.returncode,timeout=timeout,seconds=time.monotonic()-start)

def run(output):
    from .cli import context
    output=P.plain(output);P.load(output);c=context(output)
    with c.protocol.file_lock(output/'.coordinator.lock',blocking=False):return run_owned(output)

def run_owned(output):
    from .cli import context,authenticate_job
    from . import evidence as E
    output=P.plain(output);req,launch,prepared,base=P.load(output)
    if Path(__file__).resolve().parents[1]!=output/'source':raise ValueError('Frozen coordinator required')
    c=context(output);identity=authenticate_job(output,required_state='RUNNING',allow_unknown=True)
    if c.protocol.runtime_environment()!=prepared['environment']:raise ValueError('Original installed environment changed')
    P.reserve(output,K.POLICY['raw_limit']+K.POLICY['log_limit'])
    started=time.monotonic();deadline=min(started+K.RESOURCES['minutes']*60-K.POLICY['shutdown_seconds'],
        started+float(os.environ['SLURM_JOB_END_TIME'])-time.time()-K.POLICY['shutdown_seconds'])
    stopped=[False];handlers=[]
    for name in ('SIGTERM','SIGUSR1'):
        value=getattr(signal,name,None)
        if value is not None:handlers.append((value,signal.getsignal(value)));signal.signal(value,lambda *a:stopped.__setitem__(0,True))
    def alive():
        marker=os.environ.get('EVTRANSFORMER_SPORC_STOP_FILE')
        if stopped[0] or marker and Path(marker).exists() or time.monotonic()>=deadline:raise TimeoutError('Incomplete diagnostic after stop/deadline')
    phases=[];excluded={};stage=['entry']
    header=dict(schema=K.SCHEMA,request_sha256=req['content_hash'],source_sha256=req['source_sha256'],job=identity['job'],authorizes_training=False)
    def phase(kind,mode,repeat=None):
        alive();identifier=K.phase_id(kind,mode,repeat);directory=output/'results/phases'/identifier
        stage[0]=identifier
        directory.mkdir(parents=True,exist_ok=False)
        args=command(output,launch['python'],kind,mode,repeat)
        P.write(directory/'intent.json',P.sealed(dict(header,phase_id=identifier,command=args)))
        print(json.dumps(dict(phase=identifier,stage='start',authorizes_training=False)),flush=True)
        result=execute(output,args,identifier,deadline=deadline,alive=alive)
        P.write(directory/'exit.json',P.sealed(dict(header,phase_id=identifier,**result)))
        row=dict(phase=kind,mode=mode,repeat=repeat,phase_id=identifier)
        checked=E.phase_result(output,row,req,base,identity['job'])
        phases.append(row);c.protocol.write(output/'progress.json',P.sealed(dict(header,finished=[r['phase_id'] for r in phases],seconds=time.monotonic()-started)))
        return checked
    try:
        for repeat,mode in K.schedule():
            if mode in excluded:continue
            result=phase('timing',mode,repeat)
            if result['status'] in ('memory_limit','cuda_oom'):excluded[mode]=result['status']
        screen=E.screen(output,phases,req,base,identity['job'])
        selected=screen['selected']
        if selected is not None:
            phase('math',selected)
            qualification=phase('qualification',selected)
            if any(v['checks'].get('passed') is not True for rank in qualification['cases'] for v in rank):raise ValueError('Selected numerical qualification failed; no fallback or restart evidence allocation')
            phase('continuation',selected)
        report=dict(header,complete=True,phases=phases,selected=selected,screen=screen,seconds=time.monotonic()-started)
        review=E.review_raw(output,report,c);report['diagnostic_passed']=review['passed'];report['review']=review
        P.write(output/'results/report.json',P.sealed(report));print(json.dumps(review,indent=2),flush=True)
    except BaseException as error:
        P.write(output/'results/error.json',P.sealed(dict(header,complete=False,stage=stage[0],phases=phases,error=type(error).__name__+': '+str(error)[:4000],seconds=time.monotonic()-started)))
        raise
    finally:
        for value,handler in handlers:signal.signal(value,handler)
