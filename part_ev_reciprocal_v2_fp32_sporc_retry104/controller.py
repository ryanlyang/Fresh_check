"""New operational authority; the original experiment and 114-hour records stay intact."""
from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import shlex
from part_ev_reciprocal_v2_fp32_sporc_allocation.controller import Session as Historical,PHASES
from part_ev_reciprocal_v2_fp32_sporc_allocation import source as HS
from part_ev_reciprocal_v2_fp32_sporc_allocation import policy as HK
from . import source,policy as K


class Session(Historical):
    def __init__(self,output,ctx=None):
        super().__init__(output,ctx or source.original(output,worker=True))
        self.historical=Historical(output,self.ctx)
        self.directory=self.P.owned(self.output,K.DIRECTORY)

    def enrollment(self,plan,*,create=False):
        K.require_policy();snapshot=source.verify(self.output)
        old=self.historical.enrollment(plan)
        # Imported historical code must be byte-identical to its old frozen code.
        old_snapshot=HS.verify(self.output)
        if any(snapshot['files'].get(n)!=v for n,v in old_snapshot['files'].items()):
            raise ValueError('Historical controller dependency differs from its frozen 114-hour snapshot')
        row=self.P.hashed(dict(schema=K.VERSION,policy_sha256=K.POLICY_SHA256,
            output=str(self.output),adapter_source_sha256=snapshot['content_hash'],
            historical_authority_sha256=old['content_hash'],
            historical_journal_sha256=self.P.sha(self.output/'production_submissions.json'),
            candidate_source_sha256=plan['source_sha256'],production_sha256=plan['content_hash'],
            launch_sha256=plan['launch_sha256'],benchmark_sha256=plan['benchmark_sha256'],
            original_full_recommendation=plan['recommendation']))
        path=self.directory/'authority.json'
        if path.exists():
            if self.P.checked(path)!=row:raise ValueError('Eight-day retry authority changed')
        elif create:self.P.write(path,row)
        else:raise ValueError('No reviewed 104-hour retry enrollment')
        return row

    def no_progress(self,plan):
        """Fail closed on any native production artifact, even a zero-step checkpoint."""
        run=self.P.run_directory(self.output);root=self.output/'production'
        if self.P.checked(root/'campaign.json')!=plan:raise ValueError('Original scientific campaign changed')
        lock=(run/'.training.lock').relative_to(root).as_posix()
        directories={p.relative_to(root).as_posix() for p in (run,*run.parents) if p!=root and p.is_relative_to(root)}
        for p in root.rglob('*'):
            name=p.relative_to(root).as_posix()
            if p.is_dir() and not p.is_symlink() and name in directories:continue
            if p.is_symlink() or not p.is_file() or name not in ('campaign.json',lock):
                raise ValueError('Training/progress artifacts exist; use complete-state recovery, never fresh initialization')
            # Windows' native lock implementation holds byte zero exclusively;
            # stat is safe while this process owns it. RC's POSIX lock is empty.
            if p.name=='.training.lock' and p.stat().st_size not in ((0,1) if os.name=='nt' else (0,)):
                raise ValueError('Unexpected nonempty training lock')
        # A positive progress heartbeat outside production also blocks a reset.
        for p in (self.output/'logs').glob('*train_'+K.OLD_JOBS['train']+'.out'):
            if p.stat().st_size:raise ValueError('Training stdout exists; investigate before a first-start retry')
        return dict(files=sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()),
            production_sha256=plan['content_hash'],progress_absent=True)

    def never_started(self,plan):
        """Authenticate the actual unallocated DEADLINE job, not a user-edited summary."""
        rows=self.S.journal(self.output,'production')
        if [(r['phase'],r['job']) for r in rows]!=list(K.OLD_JOBS.items()):
            raise ValueError('Only the exact reviewed 114-hour chain may be retried')
        for row in rows:
            dep=next((v.split('=',1)[1] for v in row['request'] if v.startswith('--dependency=')),None)
            auth=self.historical.load_auth('production',plan)
            with self.historical.using(auth):
                expected=self.historical.request(self.output,self.P.load_launch(self.output),row['phase'],dependency=dep,plan=plan)
            if row['request']!=expected:raise ValueError('Historical 114-hour request changed')
        fields='JobIDRaw%32,JobName%128,User%64,Account%128,Partition%64,State%64,ExitCode%32,Start%64,End%64,ElapsedRaw,AllocTRES%512,SubmitLine%8192,StdOut%2048,StdErr%2048,QOS%128'
        launch=self.P.load_launch(self.output,worker=True)
        text=self.S.command(['sacct','-X','--starttime=1970-01-01','--noheader','--parsable2',
            '--jobs='+','.join(sorted(K.OLD_JOBS.values())),'--format='+fields],
            env=self.S.environment(launch['python'],self.output/'source'))
        owner=self.S.scheduler_user();observed={}
        for line in text.splitlines():
            f=[v.strip() for v in line.split('|')]
            if len(f)==16 and f[-1]=='':f.pop()
            if len(f)!=15 or f[0] in observed:raise ValueError('Incomplete/duplicate never-started accounting')
            job,name,user,account,partition,state,exitcode,start,end,elapsed,tres,submitline,stdout,stderr,qos=f
            matches=[r for r in rows if r['job']==job]
            if len(matches)!=1:raise ValueError('Foreign never-started accounting job')
            row=matches[0];actual=shlex.split(submitline);expected=row['request']
            if (name!=self.ctx.C.JOB_STEM+'_'+row['phase'] or user!=owner or account!=launch['account']
                or partition!='tier3' or qos!=launch['qos'] or not actual
                or Path(actual[0]).name!=Path(expected[0]).name or actual[1:]!=expected[1:]):
                raise ValueError('Never-started job owner/command/account/QoS differs')
            normalized=state.split()[0].rstrip('+')
            if normalized not in self.S.TERMINAL:raise ValueError('All old chain jobs must be terminal; inspect outstanding dependencies before retry')
            self.S.verify_log_paths(self.output,name,job,actual,stdout,stderr)
            if row['phase']=='train':
                if normalized!='DEADLINE' or start not in ('None','Unknown') or elapsed!='0' or tres!='' or end in ('','None','Unknown'):
                    raise ValueError('Cannot establish that the exact DEADLINE training job never started or allocated resources')
            observed[job]=dict(phase=row['phase'],state=state,exit_code=exitcode,start=start,end=end,
                elapsed_raw=elapsed,allocated_tres=tres,command=actual,stdout=stdout,stderr=stderr,
                user=user,account=account,partition=partition,qos=qos)
        if set(observed)!=set(K.OLD_JOBS.values()):raise ValueError('Never-started accounting incomplete')
        return self.P.hashed(dict(schema=K.VERSION,production_sha256=plan['content_hash'],
            historical_authority_sha256=self.historical.enrollment(plan)['content_hash'],
            historical_journal_sha256=self.P.sha(self.output/'production_submissions.json'),jobs=observed))

    def origin(self,plan):
        proof=self.P.checked(self.directory/'never_started.json')
        if proof!=self.never_started(plan):raise ValueError('Archived never-started scheduler evidence changed')
        expected=self.P.hashed(dict(reviewed=True,production_sha256=plan['content_hash'],first_phase='train',
            restart_index_sha256=None,old_jobs=sorted(K.OLD_JOBS.values()),recovery_projection=None,
            kind='reviewed_never_started_first_retry',retry_policy_sha256=K.POLICY_SHA256,
            never_started_sha256=proof['content_hash']))
        if self.P.checked(self.output/(K.RETRY_PREFIX+'_origin.json'))!=expected:
            raise ValueError('First-start retry origin differs')
        return expected

    def make_auth(self,prefix,plan,*,state=None,restart=None,projection=None):
        if prefix=='production':return self.historical.make_auth(prefix,plan,state=state,restart=restart,projection=projection)
        if prefix==K.RETRY_PREFIX:
            if state is not None or restart is not None or projection is not None:raise ValueError('Never-started retry cannot inherit progress')
            return self.P.hashed(dict(schema=K.VERSION,enrollment_sha256=self.enrollment(plan)['content_hash'],
                prefix=prefix,first_allocation=True,training_minutes=K.FIRST_MINUTES,entry_state=None,
                training_deadline=K.FIRST_DEADLINE,training_deadline_epoch=K.FIRST_DEADLINE_EPOCH,
                entry_restart_index_sha256=None,recovery_projection=None,
                never_started_sha256=self.P.checked(self.directory/'never_started.json')['content_hash']))
        row=super().make_auth(prefix,plan,state=state,restart=restart,projection=projection)
        return self.P.hashed(dict({k:v for k,v in row.items() if k!='content_hash'},schema=K.VERSION))

    def load_auth(self,prefix,plan):
        if prefix=='production':return self.historical.load_auth(prefix,plan)
        if prefix==K.RETRY_PREFIX:
            self.origin(plan);row=self.P.checked(self.auth_path(prefix))
            if row!=self.make_auth(prefix,plan):raise ValueError('Eight-day authorization changed')
            return row
        return super().load_auth(prefix,plan)

    def request(self,output,launch,phase,*,dependency=None,plan=None,script=None):
        auth=self.active.get()
        if auth is not None and auth['prefix']=='production':
            with self.historical.using(auth):return self.historical.request(output,launch,phase,dependency=dependency,plan=plan,script=script)
        if phase not in PHASES:return self._request(output,launch,phase,dependency=dependency,plan=plan,script=script)
        if auth is None or plan is None:raise ValueError('Production requires reviewed retry/resume authority')
        runner=self.directory/'source/sbatch/run_part_ev_reciprocal_v2_fp32_sporc_retry104.sh'
        if script is not None and Path(script)!=runner:raise ValueError('Frozen 104-hour controller required')
        minutes=auth['training_minutes'] if phase=='train' else None
        if phase=='train' and (type(minutes) is not int or minutes*60<=max(900,plan['recommendation']['shutdown_margin_seconds'])+60
            or launch.get('allocation_limit_hours') is not None and minutes>launch['allocation_limit_hours']*60):
            raise ValueError('Retry/resume exceeds live limit or cannot cover shutdown reserve')
        argv=self._request(output,launch,phase,dependency=dependency,plan=plan,script=runner)
        argv=[('--time='+str(minutes)) if minutes is not None and x.startswith('--time=') else x for x in argv]
        if phase=='train' and auth['prefix']==K.RETRY_PREFIX:argv=argv[:-3]+['--deadline='+K.FIRST_DEADLINE]+argv[-3:]
        return argv

    def submit_one(self,output,launch,phase,*,prefix,dependency=None,plan=None):
        if prefix!=K.RETRY_PREFIX:return super().submit_one(output,launch,phase,prefix=prefix,dependency=dependency,plan=plan)
        pending=self.active.get()
        if pending is None or pending['prefix']!=prefix:raise ValueError('Retry lacks matching allocation authority')
        self.origin(plan)
        if phase=='train':K.initial_window();self.no_progress(plan)
        self.save_auth(pending)
        return self._submit(output,launch,phase,prefix=prefix,dependency=dependency,plan=plan)

    def start(self):
        plan=self.scientific_plan();self.enrollment(plan,create=True)
        with self.P.file_lock(self.output/'.dispatch.lock',blocking=False),self.P.file_lock(self.P.run_directory(self.output)/'.training.lock',blocking=False):
            rows=self.S.journal(self.output,K.RETRY_PREFIX)
            self.audit_requests(plan)
            if rows:
                if [r['phase'] for r in rows]==list(PHASES):return dict(status='already_submitted',jobs={r['phase']:r['job'] for r in rows})
                raise ValueError('Partial retry requires explicit missing-tail repair; do not submit another root')
            if any(p.name not in ('pipeline_submissions.json','production_submissions.json',K.RETRY_PREFIX+'_submissions.json') for p in self.output.glob('*_submissions.json')):
                raise ValueError('Other recovery history exists; this first-start retry is inapplicable')
            K.initial_window();self.check_maintenance();proof=self.never_started(plan);self.no_progress(plan)
            path=self.directory/'never_started.json'
            if path.exists() and self.P.checked(path)!=proof:raise ValueError('Existing no-start evidence differs')
            if not path.exists():self.P.write(path,proof)
            origin=self.P.hashed(dict(reviewed=True,production_sha256=plan['content_hash'],first_phase='train',
                restart_index_sha256=None,old_jobs=sorted(K.OLD_JOBS.values()),recovery_projection=None,
                kind='reviewed_never_started_first_retry',retry_policy_sha256=K.POLICY_SHA256,never_started_sha256=proof['content_hash']))
            path=self.output/(K.RETRY_PREFIX+'_origin.json')
            if path.exists() and self.P.checked(path)!=origin:raise ValueError('Existing retry origin differs')
            if not path.exists():self.P.write(path,origin)
            auth=self.save_auth(self.make_auth(K.RETRY_PREFIX,plan));launch=self.P.load_launch(self.output,worker=True)
            with self.using(auth):
                requests=[self.request(self.output,launch,p,plan=plan) for p in PHASES]
                self.P.check_storage(launch,production=True);self.S.check_requested_training_budget(self.output,launch,requests)
                self.S.preflight(self.output,launch,requests)
                jobs={};previous=None
                for phase in PHASES:
                    previous=self.S.submit_one(self.output,launch,phase,prefix=K.RETRY_PREFIX,plan=plan,
                        dependency=None if previous is None else ('afterany:' if phase=='complete' else 'afterok:')+previous)
                    jobs[phase]=previous
            return dict(status='submitted',jobs=jobs,first_start_retry=True,training_minutes=K.FIRST_MINUTES,
                deadline=K.FIRST_DEADLINE,timezone=K.TIMEZONE,old_jobs_preserved=K.OLD_JOBS)

    def for_job(self,plan,phase,job):
        rows=[r for prefix,r in self.production_rows() if prefix==K.RETRY_PREFIX and r['job']==job and r['phase']==phase]
        if not rows:return super().for_job(plan,phase,job)
        auth=self.load_auth(K.RETRY_PREFIX,plan)
        if phase=='train' and os.environ.get('EVRECIP_FP32_ALLOCATION_ENTERING')=='1':self.no_progress(plan)
        return auth

    @contextmanager
    def installed(self):
        enter=self.S.enter_segment
        with super().installed():
            original_train=self.ctx.engine.train
            def segment(output,plan,phase):
                auth=self.active.get()
                if phase=='train' and auth is not None and auth['prefix']==K.RETRY_PREFIX:
                    if self.S.production_order(plan)!=list(PHASES):raise ValueError('Segmented production is not authorized')
                    self.for_job(plan,phase,os.environ.get('SLURM_JOB_ID',''));self.no_progress(plan)
                    return 1000000
                return enter(output,plan,phase)
            def train(output,plan,*args,**kwargs):
                auth=self.active.get()
                if auth is not None and auth['prefix']==K.RETRY_PREFIX:
                    self.ctx.runtime.DEADLINE=K.worker_deadline(self.ctx.runtime.DEADLINE,max(900,plan['recommendation']['shutdown_margin_seconds']))
                return original_train(output,plan,*args,**kwargs)
            self.S.enter_segment=segment;self.ctx.engine.train=train
            try:yield
            finally:self.S.enter_segment=enter;self.ctx.engine.train=original_train
