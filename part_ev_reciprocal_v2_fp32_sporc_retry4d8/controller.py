"""Guarded cancellation/replacement; all earlier jobs and authorities stay intact."""
from contextlib import contextmanager
import os
from pathlib import Path
import time
from part_ev_reciprocal_v2_fp32_sporc_retry5d.controller import Session as Previous,PHASES
from part_ev_reciprocal_v2_fp32_sporc_retry5d import source as PS
from . import policy as K,source,cancel


class Session(Previous):
    def __init__(self,output,ctx=None):
        super().__init__(output,ctx or source.original(output,worker=True))
        self.previous=Previous(output,self.ctx)
        self.directory=self.P.owned(self.output,K.DIRECTORY)

    def enrollment(self,plan,*,create=False):
        K.require_policy();snapshot=source.verify(self.output);old=self.previous.enrollment(plan)
        previous=PS.verify(self.output)
        if any(snapshot['files'].get(n)!=v for n,v in previous['files'].items()):
            raise ValueError('Previous controller dependency differs from its frozen five-day snapshot')
        row=self.P.hashed(dict(schema=K.VERSION,policy_sha256=K.POLICY_SHA256,output=str(self.output),
            adapter_source_sha256=snapshot['content_hash'],previous_authority_sha256=old['content_hash'],
            previous_journal_sha256=self.P.sha(self.output/(K.PREVIOUS_PREFIX+'_submissions.json')),
            candidate_source_sha256=plan['source_sha256'],production_sha256=plan['content_hash'],
            launch_sha256=plan['launch_sha256'],benchmark_sha256=plan['benchmark_sha256'],
            original_full_recommendation=plan['recommendation']))
        path=self.directory/'authority.json'
        if path.exists():
            if self.P.checked(path)!=row:raise ValueError('Replacement authority changed')
        elif create:self.P.write(path,row)
        else:raise ValueError('No reviewed four-day eight-hour enrollment')
        return row

    def no_progress(self,plan):
        run=self.P.run_directory(self.output);root=self.output/'production'
        if self.P.checked(root/'campaign.json')!=plan:raise ValueError('Original scientific campaign changed')
        lock=(run/'.training.lock').relative_to(root).as_posix()
        directories={p.relative_to(root).as_posix() for p in (run,*run.parents) if p!=root and p.is_relative_to(root)}
        for p in root.rglob('*'):
            name=p.relative_to(root).as_posix()
            if p.is_dir() and not p.is_symlink() and name in directories:continue
            if p.is_symlink() or not p.is_file() or name not in ('campaign.json',lock):
                raise ValueError('Training/progress artifacts exist; use complete-state recovery, never fresh initialization')
            if name==lock:
                size=p.stat().st_size
                if os.name=='nt':
                    # The existing Windows kernel-lock helper appends one '0'
                    # per acquisition. Byte zero is mandatory-locked; validate
                    # the remaining marker bytes without reading that byte.
                    if size>65536:raise ValueError('Unexpected training lock contents')
                    with p.open('rb') as stream:
                        stream.seek(1);tail=stream.read()
                    if tail!=b'0'*max(0,size-1):raise ValueError('Unexpected training lock contents')
                elif size:raise ValueError('Unexpected nonempty POSIX training lock')
        for job in (K.OLD_JOBS['train'],K.H.OLD_JOBS['train']):
            for p in (self.output/'logs').glob('*train_'+job+'.out'):
                if p.stat().st_size:raise ValueError('Previous training stdout exists; do not reset')
        return dict(files=sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()),
            production_sha256=plan['content_hash'],progress_absent=True)

    def never_started(self,plan):return cancel.terminal_proof(self,plan)

    def origin(self,plan):
        proof=self.P.checked(self.directory/'never_started.json')
        if proof!=self.never_started(plan):raise ValueError('Archived replacement accounting changed')
        expected=self.P.hashed(dict(reviewed=True,production_sha256=plan['content_hash'],first_phase='train',
            restart_index_sha256=None,old_jobs=sorted({*K.OLD_JOBS.values(),*K.H.OLD_JOBS.values()}),
            recovery_projection=None,kind='reviewed_cancelled_unstarted_replacement',
            retry_policy_sha256=K.POLICY_SHA256,never_started_sha256=proof['content_hash']))
        if self.P.checked(self.output/(K.RETRY_PREFIX+'_origin.json'))!=expected:
            raise ValueError('Replacement first-start origin differs')
        return expected

    def make_auth(self,prefix,plan,*,state=None,restart=None,projection=None):
        if prefix in ('production',K.PREVIOUS_PREFIX):
            return self.previous.make_auth(prefix,plan,state=state,restart=restart,projection=projection)
        if prefix==K.RETRY_PREFIX:
            if state is not None or restart is not None or projection is not None:
                raise ValueError('Unstarted replacement cannot inherit progress')
            return self.P.hashed(dict(schema=K.VERSION,enrollment_sha256=self.enrollment(plan)['content_hash'],
                prefix=prefix,first_allocation=True,training_minutes=K.FIRST_MINUTES,entry_state=None,
                training_deadline=K.FIRST_DEADLINE,training_deadline_epoch=K.FIRST_DEADLINE_EPOCH,
                entry_restart_index_sha256=None,recovery_projection=None,
                never_started_sha256=self.P.checked(self.directory/'never_started.json')['content_hash']))
        row=super().make_auth(prefix,plan,state=state,restart=restart,projection=projection)
        return self.P.hashed(dict({k:v for k,v in row.items() if k!='content_hash'},schema=K.VERSION))

    def load_auth(self,prefix,plan):
        if prefix in ('production',K.PREVIOUS_PREFIX):return self.previous.load_auth(prefix,plan)
        if prefix==K.RETRY_PREFIX:
            self.origin(plan);row=self.P.checked(self.auth_path(prefix))
            if row!=self.make_auth(prefix,plan):raise ValueError('Replacement authorization changed')
            return row
        return super().load_auth(prefix,plan)

    def request(self,output,launch,phase,*,dependency=None,plan=None,script=None):
        auth=self.active.get()
        if auth is not None and auth['prefix'] in ('production',K.PREVIOUS_PREFIX):
            with self.previous.using(auth):
                return self.previous.request(output,launch,phase,dependency=dependency,plan=plan,script=script)
        if phase not in PHASES:return self._request(output,launch,phase,dependency=dependency,plan=plan,script=script)
        if auth is None or plan is None:raise ValueError('Reviewed replacement/resume authority required')
        runner=self.directory/'source/sbatch/run_part_ev_reciprocal_v2_fp32_sporc_retry4d8.sh'
        if script is not None and Path(script)!=runner:raise ValueError('Frozen replacement runner required')
        minutes=auth['training_minutes'] if phase=='train' else None
        if phase=='train' and (type(minutes) is not int or minutes*60<=max(900,plan['recommendation']['shutdown_margin_seconds'])+60
            or launch.get('allocation_limit_hours') is not None and minutes>launch['allocation_limit_hours']*60):
            raise ValueError('Replacement/resume exceeds live limit or shutdown reserve')
        argv=self._request(output,launch,phase,dependency=dependency,plan=plan,script=runner)
        argv=[('--time='+str(minutes)) if minutes is not None and x.startswith('--time=') else x for x in argv]
        if phase=='train' and auth['prefix']==K.RETRY_PREFIX:
            argv=argv[:-3]+['--deadline='+K.FIRST_DEADLINE]+argv[-3:]
        return argv

    def submit_one(self,output,launch,phase,*,prefix,dependency=None,plan=None):
        if prefix!=K.RETRY_PREFIX:
            return super().submit_one(output,launch,phase,prefix=prefix,dependency=dependency,plan=plan)
        pending=self.active.get()
        if pending is None or pending['prefix']!=prefix:raise ValueError('Replacement lacks matching authority')
        self.origin(plan)
        if phase=='train':K.initial_window();self.no_progress(plan)
        self.save_auth(pending)
        return self._submit(output,launch,phase,prefix=prefix,dependency=dependency,plan=plan)

    def event(self,plan,action,**fields):
        path=self.directory/'replacement.json';authority=self.enrollment(plan)['content_hash']
        row=self.P.checked(path) if path.exists() else dict(schema=K.VERSION,enrollment_sha256=authority,
            target_jobs=K.OLD_JOBS,events=[])
        if row['enrollment_sha256']!=authority or row['target_jobs']!=K.OLD_JOBS:
            raise ValueError('Replacement action journal changed')
        self.P.write(path,self.P.hashed(dict(schema=K.VERSION,enrollment_sha256=authority,
            target_jobs=K.OLD_JOBS,events=[*row['events'],dict(action=action,time_unix=time.time(),**fields)])))

    def replace(self):
        plan=self.scientific_plan();self.enrollment(plan,create=True)
        with self.P.file_lock(self.output/'.dispatch.lock',blocking=False):
            self.audit_requests(plan);rows=self.S.journal(self.output,K.RETRY_PREFIX)
            if rows:
                if [r['phase'] for r in rows]==list(PHASES):
                    return dict(status='already_submitted',jobs={r['phase']:r['job'] for r in rows})
                raise ValueError('Partial replacement requires missing-tail repair; never queue another train')
            if any(p.name not in ('pipeline_submissions.json','production_submissions.json',
                K.PREVIOUS_PREFIX+'_submissions.json',K.RETRY_PREFIX+'_submissions.json')
                for p in self.output.glob('*_submissions.json')):
                raise ValueError('Other recovery history exists; replacement is inapplicable')
            with self.P.file_lock(self.P.run_directory(self.output)/'.training.lock',blocking=False):
                K.initial_window();self.check_maintenance();self.no_progress(plan)
                launch=self.P.load_launch(self.output,worker=True)
                # Validate every prospective request before altering the old queue.
                with self.using(dict(prefix=K.RETRY_PREFIX,training_minutes=K.FIRST_MINUTES)):
                    requests=[self.request(self.output,launch,p,plan=plan) for p in PHASES]
                self.P.check_storage(launch,production=True)
                self.S.check_requested_training_budget(self.output,launch,requests)
                self.S.preflight(self.output,launch,requests)
                states=self.S.job_states(set(K.OLD_JOBS.values()))
                if set(states)!=set(K.OLD_JOBS.values()):raise ValueError('Incomplete previous-chain state')
                if all(v in self.S.TERMINAL for v in states.values()):
                    proof=self.never_started(plan);self.no_progress(plan)
                    self.event(plan,'previous_terminal_confirmed',proof_sha256=proof['content_hash'])
                else:
                    if any(v!='PENDING' for v in states.values()):
                        raise ValueError('Refusing cancellation: old chain is not entirely pending and unstarted')
                    if (self.directory/'replacement.json').exists():
                        raise ValueError('Earlier cancellation may be partial; inspect exact old jobs before retry')
                    observed=cancel.pending(self,plan);K.initial_window()
                    try:
                        self.event(plan,'hold_intent',observed=observed)
                        self.S.command(['scontrol','hold',*K.OLD_JOBS.values()])
                        cancel.pending(self,plan,held=True)
                        self.event(plan,'cancel_intent')
                        self.S.command(['scancel','--state=PENDING',*reversed(K.OLD_JOBS.values())])
                        for _ in range(15):
                            states=self.S.job_states(set(K.OLD_JOBS.values()))
                            if set(states)==set(K.OLD_JOBS.values()) and all(v=='CANCELLED' for v in states.values()):break
                            time.sleep(1)
                        else:raise ValueError('Cancellation not completely confirmed; no replacement submitted')
                        proof=self.never_started(plan);self.no_progress(plan)
                        self.event(plan,'cancelled_confirmed',proof_sha256=proof['content_hash'])
                    except BaseException as error:
                        self.event(plan,'interrupted',error=type(error).__name__+': '+str(error))
                        raise RuntimeError('Replacement stopped. Holds/cancellation may be partial; no automatic release or new training. Inspect '+','.join(K.OLD_JOBS.values())) from error
                return self.queue_confirmed(plan,proof)

    def queue_confirmed(self,plan,proof):
        path=self.directory/'never_started.json'
        if path.exists() and self.P.checked(path)!=proof:raise ValueError('Existing replacement proof differs')
        if not path.exists():self.P.write(path,proof)
        origin=self.P.hashed(dict(reviewed=True,production_sha256=plan['content_hash'],first_phase='train',
            restart_index_sha256=None,old_jobs=sorted({*K.OLD_JOBS.values(),*K.H.OLD_JOBS.values()}),
            recovery_projection=None,kind='reviewed_cancelled_unstarted_replacement',
            retry_policy_sha256=K.POLICY_SHA256,never_started_sha256=proof['content_hash']))
        path=self.output/(K.RETRY_PREFIX+'_origin.json')
        if path.exists() and self.P.checked(path)!=origin:raise ValueError('Existing replacement origin differs')
        if not path.exists():self.P.write(path,origin)
        auth=self.save_auth(self.make_auth(K.RETRY_PREFIX,plan));launch=self.P.load_launch(self.output,worker=True)
        jobs={};previous=None
        with self.using(auth):
            for phase in PHASES:
                previous=self.S.submit_one(self.output,launch,phase,prefix=K.RETRY_PREFIX,plan=plan,
                    dependency=None if previous is None else ('afterany:' if phase=='complete' else 'afterok:')+previous)
                jobs[phase]=previous
        self.event(plan,'replacement_submitted',jobs=jobs)
        return dict(status='replaced',replaced_chain=K.OLD_JOBS,jobs=jobs,
            training_minutes=K.FIRST_MINUTES,deadline=K.FIRST_DEADLINE,timezone=K.TIMEZONE)

    def for_job(self,plan,phase,job):
        matches=[r for prefix,r in self.production_rows() if prefix==K.RETRY_PREFIX and r['job']==job and r['phase']==phase]
        if not matches:return super().for_job(plan,phase,job)
        auth=self.load_auth(K.RETRY_PREFIX,plan)
        if phase=='train' and os.environ.get('EVRECIP_FP32_ALLOCATION_ENTERING')=='1':self.no_progress(plan)
        return auth

    @contextmanager
    def installed(self):
        with super().installed():
            enter=self.S.enter_segment;train=self.ctx.engine.train
            def segment(output,plan,phase):
                auth=self.active.get()
                if phase=='train' and auth is not None and auth['prefix']==K.RETRY_PREFIX:
                    if self.S.production_order(plan)!=list(PHASES):raise ValueError('Only the original unsegmented training is authorized')
                    self.for_job(plan,phase,os.environ.get('SLURM_JOB_ID',''));self.no_progress(plan)
                    return 1000000
                return enter(output,plan,phase)
            def bounded_train(output,plan,*args,**kwargs):
                auth=self.active.get()
                if auth is not None and auth['prefix']==K.RETRY_PREFIX:
                    self.ctx.runtime.DEADLINE=K.worker_deadline(self.ctx.runtime.DEADLINE,max(900,plan['recommendation']['shutdown_margin_seconds']))
                return train(output,plan,*args,**kwargs)
            self.S.enter_segment=segment;self.ctx.engine.train=bounded_train
            try:yield
            finally:self.S.enter_segment=enter;self.ctx.engine.train=train
