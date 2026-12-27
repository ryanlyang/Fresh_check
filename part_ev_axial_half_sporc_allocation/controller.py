"""Operational extension of an unchanged admitted plan and unchanged engine."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import os
from pathlib import Path
import re
from . import policy as K,source,admission

PREFIX=r'(?:production|resume_[0-9]{3})'
PHASES=('train','complete','evaluate','report')


class Session:
    def __init__(self,output,ctx=None):
        self.output=Path(output).resolve();self.ctx=ctx or source.original(self.output,worker=True)
        self.P=self.ctx.protocol;self.S=self.ctx.port('submission');self.T=self.ctx.port('continuation')
        self.directory=self.P.owned(self.output,K.DIRECTORY)
        self.active=ContextVar('axial_half_manual_allocation',default=None)
        self._request=self.S.request;self._allocation=self.S.allocation_identity;self._submit=self.S.submit_one

    def scientific_plan(self):
        plan=admission.construct(self.output,self.ctx)
        if (self.output/'production.json').exists() and self.P.checked(self.output/'production.json')!=plan:
            raise ValueError('Existing production admission changed')
        return plan

    def bound_plan(self):
        """Fast identity check before the ORIGINAL worker's full raw review."""
        plan=self.P.checked(self.output/'production.json')
        launch=self.P.load_launch(self.output,worker=True)
        if (self.P.checked(self.output/'production/campaign.json')!=plan
            or plan['source_sha256']!=launch['source_sha256']
            or plan['launch_sha256']!=launch['content_hash']
            or plan['benchmark_sha256']!=self.P.sha(self.output/'benchmark.json')):
            raise ValueError('Bound original production/evidence identity changed')
        self.enrollment(plan);return plan

    def enrollment(self,plan,*,create=False):
        K.require_policy();snapshot=source.verify(self.output);launch=self.P.load_launch(self.output,worker=True)
        row=self.P.hashed(dict(schema=K.VERSION,policy_sha256=K.POLICY_SHA256,output=str(self.output),
            adapter_source_sha256=snapshot['content_hash'],candidate_source_sha256=plan['source_sha256'],
            launch_sha256=launch['content_hash'],production_sha256=plan['content_hash'],
            benchmark_sha256=plan['benchmark_sha256'],original_full_recommendation=plan['recommendation']))
        path=self.directory/'authority.json'
        if path.exists():
            if self.P.checked(path)!=row:raise ValueError('Manual allocation authority changed')
        elif create:self.P.write(path,row)
        else:raise ValueError('No reviewed manual allocation enrollment')
        return row

    def auth_path(self,prefix):
        if not re.fullmatch(PREFIX,prefix):raise ValueError('Invalid allocation journal')
        return self.directory/(prefix+'.json')

    def make_auth(self,prefix,plan,*,state=None,restart=None,projection=None):
        authority=self.enrollment(plan)
        state=None if state is None else {k:state[k] for k in ('step','validated_checks','train_batches_consumed','validation_batches_consumed')}
        minutes=K.FIRST_MINUTES if prefix=='production' else None if projection is None else projection['requested_minutes']
        return self.P.hashed(dict(schema=K.VERSION,enrollment_sha256=authority['content_hash'],prefix=prefix,
            first_allocation=prefix=='production',training_minutes=minutes,entry_state=state,
            training_deadline=K.FIRST_DEADLINE if prefix=='production' else None,
            training_deadline_epoch=K.FIRST_DEADLINE_EPOCH if prefix=='production' else None,
            entry_restart_index_sha256=restart,recovery_projection=projection))

    def save_auth(self,row):
        path=self.auth_path(row['prefix'])
        if path.exists():
            if self.P.checked(path)!=row:raise ValueError('Existing allocation authorization differs; no silent rewrite')
        else:self.P.write(path,row)
        return row

    def load_auth(self,prefix,plan):
        row=self.P.checked(self.auth_path(prefix));state=row['entry_state'];projection=row['recovery_projection']
        if prefix=='production':
            if state is not None or row['entry_restart_index_sha256'] is not None or projection is not None:
                raise ValueError('Initial allocation cannot inherit a checkpoint')
            expected=self.make_auth(prefix,plan)
        else:
            if state is None or not isinstance(row['entry_restart_index_sha256'],str):raise ValueError('Resume requires checkpoint-bound authority')
            if projection is not None:
                projection=K.remaining(plan['recommendation'],state)
            elif state['step']!=1000000 or state['validated_checks']!=50:
                raise ValueError('Incomplete training cannot omit a training allocation')
            expected=self.make_auth(prefix,plan,state=state,restart=row['entry_restart_index_sha256'],projection=projection)
        if row!=expected:raise ValueError('Allocation policy/projection changed')
        return row

    def production_rows(self):
        rows=[]
        for path in self.output.glob('*_submissions.json'):
            prefix=path.name[:-len('_submissions.json')]
            for row in self.S.journal(self.output,prefix):
                if prefix!='pipeline':rows.append((prefix,row))
        if len({row['job'] for _,row in rows})!=len(rows):raise ValueError('Duplicate allocation across journals')
        return rows

    def audit_requests(self,plan):
        for prefix,row in self.production_rows():
            auth=self.load_auth(prefix,plan)
            dependency=next((s.split('=',1)[1] for s in row['request'] if s.startswith('--dependency=')),None)
            with self.using(auth):expected=self.request(self.output,self.P.load_launch(self.output),row['phase'],dependency=dependency,plan=plan)
            if row['request']!=expected:raise ValueError('Recorded allocation escaped its reviewed request')

    @contextmanager
    def using(self,row):
        token=self.active.set(row)
        try:yield
        finally:self.active.reset(token)

    def request(self,output,launch,phase,*,dependency=None,plan=None,script=None):
        if phase not in PHASES:return self._request(output,launch,phase,dependency=dependency,plan=plan,script=script)
        auth=self.active.get()
        if auth is None or plan is None:raise ValueError('Production requires reviewed allocation authority')
        # Keep the original full recommendation and hashed scientific plan.
        minutes=None
        if phase=='train':
            minutes=auth['training_minutes']
            if type(minutes) is not int or minutes<=0:raise ValueError('No authorized training allocation')
            if minutes>(K.FIRST_MINUTES if auth['prefix']=='production' else K.RESUME_MAX_MINUTES):
                raise ValueError('Requested allocation exceeds the reviewed seven/twenty-day policy')
            if launch.get('allocation_limit_hours') is not None and minutes>launch['allocation_limit_hours']*60:
                raise ValueError('Measured resume exceeds frozen live allocation limit')
            if minutes*60<=max(900,plan['recommendation']['shutdown_margin_seconds'])+60:
                raise ValueError('Allocation cannot cover its admitted checkpoint reserve')
        runner=self.directory/'source/sbatch/run_part_ev_axial_half_sporc_allocation.sh'
        if script is not None and Path(script)!=runner:raise ValueError('Frozen allocation runner required')
        # The immutable full estimate may exceed one live allocation. This
        # private builder view removes only that aggregate/per-job mismatch;
        # the actual authorized duration is checked above and below.
        builder_launch=dict(launch,allocation_limit_hours=None) if phase=='train' else launch
        argv=self._request(output,builder_launch,phase,dependency=dependency,plan=plan,script=runner)
        argv=[('--time='+str(minutes)) if minutes is not None and x.startswith('--time=') else x for x in argv]
        if phase=='train' and auth['prefix']=='production':
            argv=argv[:-3]+['--deadline='+K.FIRST_DEADLINE]+argv[-3:]
        return argv

    def allocation_identity(self,jobs,launch,*,required_state='COMPLETED',plan=None):
        # Reconstruct each historical allocation under ITS authorization, never
        # under the current resume's duration. The original sacct/SubmitLine/
        # owner/resources/dependency/log-path checks are retained verbatim.
        result={};rows=self.production_rows() if any(p in PHASES for p in jobs.values()) else []
        for job,phase in jobs.items():
            if phase not in PHASES:
                result.update(self._allocation({job:phase},launch,required_state=required_state,plan=plan));continue
            matches=[prefix for prefix,row in rows if row['job']==job and row['phase']==phase]
            if len(matches)!=1:raise ValueError('Missing unique reviewed allocation origin')
            auth=self.load_auth(matches[0],plan)
            with self.using(auth):result.update(self._allocation({job:phase},launch,required_state=required_state,plan=plan))
        return result

    def submit_one(self,output,launch,phase,*,prefix,dependency=None,plan=None):
        pending=self.active.get()
        if pending is None or pending['prefix']!=prefix:raise ValueError('Submission lacks matching allocation authority')
        if phase=='train' and prefix=='production' and not self.S.journal(output,prefix):K.initial_window()
        if not self.auth_path(prefix).exists() and prefix!='production':
            # The original reviewed fallback, if selected, has now published
            # its pointer and origin. Bind that exact final pointer before the
            # durable unknown intent or any sbatch call can be created.
            origin=self.P.checked(self.output/(prefix+'_origin.json'))
            pointer=self.P.run_directory(self.output)/'restart_index.json';index=self.P.checked(pointer)
            state={k:index['latest']['state'][k] for k in pending['entry_state']}
            if (origin.get('production_sha256')!=plan['content_hash'] or origin.get('reviewed') is not True
                or origin.get('restart_index_sha256')!=self.P.sha(pointer) or state!=pending['entry_state']):
                raise ValueError('Final reviewed resume pointer/state changed')
            row=self.make_auth(prefix,plan,state=state,restart=self.P.sha(pointer),projection=pending['recovery_projection'])
            pending.clear();pending.update(row)
        self.save_auth(pending)
        return self._submit(output,launch,phase,prefix=prefix,dependency=dependency,plan=plan)

    @contextmanager
    def installed(self):
        previous=(self.S.request,self.S.allocation_identity,self.S.submit_one)
        old_recovery=self.T.recovery_feasibility
        old_environment=self.S.environment
        old_production_spec=self.P.production_spec
        self.P.production_spec=lambda output:admission.construct(output,self.ctx)
        engine=self.ctx.engine;runtime=self.ctx.runtime;old_train=engine.train
        old_deadline=runtime.DEADLINE
        def environment(*args,**kwargs):
            # sbatch parses the deadline in its client timezone. Scope it to
            # child processes, never change the installed RC environment.
            return dict(old_environment(*args,**kwargs),TZ=K.TIMEZONE)
        def train(output,plan,*args,**kwargs):
            auth=self.active.get()
            if auth is None:raise ValueError('Training lacks allocation authority')
            if auth['prefix']=='production':
                runtime.DEADLINE=K.worker_deadline(runtime.DEADLINE,max(900,plan['recommendation']['shutdown_margin_seconds']))
            return old_train(output,plan,*args,**kwargs)
        self.S.request=self.request;self.S.allocation_identity=self.allocation_identity;self.S.submit_one=self.submit_one
        self.S.environment=environment;engine.train=train
        def recovery(plan,state):
            pending=self.active.get()
            if pending is None or pending['prefix']=='production':raise ValueError('Explicit reviewed resume required')
            result=K.remaining(plan['recommendation'],state)
            pointer=self.P.run_directory(self.output)/'restart_index.json'
            row=self.make_auth(pending['prefix'],plan,state=deepcopy(state),restart=self.P.sha(pointer),projection=result)
            pending.clear();pending.update(row)
            return result
        self.T.recovery_feasibility=recovery
        try:yield
        finally:
            self.S.request,self.S.allocation_identity,self.S.submit_one=previous
            self.T.recovery_feasibility=old_recovery
            self.P.production_spec=old_production_spec
            self.S.environment=old_environment;engine.train=old_train;runtime.DEADLINE=old_deadline

    def start(self):
        plan=self.scientific_plan();self.enrollment(plan,create=True);self.audit_requests(plan)
        if not self.S.journal(self.output,'production'):
            K.initial_window();self.check_maintenance()
        with self.using(self.save_auth(self.make_auth('production',plan))):
            return self.S.dispatch(self.output,reviewed=True)

    def check_maintenance(self):
        launch=self.P.load_launch(self.output,worker=True)
        text=self.S.command(['scontrol','show','reservation',K.RESERVATION,'-o'],
            env=self.S.environment(launch['python'],self.output/'source'))
        rows=[dict(x.split('=',1) for x in line.split() if '=' in x) for line in text.splitlines() if line.strip()]
        if (len(rows)!=1 or rows[0].get('ReservationName')!=K.RESERVATION
            or rows[0].get('StartTime')!=K.MAINTENANCE_START or rows[0].get('EndTime')!=K.MAINTENANCE_END):
            raise ValueError('Live maintenance reservation/timezone differs from the reviewed January 5 boundary; do not shift the deadline silently')

    def resume(self,*,use_previous=False):
        K.resume_window()
        plan=self.scientific_plan();self.enrollment(plan);self.audit_requests(plan)
        run=self.P.run_directory(self.output)
        if any((run/name).exists() for name in ('health_failure.json','loader_failure.json')):
            raise ValueError('Health/loader failure requires independent review before resume')
        number=1
        while (self.output/f'resume_{number:03d}_submissions.json').exists():number+=1
        if number>K.POLICY['max_resumes']:raise ValueError('Reviewed bounded resume allowance exhausted')
        prefix=f'resume_{number:03d}';pointer=self.P.run_directory(self.output)/'restart_index.json'
        index=self.P.checked(pointer);state=index['latest']['state']
        pending=self.make_auth(prefix,plan,state=deepcopy(state),restart=self.P.sha(pointer))
        with self.using(pending):return self.S.resume(self.output,use_previous=use_previous)

    def repair(self,prefix):
        plan=self.scientific_plan();self.audit_requests(plan);auth=self.load_auth(prefix,plan)
        with self.using(auth):
            rows=self.S.journal(self.output,prefix);order=list(PHASES)
            if auth['training_minutes'] is None:order=order[1:]
            if not rows or [r['phase'] for r in rows]!=order[:len(rows)]:raise ValueError('No valid partial chain to repair')
            if len(rows)==len(order):return dict(status='already_submitted',jobs={r['phase']:r['job'] for r in rows})
            states=self.S.job_states({r['job'] for r in rows})
            if any(s in self.S.TERMINAL and s!='COMPLETED' for s in states.values()):raise ValueError('Failed/stopped allocation requires reviewed resume after terminal jobs')
            launch=self.P.load_launch(self.output,worker=True);missing=order[len(rows):]
            requests=[self.request(self.output,launch,p,plan=plan) for p in missing]
            self.P.check_storage(launch,production=True);self.S.check_requested_training_budget(self.output,launch,requests);self.S.preflight(self.output,launch,requests)
            jobs={r['phase']:r['job'] for r in rows};previous=rows[-1]['job']
            for phase in missing:
                previous=self.S.submit_one(self.output,launch,phase,prefix=prefix,plan=plan,
                    dependency=('afterany:' if phase=='complete' else 'afterok:')+previous);jobs[phase]=previous
            return dict(status='repaired_tail',jobs=jobs)

    def for_job(self,plan,phase,job):
        matches=[(prefix,row) for prefix,row in self.production_rows() if row['job']==job and row['phase']==phase]
        if len(matches)!=1:raise ValueError('Worker has no unique reviewed allocation')
        auth=self.load_auth(matches[0][0],plan)
        if auth['prefix']!='production':
            origin=self.P.checked(self.output/(auth['prefix']+'_origin.json'))
            if (origin.get('reviewed') is not True or origin.get('production_sha256')!=plan['content_hash']
                or origin.get('restart_index_sha256')!=auth['entry_restart_index_sha256']):
                raise ValueError('Allocation and original resume origin differ')
            if phase=='train':
                pointer=self.P.run_directory(self.output)/'restart_index.json';index=self.P.checked(pointer)
                state={k:index['latest']['state'][k] for k in auth['entry_state']}
                # A stop audit occurs AFTER training has advanced the pointer;
                # entry comparison belongs in the worker before engine entry.
                if os.environ.get('EVAXIAL_HALF_ALLOCATION_ENTERING')=='1' and (
                    self.P.sha(pointer)!=auth['entry_restart_index_sha256'] or state!=auth['entry_state']):
                    raise ValueError('Worker resume checkpoint differs from reviewed entry')
        return auth

    def stop_check(self,job):
        plan=self.bound_plan();self.audit_requests(plan)
        auth=self.for_job(plan,'train',job)
        with self.using(auth):self.S.authenticate_worker(self.output,self.P.load_launch(self.output,worker=True),plan,'train')
        run=self.P.run_directory(self.output);stop=self.P.checked(run/'stops'/f'{job}.json')
        if (stop.get('job')!=job or stop.get('phase')!='train' or stop.get('production_sha256')!=plan['content_hash']
            or stop.get('restart_sha256')!=self.P.sha(run/'restart_index.json') or (run/'loader_failure.json').exists()
            or (run/'health_failure.json').exists()):raise ValueError('No authenticated current-job complete checkpointed stop')
        store=self.ctx.port('retention').CheckpointStore(run,plan['content_hash']);row=store.load()
        self.ctx.engine.audit_resume(self.output,plan,row)
        if row['state']['step']!=stop['step']:raise ValueError('Stop/payload attempt position differs')
        return dict(status='checkpointed_pause',complete=False,authorizes_evaluation=False,job=job,
            step=row['state']['step'],validated_checks=row['state']['validated_checks'],reason=stop['reason'],
            requires_manual_reviewed_resume=True,exit_code=75)
