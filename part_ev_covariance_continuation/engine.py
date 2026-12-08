"""Real-source, finite continuation experiments. Never a benchmark/admission gate."""
from copy import deepcopy
import gc
from pathlib import Path
import time
import torch
from . import comparison as C
from .protocol import POLICY,sha,write_result
from .trace import observe,threshold_difference,saturation

AUTH=dict(probe='actual_sporc_root_model_v1')


class Experiment:
    def __init__(self,ctx,spec,output,device,rank,world,*,loader_factory,stop):
        self.ctx=ctx;self.R=ctx.runtime;self.S=ctx.restart;self.native=ctx.source('restart')
        self.spec=spec;self.output=Path(output);self.device=device;self.rank=rank;self.world=world
        self.loader_factory=loader_factory;self.stop=stop;self.live=None;self.loader=None;self.iterator=None
        self.attempts=0

    def coordinated(self,fn):return self.R.all_call(fn,self.world)

    def close_loader(self):
        if self.loader is not None:
            from part_ev_fullscale.data import shutdown_loader
            loader=self.loader;self.loader=None;self.iterator=None
            self.coordinated(lambda:shutdown_loader(loader))

    def close(self):
        self.close_loader()
        if self.live is not None:
            self.ctx.model.close(self.live[0]);self.live=None;gc.collect()

    def fresh(self):
        self.close();self.stop()
        self.live=self.coordinated(lambda:self.R.fresh('candidate',self.device,self.world))
        base=self.live[0]
        initial=self.R.parameter_digest(base)
        if not self.R.agree(initial==self.spec['initial_parameter_sha256']['candidate'],self.device,self.world):
            raise ValueError('Diagnostic fresh initialization differs from donor')
        self.loader=self.coordinated(self.loader_factory)
        self.iterator=self.coordinated(lambda:iter(self.loader))
        self.R.seed_everything(101+self.rank)
        self.state=self.ctx.engine.initial_state()

    def private(self):
        return dict(train=self.loader.generator.get_state().clone(),val=torch.Generator().manual_seed(101).get_state())

    def complete_snapshot(self):
        b,_,o,s=self.live
        return self.S.snapshot(b,o,s,self.state,AUTH,loader_generators=self.private(),world=self.world)

    def local_snapshot(self):
        b,_,o,s=self.live
        self.ctx.model.assert_clear(b)
        return self.coordinated(lambda:self.native.snapshot(b,o,s,self.state,AUTH,loader_generators=self.private()))

    def advance(self,count,*,traced=False):
        from part_ev_screen.data import batch_fingerprint
        from part_ev_readouts_sporc.population import add_counts
        if type(count) is not int or count<0:raise ValueError('Finite nonnegative attempt count required')
        if not self.R.agree(self.attempts+count<=POLICY['maximum_optimizer_attempts_per_rank'],self.device,self.world):
            raise ValueError('Finite diagnostic optimizer-attempt budget exceeded')
        records=[];states=[];traces=[];b,m,o,s=self.live
        with observe(b,traced) as recorder:
            for _ in range(count):
                self.stop();raw=self.coordinated(lambda:next(self.iterator))
                xs,y=self.R.tensors(raw,self.device)
                if self.world==2 and not self.R.agree(len(y)==256,self.device,self.world):
                    raise ValueError('Diagnostic requires actual local batch 256 on both ranks')
                recorder.clear()
                row=self.R.step(b,m,o,s,xs,y,self.state['step'],self.world)
                self.attempts+=1
                self.state['step']+=1;self.state['train_batches_consumed']+=1
                self.state['amp_skipped_steps']+=row['skipped']
                self.state['successful_updates']=self.state['step']-self.state['amp_skipped_steps']
                self.state['physical_train']=add_counts(self.state['physical_train'],row['physical_counts'])
                records.append(dict(attempt=self.state['step'],input_sha256=batch_fingerprint(raw),
                    **{k:row[k] for k in ('loss','skipped','scale','lookahead','learning_rate','gradient_norm','local_health','physical_counts')},
                    loader_generator_sha256=self.R.state_digest(self.loader.generator.get_state())))
                if traced:
                    detail=self.coordinated(lambda:recorder.take(b))
                    detail['health_count_matches_projection']=saturation(detail['projection'])['count']==row['local_health']['projection_saturated']
                    traces.append(detail);states.append(self.local_snapshot())
        return dict(records=records,states=states,traces=traces,final=self.local_snapshot())

    def save_anchor(self,saved):
        from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
        path=self.output/'probe_anchor.pt'
        def save():
            if path.is_symlink():raise ValueError('Diagnostic anchor symlink forbidden')
            atomic_torch_save(saved,path)
            if path.stat().st_size>POLICY['checkpoint_budget_bytes']:raise OSError('Diagnostic anchor exceeds budget')
            return sha(path)
        checksum=self.R.root_call(save,self.rank,self.world)
        disk=self.coordinated(lambda:trusted_load(path))
        self.coordinated(lambda:self.S.compare(disk,saved,exact=True))
        return checksum

    def restore(self,saved,*,rebuilt):
        self.stop()
        if rebuilt:
            self.close()
            self.live=self.coordinated(lambda:self.R.fresh('candidate',self.device,self.world))
        else:self.close_loader()
        b,_,o,s=self.live
        self.state=self.coordinated(lambda:self.S.restore(saved,b,o,s,AUTH,rank=self.rank,world=self.world))
        self.loader=self.coordinated(self.loader_factory);self.iterator=self.coordinated(lambda:iter(self.loader))
        self.R.replay(self.iterator,saved['state']['train_batches_consumed'],self.device,self.rank,self.world)
        self.coordinated(lambda:self.S.compare(self.loader.generator.get_state(),saved['rank_states'][self.rank]['loader_generators']['train'],exact=True))
        self.coordinated(lambda:self.S.restore_rank(saved,b,self.rank))
        # Keep the donor's entire exact-restoration comparator intact. This is
        # a hard stop, unlike non-short-circuit numerical trajectory inspection.
        self.S.exact_loaded(saved,b,o,s,self.state,AUTH,self.private(),self.world)
        return dict(exact_restore=True,private_generator_exact=True)

    def compare(self,actual,reference):
        parity=self.ctx.config.PARITY
        state=C.inspect(actual['final'],reference['final'],parity)
        existing_error=None
        try:self.S.compare(actual['final'],reference['final'])
        except (ValueError,RuntimeError) as exc:existing_error=f'{type(exc).__name__}: {exc}'
        steps=C.updates(actual['records'],reference['records'],parity)
        health=[C.inspect(a['local_health'],b['local_health'],parity,path='state.local_health')
                for a,b in zip(actual['records'],reference['records'])]
        traced=[]
        for i,(a,b) in enumerate(zip(actual['traces'],reference['traces'])):
            traced.append(dict(continuation_update=i+1,attempt=actual['records'][i]['attempt'],threshold=threshold_difference(a,b),
                actual_health_consistent=a['health_count_matches_projection'],reference_health_consistent=b['health_count_matches_projection'],
                state=C.inspect(actual['states'][i],reference['states'][i],parity),
                detached_trace=C.inspect({k:v for k,v in a.items() if k not in ('projection','valid')},
                    {k:v for k,v in b.items() if k not in ('projection','valid')},parity,path='trace'),
                projection=C.tensor(a['projection'],b['projection'],parity)))
        first=next((i+1 for i,(a,b) in enumerate(zip(actual['records'],reference['records']))
            if a!=b),None)
        return dict(full_state=state,existing_comparator_error=existing_error,updates=steps,
            per_update_local_health=health,traced=traced,first_record_difference=first,
            projection_saturation_counts=[dict(continuation_update=i+1,attempt=a['attempt'],
                actual=a['local_health']['projection_saturated'],reference=b['local_health']['projection_saturated'])
                for i,(a,b) in enumerate(zip(actual['records'],reference['records']))],
            existing_local_continuation_rules_passed=existing_error is None and steps['existing_rules_passed'],
            input_hashes_all_equal=len(actual['records'])==len(reference['records']) and all(
                a['input_sha256']==b['input_sha256'] for a,b in zip(actual['records'],reference['records'])),
            full_inspection_completed=True,gradient_and_projection_bounds_are_descriptive_only=True)

    def publish(self,phase,name,result):
        row=dict(phase=phase,trial=name,rank=self.rank,world_size=self.world,**result,
                 authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False,changes_comparison_rules=False)
        filename=f'{phase}_{name}_rank_{self.rank}.json'
        self.coordinated(lambda:write_result(self.output,filename,row))
        compared=result.get('comparison',{});state=compared.get('full_state',{})
        return dict(file=filename,sha256=sha(self.output/filename),trial=name,
            existing_rules_passed=compared.get('existing_local_continuation_rules_passed'),
            exact_restore=result.get('restoration',{}).get('exact_restore'),
            input_hashes_all_equal=compared.get('input_hashes_all_equal'),
            final_state_exact=state.get('exact'),final_state_changed_leaves=state.get('changed_leaves'),
            first_existing_rule_failure=state.get('first_existing_rule_failure'),
            failure_categories=state.get('groups'),original_comparator_error=compared.get('existing_comparator_error'),
            projection_saturation_counts=compared.get('projection_saturation_counts'),
            projection_crossings=[dict(attempt=t['attempt'],crossings=t['threshold'].get('crossings'),
                shapes_equal=t['threshold']['shapes_equal'],masks_equal=t['threshold']['masks_equal']) for t in compared.get('traced',[])])

    def phase(self,traced):
        phase='traced' if traced else 'low';rows=[];start=time.monotonic()
        try:
            self.fresh();self.advance(POLICY['prefix_updates'])
            anchor=self.complete_snapshot();checksum=self.save_anchor(anchor)
            reference=self.advance(POLICY['continuation_updates'],traced=traced)
            rows.append(self.publish(phase,'uninterrupted',dict(anchor_sha256=checksum,exact_disk_roundtrip=True,
                records=reference['records'],comparison=self.compare(reference,reference))))
            for name in POLICY['trials'][1:]:
                self.stop();proof={};prefix_comparison=None
                if name=='fresh_uninterrupted':
                    self.fresh();self.advance(POLICY['prefix_updates'])
                    other=self.complete_snapshot();prefix_comparison=C.inspect(other,anchor,self.ctx.config.PARITY)
                else:
                    saved=anchor
                    if name=='rebuilt_disk':
                        from part_ev_fullscale.checkpoint import trusted_load
                        path=self.output/'probe_anchor.pt'
                        def read_anchor():
                            if sha(path)!=checksum:raise ValueError('Owned diagnostic anchor changed')
                            return trusted_load(path)
                        saved=self.coordinated(read_anchor)
                        self.coordinated(lambda:self.S.compare(saved,anchor,exact=True))
                    proof=self.restore(saved,rebuilt=name!='same_model_memory')
                current=self.advance(POLICY['continuation_updates'],traced=traced)
                compared=self.coordinated(lambda:self.compare(current,reference))
                rows.append(self.publish(phase,name,dict(anchor_sha256=checksum,restoration=proof,
                    fresh_prefix_comparison=prefix_comparison,records=current['records'],comparison=compared)))
            return dict(phase=phase,rank=self.rank,trials=rows,seconds=time.monotonic()-start,
                note='Low mode snapshots only at the end; traced mode copies each step, gradients and projections. Neither recreates original allocator history.')
        finally:self.close()

    def retained(self,path,checksum,*,traced=False):
        """Supplemental old-anchor repeats; NOT the lost uninterrupted trajectory."""
        from part_ev_fullscale.checkpoint import trusted_load
        rows=[];reference=None
        try:
            def load():
                if sha(path)!=checksum:raise ValueError('Retained donor probe changed')
                return trusted_load(path)
            saved=self.coordinated(load)
            if saved['state']['step']!=3 or saved['world_size']!=self.world:raise ValueError('Retained probe is not the actual three-update donor anchor')
            for name in ('retained_reference','retained_repeat'):
                proof=self.restore(saved,rebuilt=True)
                current=self.advance(POLICY['continuation_updates'],traced=traced)
                if reference is None:reference=current
                compared=self.coordinated(lambda:self.compare(current,reference))
                rows.append(self.publish('retained_traced' if traced else 'retained',name,dict(donor_probe_sha256=checksum,restoration=proof,
                    records=current['records'],comparison=compared,original_uninterrupted_trajectory_available=False)))
            return dict(rank=self.rank,trials=rows,traced=traced,original_uninterrupted_trajectory_available=False)
        finally:self.close()
