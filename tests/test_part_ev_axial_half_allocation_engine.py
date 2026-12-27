"""Actual two-process CPU deadline stop and complete-state continued trajectory."""
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
import os
import time
from unittest.mock import patch
import pytest
import torch


class SyntheticLoader:
    def __init__(self,c,batch,rank):
        self.generator=torch.Generator().manual_seed(1001+rank)
        self.raw=c.source('fixtures').batch(batch,3,seed=101+rank)
    def __iter__(self):
        i=0
        while True:
            torch.rand((),generator=self.generator)
            raw=deepcopy(self.raw);raw[0]['pf_features'][0,0,0]+=i*1e-4
            i+=1;yield raw


def deadline_worker(rank,uri,directory):
    import torch.distributed as dist
    from part_ev_measurement_axial_half_sporc.context import context
    from part_ev_fullscale.data import CLASSES
    c=context();R=c.runtime;E=c.engine;P=c.protocol;S=c.restart;module=c.port('engine')
    torch.set_num_threads(2);os.environ.pop('SLURM_JOB_ID',None)
    dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=180))
    try:
        root=Path(directory)
        def metadata():
            result={'splits':{}}
            for split in ('train','val'):
                rows=[]
                for label in CLASSES:
                    for i in range(2):
                        p=root/'synthetic_metadata'/split/(label+f'_{i:03d}.root')
                        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'');st=p.stat()
                        rows.append(dict(name=p.name,path=str(p),size_bytes=0,mtime_ns=st.st_mtime_ns))
                result['splits'][split]={'files':rows}
            return result
        inventory=R.root_call(metadata,rank,2)
        model=c.model.build_model();initial=R.parameter_digest(model);c.model.close(model)
        plan=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256=c.C.science_hash(),
            initial_parameter_sha256={'candidate':initial},inventory=inventory,
            runtime={'gpu':{'cuda_rng_state_bytes':None}})
        fresh=R.fresh;step=R.step;expire=[False]
        def with_scaler(*a,**kw):
            base,ddp,opt,_=fresh(*a,**kw)
            return base,ddp,opt,torch.amp.GradScaler('cpu',enabled=True)
        def update(*a,**kw):
            index=a[6]
            result=step(*a,**kw,inject_overflow=index==3)
            if expire[0] and index==4:R.DEADLINE=time.monotonic()-1
            return result
        def loader(split,inventory,batch,**kw):return SyntheticLoader(c,batch,kw.get('rank',0)),None
        with patch.object(R,'fresh',with_scaler),patch.object(R,'step',update),patch.object(module,'build_loader',loader),\
            patch.object(module,'shutdown_loaders',return_value=[]),patch.object(P,'load_launch',return_value={}),\
            patch.object(P,'check_storage',return_value={}):
            for output,first in ((root/'resumed',True),(root/'resumed',False),(root/'continuous',False)):
                expire[0]=first;R.STOP=False;R.DEADLINE=float('inf');R.ATTEMPT_LIMIT=1000000 if first else 14
                try:E.train(output,plan,torch.device('cpu'),rank,2)
                except SystemExit as stopped:assert stopped.code==75
                else:raise AssertionError('Incomplete run cannot authorize evaluation')
                row=c.port('retention').CheckpointStore(P.run_directory(output),plan['content_hash']).load()
                assert row['state']['step']==(5 if first else 14)
                R.root_call(lambda:E.audit_resume(output,plan,row),rank,2)
                assert not (P.run_directory(output)/'training_complete.json').exists()
            a=c.port('retention').CheckpointStore(P.run_directory(root/'resumed'),plan['content_hash']).load()
            b=c.port('retention').CheckpointStore(P.run_directory(root/'continuous'),plan['content_hash']).load()
            for key in ('model','optimizer'):S.compare(a['shared'][key],b['shared'][key])
            for x,y in zip(a['rank_states'],b['rank_states']):
                for key in ('rng','modes','scaler','loader_generators','streams'):S.compare(x[key],y[key],exact=True)
            assert a['state']['step']==14 and a['state']['successful_updates']==13 and a['state']['amp_skipped_steps']==1
            assert a['state']['validated_checks']==0 and a['state']['train_batches_consumed']==14
            assert a['state']['exposure_train']=={'jets':14*512}
            assert all(r['streams']['train']['consumed']==14 and r['streams']['val']['consumed']==0 for r in a['rank_states'])
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Real two-rank CPU backend unavailable')
def test_real_deadline_pause_resume_preserves_complete_two_rank_trajectory(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(deadline_worker,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
