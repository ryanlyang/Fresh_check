"""Independent frozen Tigris artifacts; no old campaign or environment writes."""
import copy
import platform
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from part_ev_fullscale.protocol import digest,file_sha256 as sha,read_json as read,write_json as write,file_lock
from part_ev_depth_routing.protocol import hashed,checked,inventory,verify_snapshot,runtime_environment,used_bytes,verify_data


def create(ctx):
    cfg=ctx.config;SCHEMA=cfg.SCHEMA;COUNTS=cfg.COUNTS;POLICY=cfg.POLICY
    def load_launch(output,*,worker=False):
        output=Path(output).resolve(strict=True);row=checked(output/'launch.json')
        fixed=dict(schema=SCHEMA,method=cfg.method,science_sha256=cfg.science_hash(),platform='tigris',
            output=str(output),resources=cfg.PLATFORMS['tigris'],tasks=cfg.TASKS,policy=POLICY,
            production_arms=['candidate'],storage_policy=cfg.STORAGE_POLICY)
        if (any(row.get(k)!=v for k,v in fixed.items())
                or row.get('source_sha256')!=verify_snapshot(output)
                or output.parent!=Path(row['repo'])/'checkpoints/part_ev_ideas_tigris'
                or type(row.get('auto_production')) is not bool
                or not 1<=row['max_train_hours']<=480 or not 1<=row['max_evaluate_hours']<=24):
            raise ValueError('Tigris launch science/location/resources changed')
        if worker:
            if (platform.system()!='Linux' or platform.machine()!='aarch64'
                    or Path(sys.executable).resolve()!=Path(row['python']).resolve()
                    or Path(__file__).resolve().parents[1]!=output/'source'):
                raise ValueError('Use the unchanged frozen Tigris worker/interpreter')
        return row

    def check_storage(launch,*,production=False):
        budget=cfg.campaign_budget() if production or launch['auto_production'] else POLICY['benchmark_bytes']
        needed=POLICY['reserve_bytes']+max(0,budget-used_bytes(launch['output']))
        parent=Path(launch['output'])
        while not parent.exists():parent=parent.parent
        free=shutil.disk_usage(parent).free
        if free<needed:raise OSError(f'Need {needed/2**30:.2f} GiB for this campaign and reserve; available {free/2**30:.2f} GiB; nothing deleted')
        print('Storage: owned candidate-only budget checked; other campaigns remain advisory. Monitor free space.',file=sys.stderr)
        return needed

    def attention_identity():
        return None  # These methods retain native attention; no transport primitive.

    def prepare(output):
        import torch
        from part_ev_fullscale.data import inspect_dataset,DATA_CONFIG
        from part_ev_message_study.controls import verify_data_contents
        from part_ev_state_compare.identity import state_inventory
        output=Path(output);launch=load_launch(output,worker=True)
        if (output/'campaign.json').exists():raise FileExistsError('Use a fresh prepared campaign')
        check_storage(launch)
        env=runtime_environment()
        if env!=launch['environment'] or env.get('torch_cuda') is None:raise ValueError('Use unchanged CUDA preparation environment')
        torch_source=attention_identity();models={};initial={};layout=None
        for arm in COUNTS:
            torch.manual_seed(101);model=ctx.model.build_model(arm)
            models[arm]=ctx.model.inventory(model)
            from part_ev_gpu_scaling.benchmark import parameter_digest
            initial[arm]=parameter_digest(model)
            keys={n for n in model.state_dict() if not (cfg.method=='modes' and n.startswith('mod.fc.'))}
            candidate_layout=state_inventory(model,keys if layout is None else layout['tensors'])
            if layout is None:layout=candidate_layout
            elif layout!=candidate_layout:raise ValueError('Original shared buffer/parameter ownership changed')
            del model
        data=inspect_dataset(launch['data'],include_test=False,check_entries=True)
        contents=verify_data_contents(data)
        body=dict(schema=SCHEMA,method=cfg.method,launch_sha256=launch['content_hash'],
            science=cfg.SCIENCE,science_sha256=cfg.science_hash(),tasks=cfg.TASKS,parameters=COUNTS,
            policy=POLICY,parity=cfg.PARITY,identity_policy=cfg.IDENTITY_POLICY,probe_policy=cfg.PROBE_POLICY,identity_probe_policy=cfg.PROBE_POLICY,
            identity_inventory=layout,recipes={'ranger_full_v1':cfg.recipe()},environment=env,
            source_sha256=launch['source_sha256'],inventory=data,data_config_sha256=sha(DATA_CONFIG),
            data_contents_sha256=digest(contents),model_inventories=models,initial_parameter_sha256=initial,
            native_attention_source=torch_source,production_arms=['candidate'],authorizes_training=False)
        if cfg.method=='modes':body['active_probe_policy']=copy.deepcopy(cfg.SCIENCE['active_probe'])
        spec=hashed(body)
        write(output/'data_contents.json',contents);write(output/'campaign.json',spec)
        return spec

    def load(output,*,environment=True,worker=False):
        launch=load_launch(output,worker=worker);row=checked(Path(output)/'campaign.json')
        fixed=dict(schema=SCHEMA,method=cfg.method,launch_sha256=launch['content_hash'],science=cfg.SCIENCE,
            science_sha256=cfg.science_hash(),tasks=cfg.TASKS,parameters=COUNTS,policy=POLICY,parity=cfg.PARITY,
            identity_policy=cfg.IDENTITY_POLICY,probe_policy=cfg.PROBE_POLICY,identity_probe_policy=cfg.PROBE_POLICY,
            recipes={'ranger_full_v1':cfg.recipe()},source_sha256=launch['source_sha256'],
            production_arms=['candidate'],authorizes_training=False)
        if cfg.method=='modes':fixed['active_probe_policy']=cfg.SCIENCE['active_probe']
        if any(row.get(k)!=v for k,v in fixed.items()):raise ValueError('Prepared Tigris contract changed')
        if set(row.get('initial_parameter_sha256',{}))!=set(COUNTS):raise ValueError('Missing initialization fingerprints')
        if not row.get('identity_inventory',{}).get('batchnorm_running_stats'):raise ValueError('Missing typed shared identity inventory')
        if row['data_contents_sha256']!=digest(read(Path(output)/'data_contents.json')):raise ValueError('Data hash evidence changed')
        verify_data(row)
        if environment and row['environment']!=runtime_environment():raise ValueError('Preparation environment changed')
        if environment and row['native_attention_source']!=attention_identity():raise ValueError('Installed native attention changed')
        return row

    def review(output):
        output=Path(output);missing=[n for n in ('campaign.json','benchmark.json') if not (output/n).is_file()]
        if missing:return dict(passed=False,complete=False,authorizes_training=False,missing=missing)
        spec=load(output,environment=False);row=checked(output/'benchmark.json')
        if set(row.get('raw_sha256',{}))!=set(COUNTS):raise ValueError('Missing raw arm evidence')
        for model in row['models']:
            arm=model['arm'];path=output/'raw'/f'{arm}.json';raw=checked(path)
            if sha(path)!=row['raw_sha256'][arm] or {k:v for k,v in raw.items() if k!='content_hash'}!=model:
                raise ValueError('Raw arm evidence changed')
            for filename,key in [('io_restart.pt','restart_sha256'),('io_weights.pt','weights_sha256')]:
                if sha(output/'probes'/arm/filename)!=model['checkpoint'][key]:raise ValueError('Changed checkpoint I/O evidence')
            if sha(output/'probes'/arm/'io_predictions.npz')!=model['prediction_io']['sha256']:raise ValueError('Prediction I/O evidence changed')
            for filename,key in [('initial.pt','initial_sha256'),('middle.pt','middle_sha256')]:
                checksum=sha(output/'probes'/arm/filename)
                if any(c['restart'][key]!=checksum for c in model['correctness']):raise ValueError('Restart evidence changed')
        return ctx.evidence.validate(spec,row,load_launch(output))

    def production_spec(output):
        launch=load_launch(output);spec=load(output);summary=review(output)
        if summary['passed'] is not True:raise ValueError('Full one-GH200 benchmark admission required')
        return hashed(dict(schema=SCHEMA,method=cfg.method,launch_sha256=launch['content_hash'],
            campaign_sha256=spec['content_hash'],benchmark_sha256=sha(Path(output)/'benchmark.json'),
            models=summary['models'],tasks=cfg.TASKS,parameters=COUNTS,recipes=spec['recipes'],
            inventory=spec['inventory'],data_config_sha256=spec['data_config_sha256'],
            data_contents_sha256=spec['data_contents_sha256'],environment=spec['environment'],
            source_sha256=spec['source_sha256'],platform='tigris',resources=launch['resources'],runtime=summary['runtime'],
            authorizes_training=True,production_arms=['candidate'],control_mode='none'))

    def load_production(output,*,worker=False):
        load(output,worker=worker);row=checked(Path(output)/'production.json')
        if row!=production_spec(output):raise ValueError('Production admission/evidence changed')
        return row

    def task(arm):return copy.deepcopy(next(t for t in cfg.TASKS if t['architecture']==arm))
    def run_directory(output,arm):
        if arm!='candidate':raise ValueError('Disposable reference has no production run')
        return Path(output)/'production/runs'/task(arm)['run_id']/'seed_101'

    names=('load_launch','check_storage','prepare','load','review','production_spec','load_production','task','run_directory','attention_identity')
    exports=locals()
    return SimpleNamespace(**{n:exports[n] for n in names},SCHEMA=SCHEMA,COUNTS=COUNTS,digest=digest,sha=sha,
        read=read,write=write,file_lock=file_lock,hashed=hashed,checked=checked,inventory=inventory,
        verify_snapshot=verify_snapshot,runtime_environment=runtime_environment,used_bytes=used_bytes)
