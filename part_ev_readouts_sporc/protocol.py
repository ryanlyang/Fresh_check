"""Independent SPORC manifests, full source closure and sealed data boundary."""
from copy import deepcopy
from pathlib import Path
import platform
import shutil
import sys
from types import SimpleNamespace
from . import artifacts as A
from .config import SCHEMA,REGISTRY

SOURCE_PACKAGES=('part_ev_frontier_sporc','part_ev_readouts_sporc','part_ev_origin_tracking','part_ev_radiation','part_ev_covariance','part_ev_ideas_sporc','part_ev_shower_grammar',
    'part_ev_class_template','part_ev_manybody','part_ev_reference_frames','part_ev_fullscale',
    'part_ev_state_compare','part_ev_state_speed','part_ev_message_study','part_layerwise_screen',
    'part_ev_screen','part_ev_gpu_scaling','part_ev_state_fullscale')
SOURCE_FILES=('scripts/run_part_ev_readouts_sporc.py','scripts/submit_part_ev_readouts_sporc.py',
    'sbatch/run_part_ev_readouts_sporc.sh','sbatch/submit_part_ev_readouts_sporc.sh',
    'particle_transformer/data/JetClass/JetClass_full.yaml',
    'part_ev_state_compare/SOFT_RADIATION_COHERENCE_PLAN.md',
    'part_ev_state_compare/COVARIANCE_GEOMETRY_READOUT_PLAN.md')+__import__('part_ev_origin_tracking.protocol',fromlist=['SOURCE_FILES']).SOURCE_FILES

def source_allowed(name):
    p=Path(name)
    return name in SOURCE_FILES or (len(p.parts)>1 and p.parts[0] in SOURCE_PACKAGES and (
        p.suffix=='.py' or (p.parts[0]=='part_ev_shower_grammar' and p.suffix in ('.cpp','.h'))
        or (p.parts[0]=='part_ev_readouts_sporc' and p.suffix=='.md')))


def create(ctx):
    cfg=ctx.config;ALLOCATION=cfg.ALLOCATION
    def load_launch(output,*,worker=False):
        output=Path(output).resolve(strict=True);row=A.checked(output/'launch.json')
        fixed=dict(schema=SCHEMA,method=cfg.method,science_sha256=cfg.science_hash(),output=str(output),
            platform='sporc',resources=cfg.RESOURCES,policy=cfg.POLICY,tasks=[cfg.TASK],allocation=ALLOCATION,
            source_sha256=A.verify_snapshot(output),storage_policy='owned_remaining_no_foreign_reservations_v1')
        if (any(row.get(k)!=v for k,v in fixed.items())
            or output.parent!=Path(row['repo'])/'checkpoints/part_ev_readouts_sporc'
            or type(row.get('auto_production')) is not bool
            or type(row.get('max_evaluate_hours')) is not int or not 1<=row['max_evaluate_hours']<=24):
            raise ValueError('SPORC launch source/science/location/allocation changed')
        if worker:
            if (platform.system()!='Linux' or platform.machine()!='x86_64'
                or Path(sys.executable).resolve()!=Path(row['python']).resolve()
                or Path(__file__).resolve().parents[1]!=output/'source'):
                raise ValueError('Use unchanged frozen x86_64 SPORC interpreter/source')
            for name,module in tuple(sys.modules.items()):
                if name.split('.')[0] in SOURCE_PACKAGES and getattr(module,'__file__',None):
                    if not Path(module.__file__).resolve().is_relative_to(output/'source'):
                        raise ValueError('Dependency escaped frozen source: '+name)
        return row

    def check_storage(launch,*,production=False):
        output=Path(launch['output']);policy=cfg.POLICY
        if A.used_bytes(output/'probes')>policy['benchmark_bytes']:raise OSError('Owned probes exceed bounded allowance')
        if A.used_bytes(output/'logs')>256*2**20:raise OSError('Owned logs exceed 256-MiB ceiling')
        reserve=cfg.budget() if production or launch['auto_production'] else policy['benchmark_bytes']+policy['source_bytes']
        credit=0
        if (output/'source_manifest.json').exists() and launch.get('source_sha256')==A.verify_snapshot(output):credit+=policy['source_bytes']
        if (output/'benchmark.json').exists():
            evidence=A.checked(output/'benchmark.json')
            if evidence.get('complete') is True and evidence.get('launch_sha256')==launch.get('content_hash'):credit+=policy['benchmark_bytes']
        if cfg.method=='grammar' and (output/'backend/manifest.json').exists():credit+=cfg.source.POLICY['backend_bytes']
        if production or launch['auto_production']:
            run=run_directory(output)
            if (run/'restart_index.json').exists():
                pointer=A.checked(run/'restart_index.json');plan=A.checked(output/'production.json')
                if pointer.get('campaign')!=plan['content_hash']:raise ValueError('Storage restart authority changed')
                selections=set();p=cfg.COUNTS['candidate']
                for entry in (pointer['latest'],pointer.get('previous')):
                    if entry is None:continue
                    file=A.owned(run,entry['file'])
                    if file.is_file():credit+=min(file.stat().st_size,24*p+16*2**20)
                    if entry['state'].get('best_file'):selections.add(entry['state']['best_file'])
                for name in selections:
                    file=A.owned(run,name)
                    if file.is_file():credit+=min(file.stat().st_size,8*p+2*2**20)
                if (run/'training_complete.json').exists():
                    done=A.checked(run/'training_complete.json')
                    if done.get('production_sha256')!=plan['content_hash']:raise ValueError('Storage completion authority changed')
                    file=run/'best_model_val.pt'
                    if file.is_file():credit+=min(file.stat().st_size,8*p+2*2**20)
                    for side in (run/'full_validation').glob('file_*.json'):
                        row=A.checked(side);file=side.with_suffix('.npz')
                        if row['contract'].get('production_sha256')!=plan['content_hash']:raise ValueError('Prediction storage identity changed')
                        if file.is_file():credit+=min(file.stat().st_size,100000*48)
        needed=policy['reserve_bytes']+max(0,reserve-credit);ancestor=output
        while not ancestor.exists():ancestor=ancestor.parent
        available=shutil.disk_usage(ancestor).free
        if available<needed:raise OSError(f'Need {needed/2**30:.3f} GiB owned remaining headroom; available {available/2**30:.3f} GiB. Nothing deleted.')
        return dict(required_bytes=needed,available_bytes=available,advisory='Other concurrent campaigns remain advisory; monitor shared free space.')

    def activate_backend(output,expected=None):
        if cfg.method!='grammar':return None
        ctx.backend=ctx.source('backend').verify(output,expected=expected)
        return ctx.backend.identity['content_hash']

    def prepare(output):
        from part_ev_fullscale.data import inspect_dataset,DATA_CONFIG
        from part_ev_fullscale.checkpoint import seed_everything
        from part_ev_state_compare.identity import state_inventory,exact_state
        import torch
        output=Path(output);launch=load_launch(output,worker=True);check_storage(launch)
        if (output/'campaign.json').exists():raise FileExistsError('Prepared output exists; use a new campaign')
        env=A.runtime_environment()
        if env!=launch['environment'] or env.get('torch_cuda') is None:raise ValueError('Unchanged CUDA-enabled SPORC environment required')
        backend=None
        if cfg.method=='grammar':
            ctx.backend,_=ctx.source('backend').prepare(output);backend=ctx.backend.identity['content_hash']
        models={};linears={};initial={};shared=None;identity=None
        for arm in ('control','candidate'):
            seed_everything(101);model=ctx.model.build_model(arm)
            if arm=='control':identity=state_inventory(model);shared={n:v.clone() for n,v in model.state_dict().items()}
            else:exact_state({n:v for n,v in model.state_dict().items() if not ctx.model.head_key(n)},shared,identity)
            models[arm]=ctx.model.inventory(model)
            linears[arm]=sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
            initial[arm]=ctx.runtime.parameter_digest(model);ctx.model.close(model)
        data=inspect_dataset(launch['data'],include_test=False,check_entries=True)
        records=data_records(data);contents={r['path']:A.sha(r['path']) for r in records}
        proof_spec=dict(model_inventories={'control':models['control'],cfg.source_arm:models['candidate']},
            linear_inventories={'control':linears['control'],cfg.source_arm:linears['candidate']},identity_inventory=identity)
        if backend is not None:proof_spec['backend_sha256']=backend
        from .preparation import prepare as prepare_evidence
        prepared=prepare_evidence(ctx,output,data,contents,A.sha(DATA_CONFIG))
        row=A.hashed(dict(**prepared,schema=SCHEMA,method=cfg.method,science=cfg.SCIENCE,science_sha256=cfg.science_hash(),
            launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],tasks=[cfg.TASK],
            parameters=cfg.COUNTS,recipes={'ranger_full_v1':cfg.recipe()},policy=cfg.POLICY,allocation=ALLOCATION,
            environment=env,inventory=data,data_contents=contents,data_contents_sha256=A.digest(contents),
            data_config_sha256=A.sha(DATA_CONFIG),model_inventories=models,linear_inventories=linears,
            identity_inventory=identity,initial_parameter_sha256=initial,backend_sha256=backend,
            native_proof_spec=proof_spec,authorizes_training=False))
        A.write(output/'campaign.json',row);return row

    def data_records(inventory):
        if set(inventory.get('splits',{}))!={'train','val'}:raise ValueError('Train/val only; no independent-test access')
        return [r for split in ('train','val') for r in inventory['splits'][split]['files']]

    def load(output,*,worker=False,environment=True):
        launch=load_launch(output,worker=worker);row=A.checked(Path(output)/'campaign.json')
        fixed=dict(schema=SCHEMA,method=cfg.method,science=cfg.SCIENCE,science_sha256=cfg.science_hash(),
            launch_sha256=launch['content_hash'],source_sha256=launch['source_sha256'],tasks=[cfg.TASK],
            parameters=cfg.COUNTS,recipes={'ranger_full_v1':cfg.recipe()},policy=cfg.POLICY,allocation=ALLOCATION,authorizes_training=False)
        if any(row.get(k)!=v for k,v in fixed.items()):raise ValueError('Prepared SPORC science/allocation changed')
        if row['data_contents_sha256']!=A.digest(row['data_contents']):raise ValueError('Train/val content inventory changed')
        data_records(row['inventory'])
        from part_ev_reference_frames.protocol import verify_data
        verify_data(row)
        if environment and row['environment']!=A.runtime_environment():raise ValueError('Prepared environment changed')
        from .preparation import validate as validate_prepared
        validate_prepared(ctx,row,output)
        if cfg.method=='grammar':activate_backend(output,row['backend_sha256'])
        return row

    def review(output):
        output=Path(output);load_launch(output)
        missing=[n for n in ('campaign.json','benchmark.json') if not (output/n).exists()]
        if missing:return dict(passed=False,complete=False,authorizes_training=False,failures=['Missing '+', '.join(missing)])
        return ctx.evidence.summarize(A.checked(output/'benchmark.json'),load(output),load_launch(output))

    def production_spec(output):
        launch=load_launch(output);spec=load(output);raw=A.checked(Path(output)/'benchmark.json')
        summary=ctx.evidence.summarize(raw,spec,launch)
        if not summary['passed']:raise ValueError('Benchmark not admitted: '+str(summary['failures']))
        ctx.submission.authenticate_benchmark(output,raw,launch)
        return A.hashed(dict(schema=SCHEMA,method=cfg.method,authorizes_training=True,tasks=[cfg.TASK],
            science=cfg.SCIENCE,science_sha256=cfg.science_hash(),allocation=ALLOCATION,parameters=cfg.COUNTS,
            campaign_sha256=spec['content_hash'],launch_sha256=launch['content_hash'],source_sha256=spec['source_sha256'],
            environment=spec['environment'],inventory=spec['inventory'],data_contents_sha256=spec['data_contents_sha256'],
            data_config_sha256=spec['data_config_sha256'],benchmark_sha256=A.sha(Path(output)/'benchmark.json'),
            model_inventories=spec['model_inventories'],recipes=spec['recipes'],backend_sha256=spec['backend_sha256'],
            resources=cfg.RESOURCES,runtime=raw['runtime'],recommendation=summary['recommendation']))

    def load_production(output,*,worker=False):
        load(output,worker=worker);saved=A.checked(Path(output)/'production.json')
        if saved!=production_spec(output) or A.checked(Path(output)/'production/campaign.json')!=saved:
            raise ValueError('Production admission changed')
        return saved

    def run_directory(output):return Path(output)/'production/runs'/cfg.TASK['run_id']/'seed_101'
    exports=locals();names=('load_launch','check_storage','activate_backend','prepare','data_records','load','review','production_spec','load_production','run_directory')
    utility={name:getattr(A,name) for name in ('hashed','checked','owned','sha','read','write','file_lock','sync_directory','used_bytes','runtime_environment','inventory','verify_snapshot','digest')}
    return SimpleNamespace(**{n:exports[n] for n in names},**utility,SOURCE_PACKAGES=SOURCE_PACKAGES,SOURCE_FILES=SOURCE_FILES,source_allowed=source_allowed)
