"""Fixed saved-input causal diagnosis; no new production precision approval."""
import hashlib
import json
from pathlib import Path
SCHEMA='particle_field_stem_saved_input_replay_v1'
CASES=tuple((n,s) for n in (1,2,3,7,17,65,97,128) for s in (5039,8713))
DECLARATION=dict(schema=SCHEMA,cases=[dict(n=n,seed=s) for n,s in CASES],model_seed=101,
    input_origin='exact_authenticated_failed_stem_qualification_NPZ_arrays_not_regenerated_seeds',
    approved_training_profile='particle_field_tigris_stem_fp32_v1',approved_diagnostic_profile='stem_fp32',
    profiles={'current_amp':[],'stem_fp32':['embed1','embed2'],
        'classifier_fp32':['classifier1','classifier2'],
        'stem_classifier_fp32':['embed1','embed2','classifier1','classifier2']},
    original_amp_role='reference_counterfactual_not_the_current_approved_stem_profile',
    bounds='unchanged_per_jet_v3_and_strict_FP32_FP64_and_CE',
    output_casting='none_raw_FP32_classifier_outputs_retained',profile_selection='none',
    qualification_role='development_diagnosis_not_new_prospective_qualification',
    require_persistent_stem_equivalence=True,require_actual_GH200_saved_native_repeat=True,
    authorizes_training=False,optimizer_updates=0,backward_calls=0,root_event_payloads_opened=False)


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path):
    require(not Path(path).is_symlink(),'Replay metadata symlink forbidden')
    row=json.loads(Path(path).read_text(encoding='utf-8'))
    require(isinstance(row,dict) and row.get('content_hash')==digest({k:v for k,v in row.items() if k!='content_hash'}),
        'Changed sealed replay authority: '+str(path))
    return row


def evidence(campaign):
    """Torch-free authentication of the old source and complete saved population."""
    campaign=Path(campaign)
    require(not any(p.is_symlink() for p in (campaign,*campaign.parents)),'Replay campaign symlink forbidden')
    campaign=campaign.resolve(strict=True);source=campaign/'source'
    require(source.is_dir() and not source.is_symlink(),'Original frozen replay source required')
    require(not (campaign/'source_manifest.json').is_symlink(),'Replay manifest symlink forbidden')
    manifest=json.loads((campaign/'source_manifest.json').read_text(encoding='utf-8'))
    observed={}
    for path in source.rglob('*'):
        require(not path.is_symlink(),'Replay source symlink forbidden')
        if path.is_file():observed[path.relative_to(source).as_posix()]=sha(path)
    require(observed and observed==manifest,'Original frozen replay source changed')
    launch=checked(campaign/'launch.json');spec=checked(campaign/'campaign.json');benchmark=checked(campaign/'benchmark.json')
    schema='part_ev_particle_field_stem_v1'
    require(launch.get('schema')==spec.get('schema')==benchmark.get('schema')==schema,'Failed stem family authority required')
    require(launch.get('platform')=='tigris' and launch['resources']['machine']=='aarch64'
        and launch['resources']['gpu']=='gh200' and launch['resources']['gpus']==1,'Original single-GH200 stem campaign required')
    require(spec['source_sha256']==launch['source_sha256']==benchmark['source_sha256']==digest(manifest)
        and spec['launch_sha256']==benchmark['launch_sha256']==launch['content_hash']
        and benchmark['campaign_sha256']==spec['content_hash']
        and launch['science_sha256']==spec['science_sha256']==benchmark['science_sha256']
        and benchmark['environment_sha256']==digest(spec['environment']),'Replay source/campaign/science/environment identity changed')
    profile=spec['training_precision_profile']
    require(profile==launch['training_precision_profile'] and profile['version']==DECLARATION['approved_training_profile']
        and profile['fp32_linear_modules']==['embed1','embed2'],'Exact approved stem profile required')
    require(benchmark['runtime']['platform']=='tigris' and 'GH200' in benchmark['runtime']['gpu']['name'],
        'Archived GH200 execution identity required')
    summary_path=campaign/'probes/forward_qualification/tigris_rank_0/summary.json'
    require(not any(p.is_symlink() for p in (summary_path,*summary_path.parents)),'Replay summary symlink forbidden')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    require(summary.get('execution')=='gh200' and summary['jets']==32 and summary['oracle_jets']==16
        and [(c['fixture']['n'],c['fixture']['seed']) for c in summary['cases']]==list(CASES),
        'Complete saved prospective population required; no single-failure subset')
    files={n:sha(campaign/n) for n in ('launch.json','campaign.json','benchmark.json','source_manifest.json',
        'probes/forward_qualification/tigris_rank_0/summary.json')}
    for case,(n,seed) in zip(summary['cases'],CASES):
        packet=case['packet'];relative=f'probes/forward_qualification/tigris_rank_0/n{n}_seed{seed}.npz'
        path=campaign/relative
        require(packet['file']==relative and not any(p.is_symlink() for p in (path,*path.parents))
            and type(packet['bytes']) is int and 0<packet['bytes']<=128*2**10
            and path.stat().st_size==packet['bytes'] and sha(path)==packet['sha256'],'Missing/changed saved replay packet')
        files[relative]=packet['sha256']
    return dict(campaign=campaign,source=source,launch=launch,spec=spec,benchmark=benchmark,summary=summary,
        evidence_files_sha256=files,evidence_sha256=digest(files),source_manifest_sha256=sha(campaign/'source_manifest.json'))
