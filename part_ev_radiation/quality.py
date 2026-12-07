"""Bounded, native train-only audit, before and after Weaver's NaN repair.

The observer never changes a table or a preprocessing result. Its temporary
hook is confined to the single-process CPU preparation probe and restored even
on failure. No raw measurement is returned to the candidate or saved per jet.
Top-level imports and the evidence validator are Torch/NumPy/Weaver free.
"""
from copy import deepcopy
from part_ev_fullscale.protocol import digest
from .config import POLICY,SCIENCE

INPUTS = dict(pf_points=['part_deta','part_dphi'],pf_features=[
    'part_pt_log','part_e_log','part_logptrel','part_logerel','part_deltaR','part_charge',
    'part_isChargedHadron','part_isNeutralHadron','part_isPhoton','part_isElectron',
    'part_isMuon','part_d0','part_d0err','part_dz','part_dzerr','part_deta','part_dphi'],
    pf_vectors=['part_px','part_py','part_pz','part_energy'],pf_mask=['part_mask'])
RAW_FIELDS = ('part_px','part_py','part_pz','part_energy','part_deta','part_dphi')
EXPRESSIONS = dict(part_mask='ak.ones_like(part_energy)',part_pt='np.hypot(part_px, part_py)',
    part_pt_log='np.log(part_pt)',part_e_log='np.log(part_energy)',
    part_logptrel='np.log(part_pt/jet_pt)',part_logerel='np.log(part_energy/jet_energy)',
    part_deltaR='np.hypot(part_deta, part_dphi)',part_d0='np.tanh(part_d0val)',part_dz='np.tanh(part_dzval)')
COUNTERS = ('events','particles','geometry_usable','zero_pt','native_lifts','empty_jets',
            'nonfinite_inputs','spacelike_inputs','negative_energy')
FAILURES = ('empty_jets','nonfinite_inputs','spacelike_inputs','negative_energy')



def expected_preprocessing():
    params={}
    for group,names in INPUTS.items():
        for name in names:
            row=dict(length=128,pad_mode='constant' if group=='pf_mask' else 'wrap',
                     center=None,scale=1,min=-5,max=5,pad_value=0)
            if name in INPUTS['pf_features'][:5]:
                i=INPUTS['pf_features'].index(name)
                row.update(center=[1.7,2.,-4.7,-4.7,.2][i],scale=[.7,.7,.7,.7,4.][i])
            if name in ('part_d0err','part_dzerr'):row.update(center=0,scale=1,min=0,max=1)
            params[name]=row
    return dict(inputs=deepcopy(INPUTS),preprocess_params=params,expressions=deepcopy(EXPRESSIONS),
                automatic_standardization=False,reweighting=False)


def resolved_preprocessing(config):
    return dict(inputs={k:list(v) for k,v in config.input_dicts.items()},
        preprocess_params=deepcopy(config.preprocess_params),
        expressions={k:config.var_funcs.get(k) for k in EXPRESSIONS},
        automatic_standardization=config._auto_standardization,reweighting=config.weight_name is not None)


def selected_files(inventory):
    # Explicitly inspect only the native train manifest, never test or val data.
    from part_ev_fullscale.data import CLASSES
    train=inventory['splits']['train']['files'];result=[]
    for label in CLASSES:
        matches=sorted((r for r in train if r['name'].startswith(label+'_')),key=lambda r:r['name'])
        if len(matches)<POLICY['audit_files_per_class']:raise ValueError('Missing class in train-only quality audit')
        for row in matches[:POLICY['audit_files_per_class']]:
            if row.get('num_entries')!=100000:raise ValueError('Quality audit requires native 100k-event files')
            result.append(row)
    return result


def sample_files(inventory):
    """Torch-free equivalent of selected_files, for independent controller checks."""
    labels=('HToBB','HToCC','HToGG','HToWW2Q1L','HToWW4Q','TTBar','TTBarLep','WToQQ','ZToQQ','ZJetsToNuNu')
    train=inventory['splits']['train']['files'];result=[]
    for label in labels:
        rows=sorted((r for r in train if r['name'].startswith(label+'_')),key=lambda r:r['name'])
        if len(rows)<POLICY['audit_files_per_class']:raise ValueError('Missing train audit class')
        for row in rows[:POLICY['audit_files_per_class']]:
            if row.get('num_entries')!=100000:raise ValueError('Wrong train audit entry count')
            result.append(row)
    return result


def before_repair(table):
    import awkward as ak
    import numpy as np
    result={}
    for name in RAW_FIELDS:
        # Truncate, never wrap: padding cannot multiply the evidence counts.
        a=ak.to_numpy(ak.flatten(table[name][:,:128],axis=1))
        result[name]=dict(values=int(a.size),nan=int(np.isnan(a).sum()),
                          nonfinite=int((~np.isfinite(a)).sum()))
    return result


def after_finalize(output):
    import numpy as np
    mask=np.asarray(output['_pf_mask'])
    if (mask.ndim!=3 or mask.shape[1:]!=(1,128)
            or not np.isin(mask,[0,1]).all()):raise ValueError('Invalid native audit mask')
    live=mask[:,0].astype(bool);events=len(live);particles=int(live.sum())
    groups=[];nonfinite=0
    for name,channels in (('pf_points',2),('pf_features',17),('pf_vectors',4)):
        values=np.asarray(output['_'+name])
        if values.shape!=(events,channels,128) or values.dtype!=np.float32:
            raise ValueError('Native audit input shape/dtype drift')
        a=values.transpose(0,2,1);groups.append(a)
        nonfinite+=int((~np.isfinite(a[live])).sum())
    _,f,p=groups;p=p.astype(np.float64)
    momentum=np.linalg.norm(p[...,:3],axis=-1);pt=np.hypot(p[...,0],p[...,1])
    energy=p[...,3];scale=np.maximum(np.maximum(momentum,energy),1e-9)
    deficit=momentum-energy
    usable=live&(pt>=SCIENCE['minimum_pt'])
    return dict(events=events,particles=particles,geometry_usable=int(usable.sum()),
        zero_pt=int((live&~usable).sum()),native_lifts=int((live&(deficit>0)&(deficit<=1e-5*scale)).sum()),
        empty_jets=int((live.sum(-1)==0).sum()),nonfinite_inputs=nonfinite,
        spacelike_inputs=int((live&(deficit>1e-5*scale)).sum()),negative_energy=int((live&(energy<0)).sum()))



def run(inventory,data_contents,data_config_sha256):
    import weaver.utils.dataset as native
    from part_ev_fullscale.data import build_loader,shutdown_loader
    rows=selected_files(inventory)
    if rows!=sample_files(inventory):raise ValueError('Native class selection drift')
    subset=deepcopy(inventory);subset['splits']={'train':dict(inventory['splits']['train'],files=rows)}
    original=native._finalize_inputs;fetches=[];loader=None
    def observe(table,config):
        if len(fetches)>=POLICY['audit_fetches']:raise ValueError('Train quality audit exceeded bounded fetch count')
        resolved=resolved_preprocessing(config)
        if resolved!=expected_preprocessing():raise ValueError('Resolved native preprocessing contract changed')
        before=before_repair(table)
        result=original(table,config)  # Unmodified native result; observer adds no inputs.
        fetches.append(dict(before_repair=before,processed=after_finalize(result)))
        return result
    try:
        native._finalize_inputs=observe
        loader,config=build_loader('train',subset,512,workers=0,seed=101)
        # Native _SimpleIter prefetches the next 1% window before returning the
        # first batch. With ten selected files this observes exactly 20k events.
        next(iter(loader))
    finally:
        native._finalize_inputs=original
        if loader is not None:shutdown_loader(loader)
    return dict(schema='radiation_native_input_quality_v1',split='train',real_root_stream=True,
        loader='unchanged_native_loader_workers0_bounded_observer',batch=512,workers=0,
        files=[dict(row,sha256=data_contents[row['path']]) for row in rows],
        parent_inventory_sha256=digest(inventory),data_config_sha256=data_config_sha256,
        preprocessing=resolved_preprocessing(config),fetches=fetches,
        observer_restored=native._finalize_inputs is original,
        scope='two 1% ranges from one file per class; bounded sample, not a census or colour/parton inference')


def validate(row,inventory,data_contents,data_config_sha256):
    """Validate all required raw counters independently of a saved passed field."""
    fixed=dict(schema='radiation_native_input_quality_v1',split='train',real_root_stream=True,
        loader='unchanged_native_loader_workers0_bounded_observer',batch=512,workers=0,
        files=[dict(r,sha256=data_contents[r['path']]) for r in sample_files(inventory)],
        parent_inventory_sha256=digest(inventory),data_config_sha256=data_config_sha256,
        preprocessing=expected_preprocessing(),observer_restored=True,
        scope='two 1% ranges from one file per class; bounded sample, not a census or colour/parton inference')
    if any(row.get(k)!=v for k,v in fixed.items()):raise ValueError('Native input quality authority/coverage changed')
    fetches=row.get('fetches',[])
    if len(fetches)!=POLICY['audit_fetches']:raise ValueError('Missing bounded native input quality fetches')
    events=len(fixed['files'])*POLICY['audit_events_per_file_fetch']
    for fetch in fetches:
        counts=fetch['processed'];raw=fetch['before_repair']
        if (set(counts)!=set(COUNTERS) or any(type(v) is not int or v<0 for v in counts.values())
                or counts['events']!=events or not events<=counts['particles']<=128*events
                or counts['geometry_usable']+counts['zero_pt']!=counts['particles']
                or counts['native_lifts']>counts['particles'] or any(counts[k] for k in FAILURES)):
            raise ValueError('Native four-vector quality counters failed or are inconsistent')
        if set(raw)!=set(RAW_FIELDS):raise ValueError('Missing pre-repair vector/angular coverage')
        for name,values in raw.items():
            if (set(values)!={'values','nan','nonfinite'} or type(values['values']) is not int
                    or values['values']!=counts['particles'] or type(values['nan']) is not int
                    or type(values['nonfinite']) is not int or values['nan']!=0 or values['nonfinite']!=0):
                raise ValueError('Nonfinite/repaired upstream vector or angular input: '+name)
    return row
