#!/usr/bin/env python3
"""Prepare two separate frozen sources and a standalone diagnostic; never submit."""
import argparse
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT))
from part_ev_geometry_diagnostic import protocol as P
from part_ev_geometry_diagnostic.policy import METHODS,SCHEMA,RESOURCES,SCOPE,RAW_LIMIT,INPUT_LIMIT,SOURCE_LIMIT,RESERVE


def prepare(campaigns,output):
    output=P.plain(output)
    if output.exists():raise FileExistsError('Fresh independent diagnostic output required')
    if set(campaigns)!=set(METHODS):raise ValueError('Both original sparse and mixed campaigns required')
    bases={};input_bytes=0;source_bytes=0;metadata_bytes=0;environments=[]
    for method in METHODS:
        root=P.plain(campaigns[method])
        if output.is_relative_to(root) or root.is_relative_to(output):raise ValueError('Keep diagnostic separate from original campaigns')
        launch=P.checked(root/'launch.json');spec=P.checked(root/'campaign.json');benchmark=P.checked(root/'benchmark.json');manifest=P.read(root/'source_manifest.json')
        P.authenticate(method,launch,spec,benchmark,manifest,str(root))
        if P.inventory(root/'source')!=manifest:raise ValueError('Original frozen source changed')
        if any(name.startswith('part_ev_geometry_diagnostic/') for name in manifest):raise ValueError('Diagnostic namespace collision')
        if not P.same_interpreter(sys.executable,launch['python']):raise ValueError('Use original existing interpreter, including its authorized alias')
        refs=P.selected_refs(method,benchmark)
        for ref in refs.values():input_bytes+=P.verify_ref(root,ref).stat().st_size
        source_bytes+=sum(P.owned(root/'source',name).stat().st_size for name in manifest)
        bases[method]=(root,launch,manifest,refs);environments.append(spec['environment'])
        metadata_bytes+=sum((root/name).stat().st_size for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'))
    if environments[0]!=environments[1]:raise ValueError('Original environments differ')
    names={f'part_ev_geometry_diagnostic/{n}.py' for n in ('__init__','policy','protocol','compute','worker','runner')}
    names|={'scripts/run_part_ev_geometry_diagnostic.py','scripts/prepare_part_ev_geometry_diagnostic.py','part_ev_geometry_diagnostic/README.md'}
    overlay={name:P.sha(P.owned(ROOT,name)) for name in sorted(names)}
    source_bytes+=sum(P.owned(ROOT,name).stat().st_size for name in names)
    if source_bytes>SOURCE_LIMIT or input_bytes>INPUT_LIMIT:raise ValueError('Diagnostic source/input budget exceeded')
    parent=output.parent
    while not parent.exists():parent=parent.parent
    if shutil.disk_usage(parent).free<RAW_LIMIT+input_bytes+source_bytes+metadata_bytes+RESERVE:
        raise OSError('Need full diagnostic raw allowance, copied inputs/source and 1-GiB reserve; nothing deleted')
    output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    def copy(src,name):
        dest=P.owned(output,name);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    for name in sorted(names):copy(ROOT/name,'source/'+name)
    methods={}
    for method,(root,launch,manifest,refs) in bases.items():
        for name in sorted(manifest):copy(root/'source'/name,'bases/'+method+'/source/'+name)
        metadata={}
        for name in ('launch.json','campaign.json','benchmark.json','source_manifest.json'):
            copy(root/name,'bases/'+method+'/'+name);metadata[name]=P.sha(root/name)
        for name,ref in refs.items():copy(P.verify_ref(root,ref),'inputs/'+method+'/'+name)
        if P.inventory(root/'source')!=manifest:raise ValueError('Original source changed while copying')
        methods[method]=dict(original=str(root),source_sha256=P.digest(manifest),metadata=metadata,proofs=refs)
    P.write(output/'source_manifest.json',overlay)
    request=dict(schema=SCHEMA,output=str(output),python=bases[METHODS[0]][1]['python'],resources=RESOURCES,
        scope=SCOPE,source_sha256=P.digest(overlay),methods=methods)
    P.write(output/'request.json',P.sealed(request));P.load(output)
    return dict(output=str(output),resources=RESOURCES,scope=SCOPE,source_sha256=request['source_sha256'],
        copied_input_bytes=input_bytes,copied_source_bytes=source_bytes,copied_metadata_bytes=metadata_bytes,
        worker=str(output/'source/scripts/run_part_ev_geometry_diagnostic.py'))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--sparse-campaign',type=Path,required=True);p.add_argument('--mixed-campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args(argv)
    print(json.dumps(prepare(dict(sparse_code=a.sparse_campaign,mixed_orthogonal=a.mixed_campaign),a.output),indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
