"""Reproducible offline public-source checks. Does not admit a dataset profile."""
import ctypes
import ctypes.util
from pathlib import Path
import re
import sys
from .public_source_contract import verify_sources,CONTRACT_SHA256
from .public_oracle import compare


def _tcl_probe(literal):
    """Existing Tcl core only, no Tcl_Init/Tk startup files or installation.

    Evaluates one authenticated numeric brace literal, never an arbitrary card.
    """
    if not re.fullmatch(r'\{\s+0\.0\s+\}',literal):raise ValueError('Only pinned numeric brace literal supported')
    if sys.platform=='win32':
        name=Path(sys.base_prefix)/'DLLs/tcl86t.dll'
        if not name.is_file():return dict(executed=False,reason='Existing Tcl core DLL unavailable')
        name=str(name)
    else:
        name=ctypes.util.find_library('tcl8.6') or ctypes.util.find_library('tcl')
        if not name:return dict(executed=False,reason='Existing Tcl core library unavailable')
    try:lib=ctypes.CDLL(name)
    except OSError as exc:return dict(executed=False,reason=str(exc))
    lib.Tcl_CreateInterp.restype=ctypes.c_void_p
    lib.Tcl_EvalEx.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_int,ctypes.c_int]
    lib.Tcl_GetStringResult.argtypes=[ctypes.c_void_p];lib.Tcl_GetStringResult.restype=ctypes.c_char_p
    lib.Tcl_DeleteInterp.argtypes=[ctypes.c_void_p]
    interp=lib.Tcl_CreateInterp()
    if not interp:raise ValueError('Cannot create isolated Tcl core interpreter')
    try:
        script=('set audit_formula '+literal+';set audit_formula').encode('ascii')
        if lib.Tcl_EvalEx(interp,script,len(script),0):raise ValueError('Existing Tcl core failed numeric literal probe')
        actual=lib.Tcl_GetStringResult(interp).decode('ascii')
        if actual!=literal[1:-1]:raise ValueError('Tcl brace whitespace interpretation changed')
        return dict(executed=True,passed=True,value=actual,
                    equals_histogram_sentinel=actual=='0.0',numeric_literal_value=float(actual),
                    delphes_formula_execution=False)
    finally:lib.Tcl_DeleteInterp(interp)


def run(*,tcl_probe=False,root=None):
    identity=verify_sources(root)
    base=Path(root) if root is not None else Path(__file__).resolve().parent/'public_sources'
    text=lambda path:(base/path).read_text(encoding='utf-8')
    old=text('delphes_pre09/modules/ParticlePropagator.cc')
    new=text('delphes_pre12/modules/ParticlePropagator.cc')
    compact=lambda s:re.sub(r'\s+','',s)
    checks={
        'pre09_uses_original_position':all(s in compact(old) for s in
            ('d0=((x-bsx)*py-(y-bsy)*px)/pt;','dz=z-((x-bsx)*px+(y-bsy)*py)/pt*(pz/pt);')),
        'pre12_uses_perigee_position':all(s in compact(new) for s in
            ('d0=((xd-bsx)*py-(yd-bsy)*px)/pt;','dz=zd-bsz;')),
        'zero_reference_fallback_both':all('beamSpotPosition.SetXYZT(0.0,0.0,0.0,0.0);' in compact(s) for s in (old,new)),
        'mm_output_both':all('particle->D0=d0*1.0E3;' in compact(s) and 'particle->DZ=dz*1.0E3;' in compact(s) for s in (old,new)),
    }
    smear=text('delphes_pre12/modules/TrackSmearing.cc');reader=text('delphes_pre12/external/ExRootAnalysis/ExRootConfReader.cc')
    checks['errors_used_as_gaussian_sigma']=all(s in compact(smear) for s in
        ('d0=gRandom->Gaus(d0,d0Error);','dz=gRandom->Gaus(dz,dzError);',
         'candidate->ErrorD0=d0Error;','candidate->ErrorDZ=dzError;'))
    checks['parser_retains_tcl_string']='if(fObject)result=Tcl_GetStringFromObj(fObject,0);' in compact(reader)
    checks['formula_sentinel_exact_comparison']=all(
        'if(string(GetString("'+name+'","0.0"))!="0.0")' in compact(smear)
        for name in ('PResolutionFormula','CtgThetaResolutionFormula','PhiResolutionFormula'))
    calo=text('delphes_pre12/modules/SimpleCalorimeter.cc')
    checks['particle_flow_can_rescale_pt_preserving_direction']='track->Momentum.SetPtEtaPhiM(track->Momentum.Pt()*rescaleFactor,track->Momentum.Eta(),track->Momentum.Phi(),track->Momentum.M());' in compact(calo)
    card=text('jetclass/delphes_card.tcl')
    execution=re.search(r'set\s+ExecutionPath\s*\{([^}]+)\}',card)
    checks['card_has_no_beamspot_module']=bool(execution and 'BeamSpot' not in execution[1])
    ntuple=compact(text('jetclass/makeNtuples.C'))
    checks['ntuple_copies_native_tracking_fields']=all(s in ntuple for s in
        ('d0=particle->D0;','dz=particle->DZ;','d0err=particle->ErrorD0;','dzerr=particle->ErrorDZ;'))
    renamed=text('jetclass/postprocessing/rename.py')
    checks['postprocess_retains_ip_fields_without_definition']=all(
        field in renamed and not re.search(r'(?:Define|Alias)\(\s*[\"\u0027]'+field+r'[\"\u0027]',renamed)
        for field in ('part_d0val','part_dzval','part_d0err','part_dzerr'))
    formulas={}
    for name in ('PResolutionFormula','CtgThetaResolutionFormula','PhiResolutionFormula'):
        match=re.search(r'\bset\s+'+name+r'\s+(\{[^{}\n]*\})',card)
        if not match or not re.fullmatch(r'\{\s+0\.0\s+\}',match[1]):raise ValueError('Pinned zero-resolution literal changed')
        formulas[name]=dict(literal=match[1],tcl_string=match[1][1:-1],
            source_inference='Not the exact histogram sentinel; compile zero-valued formula')
    if not all(checks.values()):raise ValueError('Public source semantic check failed: '+str(checks))
    return dict(schema='common_origin_public_source_audit_v1',public_source_checks_passed=True,
        contract_sha256=CONTRACT_SHA256,source_integrity=identity,semantic_checks=checks,
        zero_formula_literals=formulas,tcl_runtime_probe=_tcl_probe(formulas['PhiResolutionFormula']['literal']) if tcl_probe else
            dict(executed=False,reason='Optional runtime probe not requested; static Tcl/source inference only'),
        synthetic_comparison=compare(),geometry_admitted=False,dataset_convention_identified=False,
        compiled_producer_chain_executed=False,authorizes_training=False)


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--tcl-probe',action='store_true')
    args=parser.parse_args();print(json.dumps(run(tcl_probe=args.tcl_probe),indent=2,allow_nan=False))
