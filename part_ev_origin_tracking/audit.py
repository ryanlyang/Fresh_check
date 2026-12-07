"""Public-source audit with explicit remaining DATASET provenance blockers.

Pinned source arithmetic is verified; selecting it for JetClass-I is not yet
justified. Integrity or synthetic agreement alone is not dataset certification.
"""
from pathlib import Path
from part_ev_fullscale.protocol import file_sha256, read_json, digest
from .public_audit import run as public_source_audit
from .public_source_contract import ARTIFACTS

PROFILE = 'CONDITIONAL_perigee_uniform_Bz_v1_NOT_DATASET_CERTIFIED'
UNRESOLVED = (
    'Which historical observation definition (pre09-like or pre12-like) generated this JetClass-I release',
    'Quantified effect of particle-flow momentum rescaling on using stored pT for track curvature',
    'Executed historical producer-chain fixtures; current public references are source-derived arithmetic only',
    'Bounded native train-only nonfinite-repair/coordinate-quality audit',
)
SOURCES = [dict(url=r['url'],commit=r['commit'],sha256=r['sha256']) for r in ARTIFACTS]+[
    dict(url='https://arxiv.org/abs/2202.03772',
         fact='JetClass/ParT paper documents millimetres and tracking error fields, not exact producer revision.'),
    dict(url='https://arxiv.org/abs/2510.24066',
         fact='Later independent paper names Delphes 3.4.3, but does not identify its prerelease tag.'),
]


class ScientificAuditBlocked(ValueError):
    pass


def report(evidence=None):
    root=Path(__file__).resolve().parents[1]
    local_sources=('particle_transformer/data/JetClass/JetClass_full.yaml',
                   'part_ev_fullscale/data.py','part_ev_fullscale/model.py')
    row=dict(passed=False,geometry_admitted=False,profile=PROFILE,
             unresolved=list(UNRESOLVED),sources=SOURCES,
             public_source_audit=public_source_audit(),
             resolved_public_facts=dict(units='IP values and marginal sigma fields documented in mm',
                 producer_sources='Two distinct immutable historical hypotheses now available offline',
                 reference='Pinned source fallbacks are zero beam spot; public card does not execute a beam-spot module',
                 direction='Pinned charged-track propagators use perigee momentum directions',
                 errors='Pinned TrackSmearing passes D0/DZ error fields as Gaussian sigma',
                 zero_formulas='Tcl preserves spaces in { 0.0 }; exact string comparison selects zero formula',
                 postprocessing='Pinned public renaming/merging does not transform the four IP/error fields',
                 caution='These statements identify public source semantics, not the dataset build'),
             native_inputs=dict(features=17,vectors=['px','py','pz','energy'],
                 charge_channel=5,processed_ip_channels=[11,13],clipped_error_channels=[12,14],
                 processed_ip='tanh(raw native IP), no inverse at saturation',
                 errors='native clip to [0,1]; endpoints supply no fitted precision',
                 padding='wrapped native features/vectors; constant validity mask',
                 local_source_sha256={p:file_sha256(root/p) for p in local_sources}),
             decision_required='Identify which public observation definition applies to JetClass-I '
             '(an author confirmation of tag/commit or equivalent evidence is sufficient; a private archive '
             'is not inherently required), quantify the stored-momentum curvature approximation, '
             'execute producer-chain fixtures and complete the native train-only quality audit. '
             'Do not choose a convention using classifier validation accuracy or learn a sign adapter.',
             evidence_supplied=evidence is not None)
    if evidence is not None:
        path=Path(evidence)
        if path.is_symlink() or not path.is_file():
            raise ScientificAuditBlocked('Audit evidence must be a regular nonsymlink file')
        supplied=read_json(path)
        row.update(evidence_sha256=file_sha256(path),evidence_content_sha256=digest(supplied),
                   note='Supplied assertions/hashes cannot resolve an unreviewed producer profile.')
    return row


def require(evidence=None,expected_sha256=None):
    row=report(evidence)
    if expected_sha256 is not None and row.get('evidence_sha256')!=expected_sha256:
        raise ScientificAuditBlocked('Measurement-audit evidence changed')
    # No JSON switch, force flag, modern-Delphes substitution or self-written
    # synthetic geometry fixture may turn this ledger into production authority.
    raise ScientificAuditBlocked('Common-origin geometry NOT admitted: '+ '; '.join(row['unresolved']))
