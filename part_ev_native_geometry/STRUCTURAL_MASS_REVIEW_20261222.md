# Structural mass arithmetic: evidence and scoped adoption

**Adopted after review:** on2026-12-22 the user replied “Approve this scoped
mass-verifier change.” The reviewed finite-program rule is now implemented in
[`part_ev_native_mass`](../part_ev_native_mass/README.md), only for fresh SPORC
snapshots of these four setups. Its extra mass envelope, exact populations,
source-bound evidence and independent summary/dispatch requirements are retained.
No old campaign is admitted or edited and no jobs are submitted. The sections
below preserve the proposal and observations as they stood before approval.

The user's saved-proof CPU replay identifies a second numerical reference
problem in all four SPORC setups. It does not establish a failed architecture.
The existing direct mass checks remain active. No production is authorized and
no benchmark retry is recommended yet.

## Observed evidence

Both saved ranks give the same singleton discrepancy in all four setups:

| log mass-squared | Value |
| --- | ---: |
| Saved A100 FP32 | 1.3863554000854492 |
| Native CPU FP32 | 1.3862943649291992 |
| Native CPU FP64 on the FP32 input | 1.3863499279217424 |
| Original direct comparison ratio | 2.0532660854469245 |

The direct requirement is `abs(error) <= 2e-6 + 2e-5*abs(reference)`.
Axial also fails this requirement for wrapped, permuted, poisoned and extreme
cases; its first three structural features pass. Dense sparse/mixed/reciprocal
wrapped and permuted cases additionally show the already investigated angular
rounding mismatch. The user's replay reports that the existing eight-epsilon
mass envelope passes every structural array from both ranks of all four setups.
Passing that envelope does **not** satisfy or supersede the direct check.

## Concrete finite-program explanation

For the reported singleton, the serialized FP32 vector is
`[22.229543685913086, -3.3506100177764893, 3.3713154792785645, 22.754011154174805]`.
The native eager computation adds the two vectors, squares their components,
sums the three spatial squares, subtracts that sum from energy squared, clamps
at the native FP32 representation of1e-8 and takes a logarithm.

Using exact rational nearest-even FP32 rounding, the rounded spatial squares
are1976.6104736328125,44.906349182128906,45.46307373046875 and the energy square
is2070.97998046875. The six orders of a three-term rounded sum yield two mass
values:4.0 and4.000244140625. Their logarithms enclose the reported CPU and A100
values respectively under the existing declared one-representable-step log
allowance. This is a concrete rounding explanation; it is not a guarantee about
an unobserved CUDA instruction trace. A hypothetical fused kernel would need its
own explicit qualification rather than being excused by this eager programme.

## Implemented analysis and proposed next boundary

`scripts/review_part_ev_structural_mass.py` is a standalone CPU reader, **not a
production verifier**. A fresh subprocess imports each unchanged frozen source,
verifies its snapshot and packet hashes and regenerates the original synthetic
fixtures. It extracts both ranks' structural mass outputs with exact packed or
dense pair identities. No classifier is constructed, no optimizer step is taken
and no JetClass event file is opened. The parent independently computes the
finite set of rounded materialized-square/reduction outcomes for each pair and
checks the saved logarithm against the union of their primitive log enclosures.
It fingerprints both `to_m2` and `pairwise_lv_fts`; changed eager expressions
fail. It writes no archive or campaign file. Its report always says
`authorizes_training=false, changes_existing_admission=false`.

The union is deliberately not replaced by a continuous min/max interval:
perturbations between separated rounding modes must reject. It also does not
replace a cancellation-sensitive check with an arbitrary larger absolute or
relative tolerance. The log allowance remains an empirically qualified rule,
not a universal library guarantee. Overflow, nonfinite or unsupported arithmetic
must fail instead of expanding the rule.

If every saved pair passes this investigation, the next concrete proposal is a
separately versioned, source-bound mass finite-program qualification for fresh
SPORC proofs, retaining the existing eight-epsilon envelope as an additional
check. It would replace **only** the misleading direct CPU-mass comparison,
without changing native features, model arithmetic, masks, gradients, precision,
training, resources or historical reports. Packed axial pairs need explicit
coverage. Missing/corrupt evidence, unsupported rounding and wrong native
sources must reject; fresh per-rank benchmark qualification remains mandatory.

This is a material verifier-policy proposal and has **not been adopted or wired
into admission**. The locked contract requires “declared, justified numerical
bounds” and says “never loosen all comparisons to avoid a failed diagnostic.”
The earlier coordinate correction intentionally retained the direct structural
mass check. Its separate replacement needs explicit review after this analysis,
not a silent extension of the coordinate approval. All four retries stay blocked.

## Read-only command on SPORC

After the reviewed script is available in the checkout:

```bash
cd /home/ryreu/atlas/Fresh_check
CUDA_VISIBLE_DEVICES="" /home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/review_part_ev_structural_mass.py \
  --run "part_ev_measurement_axial_sporc=$PWD/checkpoints/part_ev_measurement_axial_sporc/axial_s101_v3" \
  --run "part_ev_reciprocal_refinement_v2_sporc=$PWD/checkpoints/part_ev_reciprocal_refinement_v2_sporc/reciprocal_v2_s101_v1" \
  --run "part_ev_sparse_code_sporc=$PWD/checkpoints/part_ev_sparse_code_sporc/sparse_s101_geometry_v1" \
  --run "part_ev_mixed_orthogonal_sporc=$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_geometry_v1"
```

This reports every case's pair count, legacy failures and unmatched finite-program
outputs. A mismatch is retained as evidence; it must not enlarge the candidate
arithmetic set automatically. A completed diagnostic is not production admission.

## Actual saved-A100 review supplied by the user

The successful final CPU command completed after an initial missing-script
attempt and an interrupted reader. Those two attempts did not change campaigns
or submit jobs. The completed result reports both ranks of every declared case:

| Frozen benchmark | Case entries | Pair occurrences | Direct CPU comparison failures | Unmatched finite-program outputs |
| --- | ---: | ---: | ---: | ---: |
| Axial22244525 | 14 | 25,402 | 480 | 0 |
| Reciprocal-v2 22245099 | 12 | 17,224 | 2 | 0 |
| Sparse22245605 | 12 | 17,224 | 2 | 0 |
| Mixed22245614 | 12 | 17,224 | 2 | 0 |
| Total | 50 | 77,074 | 486 | 0 |

These correlated occurrences are numerical qualification evidence, not
independent classification trials. All four report `finite_program_matches=true`,
`authorizes_training=false` and `changes_existing_admission=false`.
Both native fingerprints match: `to_m2` SHA256
`76eb202943b5a7f8069ce1385ee25e975de8c3efd4051f6b5bb99d7eaab3b309` and
`pairwise_lv_fts` SHA256
`1f43582f45b7393d95eaed753d80909e43138544b2264a67179d613614fa1b6f`.
The reader authenticated the archived packet/source identities on SPORC; raw
remote packets have not been copied into or rerun in this checkout.

The reported frozen-source manifest identities are:

- Axial: `6ba33587acb4f4ac6650640a914e552a00b6e0dc0125acafbb88e51a38bcf679`.
- Reciprocal-v2: `8af32cfa7605f056d11bb51d18e1dc9f81fa14f3eb785d731b1503637be4d205`.
- Sparse: `4552b9cca0b6fcc3898c0eac004b0bc1c4a58d6f270314c0e275af859706f76f`.
- Mixed: `1f486ef4c876d21cf7c709ffd13c97a4274da115d82484d4626f312faee74997`.

The concrete proposal for explicit review is now to adopt the finite-program
mass rule **only for fresh SPORC snapshots of these four candidates**. Replace
only the structural direct CPU-mass comparison with the union of exact rounded
eager reduction outcomes and their fixed one-step log enclosures; retain the
existing eight-epsilon mass envelope as an additional requirement. Keep all
first-three-feature/coordinate checks, model-output/gradient bounds, numerical
health and other substantive admission gates. Exact dense pair populations and
axial valid-only packed populations remain unchanged. A separate immutable
policy identity and the two native fingerprints must bind fresh raw evidence,
source and independent summary/dispatch reconstruction; every fresh benchmark
must qualify both ranks before production. No old failed run is retroactively
admitted, and no job is submitted by adopting or implementing the policy.

This accepts specific correctly rounded outcomes outside the old CPU reference
while rejecting values between modes that a broad tolerance might admit. It is
a changed numerical reference with a justified finite arithmetic set, not a
claim that any small discrepancy is harmless. The current production code still
uses the original direct check; this document records the proposal, not approval.
