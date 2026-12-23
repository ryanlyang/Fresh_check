# Structural mass arithmetic: investigation, not adopted admission policy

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
