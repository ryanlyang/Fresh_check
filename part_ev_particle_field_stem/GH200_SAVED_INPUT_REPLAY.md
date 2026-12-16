# Saved-input diagnosis of the remaining stem precision failure

The approved stem-only profile failed fresh GH200 qualification at n=3,
input seed 8713, jet 0: AMP/FP32 error 0.007742900787670489 against unchanged
limit 0.007645801620065411 (ratio 1.0126996713268435); AMP/FP64 also fails.
CE passes. This remains a real rejection under the frozen rule. No tolerance,
seed, backend setting or production precision scope is changed here.

The numerical question is whether classifier rounding explains the remaining
error after the approved FP32 stem. Repeat the already declared four-way
diagnostic on **all sixteen saved qualification packets / 32 jets**, using their
exact FP32 input arrays and masks. Do not regenerate them from seeds: recorded
CPU/GH200 input hashes differ. Those seeds identify files, not a guarantee of
identical cross-platform random tensors.

| Diagnostic key | FP32 learned maps | Role |
| --- | --- | --- |
| `current_amp` | None | Original all-AMP reference counterfactual |
| `stem_fp32` | embed1, embed2 | The currently approved precision profile |
| `classifier_fp32` | classifier1, classifier2 | Classifier-only counterfactual |
| `stem_classifier_fp32` | All four above | Additional-classifier precision counterfactual |

Keep all other 73/75/77 learned scalar maps in FP16 as appropriate. Field,
geometry and normalization reductions keep their declared precision.
Record all 77 actual linear GEMMs and
fourteen exact GELUs. FP32 classifier outputs remain FP32; no output cast,
centering, rescaling, averaging jets or changed error units may manufacture a
pass. Retain every raw logit/CE comparison against fresh FP32 and independent
FP64 at lengths 1,2,3,7, with the original numerical bounds.

Authenticate launch/spec/benchmark hashes, the complete original source manifest,
the exact stem manifest, all sixteen packet descriptors and raw packet contents.
The old numerical failures are evidence, not malformed data to skip. Freeze a
combined evidence digest into the new diagnostic request and recheck before and
after collection. This reads synthetic proof arrays, never ROOT/event data,
model checkpoints or independent test payloads.

The original and persistent stem factories have identical initialization bytes.
In each case, independently observe the unchanged persistent stem factory and
require its logits to equal the temporary `stem_fp32` diagnostic execution.
On actual GH200 also require reproduction of the saved native stem logits.
Record current/saved FP32 reference agreement. Non-reproduction or observation
errors limit causal interpretation and make diagnostic completion false; every
collected case remains recorded. CPU replay is explicitly emulation, never GPU
qualification. Original all-AMP repeatability is reported separately from the
approved stem's equivalence/reproduction.

This population is now **development evidence**, not prospective qualification
of a new precision candidate. Report every profile; automatically select none.
Even if adding classifier FP32 succeeds, adoption requires a separately approved
versioned precision exception, new untouched prospective qualification, complete
gradient/checkpoint/learning/restart/capacity/cost admission and disclosure in
comparisons. A higher classification score cannot be attributed solely to
architecture after changing precision. No extra full control is authorized.

## Run one diagnostic on Tigris

After committing/pushing and pulling these diagnostic files:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
python3 scripts/submit_part_ev_particle_field_tigris_stem_replay.py \
  --campaign checkpoints/part_ev_particle_field_stem/stem_fp32_s101_v1 \
  --output diagnostics/particle_field_gh200_stem_replay_1431071_v1 \
  --submit
```

Omit `--submit` for a read-only preview. The launcher uses the original account
and interpreter and requests **one GH200, 12 CPUs, 128 GiB, 30 minutes**. It
freezes the five standalone script/policy/helper files, this note, the evidence
digest and worker checksum. The original source and packets remain read-only.
Initial scheduler preflight remains mandatory. Existing output or ambiguous
acknowledgement blocks blind retries. No dispatcher, production chain, backward,
optimizer updates or environment installation is part of this diagnostic.

Paste the compact result after completion:

```bash
cat diagnostics/particle_field_gh200_stem_replay_1431071_v1/summary.json
```

`diagnostic_complete` means successful collection/reproduction, not that all
numeric comparisons pass or that training is authorized. Reports always retain
`authorizes_training=false` and `profile_selection=none`. The frozen stem
candidate and all active forest/scalar/vector/relational campaigns stay intact.
Ranger/LR, batch 512, 1M attempted updates, 50 checks, CE-only, full-walltime
preference and every production/completion/evaluation rule remain fixed.

## Reported GH200 outcome: 2026-12-15

The user supplied summary metadata for diagnostic **1431329**, completed in
**1:17**, with `execution=actual_GH200`, `diagnostic_complete=true`, the complete
predeclared population checked, no collection errors, no strict FP32-reference
failures and exact native repeats. Both persistent/temporary stem equivalence
and reproduction of the archived stem logits passed for every case.

| Profile | Failed jets vs FP32 / 32 | Failed jets vs independent FP64 / 16 | Worst FP32 error/limit |
| --- | ---: | ---: | ---: |
| Original all-AMP | 2 | 2 | 1.13474606 |
| Approved stem FP32 | 1 | 1 | 1.01269967 |
| Classifier FP32 only | 2 | 2 | 1.18015394 |
| Stem and classifier FP32 | 0 | 0 | 0.87749545 |

All recorded CE comparisons passed for every profile. The stem-only failing
fixture is still n=3, seed 8713, jet 0, with exactly the archived ratio. Adding
classifier FP32 to the FP32 stem removes this observed failure on identical
inputs; classifier FP32 alone is insufficient. This supports a combined
precision candidate, not a claim that the classifier alone caused all error or
that any kernel is incorrect. Raw classifier outputs stayed FP32, with the same
error units and bounds.

Reported evidence digest:
`a7c9b1a42edb03a47802bb57fc27fe9ecaa5fe52862a3ca3b61b380a977c7ea2`.
Reported report SHA256:
`957dab8ce5659f9b37f1527c94d4bb7bc3d8214c7eb2cf0be27e23add739d599`.
Original benchmark identity remains **1431071**. These are user-pasted summary
records; the remote raw report and environment were not independently reopened
here. `authorizes_training=false` and `profile_selection=none` remain in force.

This development replay does not test the combined profile's gradients,
learning, restart, full-capacity memory, runtime or fresh prospective numerical
generalization. It establishes no JetClass accuracy/rejection improvement.
The [combined-profile proposal](STEM_CLASSIFIER_PRECISION_EXCEPTION_PROPOSAL.md)
subsequently received user approval for implementation/testing on 2026-12-15.
It is implemented in the [independent combined family](../part_ev_particle_field_stem_classifier/README.md).
Actual GH200 qualification remains required. The approved stem-only profile and
its failed campaign remain unchanged.
