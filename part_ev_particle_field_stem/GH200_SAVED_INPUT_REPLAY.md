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
