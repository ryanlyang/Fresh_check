# Reciprocal-v2 saved-trace operand analysis

This is a CPU-only follow-up to the independently reviewed diagnostic
**22263279**, `reciprocal_core_precision_a100_20261225_v1`. It analyzes existing
synthetic packets and submits no jobs. It changes no candidate, frozen source,
qualification bound, training setting or admission decision.

The supplied review found failing-case counts of 5/4/8 for reduction=True at
probe powers -20/-19/-18, and 1/2/5 for reduction=False. No arm passed all 80
cases. The persistent N65/seed4291/zero-state step-parameter gradient remained
substantially different between CPU and GPU at the original scale. The four
saved matrix traces each contain 49 operations per device, but their backward
execution orders diverge at event 27. The original positional comparator then
performs no comparisons. Its `null` locator is a non-result, not evidence of
CPU/GPU arithmetic agreement.

## Analysis rules

The standalone script is
`scripts/analyze_part_ev_reciprocal_core_traces.py`. It authenticates the complete
saved source before import, uses the recorded existing interpreter and reruns
the **original frozen CPU reviewer**. That reviewer authenticates the completed
allocation and independently reconstructs all six 80-case banks and four traces,
including CPU-reference regeneration, original-bank reproduction and bitwise
traced/untraced parity. A failed review blocks analysis. The report bytes are
bound before review and checked again afterward; used packets are hash-checked.

The additional matcher groups operations by phase, exact operator, tensor
dtypes/shapes and both operands' complete logical bytes. Hashes are lookup aids;
the actual operand bits are also checked. Only a group with exactly one CPU and
one CUDA event receives an output comparison. Output values never influence
matching. Duplicate groups, unequal multiplicities and unmatched inputs remain
explicitly unresolved. Every event must be accounted for exactly once.

For unambiguous pairs the report includes both execution indices, bitwise and
numerical output equality, L2 and maximum absolute differences. Every event
also has fingerprints and descriptive FP64-product statistics for the **saved,
already-rounded operands**, including input subnormals and nonzero products
rounded to zero. These statistics introduce no acceptance threshold.

An exact operand pair identifies the same numerical matrix problem; it does not
identify an autograd node. Saved CPU clones do not
establish original device strides or kernel choice. Per-device indices do not
define a shared causal order, so the report makes no “first cause” claim.
Agreement in the matched subset cannot establish agreement for unresolved
operations or the complete derivative. A zero-pair result is explicitly labelled
`no_unambiguous_comparisons`.

The same report retains independently rebuilt arm failure counts and extracts
the persistent case's step-parameter gradients and original comparisons across
all six settings. All outputs state `authorizes_training=false`,
`changes_admission=false` and `adopts_alternative=false`.

## Run on sporcsubmit

Synchronize the standalone script first. It imports its scientific dependencies
from the old frozen snapshot; it does not copy itself into that snapshot or
require a new diagnostic allocation. The complete CPU review can take a few
minutes. No CUDA work, classifier training or JetClass event reads occur.

```bash
cd /home/ryreu/atlas/Fresh_check
DIAG="$PWD/diagnostics/reciprocal_core_precision_a100_20261225_v1"

CUDA_VISIBLE_DEVICES="" python3 -B \
  scripts/analyze_part_ev_reciprocal_core_traces.py \
  --diagnostic "$DIAG" --expected-job 22263279 \
  --report "$PWD/diagnostics/reciprocal_trace_operand_review_22263279_v1.json"
```

The optional report must be a **fresh file immediately beside the diagnostic**,
outside the diagnostic and original campaign. It is limited to 2 MiB, uses
exclusive creation and contains no tensor bank or source copy. Without
`--report`, output is stdout only. An existing report is never overwritten;
choose a new versioned filename for a later analysis. Input directories and all
older results remain untouched. The report records the diagnostic source,
request/report hashes, actual allocation and this standalone analyzer's source
hash. The full sidecar includes unresolved groups and per-event detail; stdout
prints counts and unambiguous differing pairs.

## Interpretation and next boundary

This stage has not yet been run against the saved A100 archive from this
computer. Its arithmetic output must be reviewed before drawing new conclusions.
It does not implement or authorize a higher-precision reference for the **whole
scalar derivative**: FP64 matrix products are only local descriptive references.
Whether a targeted derivative investigation is necessary remains conditional on
what the saved data can localize. Any eventual policy change still requires its
own justified proposal and adoption, followed by fresh complete benchmark
admission. The failed production benchmark remains failed.

## Local verification

**88 distinct tests passed** on Python 3.14.3 / Torch 2.12.1+cpu: the combined
analyzer and existing core-diagnostic suites passed in 221.72 seconds. The final
compact stdout formatting also passed the 41-test analyzer suite in 18.61
seconds. Two existing native Torch warnings were reported. Python 3.10 grammar
and whitespace checks passed for the standalone analyzer.

```text
.venv\Scripts\python.exe -B -m pytest tests/test_reciprocal_trace_operand_analysis.py tests/test_reciprocal_core_precision.py -q --disable-warnings
```

Coverage includes scheduling permutations; unique/duplicate/unequal-multiplicity
groups; unmatched operands; dtype/phase/operator/value distinctions; signed
zero; noncontiguous logical copies; explicit scalar-product references;
nonfinite/malformed records; independent bit checking after digest lookup;
complete event accounting; no input/RNG/CUDA-query mutation; source/packet/report
tampering; report changes during analysis; full-review authority flags; exclusive
bounded sidecars outside inputs; and cold propagation of a frozen-review failure.
The original independent reviewer, numerical/trace, source closure, storage and
submission regressions also passed.

A real CPU core trace reproduced the positional-alignment limitation when its
events were reordered. The matcher recovered unique exact-operand comparisons
without resolving duplicate groups or inventing differences. Archive workflow
tests use reduced synthetic inventories and mocked source/scheduler authority;
they are software checks, not new A100 authentication. The recorded A100 archive
still needs the command above. One initial synthetic test permuted only dtype,
which the old positional-alignment predicate does not check; its fixture was
corrected to permute operator/rank as well. No frozen comparator was changed.

No GPU job, environment modification, candidate training, new checkpoint, raw
packet bank or admission-policy change was made during this implementation.
