# GH200 stem/classifier precision isolation

This is the user-authorized next diagnostic after forward job **1430895**.
That job completed collection on an actual GH200 but did not authorize training.
Its original native AMP execution failed the unchanged per-jet v3 criterion on
two of 32 synthetic jets: n=2/input seed 618, second jet (ratio 1.2381393), and
n=3/input seed 618, first jet (1.3303702). Rounded-operand FP64 accumulation still
failed the latter (1.3834191). Recorded block-state error grew gradually; the
recorded first-normalization amplification stayed near one. This supports
investigating accumulated rounding, without proving all kernels benign or
establishing any classification-performance outcome.

## Fixed four-way comparison

All profiles use the failed campaign's **original frozen source**, seed-101
weights, identical synthetic inputs, full twelve-block / 2,458,763-parameter /
227-tensor model, and the same sixteen fixtures: constituent lengths
1,2,3,7,17,65,97,128 with input seeds 618 and 1770, two jets per case.

| Profile | Temporarily FP32 learned maps |
| --- | --- |
| `current_amp` | None; original native FP16 autocast |
| `stem_fp32` | `embed1`, `embed2` |
| `classifier_fp32` | `classifier1`, `classifier2` |
| `stem_classifier_fp32` | All four above |

Selected maps use original FP32 inputs/master weights/biases under disabled
autocast; inputs arriving from an earlier FP16 result retain that prior
rounding. The GELU after `embed1` or `classifier1` consequently also runs in
FP32 when that preceding map does. This is recorded explicitly. All other
scalar linear maps retain FP16 execution. Original declared geometry/field/
normalization reductions retain their precision. No dtype or reduction switch
is changed in production or in the frozen campaign.

The driver observes **all 77 actual linear GEMMs and fourteen exact GELUs** in
each profile and the FP32 reference, authenticating the actual matching
input/weight/bias operands and dtypes. All raw logits are retained, including
FP32 classifier outputs: they are never rounded back to FP16 to compare them.
Apply the existing `L2(error) <= .002 + .002*L2(reference)` separately to each
raw ten-class vector, without centering/rescaling or pooling jets. Preserve
legacy elementwise comparisons and unchanged CE bounds. Add independent FP64
forward/CE references at all small lengths **1,2,3,7**, covering the newly
identified n=2 failure as well as the original oracle cases; preserve strict
FP32/FP64 comparisons. This expands mathematical diagnosis, not training data
or exposure. Counterfactual output dtypes do not qualify as native-AMP proof.

Evaluation mode, trimming/checkpointing disabled and grad-enabled forwards
match the original numerical probe. There are **no backward calls, optimizer
updates, model checkpoints or ROOT/event payload reads**. Check parameter/buffer,
input and mode identity after each profile. Temporary methods restore on
exceptions. A native unobserved repeat after restoration retains exactness and
error witnesses; nonexact repeats limit causal interpretation. Failures remain
visible and all profiles/cases are retained rather than selecting a winner.

## Queue on Tigris

After commit/push and pulling the complete revision on Tigris:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
python3 scripts/submit_part_ev_particle_field_tigris_precision_isolation.py \
  --campaign checkpoints/part_ev_particle_field/particle_field_s101_fullwalltime1 \
  --output diagnostics/particle_field_gh200_precision_1425642_v1 \
  --submit
```

Omit `--submit` for a read-only preview. Submission checks the original source
and actual scheduler request, then queues **one GH200, twelve CPUs, 128 GiB,
30 minutes**, using the original account/interpreter. It submits no dependencies,
production chain or requeue. Existing output directories and ambiguous
acknowledgements block blind retries. Workers authenticate the frozen driver,
Torch-free four-profile policy, existing precision-support helper, this note
and request before running. Original source manifests are checked before imports
and after collection. Actual software/hardware versions are descriptive, not a
replacement for a later full environment/admission audit.

Reports are `report.json`, compact `summary.json` bound to that report's checksum,
exclusive per-case `cases/nN_sSEED.json`, and
`diagnostic_JOBID.out/.err`. The compact stdout summary lists every profile's
per-jet failures, strict-reference failures, CE failures and collection errors.
Completed cases survive interruption; evidence is not overwritten or resumed
in place. Exit zero and `diagnostic_complete=true` mean collection completed,
even if numerical comparisons failed. Every report has
`authorizes_training=false`, and no profile is automatically selected.

After the job finishes, paste just:

```bash
cat diagnostics/particle_field_gh200_precision_1425642_v1/summary.json
```

A successful counterfactual would motivate an explicitly reviewed, versioned
**precision-policy exception** plus fresh qualification; it would not authorize
adoption or production. The current v3 rule remains blocking. Data/input,
architecture, initialization, optimizer/LR, global batch 512, 1M attempted
updates, 50 checks, CE-only training, full-walltime preference and all substantive
admission/completion/evaluation gates remain unchanged.

These are existing development fixtures, not fresh prospective qualification
for an altered training profile. Forward agreement cannot establish parameter
gradient, checkpoint/recomputation, scaler, learning, restart, memory or full
runtime admission. No diagnostic outcome bypasses those later requirements.

## Local verification

The existing Python 3.10.22 / PyTorch 2.10.0+cpu / Weaver-core 0.4.17 environment
was reused. The final focused new/shared diagnostic regression passed **80
tests**, with two upstream TorchScript deprecation warnings and no skips, in
92.92 seconds. Earlier 28-test results overlap this final run and are not added.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_particle_field_precision_isolation.py `
  tests/test_part_ev_particle_field_tigris_precision_isolation.py `
  tests/test_part_ev_particle_field_precision_diagnostic.py `
  tests/test_part_ev_particle_field_tigris_forward_diagnostic.py `
  tests/test_part_ev_particle_field_forward_diagnostic.py -ra
```

Coverage includes actual full-model CPU FP16-emulation forwards at tiny and
maximum lengths, all four observed dtype/operand scopes, raw FP32 classifier
outputs, matching native v3 norm arithmetic, independent FP64 small references,
method restoration (including existing instance methods and injected failures),
unchanged model/input/mode checks, backend cleanup, and detection of missing
FP32 overrides. A complete separate-process run imports only an authenticated
source copy plus the frozen standalone driver/policy/helper, collects all
sixteen cases and eight FP64 references, and verifies exclusive per-case/full/
summary publication without source mutation or backward/optimizer calls.
Numeric failures remain reportable even when collection succeeds.

Launcher tests use explicitly labelled metadata/fake-scheduler fixtures. They
cover read-only preview, one reviewed request, complete helper/policy/note
hashes, preflight rejection, durable unknown acknowledgements, duplicate
prevention, malformed source/launch/path/platform rejection, generated Bash
syntax and login launching without third-party site packages. Wrong-GPU,
capability, device-count and native-backend tests are rejection-only mocks;
none claims actual GH200 execution. Local CPU emulation cannot establish GH200
outcomes or any training authority. Existing production and diagnostic source
files are unchanged; no environment, job or campaign was modified here.
