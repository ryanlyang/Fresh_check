# Matched sparse-code/native CUDA precision diagnostic

The scientific-v2 candidate in `sparse_s101_v3` failed benchmark1433771 on2026-12-17. Its N3/seed618 fixture had one failing gradient unit against each reference: `mod.pair_embed.reference.embed.heads.0.0.weight`. The FP16–FP32 L2 error was0.005524597675129803 against0.0054048337958584065 allowed (ratio1.0221586608940998); FP16–FP64 ratio1.0221003603775698. Other units in that saved fixture passed. N7/N128 were not reached. Preparation1433770 passed; summary1433772 failed; production remains unadmitted. This is numerical qualification evidence, not classification performance.

The separate diagnostic compares this frozen candidate with its **unchanged full, noncompact, all-eight LW State-EV reference**. It makes no scientific change and cannot authorize training. The scripts are:

- `scripts/diagnose_part_ev_sparse_code_precision.py`: fixed synthetic forwards/backwards, raw evidence and independent CPU review.
- `scripts/submit_part_ev_sparse_code_precision_diagnostic.py`: read-only preview, isolated source freeze, one explicitly requested diagnostic submission and status/review.

All three original gradient cases `(N,seed)=(3,618),(7,1770),(128,4291)` run at B2, with identical inputs/physical tensors for both arms and FP16/FP32/FP64 roles. Public inputs retain their original no-grad status. Native dropout is off, BN is frozen, trimming and activation checkpointing are disabled as in the original bank, and the eight State-output diagnostic clones use exactly the original private generator `seed+9000`. Common retained initialization bytes and the eight dictionary/native-fc1 mappings are checked. There are293 candidate parameter tensors/467 units and285 native-reference tensors/443 units.

The objective remains `sum(logits*arange(1,11)/10)`. Only the FP16 synthetic backward uses the existing fixed256 scale; scaled and exactly unscaled FP32 master gradients are retained. Reference backward scales remain one. Original comparison rules are unchanged: AMP tensor L2 bound `.001+.01*norm(reference)`, FP32/FP64 componentwise atol2e-5/rtol2e-4. Every numerical violation is collected; there is no first-error exit, scale search, smoothing-width search, new precision profile or repair. No optimizer or data loader is constructed and no real JetClass events are read. The authenticated failed synthetic packet supplies the exact original geometry for N3; other cases use the native physical calculation once and share its result across arms/roles.

Detached hooks record forward values and unscaled backward cotangents at embedding, first physical-head Conv/BN/GELU output, its actual first-attention bias, and every particle block's pre-FFN/output boundaries. Hooks do not replace outputs or gradients. N3 also runs plain executions of both arms in all roles, saving their raw gradients/logits and checking tracing fidelity. Thus instrumentation is tested on the actual GPU too, rather than assumed harmless.

For the target1×1 convolution, let X be its input, G its incoming output cotangent and Wg its observed weight gradient. Review reconstructs the exact-arithmetic local VJP `G@X`. The AMP-minus-reference weight-gradient discrepancy is decomposed algebraically into:

1. Changed activation: `G_amp@(X_amp-X_ref)`.
2. Changed downstream cotangent: `(G_amp-G_ref)@X_ref`.
3. Changed local backward residual: `(Wg_amp-G_amp@X_amp)-(Wg_ref-G_ref@X_ref)`.

These sum to the observed discrepancy. Their norms and inner products are reported; they can cancel and are **not independent causal percentages**. A large cotangent term localizes the discrepancy downstream of that Conv, without proving that coding alone causes it. A native-reference failure would motivate reviewing the probe's baseline behavior; it does not waive the candidate's frozen gate. A native pass plus candidate failure suggests candidate-associated sensitivity, not a demonstrated bug in the pair encoder.

The launcher authenticates the original source manifest, launch/preparation identities and owned failed packet. It copies only frozen source/configuration and that synthetic packet into a **new** directory under `diagnostics/part_ev_sparse_code_precision/`. It never modifies the old campaign. The diagnostic scripts/request/wrapper, original authorities and copied source are hashed. The worker rejects mixed live/frozen imports, changed installed/native-source identities, wrong science/scaling, a different interpreter, or a non-GH200/non-Tigris allocation. Actual CUDA visibility is preserved. TF32 and cuDNN benchmarking remain disabled and native FP16 reduced-precision reduction remains enabled.

The one diagnostic job requests **one GH200,4 CPUs,32GiB host and30 minutes**, with four compute threads. This B2 probe measures neither production batch512 capacity nor full-schedule runtime. No prepare/summary/dispatch/train/evaluate/report chain is submitted. Each raw packet is capped at96MiB and combined raw evidence at512MiB, separately from copied source (at most256MiB), original failed packet (at most48MiB) and headroom. These independent diagnostic limits do not change campaign storage budgets. The launcher checks free space, uses `sbatch --test-only`, and persists an unknown intent before one real submission. Existing directories, failed/partial submissions and ambiguous/foreign acknowledgements cannot be blindly retried.

Ordinary comparison failures produce a **completed diagnostic with recorded failures**; infrastructure errors produce an incomplete/error report or failed job. Slurm COMPLETED means the diagnostic ran, not that numerical qualification passed. Every report/review has `authorizes_training=false` and `admission_eligible=false`. Independent CPU review authenticates raw packets and reconstructs all unit comparisons, trace fidelity, original-case replay and Conv decompositions. None is accepted by the production controller as benchmark admission evidence.

After committing/synchronizing the two reviewed scripts, run on Tigris:

```bash
cd /home/ryreu/atlas/Fresh_check
SPARSE_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
SPARSE_CAMPAIGN="$PWD/checkpoints/part_ev_sparse_code/sparse_s101_v3"
SPARSE_DIAG="$PWD/diagnostics/part_ev_sparse_code_precision/sparse_v3_diag_v1"

"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code_precision_diagnostic.py --mode plan --campaign "$SPARSE_CAMPAIGN" --output "$SPARSE_DIAG"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code_precision_diagnostic.py --mode submit --campaign "$SPARSE_CAMPAIGN" --output "$SPARSE_DIAG" --reviewed
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code_precision_diagnostic.py --mode status --output "$SPARSE_DIAG"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code_precision_diagnostic.py --mode review --output "$SPARSE_DIAG"
```

`plan` and `status` create no files/jobs. `submit` performs preflight and queues exactly one diagnostic. Use a new diagnostic ID after any submitted/failed/unknown run; reconcile unknown submissions with scheduler accounting before considering another job. `review` reads tensors on CPU and hides CUDA. Logs are `diagnostic_<job>.out/.err`; the detailed `report.json` and `raw/` remain in the diagnostic directory. Review after job completion; absence of a report or incomplete evidence is not success.

Local verification on the existing Python3.10/PyTorch2.10.0+cpu/Weaver0.4.17 environment: **32 tests passed** in43.68s, including a complete isolated frozen-worker run of all three cases/both arms/all three roles, raw CPU review, resealed-result rejection, matched retained initialization, exact traced/plain logits and gradients, fixed scaling, all-violation collection, invalid/nonfinite reporting, algebraic Conv-VJP reconstruction, source/artifact mutation rejection, read-only preview, bounded storage, Bash syntax, fake preflight/submission and duplicate/ambiguous acknowledgement barriers. Nonfinite gradients remain recorded failures rather than being misattributed to observation hooks. The18 warnings are inherited native AMP/mask deprecations. These are software tests and cannot establish CUDA findings. A local three-particle candidate replay gave head0 total error0.00440315, with changed-cotangent term norm0.00439198, activation term0.000214763 and local-backward term0.0000962218; the decomposition residual was about3.2e-17. The terms can cancel. Actual GH200 results remain pending.

No jobs were submitted during implementation, and this diagnostic changes no architecture, tolerance, admission rule, environment or active campaign. Commit/synchronize the diagnostic scripts before using `submit`; a dirty-script guard enforces that boundary. Existing unrelated edits are preserved.
