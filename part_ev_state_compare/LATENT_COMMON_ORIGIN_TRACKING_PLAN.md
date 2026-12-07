# Latent common-origin tracking on full layerwise State-EV ParT

Recorded: 2026-12-07. **Implementation specification only. No model, benchmark,
job, environment, campaign or independent test data is changed by this document.**

Starting point:
[the configuration/tracking/radiation/covariance overview](CONFIGURATION_TRACKING_RADIATION_COVARIANCE_OVERVIEW.md).
Target: one GH200 on Tigris, one independently trained candidate.

**Revised scientific contract (2026-12-07):** run a normal full-schedule
classifier experiment using an explicitly defined, source-inspired
common-origin compatibility model. **An exact historical Delphes tag, producer
binary, author attestation or certification of the dataset's geometry is not
required for benchmark or production admission.** This revision supersedes the
earlier historical-provenance stop condition; it does not certify the unknown
producer or make a failed numerical benchmark acceptable.

The processed inputs are the measurement authority. Section 5 defines a fixed
curvature-aware observation map as a modeling assumption, not a proven inverse
of their simulator. Section 3 separates required classifier evidence from
unresolved physical provenance. This is not a reduced schedule or a lesser
"exploratory version": the scientific claim being tested is improved
classification from a geometric inductive bias, not precision reconstruction
of true vertices. No classification gain has yet been established.

## 1. Question and primary decision

Can collective agreement between charged-particle directions and displacement
measurements reveal information that full LW State-EV does not use efficiently?

A few individually displaced tracks need not originate together. Conversely,
several modest displacements can collectively support an origin even when no
single impact parameter is striking. This could help distinguish heavy-flavour
structure in Higgs/top jets from QCD look-alikes. QCD itself contains displaced
heavy-flavour decays: displaced support is not automatically signal, and this
mechanism need not improve every class.

Choose **four class-independent soft origin factors, a fixed prompt factor and
an unassigned route**, constructed once after completed particle block 6.
Contextual states propose memberships; a short differentiable fit tests their
compatibility with a shared spatial point. Evaluate predictions in the actual
tanh-transformed measurement space. Feed support-aware, direction-dependent
innovations into blocks 7–8 and a small residual classifier beside the native
class-attention route.

Use the fixed curvature-aware, perigee-inspired observation map in Section 5,
motivated by pinned public Delphes sources. Treat the stored direction as its
tangent input and stored pT as its curvature proxy, without asserting that these
are the actual simulator's perigee measurements. Its zero-curvature limit
supplies an independent straight-line oracle, not a silent production fallback.
Missing covariance, producer identity and momentum-at-origin information make
this an approximate compatibility model, not a precision vertex reconstruction
algorithm. A mismatch can reduce its usefulness; it does not invalidate an
honestly specified classification experiment.

Important choices improving the overview:

- Specify the observation map rather than treating impact parameters as generic
  coordinates. A signed transverse distance is not a transverse position.
- Keep detector-frame geometry separate from learned state vectors and any
  physical reference-frame extension. No learned channel becomes a position.
- Use finite unrolled robust fitting, not unconstrained per-jet optimization or
  a falsely exact implicit gradient.
- Expose deleted-tangent innovations as well as support/conditioning, with the
  precise limited self-exclusion claim in Section 8.
- No truth-origin loss, reconstruction loss, forced four-vertex partition or
  across-jet adaptation. Classification cross entropy is the only trainable
  objective; fitting priors are internal operations, not extra training losses.

This is a concrete starting design, not an experimentally established optimum.
No numerical gain in accuracy or rejection is predicted.

## 2. Measurement audit: what is actually established

### 2.1 Local code is the input authority

Read and pin these sources during implementation:

- [JetClass_full.yaml](../particle_transformer/data/JetClass/JetClass_full.yaml).
- [Strict fullscale input pipeline](../part_ev_fullscale/data.py).
- [Official-style example reader](../particle_transformer/dataloader.py), useful
  documentation but **not** a substitute for the actual training loader.
- Installed Weaver 0.4.17 data config/finalization and ParticleTransformer source.
  The local inspection used the existing regression verification environment;
  the Tigris installation must be checked independently.

The four public tensors are points [B,2,N], features [B,17,N], vectors [B,4,N]
and mask [B,1,N], with N <= 128. Zero-based relevant feature channels:

| Channel | Input actually received | Consequence |
| --- | --- | --- |
| 5 | particle charge, no centering | Candidate charge/track support; not an origin label. |
| 6–10 | charged-hadron, neutral-hadron, photon, electron, muon flags | Retain native use; charge and checked measurement eligibility govern fitting. |
| 11 | tanh(part_d0val) | Preserve the signed numerical channel; its correspondence to the chosen geometric sign is an assumption, and saturation loses magnitude. |
| 12 | clip(part_d0err, 0, 1) | Neither zero nor the upper endpoint establishes a usable calibrated error. |
| 13 | tanh(part_dzval) | Do not assume this is z0 sin(theta), a production z coordinate or a jet-axis signed distance. |
| 14 | clip(part_dzerr, 0, 1) | Same clipping/missing-information limitation. |
| 15–16 | stored deta, dphi without the standardized-channel clipping | Do not treat deta as a detector polar angle. |
| vector channels 0–3 | px, py, pz, E without standardization | Derive the map's transverse direction and pz/pT here; do not claim certified perigee kinematics. |

Weaver applies its affine transform/clipping only when center is not None.
Consequently the null-centered channels are not all silently clipped to [-5,5].
The two error channels explicitly have center 0, scale 1, bounds [0,1].
The existing loader converts finalized inputs to FP32; its NaN repair can erase
missingness. A later audit must count such repair upstream, not interpret a
repaired zero as an accurate prompt measurement.

Features/vectors use wrap padding, while the mask uses constant padding. Repeated
wrapped entries must never increase fit support. Trim/shuffle all branch inputs
with the same native trimmer call; gathering untrimmed IP channels beside
trimmed hidden states is a fatal alignment error.

The YAML observer list includes jet quantities, but observers are not additional
model inputs. Do not append a primary-vertex position, perigee angle, curvature
error, hit position, extra tracking covariance or truth ancestry. Derive the
branch's coordinate axes only from the existing vectors.

### 2.2 Primary-source evidence and its limits

The [ParT/JetClass paper](https://arxiv.org/html/2202.03772v3) describes charged
trajectory displacement values/errors in millimetres, zero-filled neutral
entries, CMS-like Delphes simulation and additional impact-parameter smearing.
Its simulation omits pileup. These facts motivate displacement reasoning but
do not identify the detailed sign or perigee reference convention of our files.

The official [JetClass generation ntupler](https://github.com/jet-universe/jetclass_generation/blob/ae722ea560efa01c6ed814c72d15b7cdafdf3449/makeNtuples.C)
copies ParticleFlowCandidate D0, DZ, ErrorD0 and ErrorDZ to the corresponding
particle branches, and constructs the four-vector from candidate kinematics.
Its deta includes a jet-hemisphere reflection, whereas dphi is a wrapped angle
difference. There is no new lifetime-sign operation in those copy statements.

The [same generation card](https://github.com/jet-universe/jetclass_generation/blob/ae722ea560efa01c6ed814c72d15b7cdafdf3449/delphes_card.tcl)
uses a 3.8 T field, track smearing, formula entries requesting zero additional
P/phi/cot(theta) smearing, and tabulated D0/DZ resolutions. The
[pinned public-source audit](../part_ev_origin_tracking/PUBLIC_SOURCE_AUDIT.md)
traces how the examined sources interpret the whitespace-preserving zero
formulas and use a zero beam-spot fallback. These findings describe those
sources, not an authenticated execution of the historical dataset producer.

The [public run script](https://github.com/jet-universe/jetclass_generation/blob/ae722ea560efa01c6ed814c72d15b7cdafdf3449/run.sh)
names a local MadGraph 3.1.1/Delphes installation, not an immutable Delphes commit
and not a provenance certificate tying our downloaded files to that binary.
The 2024 source publication is useful evidence, not a proof that every historical
module matches today's upstream implementation.

Pinned Delphes
[3.4.3pre12 ParticlePropagator](https://github.com/delphes/delphes/blob/7dac4ea78283e43962da51483c5be837b8d8cd3b/modules/ParticlePropagator.cc)
motivates the selected closest-approach map. The earlier
[3.4.3pre09 source](https://github.com/delphes/delphes/blob/601a13b27b9ce32368d543adb03eaa107208d61f/modules/ParticlePropagator.cc)
uses a different D0/DZ construction; the definitions are not interchangeable.
The public audit also traces error smearing, field copying and particle-flow
momentum rescaling. Rescaling can leave the direction and IP fields intact
while changing pT, so curvature inferred from stored pT remains approximate.
Source-derived Python fixtures are not compiled historical producer execution.
Record these limitations; do not infer the dataset's exact tag from our choice.

### 2.3 Evidence ledger and declared assumptions

| Item | Evidence / uncertainty | Fixed classifier contract |
| --- | --- | --- |
| Numerical length unit | Paper says mm; YAML applies tanh directly to branch numbers. | Use 1 mm as the declared tanh scale, not a fitted unit conversion. |
| D0 sign and DZ definition | Ntupler copies fields; pinned producer versions differ. | Use Section 5's signed-normal/perigee-inspired equations; correspondence to the actual producer is unverified. |
| Reference point | No PV input; examined public sources use a zero fallback. | Define the model's origin at zero. Do not assert an observed event PV or add a free PV input. |
| Available direction and pT | Native candidate momentum is available; momentum rescaling is possible. | Use the stored direction as a tangent proxy and stored pT for curvature. Report this approximation. |
| Smearing and errors | Pinned sources motivate marginal standard-deviation scales; only clipped marginals reach the model. | Use Section 5's robust scale surrogate, not a calibrated covariance or chi-square. |
| Full covariance | Unavailable in the four model tensors. | Do not synthesize missing correlations or introduce extra measurements. |
| Saturation/missingness | Tanh/FP32 rounding, error clipping and loader repair can lose information. | Audit actual preprocessing, forward-map observations, exclude unusable coordinates and report coverage. |
| Dataset release | Native manifests identify the agreed JetClass training/validation population. | Pin those manifests; do not silently substitute another release. Historical simulator identity may remain unknown. |

**Decision:** proceed with the declared compatibility model without identifying
the historical Delphes tag. Keep the source discrepancies and unknowns in the
evidence ledger, rather than turning them into either fabricated certification
or permanent admission blockers. Fix the equations before production; do not
learn an arbitrary sign adapter or select a convention through an unreported
validation-accuracy search.

## 3. Required classifier evidence, not historical-producer certification

### 3.1 One primary model and bounded claims

The primary model is `declared_perigee_compatibility_v1`: Section 5's
curvature-aware signed observation map, Bz=+3.8 T, mm length scale, zero model
reference, four origins and unchanged robust finite fitting. The public pre12
source motivates these choices; it is **not an assertion that JetClass was
generated by pre12**. Older-source and pT-rescaling fixtures quantify sensitivity
under specified synthetic conditions, not actual dataset error or a required
agreement with every historical variant. They must not silently switch the
candidate's equations or create extra production jobs.

This is a geometric inductive bias applied to existing processed measurements.
Latent coordinates, support and fit residuals mean compatibility under that
bias. They do not establish physical vertices, ancestry, calibrated track
probabilities or correctness of the detector simulation. Unknown reference
offsets or observation mismatches are scientific performance risks to disclose,
not reasons to claim that a valid classifier experiment cannot be run.

### 3.2 Preparation evidence that is still required

Preparation must produce a hashed `measurement_audit.json` containing:

1. Native YAML, resolved Weaver preprocessing, feature order/dtype and aligned
   trimmer identities; the agreed dataset release and train/validation manifests.
2. The immutable **chosen model** equations/profile and pinned public-source
   inventory, with evidence distinguished from assumptions. Pinning sources
   used to motivate/reproduce our code is not pinning the historical producer.
3. Independent mathematical and source-derived fixtures for signs, field,
   prompt/displaced tracks, both charges, nonzero z, both hemispheres and
   azimuth branch cuts. Required value/gradient agreement is with the declared
   model and its independent oracles. Label Python source transcriptions as
   such; compiled historical ROOT/Delphes execution is not required.
4. A bounded training-only schema/quality audit through the unchanged loader:
   finite values, charged support, repaired inputs, error endpoints, saturation,
   pT/domain validity and charged PID consistency. Any nonzero tracking/direction
   NaN-repair count blocks admission unless an existing public-input convention
   provably identifies and excludes those observations. Do not silently append
   a repair flag. Inspect no extra measurement or truth branches; raw branches
   already used by native preprocessing may be inspected only to audit it,
   never forwarded to the model. This checks input integrity, not hidden truth.
5. Separate required-gate failures and nonblocking physical-provenance
   unknowns. Include unknown historical version, unverified exact reference/
   direction correspondence, and the stored-pT approximation explicitly.
   Hash them into the science contract; do not empty the unknown list to pass.

Use distinct statuses, for example:

~~~json
{
  "observation_model": "declared_perigee_compatibility_v1",
  "historical_delphes_tag": null,
  "dataset_geometry_certified": false,
  "input_contract_passed": true,
  "declared_model_oracles_passed": true,
  "physical_provenance_unknowns": ["historical producer identity", "exact stored-kinematics correspondence"]
}
~~~

This is an illustrative schema, **not passing evidence**. Actual pass fields
must be reconstructed from raw checks. `dataset_geometry_certified=false` and
an unknown tag are permitted in a passed classifier admission. They must not
be fed back into an old unconditional `ScientificAuditBlocked` path.

### 3.3 What stops a run, and what does not

Missing or changed input/model identities, failed independent oracles, hidden
repairs without defensible exclusions, invalid math, incomplete restart state,
or failed memory/runtime/storage gates stop admission. Unsupported but valid
jets follow the declared zero-correction policy and their rates are reported.

An absent exact Delphes tag, private producer archive, author response, executed
historical producer fixture or proof of exact physical measurement geometry
does **not** stop preparation, benchmarking or candidate production. Do not
replace these removed prerequisites with an external audit certificate, a
manual per-campaign physical-provenance waiver or an empty-unknowns requirement.
The normal reviewed pipeline authorizes the declared experiment once its
substantive classifier gates pass.

New evidence may motivate a separately reviewed observation-model revision;
do not mutate frozen experiments after they start. No arbitrary sign adapter,
new PV/raw inputs, unsigned-distance replacement or generic clustering is
authorized by this revision. Synthetic origins remain mathematical fixtures,
not training supervision. Do not generate a new training dataset or install
a historical simulation stack on RC.

### 3.4 Public audit history and implementation transition

Preserve the [public-source audit](../part_ev_origin_tracking/PUBLIC_SOURCE_AUDIT.md)
and its genuine source discrepancies. Its earlier conclusion that unresolved
producer identity blocks all production belongs to the **superseded contract**,
not this revised plan. Do not rewrite old evidence as producer certification.

The original implementation used that stricter gate. The revised implementation
now separates the declared contract from physical certification, adds the
bounded native pre-repair input audit, and authenticates that evidence through
preparation, benchmark, admission and candidate dispatch. See
[implementation decisions](../part_ev_origin_tracking/IMPLEMENTATION_DECISIONS.md)
and [queue instructions](../part_ev_origin_tracking/README.md) for current code
and verification status. This change applies to **fresh frozen outputs only**;
no queued campaign or existing snapshot is changed. Local verification is not
GH200 admission or a classification result.

## 4. Preserve the scientific backbone and schedule

Build from
[part_ev_state_compare/model.py](model.py), architecture state_layerwise:

- 2,327,462 native parameters, width 128, eight particle blocks/eight heads.
- Ordinary EV and rank-32 State-EV in all eight blocks; existing optimized
  query chunk 64 and checkpointing, not compact State-EV.
- Shared native pair stem, eight independent layerwise bias heads.
- Two native class-attention blocks, native normalization/classifier.
- Unchanged 17 native features, vectors, native wrap/mask/trimming and retention.

Fresh seed 101. Batch 512 on one GH200, native BatchNorm rather than inventing
a two-rank SyncBatchNorm equivalence. Preserve the
[full recipe](../part_ev_fullscale/protocol.py): Weaver Ranger/RAdam plus
Lookahead, betas (0.95,0.999), epsilon 1e-5, weight decay 0, no new gradient
clipping, native start/end learning rates and late decay boundaries.
Use FP16 native autocast with FP32 parameters and GradScaler during training;
FP32 network validation/inference with the physical solver still FP64.

There are 1,000,000 **attempted** updates, fifty checks every 20,000 attempts
over 1,280,000 validation events, and separate continuous train/validation
streams. AMP-skipped attempts consume inputs and schedule progress but do not
count as optimizer/Lookahead updates. No early stopping, extra exposure,
warm-started benchmark weights, pretraining or auxiliary origin targets.

All ten classes execute the same origin branch; no labels select factors at
inference. No test-time SGD, memory across jets or adaptation of network
parameters on a validation/test jet.

## 5. Shapes, input validity and physical observation model

### 5.1 Shapes and eligibility

Let B=512, N<=128, D=128, K=4. After block 6:

| Quantity | Shape | Precision |
| --- | --- | --- |
| Native states H6 | [B,N,128] | Native training dtype; promote copy for branch. |
| Context view phi | [B,N,32] | FP32 |
| Processed observations t and errors e | [B,N,2] | Preserve input FP32 values, then promote to FP64. |
| Geometry directions/charge | [B,N,3], [B,N] | FP64 derived from native vectors/charge. |
| Coordinate-valid flags q | [B,N,2] | Boolean |
| Six memberships a | [B,N,6] | FP64 inference; FP32 only at neural boundary. |
| Four fit variables w, positions v | [B,4,3] | FP64 |
| Coordinate residual/Jacobian | [B,4,N,2], [B,4,N,2,3] | FP64 |
| Deleted-tangent solve tile | [B,4,32,3,3] | FP64, particle tile 32 |
| Factor embedding and particle packet | [B,4,32], [B,N,44] | FP32 |

Never form a constituent-triplet tensor, run a CPU optimizer for each jet,
or maintain an origin bank across batches.

A fitting-eligible track is valid under the native mask, has checked unit
signed charge, finite momentum and pT>=0.2 GeV, and at least one coordinate with
0<e<1. Use the declared pT threshold only in the **new geometry branch**;
no constituent is removed from native attention/EV/classification. The threshold
keeps the local helix branch safely inside its observation domain and does not
mean sub-threshold tracks are intrinsically uninformative.

For coordinate l, q_il additionally requires a finite t_il in [-1,1] and
0<e_il<1. Errors at 0 or 1 are **unusable precision**, not respectively
perfect or exactly-one-mm tracks. The native network still sees those fields.
Report exclusion rates by reason, without class-dependent selection.

Valid public inputs that are negative-energy/nonfinite, impossible charges or
out of the declared range are errors, not blanket permission to repair data.
Mask branch padding before divisions, square roots, norms and nonlinearities.
Use safe finite placeholder vectors for non-fitting particles; do not evaluate
0 times NaN. Neutral particles receive no fit memberships/support or fictitious
zero-IP prompt evidence. They remain in the native network.

A jet with fewer than three eligible charged entries has exactly zero
new correction. Duplicate observations are not independent evidence; test and
report duplicate sensitivity, do not claim effective support counts unique
physical tracks when the input contains duplicates.

### 5.2 Declared curvature-aware compatibility map

These equations **define the model**, rather than requiring proof that the
historical producer implements them. Only their interpretation as the actual
measurement geometry remains conditional. Define, in the detector coordinate
system,

\[
 u_i=(p_{xi},p_{yi},0)/p_{Ti},\quad
 n_i=(u_{iy},-u_{ix},0),\quad c_i=p_{zi}/p_{Ti},
\]
\[
 \kappa_i={0.299792458\,B_z q_i\over1000\,p_{Ti}}\ {\rm mm}^{-1}.
\]

Verify this fixed normal/sign choice against independent mathematical fixtures;
do not infer an authenticated dataset convention from the field name D0.
For origin v, let x_i=u_i dot v and y_i=n_i dot v, in mm, and
z_i=\kappa_i x_i. Predict

\[
 D_{0i}(v)=y_i-{\kappa_i x_i^2\over1+\sqrt{1-z_i^2}},
 \qquad
 D_{zi}(v)=v_z-c_i x_i\,\operatorname{asinc}(z_i),
\]
\[
 \operatorname{asinc}(z)=\arcsin(z)/z,\qquad \operatorname{asinc}(0)=1.
\]

These follow from the locally connected helix through the candidate point with
the specified tangent. Using the available direction as that tangent and stored
pT as its curvature input is the declared approximation. They do not fit an
independently measured full helix or establish that these are true perigee
kinematics. The map fixes those proxies without pretending their uncertainties
or possible producer mismatch vanish.

Use the rationalized transverse expression to avoid subtracting two large
radii. Use an even asinc series through z^6 near |z|<1e-3, and safe inactive
arguments in both branches of any tensor selection. Match function and derivative
at the switch within the FP64 oracle bound. The zero-field limit is

\[
 D_{0i}=n_i\cdot v,\qquad D_{zi}=v_z-c_i(u_i\cdot v).
\]

Enforce the smooth origin domain

\[
 v(w)=L\,w/\sqrt{1+\|w\|^2},\qquad L=20\ {\rm mm}.
\]

With the declared field, unit charge and pT floor, |z_i|<0.115 throughout this
domain. Check that bound at runtime; do not silently clip an invalid square-root
argument or move a track onto a different helix branch. The 20 mm domain is a
declared compatibility-model restriction, not a statement that every physical
decay lies within it. Native classification still handles observations outside
what the branch can explain.

Forward-map to processed measurements:

\[
 m_{il}(v)=\tanh(D_{il}(v)/(1\ {\rm mm})).
\]

Do not invert t by atanh, reconstruct a pseudo production point from two
numbers, boost tracking inputs, or apply the YAML's hemisphere-reflected deta to
this geometry. A fit point means compatibility with this restricted map, not
established truth ancestry.

### 5.3 Errors, saturation and robust measurement-space residuals

For an eligible coordinate let b=tanh(e/(1 mm)). Without inverting t, define

\[
 T_+=(t+b)/(1+tb),\quad T_-=(t-b)/(1-tb),\quad
 s=\sqrt{0.02^2+[(T_+-T_-)/2]^2}.
\]

For an unsaturated transformed value these are the tanh addition identities for
a raw displacement shifted by plus/minus its supplied marginal error. Denominators
are safely positive for e<1 mm. They provide a bounded local measurement-space
scale, **not a covariance matrix or a calibrated variance**. The 0.02 floor
is a disclosed model-mismatch/conditioning floor in processed units, not a
claimed detector resolution.

Let t_star=1-2^-20. Conservatively coarsen observations with |t|>=t_star into
one-sided intervals. Use the C2 smoothed positive part H_h, with h=2^-12:

\[
 H_h(x)=\begin{cases}
 0,&x\le0,\\
 h[(x/h)^3-\tfrac12(x/h)^4],&0<x<h,\\
 x-h/2,&x\ge h.
 \end{cases}
\]

Its first and second derivatives match at both joins. Unlike a hard hinge,
it does not jump the local Jacobian/information matrix when a predicted
measurement crosses the compatible interval. Define

\[
 r(v)=
 \begin{cases}
 (m(v)-t)/s,& |t|<t_\star,\\
 -H_h(t_\star-m(v))/s,&t\ge t_\star,\\
 H_h(m(v)+t_\star)/s,&t\le -t_\star .
 \end{cases}
\]

Thus a saturated positive entry requires a sufficiently positive prediction,
not an invented finite raw impact parameter. Beyond the compatible interval it
does not supply unlimited localization precision. This deliberately discards
the last near-saturation bits in the branch, leaving native inputs unchanged.

Use pseudo-Huber cost

\[
 \rho(r)=4(\sqrt{1+(r/2)^2}-1),\qquad
 \omega(r)=1/\sqrt{1+(r/2)^2}.
\]

The transformed central prediction is not asserted to equal the transformed
noise mean: nonlinear tanh changes that mean. For symmetric raw error it maps
the median monotonically; the robust cost is an engineering compatibility
surrogate, not an exact likelihood for the smeared/clipped distribution.
Do not call the summed cost chi-square, infer calibrated vertex probabilities
or compare it to a chi-square distribution.

## 6. Memberships, prompt/unassigned routes and finite inference

Use one shared neural view

\[
 \phi_i=\tanh(W_2\,\operatorname{SiLU}(W_1\,LN(H6_i)))
 \in\mathbb R^{32},
\]

with widths 128→64→32. Six learned query vectors Q [6,32] give

\[
 \ell_{ik}=2\tanh(Q_k\cdot\phi_i/\sqrt{32}),\qquad
 a^{(0)}_i=\operatorname{softmax}(\log\pi+\ell_i).
\]

Initial route priors are pi_prompt=.5, pi_unassigned=.3 and pi_k=.05 for each
of four origins. These are shared starting biases, not measured origin rates.
The query vectors have distinct isolated seeded, small nonzero initialization;
they are feature queries, not learned physical vertex coordinates. No index,
constituent rank, label or event identity enters them.

For non-eligible tracks set a_unassigned=1, all other routes=0, and exclude
them from all charged-origin summaries. Padding has all-zero memberships.
No prompt/unassigned factor gets a free fitted point: prompt uses v=0,
and unassigned has fixed compatibility cost C_U=2.

Perform three rounds. Each round takes the current a, executes three fit updates
per origin as specified below, then computes its residual costs. After rounds
1 and 2 only, update

\[
 C_{ik}={\sum_l q_{il}\rho(r_{ikl})\over\max(1,\sum_l q_{il})},\qquad
 \widetilde C_{ik}=20\tanh(C_{ik}/20),
\]
\[
 a^{(r+1)}_i=\operatorname{softmax}
   (\log\pi+\ell_i-\tfrac12\widetilde C_i).
\]

Prompt uses the same bounded cost at v=0; unassigned uses C_U=2.
The final round does not perform an unmatched extra membership update: final
a and the fitted factors refer to the same round. Start all w=0 at round 1,
then carry w only between rounds of this single forward.

This is a **finite alternating compatibility program**, not converged EM,
exact posterior inference or a generative mixture model. Backpropagate through
all three rounds, memberships, error scaling and fits. No detach, stop-gradient
membership trick or implicit optimum-gradient substitution in the primary arm.

An unassigned route is essential: a jet need not contain a resolvable common
origin. Do not add an occupancy/balance loss forcing four vertices or assigning
neutral particles to displaced factors. Monitor persistent all-null or
identical-factor collapse; do not fix it after seeing validation by secretly
changing priors/losses.

## 7. Fit equations, regularization and conditioning

For each factor and round, define

\[
 Z_k=1+\sum_{il}a_{ik}q_{il},\qquad
 F_k(w)={1\over Z_k}\sum_{il}a_{ik}q_{il}\rho(r_{ikl}(v(w)))
              +{\lambda\over2}\|w\|^2,\quad\lambda=10^{-3}.
\]

Z stays fixed during its three fit updates but remains attached to a for
autograd. The prior acts on bounded dimensionless w, discouraging unsupported
points and approaches to the boundary. It is not a measured beam-spot covariance.

At each update compute analytic J_il=dr_il/dw and

\[
 G={1\over Z}\sum_{il}a_iq_{il}\omega(r_{il})J_{il}^TJ_{il},\quad
 b=\lambda w+{1\over Z}\sum_{il}a_iq_{il}\omega(r_{il})J_{il}^Tr_{il},
\]
\[
 \eta=10^{-3}+10^{-3}\operatorname{tr}(G)/3,\qquad
 A=G+(\lambda+\eta)I,\qquad \Delta=-A^{-1}b,
\]
\[
 w\leftarrow w+
 {0.25\,\Delta\over\sqrt{0.25^2+\|\Delta\|^2}}.
\]

Use batched Cholesky/solve, never an explicit inverse in production. The
pseudo-Huber IRLS weight is held fixed **within that local quadratic solve**,
but its dependency is differentiated through the finite program. This is a
damped robust Gauss–Newton step, not the exact Hessian or exact optimizer of F.
Do not claim nine updates find a unique physical origin or always lower F;
record objective/change diagnostics rather than inventing convergence.

Useful analytic physical derivatives, before the tanh/censor/domain chain:

\[
 {\partial D_0\over\partial v}
 =n-{\kappa x\over\sqrt{1-(\kappa x)^2}}u,\qquad
 {\partial D_z\over\partial v}
 =e_z-{c\over\sqrt{1-(\kappa x)^2}}u .
\]

Apply the exact v(w) derivative, observation-space scale and active censor
piece. Never use a straight-line Jacobian for the curvature-aware map.

All observation mapping, reductions, 3×3 matrices, solves and their backward
run FP64. Promote actual FP32 observations; do not first round them to native
FP16. Neural view/route logits and final packets run FP32 under disabled
autocast. Native backbone AMP remains unchanged.

For each final factor compute raw information G **without** adding its prior
or damping. Define

\[
 S_k=\sum_i a_{ik} I_i,\quad
 N_{\rm eff,k}=S_k^2/(\sum_i a_{ik}^2 I_i+10^{-12}),\quad
 \gamma_k={27\det G_k\over(\operatorname{tr}G_k)^3+10^{-18}},
\]
\[
 g_k={S_k^2\over S_k^2+4}\,
       {\max(N_{\rm eff,k}-2,0)\over N_{\rm eff,k}+2}\,
       {\gamma_k\over\gamma_k+10^{-3}}\,
       {\operatorname{tr}G_k\over\operatorname{tr}G_k+3\lambda} .
\]

I denotes eligible charged support, not the constant-padding mask alone.
Compute gamma from a symmetrized FP64 PSD construction; tolerate only
roundoff-sized gamma excursions within [-1e-10,1+1e-10] before clipping to
[0,1], and reject larger invalid determinants. The trace factor additionally
suppresses prior-dominated, absolutely weak information: isotropic but tiny G
is not a well-localized origin merely because gamma is large.
Do not differentiate through eigenvector choices at repeated eigenvalues.
Diagnostic eigenvalues may be computed detached. Require normalized linear
solve residual <=1e-10 in ordinary fixtures and <=1e-8 in declared adversarial
fixtures, using norm(A*x-b)/(norm(A)*norm(x)+norm(b)+1e-30). A damped solvable
A does not mean G provides a well-identified origin.

Identical straight-line directions, or identical perigee directions with
identical curvature, have rank-deficient information and zero conditioning
gate. Differing curvature can supply additional geometric information, so
direction equality alone is not an unconditional rank theorem for helices.
Poorly conditioned near-parallel systems yield small evidence, not an enormous
precise flight distance. Single/dual effective-track factors have zero gate.
If all coordinate residuals are satisfied saturation inequalities, their local
Jacobians can vanish; the factor is not localized merely because its cost is
small. Physical gates remain attached; logical eligibility/domain flags are
discrete quality decisions, not learned quantities.


## 8. Deleted-tangent innovations: useful but limited self-exclusion

In-sample residuals can look convincing because a factor fitted the same track.
Use a cheap, clearly identified **deleted local quadratic** prediction in the
classifier packet. It is not a full nonlinear leave-one-track-out refit.

At final w, recompute r, J, omega, Z, G, b and eta. Let a track's two-coordinate
normal-equation contributions be

\[
 G_i={a_i\over Z}\sum_l q_{il}\omega(r_{il})J_{il}^TJ_{il},\quad
 b_i={a_i\over Z}\sum_l q_{il}\omega(r_{il})J_{il}^Tr_{il}.
\]

For each track, solve

\[
 \Delta^{-i}=-(A-G_i)^{-1}(b-b_i),\qquad
 w^{-i}=w+{0.25\Delta^{-i}\over\sqrt{0.25^2+\|\Delta^{-i}\|^2}},
\]
\[
 \widetilde r_{ikl}=r_{il}(v(w_k^{-i})).
\]

A includes the unchanged prior/damping; Z, tangent point, current memberships
and robust weights are fixed as coefficients of this **defined local
quadratic**. In the reference oracle, explicitly rebuild its sum over j != i,
using precisely those same coefficients. That is an exact row-deletion oracle
for the local program. Do not mistakenly recompute the denominators or fit a
different objective and demand exact equality.

A-G_i remains SPD mathematically because its prior/damping are positive.
Symmetrize before Cholesky. A failed factorization or nonfinite result is a
health failure, not permission to detach or use the full-fit residual instead.
Use FP64 subtraction, batched particle tiles of 32 and no particle-pair bank.

The direct contributions of row i are excluded from that quadratic solve.
However H6, memberships, the tangent point, robust weights, damping and Z were
constructed using the full jet. Therefore this is **not strict observation
independence, a nonlinear LOO optimum, or an independent held-out track test**.
Gradients include these contextual paths. Explicitly test that perturbing a
track can still influence its prediction through them.

On tiny synthetic examples additionally run a true nonlinear track-deletion
fit from w=0. Compare the qualitative coherence ordering and approximation gap,
but do not enforce equality between two different inference programs or rename
the local program after seeing that gap. If their relation is pathological on
well-conditioned fixtures, investigate before admission.

## 9. Support-aware feedback, readout and parameter contract

### 9.1 Shared factor encoding

Use a shared 48→64→32 SiLU/tanh encoder. Its 48 inputs are:

- 32 contextual channels: a-weighted mean of phi over eligible tracks, with
  denominator max(S,1e-6) and zero when no support.
- Sixteen scalar channels, in this fixed order:
  log(1+S), N_eff/(1+N_eff), gamma, g;
  log(1+|v|/(1 mm)), |v_T|/20 mm,
  v dot jet_direction/20 mm, |v_z|/20 mm;
  weighted means of tanh(deleted r_0/4), tanh(deleted r_z/4),
  rho(deleted r_0)/(1+rho(deleted r_0)),
  rho(deleted r_z)/(1+rho(deleted r_z));
  fractions near saturation in coordinates 0,z;
  fractions with usable error in coordinates 0,z.

Coordinate summaries average only available coordinates, with explicit zero
when empty; their fractions still refer to the same eligible charged set.
Define jet_direction from the sum of retained valid native momenta, with a
1e-9 GeV norm guard and zero dot-product feature when undefined. It is a derived
coordinate feature, not an extra jet observer or original jet-axis measurement.

Let e_k=g_k tanh(encoder(inputs_k)). The gating applies to the whole embedding,
including contextual channels. Unsupported origins must not become generic
state-only slots hidden behind a token geometry calculation.

### 9.2 Feedback into later native blocks

For every fitting-eligible particle, average the following 40-channel packet
over the four origins with its final a_ik:

- e_k (32);
- g times tanh(deleted residual/4) for two coordinates (2);
- g times rho/(1+rho) for those coordinates (2);
- g, g*N_eff/(1+N_eff), g*S/(1+S), g*gamma (4).

Unavailable-coordinate entries are zero. Append prompt and unassigned
probabilities (2) and the two coordinate-valid flags (2): total 44.
Set the entire packet to zero for non-eligible particles. Use

\[
H6'_i=H6_i+
   I_{\rm jet}\,I_i\,g_i^{\rm local}\,W_{\rm p,out}\,
        \operatorname{SiLU}(W_{\rm p,in}\,packet_i).
\]

Here g_local_i=sum_k a_ik*g_k over the four fitted origins, and I_jet is zero
for fewer than three eligible tracks. Multiplying the **whole** adapter by
g_local also gates its bias and the appended prompt/error-flag channels:
otherwise it could learn a state-only correction on completely unsupported
jets. The particle adapter is 44→64→128. Its final weight and bias start at zero.

Run native blocks 7 and 8 on H6'. Their original State-EV and attention now
receive states informed by collective tracking evidence. Do not add a second
attention/dropout calculation, replace native bias heads, change the pair stem,
or add the earlier state-conditioned-bias experiment by accident.
Neutral particles can receive **indirect** information through these native
later blocks, without being used as measured tracks.

### 9.3 Native-plus-origin classifier

After the two unchanged native class blocks, retain the native 128-channel
normalized class context and original logits. Form a 36-channel origin summary:

- sum_k e_k / 4 (32);
- eligible charged fraction among valid particles (1);
- mean prompt and unassigned probabilities over eligible tracks (2);
- sum_k g_k / 4 (1).

Concatenate with native class context (164 total), apply 164→64→10 SiLU MLP,
and add its output to native logits multiplied by

\[
 I_{\rm jet}\,[1-\prod_k(1-g_k)] .
\]

Final classifier weight/bias also start at zero. Both corrections vanish
exactly if all factors are unsupported. There is no alternate classifier that
can exploit extra capacity while ignoring all physical support gates.
The native classifier is preserved, not bypassed or retrained in a second pass.

### 9.4 Initialization and exact expected count

Build/seed the native model first. Construct all new parameters under an
isolated seed derived from seed 101 and the tracking schema, preserving native
parameter order, values, trimmer counters and global RNG. Use Xavier hidden
linears, ordinary LayerNorm initialization and small distinct seeded queries;
only final particle/classifier output layers are zero-initialized.
Do not also zero an upstream scalar gate and trap learning behind two zeros.

| New component | Parameters |
| --- | ---: |
| LN(128), 128→64→32 neural view | 10,592 |
| Six 32-channel queries; fixed priors | 192 |
| Shared factor encoder 48→64→32 | 5,216 |
| Particle adapter 44→64→128 | 11,200 |
| Logit adapter 164→64→10 | 11,210 |
| Total addition | 38,410 |
| Candidate total including native 2,327,462 | 2,365,872 |

These are analytically counted proposed parameters, not measured model results.
Implementation must assert named inventory, shapes, ownership and no aliases.
No learned fit scales, covariance estimator, coordinate seed network, route
biases or extra normalizations are hidden in this total. A necessary change
requires an explicit schema/count update and documentation.

At fresh initialization logits match native logits exactly under aligned
execution/RNG, despite the branch executing and being checked. Nonzero-head
fixtures are mandatory: zero-output parity does not test usable geometry or
gradient flow into assignments.

## 10. Symmetry, gradients, failure behavior and diagnostics

Particle permutation must permute memberships/packets, leave factors and logits
invariant up to declared reduction tolerances, and never alter support through
padding/index tie-breaking. Native training trimming/dropout needs matched RNG
or fixed trim=False for a meaningful comparison; stochastic per-call trims
are not a deterministic permutation oracle.

Permuting the four origin queries and all corresponding internal tensors must
only permute factors; the shared encoders and summed summaries preserve logits.
Prompt/unassigned have distinct semantics and are not exchangeable with origins.
There is no requirement to identify stable factor numbers across jets.

A common detector azimuth rotation of momenta **and latent coordinates** preserves
the observation equations. No learned absolute azimuth/xyz seed enters the
branch. Test geometry and summaries under that rotation, with a consistent
rotation of any injected fixture points. This is not full Lorentz equivariance,
and no operation rotates a displacement measurement into a learned rest frame.

Test derivatives through observation maps, s, all nine local updates,
memberships, local deletion, physical/support gates, contextual summaries and
both residual routes. End-to-end classification gradients must reach H6,
queries, neural view, and all eight native State-EV branches/layerwise heads
when active. At zero final heads, their upstream gradients can legitimately
start at zero; test later active heads and actual learning separately.

Use non-reentrant checkpointing around each whole three-update round, with
explicit tensor arguments and preserved RNG state. Rounds contain no stochastic
branch operations. Replay the finite solver in backward; do not read mutable
cached memberships or a last-forward vertex. Tile deleted-tangent solves
independently. Test eager/checkpointed gradients and two outstanding forwards
before either backward, including an injected exception.

Retain native pair/state cache cleanup in finally blocks. No per-event fit
objects or autograd graphs survive after the batch. Branch diagnostics are
detached aggregates and must not keep solver graphs alive.

Mandatory sampled diagnostics:

- Eligible/missing/clipped/near-saturated counts and pT-domain exclusions.
- Per-factor S, N_eff, gamma, g, prompt/unassigned fractions and membership
  entropy; fractions of all-null and nearly coincident supported factors.
- Position/domain radius, |kappa*x|, F change, step norm, damping, Cholesky
  residual/condition estimate and censor-active fractions.
- Full-fit vs deleted-tangent residual gap and bounded packet ranges.
- Residual-output/native-logit norms, query/view/adapter gradient norms,
  GradScaler skips, allocated/reserved/host memory and rolling throughput.

Do not save per-track origins, all memberships, Jacobians or event dumps during
full training. A sampled diagnostic cadence of 1,000 attempts is adequate;
health flags run every attempt. Bad physics-domain arithmetic, invalid masks,
nonfinite intermediates or failed solves block optimization and admission.
They are not turned into an ordinary AMP overflow or a silent native-only
fallback. Legitimately unsupported jets get the explicit zero correction.

## 11. Independent oracles and correctness admission

Tests must be independent implementations, not two imports of the same helper.
Use synthetic mathematical fixtures and permitted training/validation streams;
independent test data remains sealed.

### 11.1 Geometry and preprocessing oracles

1. A scalar FP64 circle/helix reference: construct a known vertex, charge,
   curvature and perigee direction, solve its trajectory/perigee with a separately
   written numerical closest-approach reference, then compare D0/DZ and tanh.
   Include signed charges/field, z, both hemispheres, branch-cut angles and
   zero-field limits. Do not generate fixtures with production prediction code.
2. A straight-line reference built from explicit closest transverse approach,
   not the derived matrix alone. Confirm displacement along a track leaves its
   line measurements unchanged when curvature is zero.
3. Pinned source-derived fixtures and preprocessing checks that expose the
   chosen map's agreement and disagreement with the examined source versions.
   Cross-version disagreement is reported sensitivity, not a failed equality
   gate against an unknown producer. A compiled historical producer-chain
   fixture would support stronger physical claims but is not required for
   classifier admission. Never label a Python transcription as that execution.
4. Analytic Jacobians vs autograd and central differences; asinc switch and
   small-curvature rationalization, C2 censor joins and coordinates near the
   allowed domain edge.
5. Synthetic native preprocessing: signs, mm scale, errors below/at/above bounds,
   tanh near/at saturation, NaN-repair accounting and feature channel alignment.
   Verify no atanh or error-based raw measurement recovery in production.
6. Prompt, sparse-charged, all-neutral, one-coordinate-missing, zero-pT,
   all-parallel, nearly parallel, duplicate, wrapped-padding and empty-factor
   cases. An all-masked public jet is invalid; a nonempty all-neutral jet is not.

### 11.2 Fit and inference oracles

- Rebuild every local normal equation with explicit track/coordinate loops.
  Compare dense scalar solve to the batched Cholesky result and its residual.
- Autodifferentiate an independent finite nine-step implementation, including
  memberships and weights. Compare values and gradients, not only final F.
- For deletion, explicitly reconstruct other-track terms at the same final
  tangent point/coefficient set. Cover two-coordinate rank deletion, absent
  rows, tiny membership, prior-dominated and ill-conditioned systems.
- On a few well-conditioned small examples, compare with a separately optimized
  bounded nonlinear objective as a **converged reference**, not an equality
  oracle for the deliberately finite algorithm. Report objective and position
  differences plus iteration histories; no implicit gradient substitution.
- Test true nonlinear track deletion separately and document its difference
  from the defined local deletion program.
- Central-difference directional gradients through memberships, positions and
  the neural summaries under nonzero heads; a gradient of the scalar fit cost
  alone is not sufficient.

Predeclare mixed absolute/relative bounds before RC execution. Initial bounds:
ordinary well-conditioned FP64 geometry/program values atol 1e-9, rtol 1e-8;
FP64 gradients atol 1e-8, rtol 1e-6, with step-size convergence checks for finite
differences. Structural counters/masks/support exclusions are exact.
At censor kinks, eligibility/domain boundaries or zero-support transitions,
test one-sided behavior and finite continuity instead of demanding a nonexistent
two-sided derivative. Conditioned adversarial cases retain finite/domain/solve
checks; any looser value bound needs a documented conditioning-derived envelope,
not an unreviewed post-failure tolerance increase.

### 11.3 Mechanism-collision fixtures

Construct several jets with identical individual displacement magnitudes/error
histograms and matched simple summaries, but direction-displacement associations
that respectively support or contradict a common origin. The physical branch
must produce different compatibility evidence while the geometry-off reference
cannot exploit a changed histogram.

Also include two simultaneous compatible origins, a prompt-plus-displaced
mixture, a heavy outlier and a lone highly displaced track. Do not require that
every compatible factor be classified signal or that four factors always form.
With sufficiently many well-conditioned noiseless tracks from a within-domain
origin, the finite program must improve compatibility over a forced prompt
point and have the correct qualitative coherent/incoherent ordering.
Choose fixtures and expected margins independently of network training.

### 11.4 Integrated model tests

Require zero-output native identity with aligned fresh native states/RNG,
unchanged parameter inventory, exactly one native attention/dropout call per
block, preserved pair/trimmer order, and active-head eager/checkpoint parity.

For active FP32 packet/model comparisons start with atol 2e-5, rtol 2e-4 for
outputs, atol 2e-4, rtol 1e-3 for gradients. Native AMP full-model comparisons
may use atol/rtol 2e-3 for logits and atol 1e-3, rtol 1e-2 for gradients against
the same execution reference; the physical core remains at FP64 tolerances.
Record worst paths and absolute errors, not just boolean allclose.

Verify actual observed dtypes, graph coverage, permutation tests, slot exchange,
multi-forward lifetimes, no parameter/state mutation in eval, and no across-jet
dependence beyond native BatchNorm behavior. FP32 evaluation of each jet must
not depend on the other jets in its batch.

A sixteen-successful-update finite learning smoke with active geometry checks
must populate Ranger/Lookahead/scaler state and change queries/view weights
after zero-head startup. This tests trainability, **not future generalization**.
Do not require a performance gain on benchmark validation as an admission gate.

## 12. Distinctness, prior art and research claims

[NDIVE: Differentiable Vertex Fitting for Jet Flavour Tagging](https://arxiv.org/pdf/2310.12804)
already integrates differentiable weighted vertex fitting and track
extrapolation into transformer flavour tagging. It uses perigee parameters
and covariance information; its demonstrated dataset includes diagonal
covariances. Its standalone vertex objective uses true vertex positions,
and its flavour-tagging system includes track-origin and pair-compatibility
auxiliary supervision. This candidate does not reproduce that measurement,
supervision or precision regime. We use a finite compatibility program rather
than claiming its implicit differentiated optimum.

[Secondary Vertex Reconstruction with MaskFormers](https://arxiv.org/html/2312.12272v3)
already learns multiple vertex queries/masks and combines vertex representations
with flavour classification, using supervised vertex classes, assignments and
properties. Multiple soft factors plus a null route are not by themselves new.

The potential contribution is an input- and numerically verified **restricted-input,
classification-only collective displacement-compatibility pathway** in a strong
general jet classifier, with processed-space censor handling, support/conditioning
and a mechanism-specific ablation. Differentiable vertex fitting, robust
fitting, soft assignment and local observation deletion are established ideas.
A claim of novelty needs a broader literature check at paper-writing time and
evidence that the declared geometric inductive bias, not merely extra capacity,
provides the benefit. Without producer certification or truth measurements,
do not turn a classification gain into a claim of accurate vertex recovery.

Differences from our existing proposals:

- [Adaptive regression](PER_JET_ADAPTIVE_REGRESSION_PLAN.md) predicts learned
  views with a per-jet operator and PRESS-style innovations. Here observation
  coordinates are fixed measured tracking channels with a declared trajectory
  map and a spatial common-origin compatibility hypothesis. Local deletion is shared
  statistical machinery, not the source of distinct physical capability.
- [Decay combinations](DECAY_HYPOTHESIS_COMBINATIONS_PLAN.md) evaluate momentum
  composites/configurations, not displacement compatibility.
- [Shower grammar](LATENT_SHOWER_GRAMMAR_PLAN.md) marginalizes latent assignments
  on a fixed momentum-clustering scaffold; its ancestry is not track origin.
- Selected tree relations encode a clustering relation, not a reconstructed
  spatial vertex. Class queries and learned modes do not fit this geometry.
- No success/failure of those mechanisms is inferred from incomplete runs,
  preliminary curves or engineering errors. No independent-test improvement
  of this candidate has been observed.

## 13. Decisive ablations and failure interpretation

The default pipeline submits **only the candidate**. Additional full trainings
below are research recommendations requiring separate authorization:

1. **Geometry-free grouping control:** retain the same view, six routes,
   encoders, output capacity and native schedule, but replace the physical
   residual/location/conditioning packet with an explicitly specified
   state-only grouping reference. Preserve charged support and comparable
   bounded routing. This tests collective geometry against extra slots/capacity;
   it is not an equivalent implementation of the candidate.
2. **Direction-association control:** keep native inputs/backbone untouched,
   but scramble only the branch's direction-to-IP association within eligible
   tracks, using a frozen per-jet permutation policy. This is deliberately
   unphysical and tests the specific association, not a new competitive model.
3. **Independent-track control:** prompt-referenced IP evidence with the same
   packet/head capacity but no shared fitted point.
4. **In-sample vs deleted-tangent packet:** distinguish fit support from
   self-fitting innovations; keep all other inference fixed.
5. **Straight vs curvature-aware observation map**, as two explicitly declared
   model assumptions with identical parameters and independent mathematical
   checks. Neither requires a historical tag. Quantify numerical and
   classification effects rather than assume curvature explains any gain or
   that the better classifier identifies the true producer convention.
6. Four vs two factors and no post-H6 feedback are secondary mechanism questions,
   not an initial hyperparameter sweep.

A final single-seed gain is suggestive, not a complete research conclusion.
Use matched schedules/inputs/checkpoint selection and compatible hardware
controls, not runtime-identical claims about old two-A100 SyncBatchNorm runs.
Quantify class-wise changes and counting uncertainty; further seeds and
mechanism controls need authorization.

Main failure possibilities: mismatch between the declared map and actual inputs;
erased tracking precision;
near-collinear boosted tracks; too little charged support; multiple physical
origins within a coarse factor; class-only assignment collapse; fit priors or
gates suppressing useful evidence; local-deletion bias; and kernel/replay
overhead outweighing the small parameter addition. A healthy implementation
with no classification gain is a legitimate negative scientific result.
A failed required input/math audit or NaN-producing solver is an implementation/
admission problem, not evidence against collective tracking physics. Documented
unknown producer identity is neither that kind of failure nor a classification
result.

## 14. Repository integration and implementation sequence

Create an independent package part_ev_origin_tracking with these responsibilities:

| Planned module | Contract |
| --- | --- |
| config.py | Immutable science, analytic count, precision, schedule, parity and resource policy. |
| measurement_audit.py | Native input checks, declared observation-model identity, signed fixtures, required failures and a separate nonblocking provenance ledger. |
| geometry.py | Mask-safe FP64 observation map, analytic Jacobians, saturation/error-space residuals. |
| fitting.py | Three rounds/nine updates, support information and tiled deleted-tangent solve. |
| head.py | Six routes, factor encoder, particle/global packets; no class-label argument. |
| model.py | Source-pinned native forward with exactly one post-H6 insertion and native-plus-residual logits. |
| oracle.py / verification.py | Independent scalar geometry, finite-program/deletion/gradient/model tests. |
| runtime.py / restart.py | Native Ranger/scaler/streams, full state and restart evidence. |
| retention.py / engine.py | Transactional validation, bounded artifacts, train/evaluate/report execution. |
| benchmark.py / evidence.py | Raw measurements and independent admission reconstruction. |
| protocol.py / submission.py / status.py | Authority, snapshots, storage, idempotent dispatch and read-only status. |
| README.md | Commands, declared assumptions, actual admission prerequisites, physical-claim limits and observed remote evidence only. |

Controller scripts: scripts/run_part_ev_origin_tracking.py and
scripts/submit_part_ev_origin_tracking.py; wrappers:
sbatch/run_part_ev_origin_tracking.sh and sbatch/submit_part_ev_origin_tracking.sh.
These responsibilities are the contract; the linked implementation and tests
provide verification, not this MD by itself.

Use the current
[class-template lifecycle](../part_ev_class_template/README.md),
[restart code](../part_ev_class_template/restart.py) and
[transaction/retention code](../part_ev_class_template/retention.py) as reviewed
engineering references, not as unquestioned proof of correctness.
Reuse unchanged fullscale model/data/checkpoint/metric helpers where appropriate.
Do not import an entire old campaign authority or require its checkpoint/output.

Implementation order:

1. Freeze the declared model, input contract and independent measurement
   fixtures. Separate blocking classifier failures from nonblocking historical
   unknowns in every audit/summary/dispatch path. Add regressions proving a
   missing tag can pass with complete classifier evidence, while missing
   actual input/oracle evidence still fails. Do not require an external
   certificate or a manual provenance waiver before a GPU model.
2. Implement FP64 geometry/residuals and scalar/differential oracles.
3. Implement finite fitting/deletion and independent finite-program gradients.
4. Implement fixed-shape neural packets and masked support; assert parameter count.
5. Integrate after block 6 with native initialization, attention, RNG/cache parity.
6. Implement complete Ranger/cursor state, exact serialization, bounded trajectory
   trials, real-stream replay and validation crash transactions.
7. Implement authenticated benchmark evidence and fail-closed admission.
8. Implement pipeline submission with an initially queued dependent dispatcher;
   use a mocked scheduler for every idempotence/partial-submission scenario.
9. Run local CPU tests/source snapshots/shell parsing, then report GPU-only gaps.
   Queue readiness is not admitted production or demonstrated scientific utility.

Never patch the native/source files in place to make the candidate work.
Native source/Weaver drift must raise an explanatory identity failure.
Create a fresh independently frozen output if implementation changes after an
old benchmark; do not edit that benchmark's snapshot to retrofit evidence.

## 15. Complete restart and transactional progress

### 15.1 What a complete checkpoint contains

- Model parameters and buffers, route queries, normalization buffers and native
  BatchNorm/trimmer state; full parameter inventory and module train/eval modes.
- RAdam moments, step counters and required cached optimizer state.
- Lookahead slow weights for every parameter, counter and synchronization phase.
  An ordinary optimizer state_dict alone is not presumed to include these.
- GradScaler scale/growth/backoff state and actual overflow/skipped-update counts.
- Attempt, successful optimizer and Lookahead update counters, exact learning
  rate/scheduler position and fixed complete recipe.
- Python, NumPy, Torch CPU and all CUDA RNG states, native trimming counters,
  private data-loader generators and loader/dataset state needed for replay.
- Exact consumed train/validation batch cursors, input-file/entry order/identity,
  worker/fetch policy, stream seeds and validation subphase.
- Committed validation references/selection, best accuracy and tie policy,
  selected weight hashes, completion state and active checkpoint transaction.
- Frozen science/source/environment/input/measurement-audit/runtime identities.

Do not save ephemeral per-jet w/a/J or a geometry cache: they are deterministic
forward intermediates for the next batch, not recurrent model memory.
Physical constants and numeric policy are serialized configuration and must
match at restore.

Periodic restart every 1,000 attempted updates, around validation transactions,
on a handled termination signal and at completion. Retain the latest two
committed complete restart states plus at most one transactional temporary.
Best classifier weights are separate; **never resume training from best weights
instead of the most recent complete training state**.

### 15.2 Restore, replay and transaction ordering

Instantiate model/optimizer/loader under controlled initialization, verify
authority and inventory, restore the payload, replay only data loading to the
saved consumed cursors, and restore saved model/global/private RNG/modes at the
correct boundary. Replay must not execute model forwards, update BatchNorm,
consume native dropout/trimmer randomness, advance the optimizer or count
replayed data as new training. Include worker prefetch/private-generator effects
in the actual replay proof; a scalar consumed-batch count is not proof.

Before check j at attempt 20,000*j, commit a pre-validation full state including
the validation start cursor. Accumulate exactly 1,280,000 validation events.
Write metrics and any candidate selected-weight payload to temporary owned
paths, fsync/atomically publish them, then publish the single authoritative
index linking the checkpoint, check, cursors and selected weight.

Crash injection before/after each publication boundary must yield either the
old complete transaction or the new one, never a half-selected checkpoint.
Retry interrupted validation from its saved start and restored modes/RNG;
do not double-count a check, silently skip an incomplete check, or mutate the
already committed best choice. Use the first check on an accuracy tie.

Train completion requires attempt 1,000,000, all fifty complete checks, valid
final/best-weight identities and a complete checkpoint. An exit code zero by
itself is not completion. Evaluation must independently require that marker.

One long production allocation is intended, not chained three-day segments.
A pre-walltime margin must save complete state and terminate nonzero if the
budget is incomplete. A timeout cannot release afterok evaluation. A future
explicitly reviewed resume may use the same frozen authority after all prior
writers are confirmed terminal; no duplicate concurrent writer or hidden
automatic replacement job.

### 15.3 Exactness and numerical trajectory tests are different

Require bitwise equality of every serialized tensor/buffer, optimizer moment,
Lookahead tensor, scaler/RNG state, counters, modes and cursor **immediately
after disk restoration**. Check payload/hash/index identity exactly.
Numerical tolerance must never excuse a missing optimizer component.

Then separately compare uninterrupted-repeat, save/load continuation and
data-replay continuation on the same admitted GH200 runtime. Use populated
Lookahead state across more than one six-update cycle, nonzero residual heads,
an actual validation boundary, training/eval mode changes and an actual AMP
overflow/skip fixture. Shortened diagnostic boundaries are explicitly probes,
not counted production checks.

Start with the established bounded trajectory policy:

\[
 |x_{\rm trial}-x_{\rm reference}|
 \le \min(10^{-4},\,10^{-5}+10^{-4}|x_{\rm reference}|).
\]

Apply it to floating full-state components, including optimizer/slow weights.
Counters, successful/skip schedules, data hashes and RNG states remain exact.
For losses separately require
absolute difference <=2e-4 and <=1e-4+1e-5*|reference loss|.
Record worst paths, maximum normalized error and first divergence for every
trial. These are short numerical consistency bounds, not a guarantee of
bit-identical million-step GPU trajectories.

Compare two uninterrupted repetitions as well as restored runs to distinguish
kernel/reduction variation from restoration-specific error. Do not loosen the
gate solely because a diagnostic job completed. Missing actual ROOT replay/model
continuation evidence leaves restart admission false.

## 16. Bounded persistent storage and concurrency

Own only a new output under checkpoints/part_ev_origin_tracking/<unique_id>.
No symlink/path escape, broad cache deletion, edits to another snapshot or
cleanup of another campaign. Perform atomic same-filesystem publication.
Prune only unreferenced, hash-verified **owned** generations after the new
index is durable.

Bounds for P=2,365,872:

- Full state provision: 24P+16 MiB each; up to three including temporary.
- Selected/latest deployment weights and transactional references: conservative
  four payloads of 8P+2 MiB; actual duplication must stay inside that envelope.
- Evaluation: at most one finite prediction set for five million validation
  events, <=48 bytes/event including logits/label overhead; delete/reuse only
  owned stale chunks after authenticated successful replacement.
- Diagnostics/rolling logs <=256 MiB, metadata <=64 MiB.
- Disposable benchmark artifacts <=2 GiB total; no train/validation dataset
  cache, per-check predictions or per-jet geometry archive.
- Dependency-complete source/provenance snapshot <=256 MiB.

A conservative requested free-space budget is

\[
 4(8P+2\,{\rm MiB})+
 3(24P+16\,{\rm MiB})+
 5{,}000{,}000(48\,{\rm bytes})+
 256\,{\rm MiB}+64\,{\rm MiB}+
 2\,{\rm GiB}+256\,{\rm MiB}+4\,{\rm GiB}
 \simeq 7.07\,{\rm GiB}.
\]

The 4 GiB is an operating reserve, not a new dataset copy. Measure actual
restart/weight/prediction bytes in the benchmark; a bound breach blocks admission
until the manifest/budget is explicitly corrected, not by deleting user data.

Admission/dispatch check current free space against this campaign's remaining
owned requirement plus reserve, crediting only authenticated existing owned
artifacts. List other campaigns' speculative reservations as advisory; do not
recreate the earlier overly restrictive aggregation of every stale reservation.
Actual free space still matters. Warn that other active jobs can consume it;
recheck at periodic writes and before large evaluation publications. Insufficient
space saves a safe state when possible and fails closed, never deletes an env.

Exactly one production writer and one submission authority for this output.
A per-output filesystem lock, scheduler identity and intent journal prevent
two dispatchers/resumes racing. There is no cross-campaign concurrency cap or
cancellation policy imposed on existing SPORC/Tigris jobs.

## 17. Honest GH200 compute and benchmark contract

### 17.1 Cost accounting before measurement

The new solver scales as O(B*K*N*T*d^2) reductions plus O(B*K*T*d^3) solves,
with T=9 and d=3, and O(B*K*N*d^3) final local-deletion solves. There is no
O(N^3) constituent tensor or exhaustive vertex assignment enumeration.

At B=512,N=128,K=4:

- Nine updates involve 18,432 small 3×3 factorizations.
- Final track deletion involves 262,144 further 3×3 solves, executed in
  particle tiles rather than serialized per-track Python calls.
- One full residual bank is 4 MiB FP64 and one full Jacobian bank is 12 MiB.
  A 32-particle deletion matrix tile is 4.5 MiB, before RHS/workspace/backward.
- Training retains/recomputes nonlinear geometry, Jacobians, reductions and
  solve derivatives. Nine forward passes are not the full backward cost.
  FP64 square roots/asinc and many small kernel launches may dominate the
  apparent arithmetic. Small parameter count is not a throughput prediction.
- Native State-EV attention/pair banks and the loader still dominate some
  memory/runtime regimes. Do not report branch-buffer sizes as whole-model peak.

Profile route projections, geometry/residuals, each fit round, local-deletion
tiles, packet encoding/feedback, native backbone, loss/backward/optimizer, loader
wait, checkpoint I/O and validation. List operator coverage and uncounted
transcendental/reduction/solve work; matrix-multiply FLOPs alone are incomplete.

### 17.2 Allocations and required evidence

Use the existing Tigris interpreter
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python without changing
the environment.

| Phase | Proposed initial resources / walltime |
| --- | --- |
| Preparation/audit | CPU only, 8 CPUs, 64 GiB host RAM, 2 h |
| Benchmark | One GH200, 12 CPUs, 128 GiB host RAM, 5 h 30 min; internal work ceiling 5 h |
| Summary/admission | CPU only, 2 CPUs, 4 GiB, 15 min |
| Dependent dispatch | CPU only, 2 CPUs, 4 GiB, 30 min |
| Candidate train/evaluate | One GH200, 12 CPUs, 128 GiB; measured walltimes |
| Report | CPU only, 2 CPUs, 8 GiB, 1 h |

Read live partition/account/QoS constraints and actual CUDA device/memory.
A generic GPU or different architecture is not interchangeable admission.
Use workers=2, threads=4, local/global batch=512, native single-rank BatchNorm.
No new RC package installs or environment edits.

Required benchmark phases:

1. Authenticate the native input/declared-model audit and rerun synthetic
   observation/core oracles on the actual runtime. A missing historical tag
   or uncertified dataset geometry is a disclosed assumption, not a failure.
2. Active nonzero-head complete forward/backward and sixteen-successful-update
   learning smoke, all gradient/health gates and observed precision.
3. Exact disk restoration, repeated and resumed bounded trajectories, actual
   ROOT stream replay **with model continuation**, validation crash transactions
   and optimizer-skip accounting.
4. Short disposable native and candidate timing arms, each 20 warmup plus
   4,200 measured real-stream attempts. Use four 1,000-attempt windows plus 200;
   separately record all window walltimes and data throughput. Start production
   fresh; these are not additional full control trainings.
5. Full N=128,B=512 stress with backward and active outputs; supported,
   near-parallel, mixed missingness and near-saturated measurement fixtures.
   Exercise all candidate paths, not just g=0 fast cases.
6. At least 128,000 streaming validation events through complete FP32 network/
   FP64 solver inference and actual metrics; native batch policy unchanged.
7. A finite real validation-file probe of 100,000 events, prediction write/read,
   and synthetic five-million-event metric memory/time probe. Synthetic metrics
   measure systems cost, not classification performance. No independent test.
8. Actual full-state/selected-weight writes, read/restore times and serialized
   sizes, with optimizer/Lookahead populated.
9. Fixed128 inference throughput and batch-one latency, full allocated/reserved
   GPU peak and host RSS, plus window-to-window post-backward memory stability.

Keep peak allocated/reserved below 90% of measured GPU memory and host peak below
90% of requested/observed host allowance. Post-backward allocated-memory growth
between first/last steady windows must be <=64 MiB. Require finite derived
quantities/gradients, no domain/factorization failures and measured AMP-skip
fraction <=5%. Unsupported-jet rates are reported, not hidden as successful
geometry coverage.

An incomplete 5 h benchmark records missing evidence and does not authorize
production. Request a reviewed longer benchmark only if platform limits permit.
Do not cut fit rounds, remove deletion, lower batch/retention or declare g=0
fallback timing representative to fit the window.

### 17.3 Runtime-derived production requests

Use the slowest measured real-stream candidate attempt window, not the best
synthetic iteration or native speed. Project

\[
 T_{\rm train}=1.30[
 10^6\,t_{\rm attempt,slow}
 +500\,T_{\rm val,128k}
 +1102\,T_{\rm restart-write}
 +51\,T_{\rm selected-write}
 +T_{\rm startup}].
\]

The 500 validation units represent fifty 1.28M-event checks. The conservative
1,102 restart writes include periodic/transactional/completion allowance.
Account for the largest observed populated-state write, not empty optimizer
serialization. Round requested hours upward.

Project full-5M validation evaluation from the slower applicable finite-file
and streaming inference rates, plus fifty file writes/reads, selected-weight
loading, full-population metrics and startup, with the same 30% margin.
Bound memory for global metrics rather than average file metrics.

Do not invent a numeric train duration before measurement. Review ceilings of
480 h for training and 24 h for evaluation **and** live platform/account limits.
If either measured recommendation exceeds a ceiling or a maintenance reservation
makes the allocation infeasible, admission refuses the long-run request and
reports the reason. Never clamp a 23-day estimate to a 20-day request or silently
change the method to make it fit. Changing precision, fit rounds, batch,
measurement model or splitting strategy requires a new reviewed decision.

Queue gaps, later maintenance, future data replay and unmeasured long-run stalls
remain explicit exclusions; a 30% margin is not a completion guarantee.

## 18. Automatic pipeline, admission authority and dispatch safety

### 18.1 Initial queue graph

The reviewed initial submission queues all four jobs immediately:

~~~text
prepare/audit --afterok--> benchmark --afterany--> summary/admission
                                                   |
                                                 afterok
                                                   v
                                               dispatch
                                                   |
                                  reauthenticate raw evidence
                                                   |
                                            one candidate train
                                                   |
                                                 afterok
                                                   v
                                                evaluate
                                                   |
                                                 afterok
                                                   v
                                                 report
~~~

Summary runs after any benchmark termination to explain failures, but exits
nonzero unless **all** evidence passes. Handle invalid upstream dependencies
explicitly so cancelled/never-started benchmarks cannot strand a misleading
successful summary. Dispatch is already queued; no second manual command is
needed after a legitimate pass.

A required input-contract or declared-model audit failure in preparation
prevents GPU admission and any production. Nonblocking provenance unknowns
remain visible but do not fail that audit. A green benchmark job with missing
required audit, restart or metrics evidence still fails summary and dispatch.
Neither a human-edited passed field, a zero exit, nor --reviewed overrides
substantive gates. Conversely, dispatch must not add a historical-source
certification gate removed by Section 3.

### 18.2 Authentication and admission content

Freeze dependency-complete source, YAML, audit/provenance fixtures, source
inventory hashes, installed runtime/source identity, launch parameters and
science schema. Copy only required source/dependencies, not datasets, existing
checkpoints or enormous working directories. Include module files dynamically
loaded through native wrappers and their __init__ files. Prevent local checkout,
user-site or stale PYTHONPATH imports from overriding the snapshot.

Raw benchmark evidence must carry:

- Source/science/recipe/parameter/audit/runtime/input identities and exact
  tested policy/dtype settings.
- The declared observation-model identifier, nonblocking provenance unknowns
  and explicit uncertified-geometry status; no fabricated producer identity.
- Every oracle, active gradient/model check, numerical/domain/solver summary,
  support/exclusion stratum and worst-path result.
- Exact restoration and separately bounded trajectory/stream/validation
  transaction evidence, including actual successful/skip schedule.
- Timed complete windows, stress/validation/finite-reader/metric probes,
  allocator/host peaks, serialized bytes and I/O.
- Missing/error lists; raw unrounded recommendations and the policy used to
  derive them; job identity/state verification.

Summary and dispatch independently recompute recommendations and pass/fail from
raw evidence. They rehash referenced payloads and reject missing, changed,
stale/incompatible or benchmark-native-only evidence. Audit and runtime evidence
must refer to the candidate actually benchmarked. Hashes provide integrity,
not truth of provenance. Independent fixtures verify our declared program;
historical source attestation is optional evidence for stronger physical
claims, not a classifier-admission requirement. Neither an empty unknown list
nor dataset_geometry_certified=true is required.

After an audited benchmark, dispatch rechecks current free space, source/audit/
environment identity, actual Slurm limits, pending/running writer state and
whether any prior production chain has already been submitted. Refuse
cross-output/moved-authority reuse.

### 18.3 Idempotence and scheduler failures

Under a per-output lock, write a durable submission intent before each sbatch,
store returned IDs after each acknowledgement, and record exact dependencies.
A duplicate dispatcher with a complete valid journal returns existing IDs,
never creates a second candidate.

If sbatch may have succeeded but its acknowledgement was lost, query Slurm by
the unique campaign/phase identifier and reconcile it. An unresolved result
is an unknown-submission blocker, not a reason to retry blindly. Recover known
partial train/evaluate/report submission without submitting train twice.
Do not cancel unrelated jobs or enqueue a full control as error recovery.

Tests must mock no submission, lost stdout, partial phase success, repeated
dispatch, changed audit/model assumption, source drift, insufficient storage,
account/time-limit failure, moved/symlink output, live prior writer and missing
raw gates. Explicitly test complete valid evidence with unknown historical tag
and dataset_geometry_certified=false: it must be admissible, without a special
force/waiver flag. Removing an actual required oracle must still fail.

A benchmark-only mode intentionally omits the dispatch job. A manual dispatch
mode is a reviewed recovery convenience, not the default workflow.

### 18.4 Implemented CLI contract and fresh pipeline

The implementation provides plan, pipeline, benchmark, review, status, dispatch
and explicit resume modes. After committing/pushing and pulling the revised
code on Tigris, the normal reviewed pipeline call is:

~~~bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  ORIGIN_ROOT="$PWD/checkpoints/part_ev_origin_tracking/origin_$(date -u +%Y%m%dT%H%M%SZ)"
  # Preparation creates the input/model audit; no external producer certificate.

  bash sbatch/submit_part_ev_origin_tracking.sh \
    --mode plan --platform tigris \
    --output "$ORIGIN_ROOT"

  bash sbatch/submit_part_ev_origin_tracking.sh \
    --mode pipeline --platform tigris \
    --output "$ORIGIN_ROOT" --reviewed
)
~~~

Plan/review/status must be read-only and must not construct a mutable campaign,
load model checkpoint payloads or contact test data. Plan explains the fixed
model assumptions and actual input/benchmark prerequisites, without requiring
a tag or certificate to propose resources. Pipeline creates only its new
snapshot/output; workers use frozen source. Existing queued jobs keep their old
snapshots after later pulls.

Status shows attempts/1M, committed checks/50, latest log age and percentage
from the last committed 20k boundary toward the next. A training boundary reached
does not mean validation has finished; no fabricated live validation percentage.
Expose input/model audit, nonblocking provenance status, benchmark, admission
and dispatch states separately. An uncertified producer is not displayed as a
failed classifier benchmark.

The revised positive/negative admission and controller tests exercise this
interface. Submission refuses uncommitted relevant source and freezes a new
dependency-complete output. No jobs are submitted by updating this document
or running those tests. Actual GH200 behavior, measured feasibility and native
dataset-quality evidence remain remote admission gates, not local test claims.

## 19. Evaluation boundaries, reporting and definition of done

Accuracy-based selection remains highest training-time validation accuracy,
first tie. Do not choose another checkpoint separately for each rejection.
Evaluate the selected weights once over the finite five-million-event validation
population with complete sample accounting, no duplicate replay chunks and
authenticated model/source/science/audit identities.

Report global accuracy, loss, macro AUC OVO (and separately labelled OVR),
per-class accuracy/confusion and class-wise QCD rejection using the native
signal-vs-QCD log-odds convention. Preserve the existing working points:
30%/50% for ordinary signal classes, 99% for Hqql and 99.5% for Tbl.
Report achieved signal efficiencies, QCD/signal counts and counting intervals.
Zero QCD survivors do not establish a finite measured infinite rejection.

Report measurement exclusions/support, collapse/conditioning, fit/packet norms,
runtime, peak memory, actual storage and comparison caveats alongside accuracy.
Name the declared map and state that historical producer identity and exact
physical correspondence remain unverified. An improved classifier would show
usefulness of this pathway, not identify which Delphes version made the data.
No inferred truth-vertex resolution, fitted-origin efficiency or calibrated
chi-square p-value may appear without appropriate separate measurements and
supervision. The per-jet points are latent compatibility factors.

Do not open independent test files in preparation, benchmarking, training
selection, admission or validation reporting. No model/threshold/tolerance choice
is tuned on test data. Independent-test evaluation is a later separately
authorized locked-protocol action, including clear threshold-selection policy.
Validation improvements alone do not establish the requested final test gain.

Before calling the future implementation queue-ready, require:

- This one concrete design implemented, not a state-only clustering substitute.
- A fixed, source-motivated observation-model contract and complete required
  input audit; honest separate physical-provenance unknowns, with no passing
  placeholder checks. No exact tag, private archive, author response or
  compiled historical producer reproduction is required.
- Independent geometry/program/deletion/gradient tests and active model tests.
- Verified complete restart/storage/transaction and submission contracts.
- Dependency-complete frozen snapshots, environment identity and untouched
  existing campaigns; no hidden extra production controls.
- Local verification reported honestly, with remote-only GH200 behavior still
  marked unverified until measured.
- Initial automatic dispatch job demonstrated with a mocked scheduler, then
  admitted only by authenticated remote evidence.

**Bottom line:** run the full classifier experiment with a declared geometric
inductive bias, not a claim of certified vertex reconstruction or a guaranteed
gain. Historical provenance uncertainty remains real and disclosed, but is
not a dependency to wait for. Required mathematical, input, restart, resource
and runtime evidence still determines whether production is admitted.
