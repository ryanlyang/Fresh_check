# Sparse-code implementation decisions

The scientific plan is unchanged. User instructions supersede its allocation segmentation option: the initial production chain contains exactly one benchmark-sized training job; actual live limits can reject it. Optional explicitly supplied aggregate budgets are honored; there is no inherited default resource ceiling. Recovery after unexpected interruption is reviewed, complete-state and separately journaled.

Only particle FFN computation is replaced. The actual native ParticleTransformer.forward, pair padded BN population, layerwise attention/State cache lifecycle, embedding and class blocks remain native. Atom parameters transplant native fc1 weights without new random draws; native State outputs retain zero initialization. Tagged nonzero clones test upstream State routes and never initialize production.

The new package adapts operational patterns from the existing axial controller without importing or editing that architecture/campaign. Native13-BN health,293-tensor/467-unit gradients, raw coding witnesses, eight-GiB proof limits and single-allocation scheduling replace architecture-specific assumptions. Required proofs are retained; bounded duplicate I/O copies may be retired only after authenticated raw states exist.

The native YAML contract hash is the Windows CRLF encoding; its exact LF Git blob has a separately verified hash. Both exact encodings are recognized, changes to content still fail, and prepared campaigns remain bound to their actual frozen bytes. No YAML rewriting or semantic-equivalence relaxation occurs.

Sampled coding health stores the first8 valid constituents of the first2 jets per block, raw dictionary/threshold/step witnesses and raw preactivations/operations. Immediate restoration is exact. Later paired t1/t2 and parameter witnesses use the original capped trajectory tolerance; each trajectory's other operands, ReLU activity and native cast are independently reconstructed. Cast ulps are not substituted for the preactivation bound. Full-batch occupancy is separately logged as descriptive data and never changes the objective, LR, checkpoint selection or training budget.

Local verification is in progress. No remote job/admission or scientific performance claim is made.
