# Full-neural ridge: derivation and implementation walkthrough

This is an educational explanation and proposed implementation contract for Amendment 2, not a new scientific fit. Existing code references are `src/neuroshift/v3/residual.py: TrialRidge, solve_spd`, `benchmarks/neurobench/v3/gate3c_a1_models.py: fit_source, feature_families, priors`, and `gate3c_a1_eval.py: run_case`. Those A1 files remain frozen. Any approved A2 runner must be additive.

## 1. What information enters the decoder?

A raw observation has 192 neural channels. The existing causal filter and previous-completed-block centering produce a row x_t of length 192. The previous block mean is available before the current block; the current block's final mean is not. The same centering is used for the accepted base map v_t = x_t W0, where W0 has 192 rows and two output columns. x is already centered by the accepted temporal pipeline. The separate mu below is an additional frozen source-feature mean, not a current-session mean learned using future bins.

An affine output correction sees only [v_x,v_y,1]. Once x has been compressed to two outputs, changes of x in the nullspace of W0 cannot change this learner's input. A rank-two residual exposes two more source PCA coordinates. Full-neural learning retains all 192 standardized coordinates plus an intercept:

\[
\xi_t=[(x_t-\mu)D^{-1},\ 1]\in\mathbb R^{1\times193},\qquad
\hat y_t=v_t+\xi_t C,\quad C\in\mathbb R^{193\times2}.
\]

D is the positive diagonal scale frozen from the three source dates. It balances channel units; it does not identify a participant's intention. No new temporal lags, neural representation, rectification or output unit-normalization is added.

In A1, `feature_families` builds this `full` matrix, `priors` supplies `full_source` and 193 penalty entries of 10, and `run_case` adds v back to the residual prediction. `TrialRidge.observe(..., base=v)` subtracts v from paid targets before accumulating the cross-product. Omitting that subtraction or adding v twice would implement a different decoder.

## 2. Source prior and paid labels

Write E_q = Y_q−V_q for paid trial q, with Xi_q containing only its n_q valid target bins. The prior C_s is the exact previously fitted source residual map. Its original source objective was the date/trial/bin-weighted residual mean squared error plus 10||C||², without division by noise variance. It used three source dates and the accepted W0. A2 reuses its serialized coefficients and the original label costs; it does not refit this objective.

Current-session learning instead solves

\[
J_k(C)=\lambda\|C-C_s\|_F^2+
\sum_{q=1}^{k}\frac{\|\Xi_q C-E_q\|_F^2}{n_q\sigma_0^2},
\quad\lambda=10.
\]

Here sigma0² = 0.21623432713247906 is the stored variance. Code should use `noise`, not `noise**2`. The two output axes share a scalar noise scale and feature precision. This is a regularized least-squares recipe, not a calibrated probabilistic model of intention.

The division by n_q makes each trial a mean-loss unit. A long trial does not count as hundreds of independent user confirmations. Trials may still be correlated, so the weighting does not establish statistical independence. Do not divide the sum by k: doing so would change the prior/data tradeoff and break P07 equivalence.

## 3. Differentiate once, then keep sufficient statistics

Define

\[
G_q=\Xi_q^T\Xi_q/n_q,\quad H_q=\Xi_q^TE_q/n_q,\quad
A_k=\lambda I+\sigma_0^{-2}\sum_{q\le k}G_q,\quad
h_k=\lambda C_s+\sigma_0^{-2}\sum_{q\le k}H_q.
\]

Differentiation gives dJ/dC = 2(A_k C−h_k). The minimizer therefore satisfies

\[
A_k C_k=h_k.
\]

Every G_q is positive semidefinite. Since lambda>0, A_k is positive definite in exact arithmetic and the minimizer is unique even if a trial does not excite every neural direction. Positive definiteness is a numerical property, not a guarantee of generalization.

Initialize A_0=10I, h_0=10C_s. On each paid trial add G_q/sigma0² and H_q/sigma0². At k=0 the solution is exactly C_s. A zero-valid-label query adds nothing but still costs a reveal. After the declared cap, keep the coefficients frozen. Forgetting stays one.

The six learning-curve budgets are snapshots of this one cumulative trajectory. They do not require six independent fits at every query. Store the required snapshots after 0, 1, 2, 5, 10 and 20 updates. A smaller-budget prediction must use its frozen snapshot even after another arm pays for later labels. Affine controls use their own corresponding canonical state and priors.

A useful equivalent expression is

\[
C_k-C_s=A_k^{-1}\sigma_0^{-2}\sum_q\Xi_q^T(E_q-\Xi_q C_s)/n_q.
\]

This shows what learning does: change the source map in directions for which paid residual errors provide evidence. It cannot invent identifying feedback for unobserved target semantics.

## 4. Why regularization and coordinates matter

In an eigenvector of the cumulative scaled Gram with eigenvalue s, prior influence is proportional to lambda/(lambda+s), and data influence to s/(lambda+s). Weakly excited directions remain close to C_s. More trials can decrease estimation uncertainty in these directions, but drift and biased/noisy task-direction labels can also make additional evidence misleading.

An affine map and a full-neural map do not share the same function-space regularization merely because their numerical lambda values match. In standardized neural coordinates, changing C changes potentially many channel directions. Output-affine coefficients parameterize only W0's output span. The A1 comparison changes dimension, prior and induced penalty; it does not isolate a pure information effect.

`solve_spd` computes the canonical precision condition, scales by S=diag(sqrt(diag(A))), solves

\[
(S^{-1}AS^{-1})Z=S^{-1}h,\quad C=S^{-1}Z
\]

with Cholesky and triangular solves, then checks ||AC−h||/max(||h||,1e−30). This is computational equilibration of the entire system. Replacing D or rescaling only data while keeping 10I would change the statistical prior. No explicit inverse or silent pseudoinverse is needed.

Direct Cholesky refactorization after each of at most twenty queries is the proposed default. The matrix has only 193 rows. A rank-one square-root update for each bin or a Woodbury solve with as many columns as all queried bins may be more complicated or slower; neither is necessary here. No optimizer, learning-rate schedule, matrix-inverse RLS recursion or new dependency is introduced. The independent checker should solve the canonical normal equations by a different numerical route on saved statistics, outside the deployed learning path.

## 5. Fold the correction into one readout

Partition C into C_x (192 by 2) and c (1 by 2). Then

\[
\hat y=xW_0+(x-\mu)D^{-1}C_x+c
=xW_{\rm eff}+b_{\rm eff},
\]
\[
W_{\rm eff}=W_0+D^{-1}C_x,\qquad
b_{\rm eff}=c-\mu D^{-1}C_x.
\]

For each new coefficient snapshot, compute these two quantities once. Inference then has one 192 by 2 multiplication and a bias after the unchanged causal preprocessing. It need not perform a full-channel transform and then another readout at every bin. Keep canonical C/A/h for learning and reproduction; do not learn in folded coordinates with an untransformed prior.

Proposed execution order:

1. Produce x and the prediction using the coefficients available before the current bin.
2. At the last bin of a scheduled trial, finish its predictions, then ask the isolated broker for its paid target payload.
3. Construct Xi from already observed neural bins and construct residual targets only from that reveal.
4. Accumulate the mean-trial Gram and cross-product, solve, check condition/residual, and fold the new coefficients.
5. Activate the new readout strictly after the feedback availability bin. No earlier prediction is rewritten.

This fixed replay timing is mathematically causal. Measured update latency must be reported separately: if a 20 ms bin deadline cannot accommodate the update, the study cannot assert real-time deployment without an additional approved delayed-update implementation. Source inference latency alone does not establish feedback-update schedulability.

## 6. Computational size, rather than architectural complexity

The following are arithmetic counts generated in the artifact analysis, not measured A2 timings.

| Quantity | Full-neural size/cost |
|---|---:|
| Feature rows / learned output parameters | 193 / 386 |
| Float64 precision matrix | 297,992 bytes |
| Float64 information matrix | 3,088 bytes |
| A plus h | 301,080 bytes |
| Extra dense Cholesky factor | 297,992 bytes |
| Leading Cholesky work p³/3 | about 2.40 million FLOPs/update |
| Twenty such factorizations | about 47.9 million FLOPs/date |
| Dense Gram accumulation | about 74,498 FLOPs/paid bin, plus cross-products |
| Folded neural readout | 384 multiply-accumulates/bin, plus bias |

Gram accumulation, condition eigenvalue checks, temporary arrays, preprocessing, prediction and independent audit cost additional CPU. The 47.9 million figure is not a total runtime estimate. The source affine map has six parameters; rank-two A1 has ten; this model has 386. Ridge effective design degrees of freedom in the already saved P07 states averaged 123.78, not simply ten because ten trials were queried. Each trial contains many neural observations and target-derived labels. Twenty queries is not twenty scalar labels.

Use packed symmetric float64 Grams for disk retention: p(p+1)/2 entries, while reconstructing the canonical full matrix in memory. Store query statistics once for the nested prefixes, and scoring-interval statistics once for all six snapshots, with cross-products and residual target squares. Preserve independent whole-session and future metrics without making duplicate full Grams per arm or all unqueried trials. Preflight exact storage from existing trial metadata, including complete full-neural future predictions needed for independent angles; never silently weaken retention to meet the cap.

The accepted A1 source-plus-primary used 152.929175 measured CPU seconds for its different fourteen-arm workload. Its P01 p95 of 0.063335 ms is not a measurement of folded P07. The proposed two-CPU-hour/one-GB cap is a ceiling, not an extrapolated timing claim. Actual update p50/p95/p99, Gram formation, factorization/condition-check times, inference, wall time and peak memory must be recorded if execution is approved.

## 7. How historical evidence could eventually be reused

In a common frozen feature/target coordinate system, a labeled past trial can be represented by data-only G_q/sigma0² and H_q/sigma0² plus provenance, date, payload and availability. A future pooled estimator could add strictly earlier evidence to A and h and include the prior 10I/10C_s exactly once. Adding complete posterior A/h records would double-count priors; replaying the same label record would double-count supervision. Changing D, W0, residual targets or centering requires transforming/recomputing the records consistently. A past target residual E depends on the chosen W0 and feature pipeline.

This is an algebraic compatibility argument only. Cross-date shift can make pooled labels harmful even when equations are consistent, as earlier negative-transfer findings demonstrate. Weight choice, chronology, deduplication, source overlap, historical feedback costs and no-memory controls would need a separate approved study. No memory retrieval, pooling, confidence score, correction verification or error detector is implemented or tested in Amendment 2. High task-direction R² still cannot verify the participant's actual intention.
