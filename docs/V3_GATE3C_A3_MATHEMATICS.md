# Historical sufficient-statistics reuse: educational walkthrough

This document derives the proposed Amendment 3 mechanism. It is not an executed memory experiment. The accepted decoder remains the full-neural ridge model at `03daeeb`; all empirical findings are linked in the [accepted report](V3_GATE3C_A2_REPORT.md) and [artifact-only adverse-date analysis](V3_GATE3C_A3_ADVERSE_DATES.md). Read the [frozen protocol](V3_GATE3C_AMENDMENT3_PROTOCOL.md) for every decision threshold and comparison. A3 has no execution approval.

## 1. What is actually learned?

At time t the accepted causal pipeline produces a row x_t with 192 channels. The frozen base decoder gives v_t = x_t W0. A source-fixed transform makes xi_t = [(x_t−mu)D^-1, 1], a row with 193 entries. The learned matrix C has 193 rows and two output columns:

\[
\widehat y_t=x_tW_0+\xi_tC.
\]

W0, mu, D, the channel order, filter and residual-target definition never change in this amendment. Current-session centering still uses the previous completed block, with fresh causal state at each session. Keeping the coordinates fixed lets a past Gram matrix and a current Gram matrix refer to the same parameters. It does not guarantee that the best C remains stable across dates.

A full-neural readout can use neural directions discarded by the original two-dimensional output. Its output remains two-dimensional. Historical learning changes its estimated coefficients, not the architecture, feature dimension or meaning of the target.

## 2. Compress one paid trial without retaining another copy of the recording

Only after a scheduled trial finishes does its paid task-target payload become available. For its valid bins form the already observed design Xi_q and the residual E_q = Y_q−V0_q. The base V0 is always the same frozen W0 applied to that trial's causal features. It is not the adapted prediction.

With n_q valid bins and the fixed variance sigma0², define **already scaled, data-only** records

\[
G_q=\frac{\Xi_q^\top\Xi_q}{n_q\sigma_0^2},\qquad
h_q=\frac{\Xi_q^\top E_q}{n_q\sigma_0^2}.
\]

G_q is 193 by 193 and symmetric; h_q is 193 by 2. They summarize that trial's contribution to the quadratic fitting loss. Do not divide again by sigma0² or square the stored variance. Older A2 artifacts store unscaled `xx`, `xy` and `count`; the adapter must apply `1/(count * noise_variance)` exactly once and bind that convention in the schema.

If n_q is zero, define G_q=h_q=0 while retaining the reveal cost and availability. A paid query can supply no useful learning information. Trial-length normalization is unchanged: one long trial does not acquire the loss weight of hundreds of separate queries. The many derived direction vectors still contain supervised information and must be counted in the feedback ledger.

For verification of squared loss, the constant target term s_q = ||E_q||²/(n_q sigma0²) may also be retained or referenced. G/h are sufficient for the coefficient minimizer, not for arbitrary angular errors, task outcomes or human intention. Independent angular reconstruction needs actual stored predictions and matching direction targets. This is why the protocol retains every new common-future prediction rather than trying to infer new angles from a Gram matrix alone.

## 3. Add historical evidence and differentiate

Let H be the set of available historical acquisition identities selected before the date starts, and Q the current paid prefix. They must be disjoint. The accepted quadratic objective becomes

\[
J(C)=\lambda\|C-C_s\|_F^2+
\sum_{q\in H\cup Q}\frac{\|\Xi_qC-E_q\|_F^2}{n_q\sigma_0^2},\qquad\lambda=10.
\]

Expanding the terms that depend on C,

\[
J(C)=\mathrm{tr}(C^\top AC)-2\mathrm{tr}(C^\top b)+\mathrm{constant},
\]
\[
A=\lambda I+\sum_{q\in H\cup Q}G_q,\qquad
b=\lambda C_s+\sum_{q\in H\cup Q}h_q.
\]

The derivative is 2(AC−b), so the unique exact-arithmetic solution satisfies AC=b. Each G_q is positive semidefinite, and lambda is positive. This gives positive definite A in exact arithmetic, even when some neural directions are unobserved. It gives no guarantee of generalization, calibration or physiological correctness.

The source penalty and source information appear **once**. At session start compute A=10I+G_H and b=10C_s+h_H. Current paid trials add their G/h after availability. There is no learned memory weight, forgetting factor, optimizer or alternate regularizer. Penalize all 193 rows, including the intercept, exactly as before.

With empty H this is exactly accepted reset ridge. With empty H and Q it is exactly C_s. With no new paid trial the coefficients remain fixed. These are identities that engineering tests must verify, not new experimental hypotheses.

## 4. Why pooling posterior states can silently repeat evidence

Suppose date one contributes G1/h1. Its posterior is A1=10I+G1 and b1=10C_s+h1. If date two starts with another 10I/10C_s and adds A1/b1 as if they were new data, it has already doubled the prior. The intended date-two precision is 10I+G1+G2, not 20I+G1+G2.

It is worse if a later donor's posterior already includes earlier history. Adding both A1 and A2 repeats G1 as well as the prior. Subtracting 10I from every whole posterior removes repeated source penalties but does **not** remove repeated historical trials.

The safe rule is to store origin records or a disjoint current-date delta:

\[
\Delta G_d=\sum_{q\in\text{this date's paid prefix}}G_q,\qquad
\Delta h_d=\sum_{q\in\text{this date's paid prefix}}h_q.
\]

A donor delta excludes the source penalty and every earlier date. The acquisition-identity set ensures union semantics. Replaying the same record from a failed run and a successful run changes neither the union nor its statistical weight. Repeated computational delivery is still logged as execution cost. A changed digest for the same identity is a hard error, not a new observation.

The accepted prior C_s itself summarizes source supervision using its original source objective. Its scalar regularization weight is fixed by A2; do not reconstruct another source likelihood from its label count, pretend C_s is a calibrated posterior, or add the same source examples again. Source data remain disclosed historical supervision even though no new source fit occurs.

## 5. Self-funded chronology

For cap k and date ordinal d, define

\[
B_{d,k}=\{q:\mathrm{origin}(q)<d,\ q\text{ was paid in the origin date's first }k\text{ scheduled queries}\}.
\]

At d=0 this is empty. Pooled uses H=B_dk. Recent uses the paid records from the latest earlier date represented in B_dk. Random uses the same number of records as recent, sampled without replacement from B_dk with its fixed seed. Reset uses H empty.

At the end of date d, publish only that date's prefix-k records:

\[
B_{d+1,k}=B_{d,k}\cup Q_{d,k}.
\]

Do not publish a complete fitted precision matrix. Do not add a record twice. Do not publish before the date completes. Do not let cap twenty's extra records enter cap ten's bank. Before-current-date selection is frozen; the current prefix cannot alter which historical records were selected.

For P10, every earlier donor was paid for by that same ten-query policy. Historical labels are not an uncharged twenty-query teacher. R10 has the same earlier ten-query acquisition cost but discarded those records. Recent and random also pay for the complete available bank, regardless of which records they use. This separates acquisition cost from retrieval mass.

For k=0, B_d0 is always empty. The four zero-cap trajectories are therefore equal to source-only. The separate Z00 probe instead freezes the P10 historical map without current labels. Z00 answers a conditional question about an already funded library. It cannot produce that library while paying zero forever. Both descriptions belong in every zero-feedback claim.

## 6. A minimal implementation path after approval

```text
for date d in the frozen order:
    for cap k:
        available = bank[k].view(before_session=d)
        histories = empty / all / most_recent / fixed_random_subset
        initialize each learner with 10I + G_history, 10Cs + h_history
    reset the accepted causal neural preprocessing
    for current trial, in order:
        predict every bin before any paid label is revealed
        after a scheduled paid trial finishes:
            broker returns only the allowed completed payload
            create current data-only record in the frozen source coordinates
            update only eligible cap/family learners
            solve, check and fold; use the result strictly later
    after the full date finishes:
        publish this date's own prefix-k data-only records to each bank
```

Bank lookup enforces role/date/schema before I/O. Learners receive immutable historical sums, IDs and paid feedback, not a label owner or evaluation container. All-state provenance must explain which record created each term. The independent reader reconstructs A/b from those IDs using archived data-only query statistics and solves by a separate numerical route. Future predictions and target arrays reconstruct angles and R². Shared A2 score-interval moments reconstruct whole-session R² without a second raw replay. Whole-session angular summaries remain explicitly scoped to saved per-trial results, not an unperformed complete raw reconstruction.

## 7. Numerical solution and computational cost

Use the inherited canonical precision check and equilibrated Cholesky solve. For S=diag(sqrt(diag(A))), solve (S^-1 A S^-1)Z=S^-1 b, then C=S^-1 Z. Both data and prior are transformed together; this is numerical conditioning, not statistical reweighting. Keep zero jitter and the accepted condition/residual stops. Do not silently shrink history if it becomes ill-conditioned.

Split C into neural rows C_x and intercept c. Fold once per update:

\[
W_{\mathrm{eff}}=W_0+D^{-1}C_x,\qquad
b_{\mathrm{eff}}=c-\mu D^{-1}C_x,
\qquad\widehat y=xW_{\mathrm{eff}}+b_{\mathrm{eff}}.
\]

Inference is the same readout and causal preprocessing as accepted F20. Retrieval and historical accumulation happen outside the bin prediction path. Loading history may take time; report it separately rather than amortizing it into an artificially small per-bin number.

The canonical dense A/b state uses 301,080 float64 bytes, with another 297,992-byte factor if allocated. A packed symmetric G plus h uses 152,856 bytes per stored trial before metadata. Six pooled prefix states use 1,806,480 bytes before temporary solves and provenance. These are algebraic storage counts, not measured RAM. Keeping all original per-trial records is needed for recent/random comparison and audit, so cumulative bank storage is not constant merely because the pooled aggregate has fixed size.

A new Gram costs O(n_q p²) arithmetic; adding a cached record costs O(p²); a dense factorization costs O(p³), with p=193. Different caps have different historical banks. Unlike A2's one reset trajectory, the nonzero memory caps **cannot** share one posterior path just by stopping at different updates. They can share paid data-only records and zero-budget aliases. This distinction is required for both correctness and the storage preflight.

The metadata-only allocation allows sixteen distinct new common-future output maps: three memory families at five positive caps, plus Z00. Reset and source-only outputs are referenced by immutable A2 hash. Canonical coefficients at every update and actual per-trial summaries are retained. No full neural projection cache, source refit or extra architecture is required. The fixed resource ceilings are eligibility gates, not claims about measured A3 latency or success.

## 8. Why more history can make a correct implementation worse

If the mapping and task-label relationship are stable in these frozen coordinates, historical trials can constrain parameter directions that a few current trials do not constrain well. That is the testable motivation, not a guarantee.

If they shift, minimizing average historical squared loss can move the current readout away from its useful solution. As the historical Gram grows, fixed current feedback may have less influence. A large precision matrix therefore need not mean high reliability. The fixed objective is intentionally not modified with a searched history multiplier, recency decay or drift detector. A negative-transfer result must stand.

The three adverse accepted F20 dates illustrate that more current feedback was already nonmonotonic. Their saved conditions and target moments do not identify the physiological cause. Task-direction angle and squared loss also differ: for unit target y and prediction a u with unit u,

\[
\|y-au\|^2=1+a^2-2a\cos\theta.
\]

A better angle alone does not establish smaller squared loss. This identity is explanatory, not permission to normalize predictions or fit an output gain. No date-specific repair, exclusion or change to the absolute floor is proposed.

## 9. What a pass would and would not establish

Only P10 can pass, by satisfying all absolute, noninferiority, cost and harmful-transfer criteria in the protocol. A successful recent/random or different-cap diagnostic would not validate pooled P10. Conditional bootstrap intervals summarize the one dependent familiar DEV trajectory; they do not account for a new participant or independent replication.

A pass would support this specific form of supervised evidence reuse and reduced simulated current feedback. It would advance the Learn/Improve part of the original NeuroShift objective. It would not establish autonomous uncertainty recognition, mistake identification, meaningful intent verification, closed-loop counterfactual benefit, clinical reliability or a universally sufficient feedback budget. Those research questions remain open and require separate approval.
