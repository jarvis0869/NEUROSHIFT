# Historical trust learning guide

Purpose: explain the accepted decoder, transfer failure, proposed toy mechanisms and limits. F20 stays accepted; none of these lessons implies autonomous semantic verification. Plain explanation blocks follow STE-100 principles: short sentences, one action per sentence, consistent terms and defined technical nouns. They are not certified STE-100 compliance or a full approved-dictionary audit. The official specification is [ASD-STE100](https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf), accessed2026-12-07. Mathematical notation and technical noun phrases are retained for precision.

Glossary: **prior** means an explicit regularization center and penalty here, not necessarily a true probability distribution. **precision** means curvature of the quadratic objective. **feedback** means a paid synthetic target observation. **gain** means reset loss minus candidate loss. **propensity** means query probability. **causal** means available before the prediction or decision it controls. **certificate** must name a specific estimand and assumptions. **semantic** means related to the intended target, rather than neural likelihood alone.

The complete formal derivations and references are in `MATHEMATICAL_FINDINGS.md`. The executable examples are in `benchmarks/neurobench/research/mathematical_checks.py`; generated JSON accompanies the final report. Exercises below require independent work before consulting those examples. No exercise authorizes a recording read.

## 1. Sufficient statistics and one prior

**STE explanation.** Keep the paid evidence in two matrices. Add each observation once. Add the source prior once. Do not count old predictions as new evidence.

**Derivation.** With J(C)=lambda||C-C_s||_F^2+sigma^-2 sum||y_i-C^T x_i||^2, expand the quadratic. Its gradient divided by2 is lambda(C-C_s)+sigma^-2 sum x_i(x_i^T C-y_i^T). Define G=sum x_i x_i^T/sigma^2 and h=sum x_i y_i^T/sigma^2. Set the gradient to0: (lambda I+G)C=lambda C_s+h. Positive lambda gives a unique solution. Disjoint data can be accumulated by adding G/h. A fitted posterior already contains its prior and cannot be appended as independent data without subtracting shared terms.

**Code walkthrough.** `FourRidges.__init__` makes four prior-plus-data systems. `observe` adds one outer product to every matched current learner and records a unique point identity. The audit rebuilds the same matrices with independent `np.linalg.solve`, rather than calling the learner's Cholesky function. Real F20 remains implemented in the existing V3 budgeted module, not this toy class.

**Numerical example.** In one dimension with lambda10, source1, two points x1=x2=1 and y1=y2=2, C=(10+2+2)/(10+1+1)=14/12. Counting the prior twice gives24/22, a different answer without new data.

**Assumptions and limits.** The quadratic solution is exact for the specified objective. A Gaussian interpretation additionally needs a valid noise/prior model. Chronological correctness does not establish cross-session relatedness. Summed correlated labels are not independent information merely because their IDs differ.

**Exercise.** Derive the result with three points and a two-coordinate output. Show exactly which sufficient-statistic terms must be removed when two acquisitions overlap.

## 2. Historical precision versus reversible influence

**STE explanation.** A large old data bank can resist new feedback. Limit its influence. Keep a reset path. A small coefficient change can still make a large prediction error.

**Derivation.** Subtract reset from pooled normal equations to get (A_R+G_H)(C_P-C_R)=h_H-G_H C_R. Whitening with A_R=LL^T gives sensitivity (I+L^-1G_HL^-T)^-1. For eigenvalue tau, current evidence has relative response1/(1+tau). Instead clip historical displacement D to norm r and use J_s from the mathematical findings. Then C_B-C_R=lambda s A_R^-1D, so norm<=sr because lambda_min(A_R)>=lambda. At s=0 the result is exactly reset. This bounds an operator, not expected task harm.

**Code walkthrough.** `bounded_center` clips the historical-source coefficient displacement. The fourth `FourRidges` system carries only current precision and a shifted center. The second system deliberately retains unbounded pooled likelihood as a negative-transfer control. The one-prior tests reconstruct both systems offline.

**Numerical example.** Lambda10, current curvature10 and historical curvature100 give reset response1/20 and pooled response1/120, a sixfold reduction. A prior displacement0.4 contributes only10*0.4/20=0.2 after current curvature10. A coefficient difference0.1 at input1000 still changes output by100.

**Assumptions and limits.** A meaningful loss bound also requires bounded inputs/outputs or justified tails. The simulation uses unit-ball projection. Accepted F20 does not. Biased regularization is an established hypothesis-transfer method, not new architecture.

**Exercise.** Prove the Frobenius bound for a matrix-valued D. Construct a case where the bounded prior is harmful despite satisfying it.

## 3. Neural identifiability and semantic anchors

**STE explanation.** Similar neural signals can have different meanings. A model cannot detect a hidden change from unchanged observations. A trusted target can resolve some ambiguity. It cannot prove that future targets remain stable.

**Derivation.** Hold the joint law of neural observations and all paid past labels fixed. Let reset/historical predictions on the unlabelled region be f_R/f_H. In world A set y=f_R; in world B set y=f_H. Gain is respectively negative/positive whenever predictions differ. Every selector measurable with respect to the available information has the same distribution in both worlds. Thus it cannot uniformly identify the correct sign. Structural invariances may reduce the hypothesis class, but a rotation preserving neural dynamics remains ambiguous unless an external semantic anchor fixes its orientation.

**Code walkthrough.** `findings` computes the two-world witness. `generated_day` implements `late_hidden_flip` with unchanged current feature generation and a target reversal after acquisition. The future labels are saved for evaluation only. No algorithm receives the hidden world name.

**Numerical example.** Reset predictions[1,-1] and historical[-1,1] produce unnormalized mean-squared gain-4 when reset is truth and+4 when history is truth. The neural observation can be identical.

**Assumptions and limits.** This is unrestricted conditional-shift impossibility, not proof that every BCI task lacks useful invariant structure. One anchor may resolve a simple sign symmetry; a rich changing map requires enough anchors in its disagreement support.

**Exercise.** Construct a two-dimensional rotation that preserves the feature covariance but changes intended direction. State the additional measurement that would identify its orientation.

## 4. Paid residual evidence and query probability

**STE explanation.** Compare both predictions before you use a label. Pay for the label once. Record its query probability. Do not use labels from future scoring points.

**Derivation.** Expanding squared losses cancels y^T y. The paired normalized gain is y^T(f_H-f_R)/2-(||f_H||^2-||f_R||^2)/4. If Q is drawn before the label with probability p>0, E[Q y_tilde/p | past,x]=E[y_tilde | past,x]. Therefore the importance-weighted residual score is unbiased for conditional gain when paid feedback is semantically unbiased. Known prediction-norm terms need no label. Label-dependent selection with a false propensity breaks the identity; p=0 leaves a region unidentifiable.

**Code walkthrough.** `run_case` first stores predictions, expert weights and flags. It then draws the query and passes only the paid payload to `PaidEvidence.observe`. Only after the pre-update comparison does `FourRidges.observe` update coefficients. Unqueried payloads are stored as NaN. Independent reconstruction checks every stored probability and mask from the frozen query seed.

**Numerical example.** With p0.25 and gain0.2, a queried gain estimate is0.8 and an unqueried estimate is0. The expectation is0.25*0.8=0.2. Zero support can hide a region with gain-0.5 while queried gain is+0.1.

**Assumptions and limits.** Known positive propensity, bounded semantic feedback and pre-label comparisons are necessary for the stated bound. Noisy unbiased feedback can preserve the paired expectation; biased outcome proxies cannot. Synthetic point labels differ from PRI-T trial label payloads.

**Exercise.** Derive the conditional variance of Q a/p for fixed a. Explain why querying only positive observed residuals with an unconditional nominal p is invalid.

## 5. Running confidence is not future verification

**STE explanation.** A confidence bound describes a defined quantity. This bound describes past average gain. It does not certify the next correction. State a drift assumption before you predict future safety.

**Derivation.** For ||delta||<=r, variance per score is at most r^2/(4p_min); centered increments are at most r(1+1/p_min)/2. Apply the deterministic-variance martingale Bernstein bound at each n with a_n=log(pi^2n^2/(3alpha)). Sum the two-sided error probabilities: sum_n2exp(-a_n)=alpha. Divide the boundary by n to obtain the running mean CS in `MATHEMATICAL_FINDINGS.md`. If a separately justified future-past gap is at most D, the prospective lower bound is L_n-D. Without D or persistence, no such inference follows.

**Code walkthrough.** `PaidEvidence.lower` uses conservative deterministic variance and increment bounds. It does not plug a random variance estimate into a fixed-variance theorem. `scalar_stress` separately tests hidden drift, proxy bias and false propensity. `trust_audit.scalar_audit` recalculates the entire trajectory with vectorized equations and verifies every recorded coverage result.

**Numerical example.** The fixed algebraic witness uses4096 rounds, mean0.2, p1 and alpha0.05. It calculates a positive lower bound, then sets next mean-0.2. The running bound can remain correct; the future-safety interpretation fails.

**Assumptions and limits.** Concentration controls sampling error under the stated martingale model. It cannot establish semantic validity or a future persistence assumption. A changing-map average does not verify the last fitted map. Ten or twenty observations may be insufficient even when assumptions hold.

**Exercise.** Recompute the boundary at n20 and n4096 with p0.125. Identify which part comes from rare-query variance and which from large increments.

## 6. Historical advice, betting wealth and expert aggregation

**STE explanation.** History may suggest a bet. It cannot supply current evidence. Start each current test with one unit of wealth. Keep a current-only control. A good total score can include harmful decisions.

**Derivation.** Let U=Q g/(p r_t), with pre-context scale r_t and predictable stake theta<=1/2. Under the all-times nonpositive marginal-gain null, E[U|past]<=0 and |U|<=1/p_min. Thus factor1+theta p_min U is positive and has conditional expectation<=1. Products are nonnegative supermartingales. Ville gives a valid ever-crossing probability<=alpha. A half-mixture of two such processes is also valid, and log E_mix>=max(log E_H,log E_R)-log2. In contrast, expert aggregation predicts using normalized exp(-eta cumulative estimated losses); convexity and standard potential analysis yield expected cumulative regret<=logK/eta+eta T/(2p_min) for the acquisition period. Fixed share pays for comparator changes. Neither statement guarantees the next future block.

**Code walkthrough.** `PaidEvidence` holds separate historical-stake and current-stake log wealth, restarted daily at0. It uses the coefficient-disagreement bound computed before current x. `Experts` implements exponential weights and fixed share; all observe the same paid labels. The portfolio gate is a synthetic heuristic that reuses null rejection for future selection, not a new validity theorem. A current-x-dependent normalization can reverse marginal gain, so the tests contain an explicit counterexample.

**Numerical example.** Historical wealth20 and current wealth1 give half-mixture10.5. Its log gap to the best is log(20/10.5)<log2. This does not say it needs twice as many labels. A baseline loss0.1 for100 points and candidate losses[1,0,...,0] give positive total gain9 with first-point harm0.9.

**Assumptions and limits.** Predictable bounded stakes and correct semantic loss model are essential. Historical stake may be bad without invalidating the all-times null test; bad advice can still make the test inefficient. Expert regret requires support on the rounds it covers and permits local harm. These are established tools, with very close prior work identified in `NOVELTY_AUDIT.md`.

**Exercise.** Prove the half-mixture inequality. Find a data sequence on which fixed share adapts faster but suffers more cumulative loss than reset. Explain why using current-context disagreement as r_t can change the tested null.

## 7. Feedback information and lower bounds

**STE explanation.** Each label carries limited information. Small differences need more labels. Count actual labels and coordinates. Do not compare unequal supervision budgets as if they were equal.

**Derivation.** In IID Bernoulli worlds0.6 versus0.4, the expected stopped log likelihood under the good world is E[tau] KL(.6||.4). Any decision with both error rates<=0.05 must carry at least kl(.95||.05) information by data processing. Divide these quantities for a necessary expected label count. This applies to the specified worlds and stopping assumptions, not arbitrary BCI trial feedback.

**Code walkthrough.** `findings.kl` and `label_requirement` calculate the bound from fixed probabilities. No model is fitted. The report ledger separately counts128 source targets per seed, paid warmup, current acquisitions, two-coordinate payloads and shared-label reuse across controls. Bernoulli expected budgets are not hard caps.

**Numerical example.** The executable JSON gives the KL ratio; it exceeds20. One trial with several dependent bins cannot be equated to the same number of independent Bernoulli draws.

**Assumptions and limits.** IID worlds, finite expected stopping, correctly defined binary decisions and two-sided error requirements are essential. More informative feedback or stronger valid structure can change the bound. A poor observation channel can make semantic identification impossible at any budget.

**Exercise.** Repeat the KL bound for0.55 versus0.45. Derive its small-gap scaling and explain how feedback bias changes the question.

## 8. Independent reconstruction and scientific decisions

**STE explanation.** Freeze the plan before the full run. Keep every outcome. Use separate code to rebuild the metrics. Stop when the primary rule fails. Do not select a favorable control as a replacement.

**Derivation.** Each recorded mean is sum of fixed-bin losses divided by its count. For paired differences, cluster by seed before bootstrap: sample eight seed indices with replacement and average all corresponding world/date means. Reuse the same paired draw indices for each fixed control. Harm is an episode indicator above the registered loss threshold; its bootstrap uses the same seed clusters. These intervals describe the finite synthetic design under seed sampling, not human population uncertainty. Conjunctive criteria avoid counting an all-reset gate as successful memory use.

**Code walkthrough.** The frozen CLI refuses an existing synthetic attempt. `trust_audit` rebuilds source coefficients, paid chronological matrices, predictions, queries, expert weights, gates and all losses without importing the learner or generator. It checks every file hash in its input ledger. `screen` alone applies the fixed primary rule. The report reads that verdict, including failures; it does not refit or select a policy.

**Numerical example.** If a gate always chooses reset, its excess loss and harm are0. Its historical use is also0, so it fails the explicit10% use criterion even before the gain requirement. Safety by doing nothing cannot establish useful transfer.

**Assumptions and limits.** Independent numerical code can catch implementation discrepancies, not prove that the simulated worlds model real BCI semantics. Shared NumPy and telemetry are disclosed. A passed toy screen would only motivate a proposal, never authorize real-data validation.

**Exercise.** Reconstruct a single saved date from its paid x/y pairs without importing either implementation. Write a test that fails when a future label changes an earlier decision. State what evidence would justify a prospective, rather than retrospective, claim.

## 9. Semantic anchors and rank

**STE explanation.** A label constrains some coefficient directions. It may leave other directions unknown. A prior chooses values for them. It does not prove those values correct.

**Derivation.** If X_A has rank r<p, choose a null-space basis N. Every C+ND predicts the same paid anchors because X_A N=0. There are m(p-r) free directions for m outputs. An unlabelled dynamics model can retain rotational symmetry. See `HISTORICAL_TRUST_SEMANTIC_LIMITS.md` for the full derivation and the conditions that remove the ambiguity.

**Code walkthrough.** The artifact-only challenge writes a constant-matrix null-space witness. It computes two anchor predictions and one unlabelled prediction. It fits no decoder and opens no recording.

**Numerical example.** With anchors[1,0,0] and[0,1,0], the coefficient direction[0,0,1] is unconstrained. Adding that direction with outputs[1,-1] changes only an unanchored third-axis prediction.

**Assumptions and limits.** Full rank identifies a noiseless unconstrained linear map, but does not guarantee noisy accuracy. A trial can provide several dependent feature rows. Do not equate feature rank with the number of queried trials.

**Exercise.** Add an intercept to this example. State how many independent noiseless feature directions are then needed. Construct a stronger structural assumption under which fewer anchors suffice, and a counterexample when that assumption fails.

## Completed-study reading route

Read `HISTORICAL_TRUST_REPORT.md` for the fixed primary failure, `NOVELTY_AUDIT.md` for established overlap, and `MATHEMATICAL_FINDINGS.md` for conditional guarantees. The primary never used history and therefore did not demonstrate useful correction. No alternative is promoted. The raw synthetic artifacts and independent reconstruction let you reproduce each table without a new scientific run.

Further comparator caution: for adaptive experts the elementary expected regret derivation compares each fixed index, or the minimum of expected index losses. A realized hindsight minimum inside the expectation needs additional analysis. The full derivation and a two-world numerical example are in `HISTORICAL_TRUST_SEMANTIC_LIMITS.md`. No theorem here covers the zero-query future block.

## 10. A narrow safe correction from known geometry

**STE explanation.** A known target bound can support a limited correction. Project the prediction into that bound. Check that the bound applies to the true target. This does not identify its direction.

**Derivation.** Projection q onto a closed convex target set K satisfies (f-q)^T(y-q)<=0 for y in K. Expand ||f-y||^2 as ||f-q||^2+||q-y||^2+2(f-q)^T(q-y). The last term is nonnegative, so projection cannot increase squared error. See `HISTORICAL_TRUST_SEMANTIC_LIMITS.md` for the full statement and exception to unrestricted impossibility.

**Code walkthrough.** `ball` divides a vector by max(1, its norm). All synthetic paths use it before scoring. It is not added to F20. Its test checks unit-bounded normalized loss, while the semantic-limit appendix states the additional target assumption.

**Numerical example.** Prediction[2,0] and target[1,0] have squared error1. Projection to[1,0] gives0. If the target is instead[2,0], projection increases error from0 to1.

**Assumptions and limits.** The target must belong to the specified set. The guarantee addresses squared error only. It does not verify a historical map, intended direction or a clinical correction.

**Exercise.** Prove the projection inequality for a Euclidean ball. Explain what changes for a nonconvex unit sphere and why the convex-ball result is the one used here.
