# Historical transferability: curvature, semantic information and a bounded prior

This is an artifact-informed derivation, not a new experimental amendment or implemented method. A3 at `63ab321` is accepted as a completed negative primary. F20 at `03daeeb` remains the decoding foundation. No numerical prior radius, retrieval rule, forgetting rate or selector is chosen here. The [artifact report](V3_HISTORY_TRANSFERABILITY_REPORT.md) provides measured diagnostics and their limits.

## 1. The accepted decoder and the accumulated objective

Keep the accepted causal preprocessing, frozen source coordinates and unnormalized predictions:

\[
\widehat y=xW_0+\xi C,\quad
\xi=[(x-\mu)D^{-1},1],\quad C\in\mathbb R^{193\times2}.
\]

For each unique paid trial q, with n_q valid labels, retain the source-defined residual E_q=Y_q−V0_q and the data-only increments

\[
G_q=\Xi_q^\top\Xi_q/(n_q\sigma_0^2),\qquad
h_q=\Xi_q^\top E_q/(n_q\sigma_0^2).
\]

Zero-valid trials cost feedback but add zero terms. The variance and penalty remain the accepted values; λ=10. A3 treats every valid paid trial as one trial-mean loss, irrespective of its duration. It does not divide the historical sum by the number of dates or trials.

Write G_Q,h_Q for current paid terms and G_H,h_H for strictly earlier own-prefix-ten terms. Define

\[
A_R=10I+G_Q,\quad b_R=10C_s+h_Q,\quad A_RC_R=b_R,
\]
\[
A_P=A_R+G_H,\quad b_P=b_R+h_H,\quad A_PC_P=b_P.
\]

These are identities for the already archived reset and pooled coefficients, not instructions to refit them in this investigation. Only one source penalty appears. Identity-deduplicated data terms prevent repeated supervision, but they cannot make conflicting conditional mappings compatible.

Subtract the reset normal equation:

\[
(A_R+G_H)(C_P-C_R)=h_H-G_HC_R.
\]

There are two distinct effects. The right side is historical disagreement with the current reset solution. The left side contains historical curvature that resists subsequent movement. Large history alone does not determine the sign of transfer: the disagreement's direction relative to future target residuals matters.

## 2. What precision dominance means mathematically

Let A_R=LLᵀ and K=L⁻¹G_HL⁻ᵀ, with eigenvalues τ_i≥0. Then

\[
A_P=L(I+K)L^\top.
\]

Hold the neural design matrices fixed and perturb only a label cross-term by Δb. In generalized coordinates z=LᵀΔC and g=L⁻¹Δb,

\[
z_R=g,\qquad z_P=(I+K)^{-1}g.
\]

The component sensitivity is 1/(1+τ_i). Historical trial count can grow while current feedback stays fixed, causing these response factors to approach zero in historically constrained directions. This is a structural consequence of the objective, without any duplicate source prior or numerical failure.

The reported average of these factors weights generalized parameter directions uniformly. It is **not** the fraction of useful information, the fraction of a particular actual update retained, a posterior probability, or an effective count of independent feedback samples. A real new query also changes G_Q, and its gradient depends on the learner's previous coefficients. The fixed-design derivative isolates one mechanism rather than claiming to describe every part of that update.

Trace(G_H)/trace(G_Q) is a simpler scale-dependent diagnostic. Equal trace does not mean equal spectra or equal target relevance. Both quantities use the inherited coordinates. A small inverse precision under a working linear/noise model can coexist with a confidently wrong mapping after concept shift. Source variance, correlated bins, trial normalization and misspecification prevent interpreting it as automatically calibrated semantic uncertainty.

## 3. What the recorded moments and disagreements can identify

For an accumulated augmented Gram G, with positive intercept entry a=G_pp, the trial-mean feature moments are

\[
m=G_{1:p-1,p}/a,\qquad
\Sigma=G_{1:p-1,1:p-1}/a-mm^\top.
\]

The report compares mean RMS displacement and symmetric relative covariance distance. Because the stored query Grams use paid-label validity masks and observed cursor-derived targets, these are **paid-prefix, task-conditioned moments**. They are not an unlabelled key available before calibration. Movement composition, sampling noise and neural encoding changes can all alter them.

For two existing coefficient maps with difference ΔC, the current paid-design prediction disagreement is

\[
d_Q=\operatorname{tr}(\Delta C^\top G_Q\Delta C)/(2G_{Q,pp}).
\]

This accounts for which coefficient directions the current paid design excites. It improves interpretability over a raw coefficient norm, but does not say which prediction is correct. The current reset map itself depends on paid labels and is not ground truth. Pairwise donor/reset disagreement is not a measured donor-specific transfer effect; A3 did not run individual-donor ablations.

Age is known causally, but relevance does not follow from age. Recurring conditions could make an old record useful and a recent one harmful. In this one chronology, bank size, age and date covary. No correlation here isolates their causal effects or validates a forgetting rule.

## 4. The missing quantity in neural-only transfer selection

For fixed candidate outputs f_R and f_H, let δ=f_H−f_R. The reduction in squared loss is

\[
u(Y)=\|Y-f_R\|^2-\|Y-f_H\|^2
=2(Y-f_R)^\top\delta-\|\delta\|^2.
\]

Neural observations can reveal disagreement and its magnitude. They do not generally reveal the residual alignment (Y−f_R)ᵀδ. Construct two worlds that share the entire neural distribution, source data, historical labels and paid current prefix, but change that alignment on a later unobserved task region. A causal selector receives identical information in both worlds although the preferred candidate differs. No selector can be uniformly correct over this unrestricted class. Future conditional drift can preserve this ambiguity even after a full-rank past calibration.

This is a conditional impossibility result, not proof that no neural signal or useful transfer exists in PRI-T. Stable P(Y|X), known semantic channel anchors, a validated behavior-conditioned dynamics model, or appropriately annotated neural error responses would restrict the worlds. Stability of P(X) alone does not establish those restrictions. A source-trained neural likelihood contains a transferable semantic anchor only if the relevant encoding relationship remains valid. The earlier F0 sign/gauge counterexamples apply to unrestricted interpretations, not every narrower anchored model.

### A useful exception: trusted task constraints can sometimes establish dominance

For the registered unit-direction target, assume its semantic definition is trusted and ||Y||=1. Set d₂=||f_H||²−||f_R||². Then

\[
-2\|\delta\|-d_2\le u(Y)\le 2\|\delta\|-d_2.
\]

If d₂≥2||δ||, the historical candidate cannot improve squared loss for any allowed unit target. If d₂≤−2||δ||, it cannot worsen that loss. Otherwise the interval admits both signs and orientation/target information is still needed. This exception prevents overstating the impossibility result: an extremely mis-scaled output can be dominated using task geometry alone. The bounds do not identify a person's intention, establish angular improvement, or solve general transfer selection. No dominance gate, output normalization, clipping or retrospective policy is implemented or evaluated here.

## 5. What paid feedback adds, and what it cannot certify

The recorded prequential score compares the two learners' predictions on each queried trial **before** revealing that trial's label. Its target was already paid in the registered simulation. This is legitimate arrived semantic evidence about those predictions. However, the maps change after each reveal. Averaging ten such scores compares a sequence of earlier states, not the final two maps later used on the common-future panel.

A positive association with later utility motivates investigation of persistence. It does not validate a final-map verifier. Applying the final fitted map to its own calibration labels would introduce in-sample optimism, so that calculation is deliberately absent. Choosing a retrospective cutoff or replaying a policy after inspecting future outcomes would be a new experiment, also absent.

To compare two fixed shadow maps prospectively, freeze them before each checking observation, acquire informative task feedback on disagreements, and score both before any update. Every such reveal costs feedback. If the labels subsequently update the maps, they have created new candidates and the evidence no longer verifies those new fixed maps automatically. Training/checking allocation must be compared against F20 at matched total payload. Neither held-back labels nor archived teacher labels are free.

Even perfectly measured past utility cannot certify arbitrary future drift. With a stable target relationship, adequate overlap and informative sampling, sequential paid comparisons can estimate a useful conditional loss gap. Without those assumptions, confidence over completed checks is not confidence about the next task regime. Bounded-loss or finite-moment assumptions, temporal dependence and adaptive sampling must be justified before any statistical guarantee; the accepted unnormalized decoder does not supply a global output bound by itself.

There is no universal minimum query count. For an unrestricted fixed linear residual map, exact paired observations identify arbitrary coefficients when the augmented design has rank 193. A null direction leaves different maps indistinguishable on the queried design. For comparing only two fixed maps, much less information may suffice if a trusted observation constrains their disagreement direction. One trial reveal can label many bins, so 193 design directions does not mean 193 target queries, and many correlated bins are not independent confirmations. Noise, small loss gaps and drift can require substantially more evidence. Task targets remain surrogates for intention.

## 6. A minimal bounded, reversible historical-prior hypothesis

The mechanical analysis justifies removing unbounded historical curvature as a design hypothesis. It does not establish that any historical mean is useful. Keep the accepted full-neural representation, noise, penalty, inference and current likelihood. Let C_H be the source-regularized history-only map built before the current date from deduplicated, self-funded evidence. Define, symbolically,

\[
D_H=C_H-C_s,\qquad
\widetilde D_H=D_H\min(1,r/\|D_H\|_F),
\quad r>0,
\]

with zero displacement treated as zero. Use a reversible switch s∈{0,1} and **one** prior center m_s=C_s+s\widetilde D_H:

\[
J_s(C)=10\|C-m_s\|_F^2+
\sum_{q\in Q}\|\Xi_qC-E_q\|_F^2/(n_q\sigma_0^2).
\]

This is a changed prior-center hypothesis, not the frozen A3 likelihood and not a silent repair of its failure. No G_H term is added to the current precision. No additional source penalty is added beside 10||C−m_s||². C_H contains a source anchor, so the resulting center is an empirical historical prior, not an independent posterior or an additional acquisition of source data.

The normal equations give

\[
C_B(s)=C_R+10s(10I+G_Q)^{-1}\widetilde D_H.
\]

Since the operator norm of 10(10I+G_Q)⁻¹ is at most one,

\[
\|C_B(s)-C_R\|_F\le sr.
\]

Historical count cannot make the current precision arbitrarily large. Current-label sensitivity is the reset learner's, and current evidence can overwhelm the prior in sufficiently excited directions. In unexcited directions the prior can persist, so an incorrect mean can still hurt. A coefficient bound only implies ||Δy||≤||ξ||r for an individual input; without an input bound it is not a uniform output or risk guarantee.

Store current G_Q,h_Q separately. Setting s=0 returns exactly the accepted reset method at the **actually paid current budget**, without undoing valid learning or deleting historical evidence. At ten queries it returns R10, which failed the absolute floor; it does not conjure F20 performance from half the labels. At twenty it returns the accepted F20 method. Preserve every acquisition identity and historical/current cost even if the prior is disabled.

This proposes one generic historical summary, not similarity retrieval or a forgetting schedule. The decoder remains a 193-by-two residual readout folded into the original inference path. Algebraically the same current precision factor can support reset and alternative prior centers; no new neural architecture is needed. No new latency, performance or feedback-efficiency result follows from this observation.

Neither r nor a switch rule is selected here, and no candidate coefficient is calculated. Choosing a radius, checking schedule or acceptance rule requires a new approved protocol. The purpose of the derivation is to separate a demonstrably removable curvature problem from the unresolved information problem. Reversibility is a mechanical property, not successful recognition of when to revert.

## 7. Research implication

The evidence supports preparing a narrowly scoped feasibility protocol for bounded generic historical influence **and** genuinely prospective compatibility measurement. It does not support deploying that prior, selecting recent/random retrieval, assuming decay works, reducing feedback, relaxing absolute/harm criteria or opening protected recordings. A future proposal should ask first whether fixed-map paid comparisons predict later benefit at an honestly accounted budget. If they do not, further selection complexity is not justified by these observations; stronger task/outcome/error-response anchors or a different approved data regime may be needed.

The existing artifacts do not contain outcomes of NeuroShift's counterfactual closed-loop interventions. They cannot establish the full Predict → Recognize uncertainty → Select → Obtain feedback → Learn → Improve loop. The ambition remains, while F20 is retained and further execution stops for owner review.
