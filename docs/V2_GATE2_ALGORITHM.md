# Gate 2 mathematical algorithm

This algorithm is an assessment-informed finite pilot, authorised by the owner. It tests correction and verification assumptions rather than presuming the six-capability architecture succeeds.

## Immutable reference and nested supervision

U supplies p0(t)=xU(t)W+b, with xU built from past-only running normalisation. The fixed reference weights never change. A supervised diagnostic fits theta=[D;a] with Z=[xU,1] and residual R=(Y-p0)/source_SD:

    theta_lambda = (Z'Z + n lambda I)^(-1) Z'R.
    p_lambda(t) = p0(t) + [xU(t),1] theta_lambda * source_SD.

The penalty is squared deviation from the reference function in standardised-output coordinates, including its intercept. The no-change candidate is exactly theta=0, available independently of finite lambda. A chosen finite lambda receives only permitted chronological calibration labels. U state changes remain part of xU; a fixed target normaliser is never silently substituted. This finite supervised comparison does not bound all possible decoders or true intention.

## Bounded amplitude candidates

Let g(t) be the frozen source-trained gain indexed by a source-trained movement probability. Clip its desired multiplier to [1-c,1+c], then causally limit its change from the prior multiplier to r*0.02 per bin. Start at one. The five candidates are p_j(t)=[1+rho_j*(g_bounded(t)-1)]p0(t), rho_j=j/4. Candidate0 is bit-identical U. Direction is preserved by nonnegative multipliers. Direction/remapping errors are outside this corrective family.

## Source semantic encoding and independent-channel evidence

Partition channels into disjoint decoder A and reserved B. Decoder fitting, gain fitting, features and U adaptation use A only. Let h(t) be ten source-PCA coordinates of preceding-bin A rates, zB(t) source-standardised log-transformed causal B rates, and v_j(t) source-standardised predicted behavioral coordinates. One common model is

    zB(t) = H h(t) + E v_j(t) + a + epsilon,
    epsilon ~ diagonal Gaussian(0, Sigma).

Fit H,E,a with source recorded kinematics replacing v_j; select regularisation and residual variance using separate S3 design blocks, then freeze before assessment. All candidates are scored with the same E,H,Sigma. A history-only score omits E and is exactly invariant to output changes. A nonzero E makes the conditional score candidate dependent, but does not prove its behavioral ranking survives a session shift.

At the end of window k, average the diagonal-Gaussian log likelihood for each candidate and subtract candidate0's score. The best positive-rho candidate is proposed; accept only if its advantage exceeds the design-frozen margin. Apply the chosen multiplier in k+1. On rejection, restore candidate0. The no-abstention and no-rollback ablations distinguish the effects of selection and return to reference. B observations are independent of decoder computation, not an independent semantic measurement of intention.

This method assumes that the source behavioral encoding relationship relevant to E remains valid. The Gate 1 same-neural-distribution counterexample still applies if that relationship changes without another distinguishing observation. The pilot tests this conditional model using behavioral utility and movement-confounding controls; neural likelihood alone cannot certify it.

## Explicit simulated semantic learning

Preferences and error bits update Beta counts. Preferences select a correction only if its posterior mean success probability minus one posterior standard deviation exceeds .5. Error bits select only if a candidate's mean error rate plus one standard deviation is below U's mean minus one standard deviation. Anchors update candidate utility means and variances and require at least two anchors and a positive mean minus one estimated standard error. The variance floor is .01 in source-standardised loss units. These one-standard-deviation rules are conservative pilot heuristics, not frequentist safety guarantees under dependent/nonstationary observations.

All events carry observation and availability windows. An event observed at k with delay d arrives only after k+d and can alter k+d+1 onward. Preference/error simulation hides the label vectors and reveals one bit; an anchor reveals one noisy seven-dimensional vector, whose deterministic candidate-loss differences enter the learner. Record query counts, actual payload type, noise, delay and all sufficient-statistic updates. This is parameter learning from simulated label revelation; it is not real human feedback and not episodic-memory retrieval.

The minimum useful feedback rate depends on stability, noise, excitation, candidate restrictions and persistence of benefit into subsequent windows. A low-rate failure does not imply that dense feedback is universally necessary. A successful tested budget is not a universal minimum.

## Measured meaning of success

Evaluate all candidate/policy predictions on identical bins. Keep variance-weighted R² separate from equal-axis normalised loss and window harm. Primary F1 tests ranking against actual recorded labels, F2 tests delayed selection with both safety and coverage, and F3 conditions error detection on true target-energy strata only inside the evaluator. True energy and retrospective utility never enter a neural-only online API. Candidate identity, movement intensity, time, neural shift, artificial corruptions and oracle switching are explicit controls.

A decoder may improve without detecting mistakes; it may rank shadow candidates without making useful delayed choices; it may learn from supplied labels without autonomously verifying them. Each capability needs its own criterion and failure report. None of this replay establishes subjective intention, closed-loop causal benefit, physical fault identification or independent generalisation.
