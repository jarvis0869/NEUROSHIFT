# Semantic anchors and the next identifiable question

This is an additional algebraic interpretation, not a new fit or experimental amendment. The frozen synthetic primary failed and remains failed. F20 remains accepted. No claim below is novel linear algebra or an empirical finding on a new recording.

## What neural structure can identify

Suppose an unlabelled latent state has covariance I and dynamics h_(t+1)=a h_t+epsilon_t with isotropic noise. Every orthogonal R preserves its distribution and dynamics: Rh_(t+1)=a Rh_t+R epsilon_t. Neural dynamics alone cannot choose the semantic orientation of a behavioral readout. Stable channel relationships can fix coordinates relative to the sensors without fixing their meaning under unrestricted changes in the neural-to-intention map.

This counterexample does not deny manifold-alignment success under stronger anchored invariance. It says that the invariance has to be specified and justified. Identifiability is always relative to a model class. If a known proper two-dimensional rotation is the only ambiguity, a nonzero noiseless directional anchor can determine its angle. If an unconstrained affine map is allowed, that anchor is insufficient. Distinguish these cases before claiming that a small feedback budget is universally sufficient.

## Rank of paid semantic anchors

Let X_A contain p-dimensional frozen neural features at semantically labelled anchor points, and let Y_A=X_A C for a linear readout C in R^(p by m). If rank(X_A)=r<p, let N span the null space of X_A. For every D in R^((p-r) by m),

    C'=C+ND,        X_A C'=X_A C.

All paid anchors and all neural observations agree. On a future feature x with x^T N nonzero, predictions differ by x^T ND, whose sign and magnitude are unconstrained without additional restrictions. There are m(p-r) free coefficient directions. With no prior structure and noiseless labels, rank p is necessary to identify the entire map; full rank is sufficient for uniqueness. An intercept is a feature and must be included in p.

This is not a claim that p queried trials are required: a trial may provide many bins, masks and target coordinates. Those rows may also be dependent or rank deficient. With noisy labels, rank alone gives neither confidence nor finite-sample accuracy. A source prior can regularize unobserved directions, but its correctness after shift is an assumption, not information obtained from those anchors.

Minimal executable witness: choose X_A=[[1,0,0],[0,1,0]], N=[0,0,1]^T, C=0 and D=[1,-1]. Both maps agree exactly on the two paid anchors. On x=[0,0,1], their predictions differ by[1,-1]. `trust_addendum.py` records this calculation without fitting a predictor.

## The narrow prospective claim that could become defensible

For two fixed candidate maps, define the current-population mean paired loss gain mu. Obtain semantic labels with known positive propensity and evaluate predictions made before their labels. A valid current-risk lower bound L>0 can support a current-population decision under the stated boundedness and sampling assumptions. To use it prospectively, separately require a justified gap bound |mu_future-mu_current|<=D. Then L-D>0 is sufficient. Neither L nor neural resemblance determines D under unrestricted conditional drift.

When fitting continues, the estimand must track the actual predictable changing policy, or a new fixed-map audit is needed. Reusing the same label for a pre-update comparison and a later update is causal, but it verifies the prior prediction, not the updated map on future data. Holding back labels has a real learning cost. Extra audit queries can erase the feedback reduction that memory was intended to achieve. Total source, historical acquisition, current fitting and prospective audit payloads must all be counted.

The accepted F20 absolute criteria remain a separate conjunctive requirement. A safe mean gain on a bounded toy loss, a low-regret policy, an abstaining verifier or a positive retrospective association cannot replace those criteria. Unit-ball projection is absent from accepted F20, so tail assumptions must also be justified before porting a toy concentration theorem.

## Recommended owner decision

Do not approve a new memory-gate neural experiment from the present result. First specify the trustworthy semantic feedback channel and the precise future-risk/persistence claim that the application can support. Prefer an externally anchored, fixed-comparator prospective assessment question over another retrieval heuristic. Use established label-efficient experts and biased ridge as controls if a later protocol becomes justified; do not promote a favorable diagnostic now. No Amendment4 neural protocol is prepared after the failed screen.

If unrestricted hidden semantic drift is the intended guarantee, the research outcome is an information limitation: no neural-only selector can supply that guarantee. If task structure or paid outcomes legitimately restrict the ambiguity, a focused future protocol can test that assumption and its feedback cost. The long-term correction and continual-learning objective remains, but it requires that information contract before another algorithm claim.

## Additional challenge: precise expert comparator

The conventional label-efficient bound must name its comparator carefully. For two predictable experts and estimated feedback losses hat_ell=Q ell/p, exponential-weights potential analysis gives, for each fixed index k,

    sum_t <w_t,hat_ell_t> - sum_t hat_ell_(t,k)
      <= log K/eta + (eta/2) sum_t <w_t,hat_ell_t^2>.

This follows from exp(-u)<=1-u+u^2/2 for u>=0 and comparison of the total weight with the kth initial weight1/K. Conditional unbiasedness and second moment<=1/p_min imply

    E sum_t(ell_mix,t - ell_(t,k))
      <= log K/eta + eta T/(2 p_min).

Convexity bounds the mixture prediction loss by weighted expert loss. With adaptive experts driven by paid random labels, this safely compares each fixed index and hence the minimum of their expected cumulative losses. It does not, without an additional argument, permit moving a realized hindsight minimum inside the expectation. For an oblivious loss sequence, the best fixed index is deterministic and the usual best-fixed-expert reading applies. A bounded noisy feedback loss also differs from true task loss; unbiased paired residual evidence can cancel the common conditional squared-noise term, but a retrospective minimum still needs careful treatment. No such bound is asserted for the unsampled future block.

Simple distinction: expert loss vectors[0,1] and[1,0] in two equally likely worlds each give expected expert loss0.5, but expected realized minimum0. Our shorthand 'best fixed expert' in the frozen derivation must be read under these comparator assumptions. This clarification changes no implementation, metric, threshold or failed primary verdict.

## Exception: known target geometry can justify a narrow correction

The impossibility statement concerns ambiguity within the permitted target class. It does not rule out deterministic dominance from a known target constraint. If y belongs to a known closed convex set K, projection q=P_K(f) obeys (f-q)^T(y-q)<=0. Expanding squared loss gives

    ||f-y||^2 >= ||q-y||^2 + ||f-q||^2.

Thus projection cannot increase squared error for any y in K. For K equal to the unit ball, f=[2,0] and y=[1,0] give raw loss1 and projected loss0. This does not identify intended direction, establish semantic feedback validity or prove that a historical decoder is superior. If the target can leave K, the guarantee fails: y=[2,0] makes the same projection harmful. The synthetic study uses known unit-bounded targets and projects all paths equally. Accepted F20 is unchanged; no real-data projection experiment or new family is executed. Any future protocol would need to justify its target constraint and retain the accepted absolute criteria. Known geometry is an important exception to overly broad claims that every possible label-free correction is impossible.
