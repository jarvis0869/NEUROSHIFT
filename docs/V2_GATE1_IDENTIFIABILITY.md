# Gate 1 identifiability analysis

This analysis concerns recorded attempted-kinematic labels and finite decoder classes. It does not identify a person's subjective intention or error awareness from open-loop H1. F0 tests model symmetries and information access; F1 behavioral-utility prediction and F2 acceptance policies have not been run.

## A neural-only verification impossibility under unrestricted mapping changes

Let H be the complete neural history available at a decision. Construct two target-session worlds with the same distribution P(H) and the same source-training observations, but different conditional intended outputs f(H) and g(H). The target-session mapping is allowed to change in this construction. For any neural-only estimator a(H), and any positive semidefinite loss weighting M,

E[(||a-f||²_M + ||a-g||²_M)/2 | H] = ||a-(f+g)/2||²_M + ||f-g||²_M/4.

Thus identical neural evidence admits a strictly positive unavoidable average loss whenever f and g differ in a loss-relevant direction. No increase in architecture size removes the final term. A selector between f and g has the same choice distribution in both worlds; under equally likely worlds it cannot exceed chance in identifying the correct mapping. An error flag for a fixed candidate is likewise unidentifiable wherever that candidate is correct in one world and sufficiently wrong in the other.

This is a conditional impossibility result for an unrestricted model class, not proof that H1 contains no error information. It ceases to apply when assumptions or observations distinguish the worlds. In particular, assuming an unchanged P(Y|H) excludes the constructed concept shift. That stationarity assumption itself is information, not something established by a small neural reconstruction error.

## Latent gauge and neural likelihood

Consider z_(t+1) = A z_t + ε_t, x_t = C z_t + η_t and y_t = W z_t. For any invertible T, set z'_t = T z_t, A' = T A T^(-1), C' = C T^(-1), and transform the initial state and process-noise covariance consistently. The distribution of observed neural sequences is unchanged. If the behavioral map is also transformed as W' = W T^(-1), the same behavior is preserved. If the interpretation W is instead reassigned without an external semantic anchor, neural likelihood cannot tell which behavioral interpretation is correct.

An even simpler example changes only a decoder readout while leaving its neural predictor fixed. The candidate-independent quantity log q(x_B | x_A history) is exactly identical across candidates. This is the explicit F0 invariant. Its invariance is a defect only if it is claimed to rank those readouts; it remains a valid neural prediction score. Reserved channels are another observation of the neural process, not automatically an independent measurement of intention.

A source-trained behavior-conditioned verifier q(x_B | predicted y, neural history) can break that particular score invariance because it contains a source semantic anchor. It relies on the relevant encoding relationship remaining valid after shift. That is a stronger assumption than good neural prediction, and its behavioral ranking still requires the separately approved F1 experiment. F0 does not test or endorse that verifier.

## What stable dynamics can and cannot identify

If both A and process noise are rotationally symmetric, arbitrary rotations remain indistinguishable. When A has distinct eigenvalues and is known to stay fixed in the source coordinate system, a compatible transformation must commute with A. This removes many rotations but generally leaves sign and scale ambiguities; with known isotropic noise, sign changes can still remain. The synthetic F0 test with distinct diagonal dynamics and a sign-flip matrix is an exact counterexample to the claim that distinct stable dynamics necessarily identify behavioral orientation.

If A and C are both freely refitted on each session, dynamics do not supply an anchor at all: their similarity transformation preserves the observable process. Distinct eigenvalues estimated from data identify at most equivalence classes unless the semantic coordinate relation is also constrained. Sufficiently distinctive, invariant, semantically anchored dynamics could supply useful restrictions, but their invariance is an assumption to validate, not an outcome of these F0 counterexamples.

## Stable channel anchors

Suppose source semantic coordinates are fixed and some observation rows C_anchor are known to remain unchanged. A compatible gauge must obey C_anchor T^(-1) = C_anchor. If C_anchor has full column rank, its left inverse forces T = I. If it is rank deficient, transformations can survive in its null space. The F0 test constructs a reflection invisible to a rank-deficient anchor matrix and shows that a full-rank matrix detects it.

Consequently, stable channel relationships could identify a low-dimensional alignment only when enough independent, correctly matched anchors are stable and their relationship to the desired behavioral coordinates remains valid. The number of channels alone is insufficient; rank, conditioning, noise and misidentified anchors matter. A shift detector cannot certify those behavioral assumptions from P(X) alone.

## Correction-function identifiability is weaker than physical-cause identifiability

In the input-affine diagnostic, many channel offsets map through a fixed readout into a much smaller output-offset space. Null-space offsets can have identical decoded effects. Ridge regularisation picks a representative solution; it does not establish the true physical cause. A successful affine prediction correction therefore supports that functional model class, not unique identification of neural drift, intention change or a particular electrode fault.

The same distinction applies to readout recalibration: improved held-back error with permitted labels is evidence of achievable prediction improvement. It is not independent verification that a neural-only device could have selected the update.

## Minimum additional information is mechanism dependent

- A noiseless preference identifying the better of two fixed candidates resolves that particular binary choice. An error bit that says both are wrong does not tell which direction or mechanism to change. Noisy, delayed or nonstationary preferences require additional observations and assumptions.
- Under a trusted scalar-gain model, a nonzero paired calibration anchor can identify gain. Under a trusted additive-offset model, verified zero-intention observations can identify offset. A neural rest classifier does not provide independent zero-intention truth if its relation to intention may also have shifted.
- For an unrestricted affine output map from d latent coordinates, the augmented calibration matrix [z,1] must have rank d+1. At least d+1 affinely independent noiseless paired anchors are sufficient; rank-deficient anchors admit distinct maps agreeing on every calibration observation. The F0 test verifies both cases. Noisy and autocorrelated observations require more data, and a fixed duration does not guarantee sufficient excitation.
- Directional/task anchors can resolve rotational ambiguities. Task selections or outcomes can provide semantic information without new hardware, but a delayed outcome may justify only subsequent updates. They do not retroactively make an earlier decision causal.
- Appropriately annotated error-related neural activity could supply semantics using the same recording modality. Its presence in one feedback task does not establish its presence or calibration in open-loop H1.

There is no distribution-free universal feedback rate for an unrestricted changing decoder. The information must separate the remaining indistinguishable mechanisms or constrain the relevant continuous parameter directions. The protocol's first milestone does not measure a noisy-feedback learning curve or run closed-loop interventions; those remain later experiments requiring approval.

## Audit implications for the six-capability objective

The V1 retrieval key used a later observation prefix to select a state applied from time zero. That is an implementation-level causal violation, rather than a theorem that memory cannot help. The F0 availability test returns no retrieval key until the prefix exists. It is a diagnostic guard, not a newly evaluated memory algorithm.

Recalled bias values being overwritten means the earlier memory comparison does not isolate learned-parameter reuse. Its benefit can come from earlier activation. The preserved-loop synthetic test confirms identical predictions after changing the stored bias value while keeping the trigger and rest buffer fixed. A future trigger-only ablation is required before a learning claim.

The normalisation-coordinate mismatch was an implementation flaw in the supervised comparator. The new baseline preserves the same affine function under a coordinate change after full lag history exists, and uses only permitted calibration labels. Historical baseline results stay unchanged and cannot establish a limit of supervision.

The release decision occurs on the ninth quiet window and affects the tenth window's predictions. An exact boundary test now distinguishes decision time from output effect. No hysteresis behavior was altered.

Incomplete historical provenance limits exact reconstruction. Every new execution stores a clean committed code revision, the complete environment, input hashes and a read log. An interrupted or superseded execution remains evidence of what was actually attempted, not a result to erase.

Together, the experiments can demonstrate adaptation or supervised correction headroom while Detect, Identify and Verify remain conditional capabilities. Positive headroom cannot substitute for an identifying signal; an F0 impossibility under broad assumptions cannot substitute for testing a narrower, justified algorithm.

## Original-source context

These theoretical arguments and counterexamples are derived here. Relevant published mechanisms, checked in the approved protocol on 2026-12-04, are [Degenhart et al.](https://www.nature.com/articles/s41551-020-0542-9) for stable-channel manifold anchoring, [Karpowicz et al.](https://www.nature.com/articles/s41467-025-59652-y) for dynamics-informed alignment, [Hyvarinen et al.](https://proceedings.mlr.press/v89/hyvarinen19a.html) for identifiability under explicit auxiliary-variable assumptions, and [Wallace et al.](https://pubmed.ncbi.nlm.nih.gov/37567222/) for error-related signals in a feedback task. None is used as proof of neural-only human-intention verification in H1.


## Scope of the numerical rotation experiment

The committed Cayley map Q = (I-K)^(-1)(I+K), with real skew-symmetric K, has determinant positive one. Hence its search is within proper rotations and excludes reflections. Exact negative-one eigenvalues are not attainable with finite Cayley parameters. The approved numerical investigation was also local and iteration limited. Its negative result is therefore not a certificate for the entire orthogonal group, quite apart from the data-identifiability ambiguities proved above. This is an implementation/model-class limitation, not evidence that a reflection can be rejected from neural observations. No new reflection search was run after assessment.

## Why output gain can help without identifying mistakes

For a fixed decoded vector p and scalar g, the reduction in squared error is

    ||y-p||² - ||y-gp||² = 2(g-1) y dot p - (g²-1) ||p||².

Within a fixed source movement-probability bin, the unconstrained least-squares optimum is the ratio of summed y dot p to summed squared p norm, clipped at zero by the V1 gain fit. The source gain table is therefore an explicit low-dimensional readout correction, rather than evidence of error awareness. The formula also shows why it can fail: an individual window's y dot p can differ substantially from its source conditional expectation, especially for direction errors, noise or output bias.

Variance-weighted aggregate R² and equal-axis training-normalised harmful-window error apply different output weights. A gain can improve the former while harming many windows in the latter. Both are reported. The observed source gain is a defensible finite improvement opportunity, but its aggregate advantage cannot supply the missing per-window utility signal.
