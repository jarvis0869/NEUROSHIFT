# Gate3C mathematical interpretation

This is the interpretation of the frozen affine family, not another experimental family or a change in its criteria. Data-dependent conclusions belong in the accompanying execution report.

## What is learned

With a frozen neural readout v=W^T x, define phi=[v_x,v_y,1]^T and predict yhat=Theta^T phi. Theta has six coefficients and the reference Theta0=[I;0]. For queried trial q, retain Xq=sum(phi phi^T)/nq and Zq=sum(phi y^T)/nq. At the source-selected forgetting factor lambda=1, the estimator exactly minimizes

J(Theta)=||Theta-Theta0||_F^2 + (1/sigma^2) sum_q (1/nq) sum_t ||Theta^T phi_t-y_t||^2.

Thus Lambda=I+sum_q Xq/sigma^2, eta=Theta0+sum_q Zq/sigma^2, Theta=Lambda^-1 eta. Each queried trial contributes a mean loss, not nq independent confirmations. Evidence-only memory adds weighted data precision and information, excluding the common identity prior. Repeatedly adding that prior would create unsupported confidence.

A loaded memory changes the actual coefficients. It is neither an earlier trigger nor merely a count of past outcomes. The deployed map can differ from the estimator: a proposal waits for later feedback, and rollback can restore identity. Retained evidence comes from the last deployed/verified state. The estimator may continue learning after rejection.

## Identification and the information boundary

Neural observations alone do not generally identify the intended output map. If two latent intention/encoding models induce the same distribution over observed neural activity but assign different desired outputs, no observation-only rule distinguishes them. For instance, an invertible rotation of the latent intention coordinates can be absorbed into the neural encoding map while preserving the neural distribution. Stable neural covariance or dynamics can constrain this equivalence class, but cannot choose a semantic orientation unless some component of that orientation is externally anchored. Neural predictive accuracy is not semantic correctness.

Task targets supply such an anchor under the explicit cursor-to-target surrogate assumption. In the noise-free affine model, a full-rank three-column design identifies the six output coefficients. Three non-collinear output-feature examples can suffice algebraically, with two coordinates per label. They do not suffice for reliable noisy, nonstationary or out-of-model correction. A scalar reward or error bit generally constrains a set of maps rather than determining a unique two-dimensional correction; its sufficiency depends on informative repeated interventions and task assumptions. No minimum human-feedback guarantee is established here.

Memory helps selectively only if the calibration signature contains information about the appropriate correction beyond the generic pooled prior. Similar neural means can instead reflect task mix, recording drift or an unrelated nuisance. Comparison with matched random retrieval and indiscriminate pooling is therefore essential. Better than reset alone does not establish context-specific recognition.

## What the covariance means

P=Lambda^-1 depends on observed design and supplied information weights. With fixed sigma, changing the revealed labels while retaining the design changes Theta but leaves P unchanged. Its predictive variance c sigma^2(1+phi^T P phi) is an uncertainty model conditional on a correctly specified linear/noise model. It cannot independently diagnose a wrong semantic target or a systematic error outside that model. The synthetic opposite-label test demonstrates this distinction directly.

A pooled source-fitted scalar c does not imply 90% coverage in every later session. Unit-vector targets have bounded, dependent coordinates and errors can be heteroskedastic and temporally dependent. The joint-bin coverage criterion is tested as registered, without interpreting the covariance as a calibrated probability of human misunderstanding. Information-gain query selection reduces design covariance; it need not select the trial with greatest future correction benefit.

## Verification and limits

A candidate's error on a later queried trial is prospective relative to its creation, but the target is still a supervised task surrogate. Passing that comparison does not establish benefit on all future trials or under a changed neural state. Preventing a harmful shadow proposal on the same checking trial is partly a consequence of the decision rule; unqueried future harm and correction coverage must also be reported. Rollback is a reversible implementation safeguard, not proof of reliable autonomous verification.

Every recording reflects the original online decoder and the participant's responses to it. Offline replay changes the output map while holding those responses fixed. It cannot identify the closed-loop outcome of deploying that map. Unknown RMS-estimation timing additionally limits claims about raw-feature causality. These limitations persist even if every downstream invariance test passes.
