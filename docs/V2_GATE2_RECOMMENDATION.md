# Gate 2 recommendation pending approval

Do not advance the present alignment, full-readout or Kalman candidates, and do not ship ungated output gain. The operational C0 criterion was not met. C1's recovery fraction is not evaluable without positive readout headroom in both sessions. The protocol therefore stops further label-free correction development on these recordings at this gate.

The strongest defensible mechanism to investigate next is **low-dimensional output-amplitude correction with an explicit semantic verification signal**. Its motivation is the already-prespecified source-trained gain baseline, not the poorly performing complex controls. Aggregate improvement is accompanied by many harmful windows, so it is evidence of correction opportunity rather than a deployable self-verification mechanism.

## Required protocol amendment before a pilot

The registered supervised reference did not behave as a useful ceiling. The source reduced-rank/latent controls selected a boundary value in the allowed regularisation grid, and their assessment performance was weak. The static-coordinate privileged classes also do not contain time-varying U. Before inferring that little recoverable signal remains, a separately approved amendment should define a nested reference around U, permit an appropriately scaled source-selected regularisation grid, and explicitly retain the no-change candidate. No wider grid or U-plus-readout variant was run after seeing these results.

A causal labelled-prefix reference is the cleanest initial repair: fit only on the permitted prefix, form its features from past-only U states, and score every method after the same cut. Future assessment observations cannot enter its prefix calibration. For a readout change, solve mean squared error plus lambda times the squared deviation from the current readout; zero change must remain an available candidate. This is a proposed amendment, not a reinterpretation of the completed comparisons.

## Proposed correction and architecture

Keep the frozen source decoder and causal U path as the stable reference. Let p_move(t) be the source-trained neural movement probability, j(t) its fixed bin, and g_j the source-trained scalar gain. Consider

    y_hat_rho(t) = [1 + rho * (g_j(t) - 1)] * y_hat_U(t),  rho in {0, 1/4, 1/2, 3/4, 1}.

Caps and any rate limit must be selected and frozen using source/design data only. The rho = 0 candidate is exactly U. A scalar nonnegative gain preserves direction, so this mechanism cannot fix direction errors, remapping, unknown faults or every failure of a decoder.

Use four explicit components: causal features and U, a small bounded candidate set, a delayed semantic-evidence interface, and a shadow accept/retain/rollback controller. The semantic interface may receive permitted calibration anchors, task outcomes or reliable preferences for candidates. It must log what information was available and when. A candidate-independent neural likelihood is excluded as a sole acceptance signal by F0. A behavior-conditioned neural verifier remains an F1 hypothesis and cannot be promoted merely because it predicts held-out channels.

With paired intention/calibration anchors z, candidate utility can be estimated from differences in a pre-stated loss on matching observations. Select a candidate only when a conservative estimate of benefit exceeds a design-frozen margin; otherwise retain U. The accepted candidate affects later windows only. Maintain an immutable reference and log every proposal, rejection, acceptance and rollback. No new episodic memory should be added until the earlier-trigger-only and actual-parameter-reuse mechanisms are distinguishable.

This architecture is smaller than a freely adapting readout and has an explicit no-change option. It tests a correction beyond input normalisation. It does not presume that the intended six-capability architecture must contain these exact modules.

## Expected advantages and limitations

A small gain family has lower calibration dimensionality, makes an explicit source-observed amplitude bias testable, and permits direct comparison with a known strong baseline. It may require less semantic information than an unrestricted readout. These are hypotheses, not measured benefits of the proposed controller.

Movement probability is not an error detector. Gain can amplify noise, false movement and output bias. Independent labels or task structure may be delayed, noisy or unavailable; a single error flag may not rank competing corrections. Verification on recorded trajectories does not establish closed-loop causal benefit under user co-adaptation. Real intention and real task success remain distinct from recorded attempted-kinematic labels.

## Falsifiable pilot criteria

A future approved pilot should retain the existing C2/F1/F2 criteria: matched-bin mean gain over U of at least 0.02 R² in both familiar assessment sessions, no session loss beyond 0.005, no increase in the prespecified harmful-window share, utility Spearman at least 0.30 and AUROC at least 0.65 where both classes have adequate support, harmful acceptance at most 0.10, and acceptance coverage at least 0.20. Report every failed criterion. The current ungated gain baseline does not establish these safety conditions.

All candidate/cap/threshold choices must be locked on design data, never tuned on S4/S5. Those sessions are spent and can support only assessment-informed engineering evidence. Independent generalisation requires separately approved untouched data and a power plan. If feedback is simulated by revealing H1 labels, name it simulated feedback, record the information budget and delay, and do not call it real self-verification. New dataset acquisition and hardware work are not included.

Reject this pilot if its verification signal is invariant to behaviorally different candidates, if it remains a movement-only proxy after conditioning checks, if improvements require unavailable future information, or if acceptable aggregate accuracy still conceals unacceptable harm. Under those outcomes the next step is more informative feedback or a different justified model, not more modules.

No Gate 2 implementation, feedback experiment, new hyperparameter search or dataset acquisition has begun. Approval of a concrete amendment is required before proceeding.
