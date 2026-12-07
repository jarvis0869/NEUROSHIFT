# Approved Gate 1 execution freeze

The owner explicitly approved Gate 1 on 2026-12-04 against protocol revision `4056313b28766cd9d07fbe42ab4cac84ce0f6c06`. C0/C1 diagnostics and F0 tests are authorised. C2 and F1/F2/F3 remain outside this milestone. No V1 result or algorithm is changed.

The complete configuration is `configs/v2/gate1.json`; its expanded fit plan covers every privileged family, outer fold and labelled-prefix budget for S3 design and S4/S5 retrospective assessment. `gate1_data_manifest.json` commits the allowed file hashes, lengths, session roles, boundaries and seeded channel partition. Only the thirteen listed held-in calibration files are available to the runner. No held-out raw/cache input is mounted in the temporary checkout.

The implementation resolves details left open by the protocol without adding experimental families:

- All privileged calibration models use immutable source-normalised coordinates. This prevents evaluation-fold neural statistics entering an offline calibration fit. U remains an independently replayed, past-only baseline. The static affine/rotation classes are finite comparisons and do not contain every time-varying U trajectory; none is called a universal upper bound.
- Source models are fitted on S0/S1/S2 for S3 selection, then S0/S1/S2/S3 for both S4 and S5. The saved V1 final decoder is never loaded. Output-gain training uses source-session-out U predictions and source-only movement labels. Historical V1 gains are context, not fresh validation or a target for tuning.
- Reduced-rank ridge implements the approved reduced-rank/PLS family. The protocol's ranks are capped by output rank and deduplicated. Kalman controls use a source-standardised kinematic state and fixed source PCA observations, stable ridge dynamics and a causal steady-state filter. There is no backward smoother.
- Nested selection uses three blocked inner folds, the committed ten-second embargo and calibration-only scores. When too few inner folds survive, a cell is unavailable with an explicit reason. The ten-second labelled prefix cannot support that embargo. Fixed-setting coordinate-consistent few-shot baselines still execute at every prefix budget.
- The readout prior is mapped into new normalisation coordinates. The same-function invariant applies after full lag history exists; the initial history interval is excluded uniformly from assessment. Inference APIs do not receive labels.
- Rotation fitting is a finite Cayley-parameterised orthogonal optimisation with the committed starts and iteration limits. All convergence statuses are saved. An optimisation failure cannot establish absence of rotational headroom.
- The total research CPU budget includes earlier failed Gate 1 runs. A process CPU limit and aggregate artifact-size checks enforce the cap, with a small reserve for engineering checks. No new runtime dependency is introduced.

The initial environment had macOS-offloaded, dataless executables. A temporary checkout and an environment containing the already-declared dependencies avoid changing the original environment. The unchanged baseline suite passed before research execution; synthetic development tests verify implementation before the freeze. Reported F0 tests are rerun on the committed experiment revision and retained in its run directory.

Every run must start from clean committed code, preserve failures, store the complete package freeze and read log, and write into a new V2 directory. Results will be reviewed at Gate 1 before any Gate 2 implementation.

After the completed experiments, file lookup was made portable to the original nested DANDI extraction layout. It matches only committed allowlisted basenames and verifies the same data hashes before loading. Synthetic filesystem tests check that a forbidden file is neither read nor hashed. This path-resolution change does not change any model, fit, config or recorded prediction, and no additional scientific run was performed for it.
