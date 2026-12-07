# Gate 2C amendment 2: deployed-decoder prior, reversible memory, aggregated feedback, calibrated uncertainty

**Status:** committed before any amendment-2 learning run. It was written after the Gate 2C development results (`docs/V2_GATE2C_DEV_REPORT.md`). The changes are therefore *motivated by development data* and test a revised algorithm on the same familiar sessions (H1 S2–S5, now in their third use). Results remain development evidence and establish neither novelty, feedback efficiency nor reliable autonomous correction.

**Owner-approved directions (2026-12-06):** items 2–8 of the owner's instruction. The research objective is unchanged: predict → recognise uncertainty → select a correction → obtain minimal feedback → learn → improve future decisions. The goal is to learn *which* corrections help and to reuse that knowledge, not simply to stop correcting.

## 1. Algorithm changes (class B; class N unchanged)

**A2.1 Prior from the deployed decoder's recipe.**
- Three chronological outer folds over S0 and S1, with a 35 s embargo (the Gate 2B fold construction).
- In each fold, a decoder with the deployed settings (4 lags, stride 8, alpha 3e5, U) is trained on the other folds and run causally on the held-out fold.
- Per-cell sufficient statistics Σ U'MY and Σ U'MU are pooled over the six held-out fold-session regions, giving g₀ = ΣZ/ΣX.
- Prior variance v₀ = max(variance of the six fold-session estimates, 0.1²). σ² is the out-of-fold residual variance per cell.
- These fold decoders see about two thirds of S0∪S1, rather than one session as in Gate 2C. A residual cross-session bias is still possible and will be reported.

**A2.2 Aggregated feedback.**
- One query returns the labels of a contiguous block of L bins inside the queried 1 s window.
- The update uses x = Σ_block U'MU and z = Σ_block U'MY with effective noise c_L σ².
- L ∈ {1, 5, 25, 50}, that is 20 ms, 100 ms, 0.5 s and 1 s.
- For L < 50 the block position is uniform within the window. L = 50 is the whole window (valid bins only).
- Cost is reported both per query and per labelled bin.

**A2.3 Calibrated uncertainty (the simplest form).**
- A single variance-inflation factor c_L per block length.
- It is chosen on source out-of-fold replays as the smallest c in {1, 2, 4, 8, 16, 32, 64} whose prequential 90% predictive coverage of z is at least 0.90. The predictive is N(m x, v x² + c_L σ² x).
- The same c_L enters the update, so the calibration and the learning rule are consistent.

**A2.4 Reversible, evidence-dependent harm memory.** Permanent suspension is replaced.
- Each cell keeps benefit statistics (n, Σd, Σd²) of *shadow* benefits d. A shadow benefit is the loss of U minus the loss of the pre-update posterior-mean correction, on each newly arrived block, computed before that block updates anything.
- Memory contributes these statistics from similar sessions as pseudo-observations, weighted by similarity w, discount κ = 0.25 and decay 0.5^(age/h), with h = 2 sessions.
- The cell status is recomputed after every arrival from the pooled (remembered plus new) statistics:
  - **harmful** if the 90% upper bound is below 0: deploy gain 1, but keep computing shadow benefits;
  - **verified** if the 90% lower bound is above 0;
  - otherwise **unverified**, deploying the posterior mean.
- A previously harmful cell becomes eligible again as soon as new shadow evidence lifts the pooled upper bound above 0. Remembered harm is discounted and decays, so it cannot block indefinitely.
- Gain evidence (precision, precision-weighted mean) is pooled with the same weights and decay.

**A2.5 Feedback schedule.** The fixed 5 s schedule is the baseline and the only schedule. The uncertainty trigger is retired, since it gave no benefit in Gate 2C.

## 2. Arms (identical decoder, cells, anchors and bins; L = 25 unless stated)

| Arm | Definition |
|---|---|
| U | V1 baseline, no correction |
| Fixed-A2 | g₀ from A2.1 applied without learning |
| NoMem | A2.1–A2.4 learning reset each session (no memory) |
| CarryAll | Pools all previous sessions without similarity, weight 1, no decay |
| **Selective-A2 (primary)** | Similarity-gated, decaying, reversible memory as above |
| Selective-G2C | Gate 2C memory (permanent suspension), kept for continuity |
| RandomMem | Selective-A2 with the retrieved cell mapping permuted (negative control) |
| NoVerify | Selective-A2 without status gating (posterior mean always deployed) |
| Decay ablation | Selective-A2 with h = 1 and h = ∞ |
| Aggregation study | NoMem and Selective-A2 at L = 1, 5, 25, 50 |

**Scenarios:**
- natural chronological S2→S5;
- all 24 session orders;
- contradiction (S4 decoder output × 0.5);
- context change (S5 neural shift on 30% of channels).

The two manipulated scenarios are the same synthetic injections as Gate 2C.

## 3. Decision decomposition (owner item 5)

These are computed per scored 1 s window, with u = loss(U) − loss(deployed) in M-normalised units:

- **Coverage:** fraction of windows where the deployed gain differs from 1 by more than 0.05.
- **Beneficial retained:** among windows where NoMem's correction was beneficial (u > 0.02), the fraction where this arm's correction was also beneficial.
- **Harmful prevented:** among windows where NoMem's correction was harmful (u < −0.02), the fraction where this arm's was not harmful.
- **Decision precision:** among applied, non-neutral windows, the fraction beneficial.
- **Cumulative error:** Σ loss(deployed) − Σ loss(U); variance-weighted R² and ΔR² vs U.
- **Learning curve:** occupancy-weighted |g − g*| after k = 0, 5, 10, 20, 40 arrived queries, by session position. g* is the evaluator-only per-session oracle cell gain.

## 4. Pre-registered development criteria (indications only)

| ID | Criterion |
|---|---|
| D1 decoding | Selective-A2 mean ΔR² vs U over positions 2–4 (24 orders) is > 0 and > NoMem's; order-level sign test reported |
| D2 harm without abstention | At positions 3–4, Selective-A2 harmful share ≤ 0.5 × NoMem's, **and** coverage ≥ 0.5 × NoMem's, **and** beneficial retained ≥ 0.7 |
| D3 reversibility | Contradiction scenario: Selective-A2 ΔR² on S4 ≥ NoMem's − 0.01, with at least one harmful cell reinstated in some session |
| D4 aggregation | Parameter error after 10 queries decreases with L in at least 3 of 4 steps (NoMem). Error per labelled bin is reported |
| D5 calibration | Anchor-block 90% predictive coverage in [0.85, 0.95] on each development session (Selective-A2 and NoMem) |
| D6 specificity | RandomMem not better than NoMem on harmful share or ΔR² at positions 2–4; decay ablation reported |
| D7 experience | At positions 3–4, Selective-A2 parameter error after 10 queries < NoMem's after 10, **and** ≤ NoMem's after 40 ("fewer queries for the same accuracy") |
| D8 latency | Per-bin cost reported; deployed class B per-bin work must stay O(1) |

A failure of any of D1, D2 or D7 means the amended algorithm has not shown useful, reusable correction knowledge on development data, and it is reported as such.

## 5. Procedure and integrity

1. Commit this amendment, the code, tests and config.
2. Run stage `source2` on S0/S1 only (out-of-fold prior and c_L) and commit its hashed freeze.
3. Run stage `dev2B` once on S2–S5.

The one-shot rule, stop rules (forbidden reads, leakage, hash mismatch, RuntimeWarning, CPU budget) and preservation rules carry over. The Gate 2C runs and the class N rerun stay unchanged. CPU allocation: 2400 s.
