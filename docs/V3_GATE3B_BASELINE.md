# Gate 3B: Wilson et al. baseline reproduction (DEV only)

Date: 2026-12-06. Script: `benchmarks/neurobench/v3/gate3b_wilson.py`. Results: `results/v3/gate3b/linear_dev_pairs.json`, `results/v3/gate3b/hmm_dev_pairs.json`. Authors' code: `guyhwilson/nonstationarities` at 844f489, run in a pinned Python 3.10 environment.

**Verdict: pass.** Criterion (protocol section 6): median absolute R^2 difference at most 0.02 against the authors' stored scores on the same DEV pairs.

## 1. Scope and split discipline

- The authors scored all 2,628 ordered pairs of 73 sessions (each method). Of these, 861 are DEV-DEV pairs over 42 DEV sessions. All other pairs (VAL or EVAL involved) were discarded by file name before any metric field was read.
- Linear baselines: all 861 DEV pairs. HMM (PRI-T): 40 DEV pairs drawn with seed 0, fixed in the script before running.

## 2. Agreement with the authors' stored scores

| Method | Pairs | Median abs. R^2 difference | Max abs. difference | Max Pearson r difference |
|---|---|---|---|---|
| No recalibration | 861 | 0.0000 | 3.0e-8 (non-degenerate) | 3.4e-5 |
| Mean recalibration | 861 | 0.0000 | 3.0e-8 (non-degenerate) | 3.3e-5 |
| Supervised recalibration | 861 | 0.0000 | 3.0e-8 (non-degenerate) | 1.4e-5 |
| HMM (PRI-T) | 40 | 1.5e-9 | 5.2e-5 | 1.2e-4 |

Degenerate pairs: 46 entries reach |R^2| > 10 on **both** sides (up to about 1e21), almost all with session 2018-04-09 as the target. Our values agree with theirs to 0.13% relative. These are ill-conditioned fits, not reproduction errors, and are excluded from the levels below.

## 3. DEV baseline levels (for later comparison)

Over 820 non-degenerate DEV pairs:

| Method | R^2 median [IQR] | Pearson r median |
|---|---|---|
| No recalibration | -0.164 [-0.305, -0.025] | 0.094 |
| Mean recalibration | -0.077 [-0.186, 0.031] | 0.102 |
| Supervised recalibration | 0.396 [0.162, 0.484] | 0.658 |

On the 40-pair subset (median 292 days apart): HMM R^2 -0.013, r 0.192; mean recalibration R^2 -0.054, r 0.105; supervised R^2 0.380, r 0.626. HMM beats mean recalibration on r in 36 of 40 pairs.

These are offline replay numbers on the intention label (target minus cursor). They are not closed-loop performance.

## 4. Deviations from the released code (all logged)

1. `get_BlockwiseMeanSubtracted`, called by the authors' dataset notebook, exists only in a Jupyter checkpoint file (`utils/recalibration/.ipynb_checkpoints/`). Used as is, via a renamed copy.
2. `sweep_utils.test_HMM` passes `return_viterbi_prob` to `HMMRecalibration.recalibrate`, which the released `hmm.py` does not accept.
3. The released `recalibrate` takes the maximum over axis 0 of a time x states array and cannot run. We use axis 1 (per-timepoint maximum state probability, squared, as weighted least-squares weights). The near-exact match confirms this is what the authors ran.
4. `alignTaskScreens` loads `../utils/misc_data/screen_realignments.npy` by relative path, so the script runs from the repo's `notebooks/` folder.
5. Memory: the authors' score entries carry a 400 x 400 transition matrix each; only scalar fields are kept.

## 5. Caveats for V3 comparisons

- **Hyperparameter leakage in the baseline.** The authors chose HMM settings (kappa 2, inflection 70, exponent 0.5, stay probability 0.999, 20 x 20 grid) from sweeps over their full period, which includes our VAL and EVAL sessions. Any NeuroShift comparison on EVAL must state this; it favours the baseline.
- **Label-geometry lookahead.** Screen bounds for the HMM target grid and the screen realignment use each session's full set of target positions.
- **Pair-level, not session-level.** The authors' metric trains on half the blocks of the new session; it is not a streaming evaluation. V3's streaming protocol will report both.
- Mean recalibration is negative R^2 at the median: the intention label's scale is poorly matched by a fixed decoder. Pearson r is the more stable comparison.
