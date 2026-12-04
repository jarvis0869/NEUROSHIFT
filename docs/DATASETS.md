# Datasets

Status key: **verified** (checked against code or files), **from docs** (stated on an official page, not yet checked on files), **to verify** (must be filled in from the downloaded files or DANDI metadata).

Access note: the cloud workspace cannot reach `dandiarchive.org` (egress policy, HTTP 403 at the proxy, 2026-12-04). Data is acquired and processed on the author's local machine with `scripts/acquire_falcon_h1.sh`. The DANDI version and file checksums are recorded in `data/manifest.json`.

## Primary: FALCON H1 (DANDI 000954)

| Property | Value | Status |
|---|---|---|
| Modality | Intracortical Utah arrays, human motor cortex (arm and hand areas) | from docs |
| Participant | 1 (sub-HumanPitt in file names) | verified (`config.py`) |
| Task | Attempted 7-DoF reach and grasp of a virtual arm, open loop; phases: translation, orientation, grasp | from docs |
| Neural channels | 176 units in every file (the FALCON paper figure says 172; the files and evaluator say 176) | verified (manifest) |
| Neural features | Spike times in `nwbfile.units`, binned by the official loader | verified (`dataloaders.py`) |
| Bin size | 20 ms; `OpenLoopKinematics.rate` field stores 0.02 (a period, not Hz); timestamps evenly spaced in every file | verified (manifest) |
| Behaviour | `OpenLoopKinematicsVelocity`, 7 dims | verified |
| Masks | `eval_mask` per bin (older files: inverse of `Blacklist`) | verified |
| Trial markers | `TrialNum` | verified |
| Sessions | 13: S0–S5 held-in, S6–S12 held-out; dates shifted (19250101–19250209), about 40 days | verified (`config.py`, `evaluator.py`) |
| Files per session | 2–3 "sets" per session | verified |
| Public splits | held-in calib, held-in minival, held-out calib (small) | verified (README) |
| Private split | held-out evaluation; EvalAI only | verified (README) |
| Closed-loop interaction | None | from docs |
| Error-related annotations | None | from docs |
| License | CC-BY-4.0 (dandiset.yaml) | verified |
| Size on disk | 102.3 MB, 40 NWB files (13 held-in calib, 13 minival, 14 held-out calib) | verified |
| Official metric | Per-session variance-weighted R² on `eval_mask` bins; mean and std across sessions | verified (`evaluator.py`) |
| Official reference numbers | README: sklearn linear decoder CV fit 0.26; held-in minival mean 0.195 | from docs |

Implications for NeuroShift:

- Held-out labelled data is only the small calibration split. It is both the adaptation stream and the retrospective evaluation target. Unsupervised modes never read its labels online. Few-shot modes take labels only from the start of each session and are scored on the rest.
- Because the task is open loop, decoded output never affects the participant. Adaptation effects on the user cannot be studied.

## Measured stream lengths (data/manifest.json)

| Split | Per session | Total |
|---|---|---|
| Held-in calibration S0–S5 | 17,275–25,524 bins (345–510 s) | 135,991 bins (45 min) |
| Minival S0–S5 | 3,037–5,283 bins | 20,920 bins |
| Held-out calibration S6–S12 | 4,672–5,303 bins (93–106 s) | 34,490 bins (11.5 min) |

Binning by `neuroshift.data.falcon_h1` equals the official FALCON `bin_units` exactly on real files (`tests/regression/test_h1_real.py`).

## Considered, not used in v1

| Dataset | Why considered | Why not in v1 |
|---|---|---|
| FALCON M1 (000941, 001209) | Monkey reach/grasp, EMG targets, 4 held-in and 3 held-out sessions | EMG outputs; secondary replication target |
| FALCON M2 (000953) | Monkey finger velocity, 2 outputs, 7 held-in and 6 held-out runs | Good replication target for v2 |
| FALCON H2 (000950) | Human handwriting | Discrete character outputs; different problem |
| BNCI 2015-013 ErrP (NEMAR nm000168) | Real ErrPs, 6 subjects, 64-ch EEG, 512 Hz; CC-BY-NC-ND-4.0 per EEGDash | EEG, other subjects, observation task. Only as a separate Mode E study of feedback noise. Never fused with H1 |
| Wilson et al. T5 data (Dryad) | Closed-loop human cursor data with targets | Would allow RTI-type feedback; 1.69 GB; licence and size to check; v2 candidate |
| NoMAD data (Dryad) | Two monkey sessions, 192 ch, 20 ms bins | Only two sessions |

## Acquisition

`scripts/acquire_falcon_h1.sh` (run locally):

1. `pip install dandi` into the project environment.
2. `dandi download DANDI:000954/<version>` into `data/raw/000954/`.
3. `python scripts/build_manifest.py` writes `data/manifest.json`: DANDI version, every file path, size, SHA-256, split (held-in calib / minival / held-out calib), session ID via FALCON's `H1_NEW_TO_OLD` map, channel count, bin count, and `eval_mask` coverage.

Data files are not committed. The manifest is.
