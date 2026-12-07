# Gate 3A: PRI-T acquisition and file-level audit

Date: 2026-12-06. Report: `results/v3/gate3a/prit_audit.json`. Tool: `benchmarks/neurobench/v3/prit_audit.py`.

## 1. Acquisition and integrity

- Downloaded by the owner in a browser via Dryad's whole-dataset download (folder `doi_10_5061_dryad_1jwstqk6g__v20250529`), under the temporary Mac storage exception.
- Mac SHA-256 `08bfbad8b1ac2059d40c8bdc3575c5d3c7911630a70b57b0028c7d85a6b31cd0`, 1,685,376,425 bytes. Transferred to the cloud in five parts; reassembled SHA-256 matches exactly.
- **The archive is truncated.** `gzip -t` reports an unexpected end of file. It is about 156 KB shorter than Dryad's stated storage size (1,685,544,141 bytes including the 10.9 KB README), and the Mac file has the same hash, so the shortfall came from the download, not the transfer.
- **Effect.** Members are stored in order T5 then simulator. All 5,054 T5 members are listed and extract without error; the break falls inside `simulator/HP_sweeps/regular/`, the authors' simulator hyperparameter sweeps, which V3 does not use. The archive's own CRC cannot be checked, so T5 integrity rests on the deflate stream decoding cleanly through every T5 member.
- Extracted: `README.md` and `T5/raw_data/` (8.0 GB) to `data/raw/prit/extracted/` (gitignored). `T5/methods/` (19.7 GB of the authors' precomputed scores) is not extracted yet.

## 2. Sessions and splits

| Split | Sessions in archive | Expected from code | Dates | Hours | Trials |
|---|---|---|---|---|---|
| DEV | 61 | 66 | 2016-09-26 to 2018-12-19 | 21.8 | 36,140 |
| VAL | 22 | 22 | 2019-01-09 to 2020-02-26 | 13.2 | 25,163 |
| EVAL | 20 | 20 | 2021-04-26 to 2021-07-26 | 3.5 | 7,863 |
| ONLINE_HOLDOUT | 6 session folders | 6 | 2022-06-08 to 2022-07-06 | not opened | not opened |
| UNASSIGNED | 5 session folders | 0 | 2022-05-16 to 2022-06-03 | not opened | not opened |

- Five DEV dates in the authors' code are not in the archive: 2018-04-25, 05-16, 06-06, 06-13, 08-04. Likely sessions the authors excluded; recorded, not substituted.
- The one-month online folder holds 11 session dates, not 6. The five earlier ones (May 16, 18, 23, 25, June 3) fall outside every frozen range. Per the split rule they are reported and **left untouched**. Proposed handling: treat all 11 online sessions as held out, since they are later than EVAL and come from the same online recalibration experiment as the six MINDFUL-overlap sessions.
- VAL, EVAL, ONLINE_HOLDOUT and UNASSIGNED were read for structure only. No outcome values were computed for them.

## 3. Audit items

| Item | Finding |
|---|---|
| Neural features | 192 channels of threshold-crossing counts (`TX`, uint16) at -3.5 x RMS in every session. The `spikePow` field exists but is empty in all 103 sessions. |
| Sampling resolution | **20 ms**, confirmed: system clock steps 20 ms and NSP clock steps 600 samples (30 kHz) in every session. |
| Field layout | 20 named fields, identical in all 103 sessions. The README omits `spikePow` (9), `decClick` (11), `decodingClick` (14) and `instructedDelays` (16). |
| Decoder parameters | Historical and newer: none stored. Online 2022: decoder files per block (`.mat` and `.pkl`; some need the authors' `stabilizer` module), plus `alpha`, `beta` and `bias` columns. |
| Online decoder outputs | Historical and newer: decoded velocity and decoded click per bin. Online: `raw_vel` and `cursor_vel`. |
| Targets and trajectories | Target position and size, cursor position and size, per bin, in all sessions. |
| Trial success and failure | `isSuccessful` per trial in all sessions. DEV: median success rate 0.989 (range 0.782 to 1.000); 1,150 failed trials over 61 sessions; 23 sessions have 10 or more failures. Online: game `state` 0 to 3 (not read). |
| Tasks | Block types `cursor` (100 sessions), `fitts` (29), `keyboard` (20). |
| Causal preprocessing | Threshold is a single -3.5 x RMS multiplier per session. **How and when the RMS was estimated is not recorded**, so threshold causality remains open (question 2 of outreach draft 1). Counts themselves are binned causally. The authors' smoothing is causal. Their baseline's screen alignment and HMM target grid use each session's full target extent: label-geometry lookahead, reported with the reproduction. |
| Semantic feedback available | Trial outcome (success or failure), on-target per bin, target identity per trial, click decoded and click used, instructed delays. No error labels, no participant report. |
| Recurring conditions | Not labelled. To be studied on DEV only. |
| MINDFUL overlap | Six online dates match MINDFUL T5 exactly (V3_DATA_STATUS.md). Unchanged. |

## 4. Implications for V3

- Errors are rare: about 3% of DEV trials fail. Any detection claim must handle this imbalance (precision and recall, not accuracy).
- Task errors here are failures of the **original** decoder in closed loop. They describe the recorded loop, not a replayed NeuroShift decoder.
- Only threshold crossings are usable; the protocol already assumes this.

## 5. Open items before Gate 3B

1. Your decision on the five UNASSIGNED online sessions (recommendation: hold out).
2. Threshold-RMS causality: needs the authors (draft 1, question 2).
3. Extract `T5/methods/` (19.7 GB) for baseline comparison; only DEV pairs will be read.
