# V3 migration and data recovery verification

This report records the migration from Claude's checkpoint `bd1b5af`. All historical commits, authorship, artifacts and milestone tags are preserved. The active branch is `experimental/v2`; future commits use the owner's configured identity. Claude's cloud workspace is separate and unavailable. No new cloud connection, dataset download or researcher outreach was attempted.

## Existing data recovered

The existing file `/Users/pingashvohra/Downloads/doi_10_5061_dryad_1jwstqk6g__v20250529.zip` contains `PRIT_paper_data.tar.gz`. The ZIP is 1,685,544,409 bytes. The complete tar member is 1,685,533,203 bytes and has SHA256 `12f60dce551336d6472b7743380b959092f0626184845da35c12377b7dd263f6`.

The first 1,685,376,425 compressed bytes have SHA256 `08bfbad8b1ac2059d40c8bdc3575c5d3c7911630a70b57b0028c7d85a6b31cd0`, exactly matching Claude's truncated copy. The existing ZIP therefore supplies its missing 156,778-byte suffix. Full ZIP-member and gzip CRC checks passed by streaming, without creating another tarball. The historical archive was truncated; its old transfer checksum alone did not prove completeness. This independently recovered copy is complete under these checks; an independent publisher per-file digest was unavailable.

Only the 61 DEV MAT members were opened/extracted. Names and sizes match the prior dataset audit. All extracted files have newly frozen SHA256 values in `configs/v3/dev_data_manifest.json`. There are 262,315,125 bytes of MAT recordings. No excluded recording payload was opened. Traversing archive headers or skipping compressed bytes is not analysis of protected recording outcomes.

Durable placement:

```
/Users/pingashvohra/code/NeuroShift/data/raw/prit/restored_dev/
  README.md
  PRITpaper2025/T5/raw_data/historical/
    t5.YYYY.MM.DD.mat
```

The temporary execution clone points to this directory through a symlink. Raw data remain ignored and uncommitted. The original ZIP and checksum are retained. Minimum restored recording storage is 262,315,125 bytes plus the small README and filesystem overhead. Up to 1,000,000,000 additional bytes were reserved for new research artifacts; another full archive or environment is unnecessary.

The loader verifies date allowlists before any file access, then exact size and SHA256 before MATLAB loading. The 2019 VAL, 2021 EVAL and all eleven 2022 online holdout recording payloads remain closed. The five additional online dates are captured only in `configs/v3/additional_online_holdouts.json`; original split boundaries are unchanged.

## Independent baseline verification

The retained baseline outputs contain 861 chronological DEV pairs on 42 sessions. Independent arithmetic on their stored scalars gives the following agreement with the authors' stored values:

| Method | Median absolute R2 discrepancy | Maximum nondegenerate discrepancy |
|---|---:|---:|
| norecal | 2.45158282564e-09 | 2.99755683608e-08 |
| meanrecal | 2.27457497282e-09 | 2.56937339738e-08 |
| suprecal | 1.88820359348e-09 | 2.18179961875e-08 |

The reported 46 degenerate values are method entries, not 46 distinct pairs: their union is 41 pairs, leaving 820 pairs. The maximum degenerate relative discrepancy is approximately 0.127%. The 40 HMM pairs have median absolute discrepancy 1.5148958476540741e-9 and maximum 5.174975505228829e-5; HMM correlation exceeds mean recalibration in 36/40. The retained supervised median is 0.3957449585222743 on the 820 nondegenerate pairs.

This confirms scalar agreement, not an independent reconstruction from per-bin predictions: the retained reproduction lacks those predictions and Claude's author-code environment is unavailable. The legacy script hardcodes a cloud environment path and needs the previously documented compatibility repairs. It forms displacement labels, whereas the approved V3 protocol specifies unit directions. New unit-direction replay scores cannot be compared directly with its 0.396 level. The published HMM parameters also overlap our protected time periods. The new source-geometry HMM is explicitly a causal comparison variant, not a second exact published reproduction.

The old baseline script loads a mixed precomputed-score container before filtering its entries to DEV. Its reported metrics are DEV-only, but deserialization is not a strict I/O firewall. This is a provenance/access limitation; it does not establish that protected outcomes were tuned against. New execution uses an extracted DEV-only tree and never opens those mixed containers.

## Format and causality findings

The README defines MATLAB one-based inclusive trial endpoints. A strict initial format check failed on 55/61 sessions because some intervals cross recording blocks or extend beyond the recording. The failed and repaired preflights are both retained. Before any new fit, the fixed policy conservatively excluded 190 incomplete/boundary trials from 36,140, leaving 35,950 complete trials before calibration-block exclusion. Endpoints were not shifted, sessions were not reassigned, and original trial IDs are retained.

Past-only half-Gaussian filtering, previous-completed-block means, feedback arrival times, chronological memory, unrevealed-label isolation and streaming/batch equivalence have automated tests. These establish downstream causality conditional on supplied features. The timing of RMS estimation for the recorded threshold crossings remains unresolved. Cursor-to-target direction is a task surrogate, not measured human intention. Replay cannot establish the user's response to a different decoder or its counterfactual closed-loop success.

The first DEV invocation failed on a relative source-freeze path before any recording read. Its traceback and empty read log are retained. The owner explicitly approved an unchanged-method retry; paths were canonicalized and regression-tested. The retry cannot override a completed/data-read attempt. No fitted setting or scientific threshold was changed.

Historical V1 noncausal retrieval, overwritten bias, supervised-normalization mismatch and release-boundary findings remain documented in the prior audit. The V3 code is a separate path; it neither silently repairs nor reinterprets those historical scores. Old Codex baseline-check logs, previously inaccessible to Claude, were recovered and preserved as provenance repairs.

## Exact required DEV filenames

The manifest supplies the corresponding sizes and hashes. All use the directory above.

- `t5.2016.09.26.mat`
- `t5.2016.09.28.mat`
- `t5.2016.10.03.mat`
- `t5.2016.10.05.mat`
- `t5.2016.10.07.mat`
- `t5.2016.10.10.mat`
- `t5.2016.10.12.mat`
- `t5.2016.10.13.mat`
- `t5.2016.10.17.mat`
- `t5.2016.10.19.mat`
- `t5.2016.10.24.mat`
- `t5.2016.10.26.mat`
- `t5.2016.10.31.mat`
- `t5.2016.12.06.mat`
- `t5.2016.12.08.mat`
- `t5.2016.12.15.mat`
- `t5.2016.12.16.mat`
- `t5.2016.12.19.mat`
- `t5.2016.12.21.mat`
- `t5.2017.01.04.mat`
- `t5.2017.01.30.mat`
- `t5.2017.02.15.mat`
- `t5.2017.02.22.mat`
- `t5.2017.03.30.mat`
- `t5.2017.04.26.mat`
- `t5.2017.05.24.mat`
- `t5.2017.05.31.mat`
- `t5.2017.07.07.mat`
- `t5.2017.07.31.mat`
- `t5.2017.08.04.mat`
- `t5.2017.08.07.mat`
- `t5.2017.09.20.mat`
- `t5.2017.12.27.mat`
- `t5.2018.01.08.mat`
- `t5.2018.01.17.mat`
- `t5.2018.01.19.mat`
- `t5.2018.01.22.mat`
- `t5.2018.01.24.mat`
- `t5.2018.04.09.mat`
- `t5.2018.04.16.mat`
- `t5.2018.04.18.mat`
- `t5.2018.04.23.mat`
- `t5.2018.05.14.mat`
- `t5.2018.06.11.mat`
- `t5.2018.06.25.mat`
- `t5.2018.06.27.mat`
- `t5.2018.07.02.mat`
- `t5.2018.07.06.mat`
- `t5.2018.07.11.mat`
- `t5.2018.07.25.mat`
- `t5.2018.07.27.mat`
- `t5.2018.08.06.mat`
- `t5.2018.08.08.mat`
- `t5.2018.08.22.mat`
- `t5.2018.09.17.mat`
- `t5.2018.10.24.mat`
- `t5.2018.11.21.mat`
- `t5.2018.11.28.mat`
- `t5.2018.12.12.mat`
- `t5.2018.12.17.mat`
- `t5.2018.12.19.mat`
