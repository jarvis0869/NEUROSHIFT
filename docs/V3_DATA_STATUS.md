# V3 data status and PRI-T pre-download audit

Date: 2026-12-06. Status: **PRI-T approved but not downloaded (network block). MINDFUL conditional, not downloaded.**

## 1. Licensing and access checks

| Item | Result |
|---|---|
| PRI-T licence | CC0. Dryad publishes every dataset under CC0 (Dryad publication policy). Citation is a courtesy. T11 personal-use data was withheld by the authors and is not in the release. |
| PRI-T access from the cloud workspace | **Blocked.** `datadryad.org` is refused by the session egress proxy (CONNECT 403). |
| PRI-T access from the linked desktop VM | **Blocked.** Same proxy refusal. |
| Workaround policy | Not attempted. The proxy rules say not to route around a policy denial, and your standing rule keeps datasets off the Mac. |
| MINDFUL on Dryad | Same block as PRI-T. |
| MINDFUL on NEMAR (nm001016 v1.0.2) | CC0-1.0. Metadata repository on GitHub cloned (annex pointers only, 2.5 MB, no data). Data host `data.nemar.org` is **blocked** from the cloud (no connection). The anonymous S3 bucket answers but data was not requested. |

### Does NEMAR resolve the MINDFUL access limitation? No.

1. Its main download host is blocked from the cloud too.
2. The NEMAR conversion is BIDS iEEG: 192 neural channels at 50 Hz plus `events.tsv` with trial onset, duration and task name only. Cursor position, target position, decoded velocity and trial success are **not** carried over. Those are the fields MINDFUL would be used for.
3. NEMAR's own sidecars for T5 label the neural feature `NonCausalThresholdCrossings` (20 ms, "nctx"), and its README describes the signal as spike-band power. The two statements disagree; the sidecar matches the Dryad README for T5. The causality question is unresolved either way.

### MINDFUL T5 is the same recordings as PRI-T's online sessions

The PRI-T code references six 2022 session dates (2022-06-08, 06-13, 06-15, 06-20, 06-22, 07-06). Their day offsets from the first, shifted to MINDFUL's first T5 day (2121), are 2121, 2126, 2128, 2133, 2135 and 2149: an exact match to MINDFUL's six T5 sessions. Both are Fitts tasks over 28 days. This implies an implant reference date of 2016-08-17. It is an inference from dates, to be confirmed with the authors, but it is strong enough that MINDFUL T5 **cannot** serve as independent validation for PRI-T. Both are placed in the untouched `ONLINE_HOLDOUT` split. MINDFUL T11 remains a possible cross-participant check.

## 2. PRI-T audit from released documentation and code (no data)

Source: Dryad README and `github.com/guyhwilson/nonstationarities` at commit 844f489.

| Audit item | What is known | Still needs the data |
|---|---|---|
| Session count and chronology | Code references 114 T5 session dates: 88 historical (2016-09-26 to 2020-02-26), 20 newer (2021-04-26 to 2021-07-26), 6 online (2022-06-08 to 2022-07-06). List in `configs/v3/prit_session_dates_from_code.txt`. | Actual file count; sessions dropped as "bad" by the authors |
| Neural features | 192 channels of binned threshold-crossing counts (`dat[12]`), plus the per-channel RMS threshold (`dat[13]`). Online sessions: `neural`, 192 binned spike counts. No spike-band power listed. | Threshold multiplier |
| Sampling resolution | Not stated. The authors' simulator uses 20 ms. | Bin width from the clocks (`dat[4]`, `dat[5]`) |
| Decoder parameters | Online 2022 sessions: smoothing `alpha`, gain `beta`, `bias_killer` state, and per the Dryad page, decoder coefficients and bias. Historical sessions: **no decoder coefficients listed.** | Whether historical decoders can be recovered |
| Online decoder outputs | Historical: decoded velocity and decoded click per bin. Online: `raw_vel` before smoothing and gain, and `cursor_vel`. | None |
| Targets and trajectories | Target position and size, cursor position and size per bin; target radius per trial (online). | Screen realignment handling (authors have a screen-realignment notebook) |
| Trial success and failure | Historical: per-trial success indicator (`dat[19]`). Online: game `state` (0 play, 1 hover, 2 success, 3 failure). | Failure rate per session |
| Causal preprocessing | The authors' smoothing option is a causal half-Gaussian. Their block-wise mean subtraction uses the **prior** block for test data (causal). Open: whether the RMS threshold was set online from an earlier block or computed offline from the whole session; whether the spike filter was causal. | Contact the authors |
| Semantic feedback available | Trial outcome (success or failure), target identity at trial end, on-target and hover state, click. No explicit error labels and no participant report. | None |
| Recurring conditions | Not labelled. A 5.8-year span with a 14-month gap (2020-02 to 2021-04) gives room for recurrence to be tested, not assumed. | Session-key analysis on DEV only |
| Overlap with MINDFUL | T5: the six online sessions (see above). T11: none (PRI-T has no T11 data). | Confirmation from the authors |

## 3. What the data can and cannot show

- **Recorded task error versus human intention.** The intention label used by Wilson et al. is the cursor-to-target vector. It is an assumption about intention, not a measurement of it. A failed trial records a task outcome, not why it failed. V3 reports both separately.
- **Offline replay versus closed-loop intervention.** All recorded cursor trajectories were produced by T5 reacting to the *original* online decoder. Replaying the neural data through a NeuroShift decoder estimates what that decoder would have output for the same neural activity. It does not show what T5 would have done in response, so it cannot measure closed-loop success of a new decoder. Only the 2022 online sessions contain genuine closed-loop comparisons, and those were of the authors' methods.

## 4. Options to unblock PRI-T (your decision)

1. **Allowlist** `datadryad.org` for this workspace (organisation owners: Admin settings, Capabilities). Cleanest; keeps data in the cloud.
2. **Manual transit:** you download the 1.69 GB archive on the Mac, and I stage it to the cloud in parts under 400 MB, then the Mac copies are removed with your permission. Uses about 3.4 GB of Mac disk temporarily, so it needs your explicit override of the storage rule.
3. **Wait for author contact** if they can share through a host the workspace can reach. Slowest, and uncertain: on 2026-12-06 the DANDI API was also refused by the proxy, although H1 was downloaded from DANDI earlier, so the allowlist has changed since.

## 5. Approved acquisition route (2026-12-06, temporary Mac exception up to 3.4 GB)

- Official source: https://datadryad.org/dataset/doi:10.5061/dryad.1jwstqk6g (version 4, Dryad version id 367433). Licence confirmed through the Dryad API: CC0-1.0. Dataset storage size 1,685,544,141 bytes including the 10.94 KB README, so the archive should be about 1,685,533,000 bytes.
- Local placement: `~/code/NeuroShift/data/raw/prit/PRIT_paper_data.tar.gz` (already gitignored by `data/raw/`).
- Transfer: SHA-256 on the Mac, split into parts of 350 MiB, staged to the cloud one part per call, reassembled, SHA-256 compared, then `gzip -t` and a full `tar -t` listing.
- Per-file Dryad checksums could not be read (the files endpoint was refused), so integrity rests on the Mac-to-cloud SHA-256 match plus the gzip CRC.
- Deletion of the Mac copies is requested only after the cloud copy verifies.

## Local recovery status, superseding the earlier acquisition status

An existing Downloads ZIP was located and reused on the owner's instruction. No new dataset download occurred. Its complete tarball extends the old truncated copy by156,778 bytes, with the historical prefix hash matching exactly and full ZIP/gzip CRC verification. Only61 DEV MAT files were extracted and hashed. They now reside at `/Users/pingashvohra/code/NeuroShift/data/raw/prit/restored_dev/PRITpaper2025/T5/raw_data/historical/`. The original ZIP and checksum remain intact. The original split file is unchanged; all11 online dates are protected through an additive holdout overlay. The restored DEV files total262,315,125 bytes. Details, exact filenames, hashes, archive limitations and baseline verification scope are in `docs/V3_MIGRATION_VERIFICATION.md` and `configs/v3/dev_data_manifest.json`. RMS-estimation causality remains unresolved.
