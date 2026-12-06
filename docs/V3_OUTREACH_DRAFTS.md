# V3 outreach drafts (for review, not sent)

Nothing has been sent. Replace `[Your name]` and `[affiliation]` before sending. Addresses marked "confirm" were not shown on a source page and must be taken from the paper's correspondence line.

| # | Recipient | Address | Verified from | Topic |
|---|---|---|---|---|
| 1 | Frank Willett (PRI-T, last author) | fwillett@stanford.edu | Correspondence line of Wilson et al. 2025 (Nat. Biomed. Eng.); Dryad page of the array release | PRI-T bin width, threshold causality, historical decoders, MINDFUL overlap, outcome-error data |
| 2 | Tsam Kiu Pun (MINDFUL, first author) | tsam_kiu_pun@brown.edu | Author affiliation record of Pun et al. 2024 (Commun. Biol. 7:1363, PMID 39433844) | Meaning of "non-causal" threshold crossings; causal version |
| 3 | Nick Hahn, Frank Willett (array release) | nickhahn26@gmail.com, fwillett@stanford.edu | Dryad page doi:10.5061/dryad.x0k6djj1h | MAD threshold window; target radius and trial outcome |
| 4 | Cynthia Chestek (Wallace et al. error data) | cchestek@umich.edu | Deep Blue README of doi:10.7302/np99-cz36 | Licence; additional days of trial data |

Not verified, so not used: Guy Wilson and Leigh Hochberg. Draft 1 goes to Frank Willett only; draft 2 to Tsam Kiu Pun only.

Drafts 1 and 3 both go to Frank Willett; send them as one message if you prefer.

---

## 1. PRI-T (Willett)

**Subject:** Questions about the PRI-T Dryad release (doi:10.5061/dryad.1jwstqk6g)

Dear Dr. Willett,

I am [Your name], a student at [affiliation], working on an open research project on error-aware, self-correcting decoders for intracortical BCIs. I plan to use your PRI-T release and to reproduce your published baselines before testing anything new. I have a few metadata questions I could not answer from the README or the nonstationarities repository:

1. What is the bin width of the historical and newer session files (`dat[12]`)?
2. Was the per-channel RMS threshold (`dat[13]`) set online from an earlier block, or computed offline over the whole session? Was the spike-band filter causal?
3. Are the decoder coefficients used online in the historical (2016 to 2021) sessions available anywhere?
4. The six 2022 one-month sessions appear to match the six T5 sessions in Pun et al. (MINDFUL, trial days 2121 to 2149) by their day spacing. Are they the same recordings?
5. Do you know of any released BrainGate data in which outcome-error activity, as studied by Even-Chen et al. (2018), can be analysed, or would such data be shareable on request?

I will cite the dataset and paper in any output. Thank you for releasing this data.

Best regards,
[Your name]

---

## 2. MINDFUL (Pun)

**Subject:** Causality of threshold crossings in the MINDFUL release (doi:10.5061/dryad.n2z34tn5s)

Dear Dr. Pun,

I am [Your name], a student at [affiliation], studying online error detection and recalibration for intracortical BCIs. I would like to use your MINDFUL dataset as a validation set, and I need to confirm one preprocessing detail.

The README describes the T5 `nctx` field as non-causal threshold crossings. Could you tell me which step is non-causal (for example a zero-phase spike filter, or a threshold computed over the whole session) and roughly how far ahead in time it looks? Is a causal version of the features available?

I would also be grateful to know whether the T5 sessions are the same recordings as the 2022 online sessions in Wilson et al.'s PRI-T release, since their day spacing matches.

Thank you for making this data public.

Best regards,
[Your name]

---

## 3. Array performance release (Hahn, Willett)

**Subject:** Questions about the decoding files in doi:10.5061/dryad.x0k6djj1h

Dear Dr. Hahn and Dr. Willett,

I am [Your name], a student at [affiliation], working on self-correcting intracortical decoders. Before deciding whether to use the decoding subset of your 20-year array release, I have three questions:

1. Over what window were the 1.4826 x MAD thresholds computed (whole session, first block, or a rolling window)?
2. Is the target radius or a trial success flag available for the decoding sessions?
3. Were the online decoder outputs recorded, and could they be shared?

Thank you for this release.

Best regards,
[Your name]

---

## 4. Error detection data (Chestek)

**Subject:** Licence and additional days for the Wallace et al. 2023 error dataset (doi:10.7302/np99-cz36)

Dear Dr. Chestek,

I am [Your name], a student at [affiliation], working on error-aware intracortical decoders. The README for the Wallace, Benyamini et al. dataset invites requests for additional data, so I am writing with two questions:

1. What licence applies to the Deep Blue deposit? I could not read it from the record page.
2. Would trial data from more experiment days (online brain control with error monitoring and correction) be shareable for non-commercial research, with citation?

Thank you for considering this.

Best regards,
[Your name]
