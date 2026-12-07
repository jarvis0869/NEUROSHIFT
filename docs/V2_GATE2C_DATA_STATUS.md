# Gate 2C external data: verification status (2026-12-06)

Both acquisitions were conditionally approved. Neither condition is met yet, so **nothing has been downloaded**.

| Check | LINK (DANDI 001201) | MINDFUL (Dryad 10.5061/dryad.n2z34tn5s) |
|---|---|---|
| Licence | Not stated on the author page. The earlier API read (2026-12-05) recorded CC-BY-4.0. DANDI refused automated reads today (robots), so it could not be re-verified. **Unverified today** | The Dryad page fetched today states **no licence**. The earlier JSON-LD read (2026-12-05) recorded CC0-1.0. **Conflict; unresolved** |
| Usage notes | Cite the LINK paper and DANDI | Page carries an FDA notice: "Investigational device. Limited by Federal law to investigational use" |
| Size | Total about 12.6 GB (earlier API read); per-file sizes not visible today | 411.95 MB zip plus README |
| Participants and sessions | One rhesus macaque; 312 sessions on 303 days over 1,242 days; 375 trials per session | T5: 6 sessions over 28 days (fixed linear decoder); T11: 15 sessions over about 4 months (fixed RNN decoder) |
| Features and resolution | Threshold crossings and spiking-band power; 20 ms bins. **Causality not stated** | Threshold crossings described in the README as **non-causal**; spike-band power (250–5000 Hz) with **no causality statement**; 20 ms bins |
| Targets and outcomes | Finger angles; center-out and random-target sessions; closed-loop vs open-loop not specified | Inferred cursor-to-target vector, decoded velocity, cursor and target position, success, time to target, path efficiency |
| Cloud transfer | The cloud workspace cannot reach DANDI (network allowlist) | The cloud workspace cannot reach Dryad (network allowlist) |

**Consequences:**
- No untouched evaluation split can be frozen for either dataset until file-level manifests are readable.
- Acquisition needs a route that does not use the Mac's disk. Downloading through the Mac and moving the files to the cloud would temporarily need up to about 1 GB of Mac storage per transfer, plus permission to delete afterwards.
- MINDFUL additionally needs causal features: only spike-band power is a candidate, and its causality is unknown.

Both points are owner decisions for the review gate.
