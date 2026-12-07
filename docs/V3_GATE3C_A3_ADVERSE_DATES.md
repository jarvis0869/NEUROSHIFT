# Existing-artifact analysis of the three adverse F20 dates

Prepared for the Amendment 3 proposal. All observations below come from accepted A2 JSON outputs; no recording, new fit or memory experiment was used. The dates were identified before this amendment and remain in every registered panel.

| Date | F00 R² | F10 R² | F20 R² | H13 R² (privileged) | F20 angle | Valid future bins |
|---|---:|---:|---:|---:|---:|---:|
| 2018-01-08 | -0.048167 | -0.338201 | -0.408156 | -0.015356 | 76.269° | 101061 |
| 2018-01-17 | -0.071488 | -0.338295 | -0.373566 | -0.074426 | 77.599° | 56632 |
| 2018-06-11 | -0.187653 | -0.036631 | -0.045873 | 0.231890 | 59.376° | 2509 |

| Date | Max penalized condition | Max solve residual | Future target variance, x/y |
|---|---:|---:|---|
| 2018-01-08 | 187.534 | 7.2e-16 | [0.4845772331051539, 0.5105289078006411] |
| 2018-01-17 | 94.108 | 6.09e-16 | [0.48275884994517576, 0.46960557744843245] |
| 2018-06-11 | 105.620 | 7.16e-16 | [0.5213382963333572, 0.41988518055641655] |

All saved solves are finite, zero-jitter and below the registered numerical limits; target variances are far above the degeneracy threshold. This supplies no evidence of the archival-metadata bug causing these scores. It does not prove numerical implementation can never fail or identify the physiological cause.

On both January dates, F10 and F20 have poorer R² than the source-only map while their angular errors are lower. On June 11, F20 improves angular error over F10 while worsening future R², and its whole-session R² is positive. Squared-error magnitude and angular alignment are different criteria; feedback improvement is neither monotonic nor uniform across scoring periods. The two January privileged H13 references also remain negative. H13 is positive on June 11, with different labels, timing and fitting weights. It cannot isolate a causal explanation or establish a matched-budget rescue.

Possible explanations include source/current mapping shift, unrepresentative early queries, within-session change and imperfect task-direction labels. These remain hypotheses. No new decoder, gain, exclusion, regularizer or donor filter is chosen from these dates. A3 must report their full pooled/reset/recent/random comparisons alongside all other dates, including memory mass, canonical solve diagnostics, coefficient displacement, paid payload and chronological donor ages. These diagnostics cannot change a run or rescue the primary.

Source JSON records and exact input hashes are in [results/protocol_review/20261207T214126Z_gate3c_amendment3_freeze/analysis.json](../results/protocol_review/20261207T214126Z_gate3c_amendment3_freeze/analysis.json). The accepted run and reports remain unchanged.
