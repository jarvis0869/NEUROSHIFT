# Repository publication audit

Date: 2026-12-06 (America/Toronto). Scope: publication and merge preparation only. **Main is not merged. No scientific protocol, split, model, accepted result or threshold is changed. No new research experiment is run.** Gate 3C remains accepted as a completed DEV experiment with mixed outcomes. The requested next amendment is paused separately, not adopted or executed.

## 1. Verified publication gap

| Item at audit start | Verified state |
|---|---|
| GitHub default branch | `main` |
| Main head | `6a7bd30b9b93da775da0be5a68d51afa53c342c1` |
| V2 head | `bbda594124f657ebbb8ef7bbad7d67c38c1d3b6b` |
| Tracked main files | 277 |
| Tracked V2 files | 1298 |
| Files present only on V2 | 1021 |
| Files present only on main | 0 |
| V3 result files on V2 / main | 193 / 0 |
| V2 commits ahead of main | 48 |
| Main is an ancestor of V2 | Yes; fast-forward integration is possible |

The 193 accepted V3 result files were already on GitHub's V2 branch. They were missing from the default branch, not globally absent from GitHub. All accepted research commits found in local branches and Claude transfer bundles are already reachable from the published V2 head.

## 2. Accessible local inventory

The original checkout, Gate 1 checkout, V3 takeover checkout and initial Codex work copy were inspected. The inventory covers local branch refs, all untracked paths, and ignored-file metadata. Raw recording payloads and credentials are not opened. A project-name search across Documents/Codex found no additional NeuroShift research checkout beyond these known copies. Named project PDFs/archives in Downloads and accessible Claude project-name paths were checked; unrelated projects were excluded.

| Checkout alias | Local branches | Initial untracked | Ignored paths |
|---|---:|---:|---:|
| original | 2 | 5 | 12031 |
| gate1 | 1 | 3 | 140 |
| v3 | 1 | 0 | 152 |
| initial_work_copy | 3 | 0 | 16581 |

The five `.sync` bundles (`v3review`, `v3sync`, `v3prep`, `v3a`, `v3b`) contain already-published ancestor heads. They remain intact locally and are now explicitly ignored. No bundle, cache, virtual environment or raw dataset is added to Git. Three untracked Gate 2B source drafts in the old Gate 1 checkout are preserved as inactive, byte-exact source text, with their original baseline and hashes.

Claude's separate cloud workspace has no authorized shared mount or connection. Untransferred cloud-only files cannot be inspected; no claim of a global cloud-filesystem audit is made. The accepted synchronized reports and bundle heads are accounted for.

## 3. External deliveries and recovery

Of 112 delivered files outside the repository, 68 exactly match artifacts already published on V2, one is an older version reachable in GitHub history, and 43 were absent from published history. The missing items are primarily CI/verification records, historical delivery indexes and delivered report variants, not 43 new experiments. The older capability-matrix version was verified in commit `df887390d98c9199f380d908b781417267039da8` and is linked through the recovery manifest.

Recovery adds 101 archival files (2708631 bytes): 51 delivered files, 30 V3/helper records, 3 abandoned drafts, 11 supporting helper/source-metadata files and 6 failure logs. Eight already-published payloads are included with the complete old synthetic engineering smoke snapshot so that its historical run is self-contained; they are not additional scientific results. All other exact duplicates resolve to canonical paths through the manifest.

The imported files retain their original bytes. They are not rewritten to hide errors, repair old conclusions or invent provenance. Archived delivery links can contain historical local paths; the new research index supplies current canonical links. `.py.txt` snapshots are historical documents, not current executable modules. Their unsupported paths are not presented as portable drivers.

[Recovery manifest](publication/RECOVERED_FILES.json) provides every source alias, SHA256, destination, duplicate mapping and historical revision. [Local inventory](publication/LOCAL_INVENTORY.json) records checkout/bundle coverage and exclusions. [Accepted result blobs](publication/ACCEPTED_RESULTS.json) protects all 1,088 prior result files through Gate 3C.

## 4. Deliberate exclusions and preservation

- Raw PRI-T/H1 recordings and caches, existing Downloads data archives, virtual environments, bytecode, font/tool caches and build outputs remain outside publication. Dataset archives receive metadata-only inventory, not a payload read.
- Credentials and `.env` files are excluded. Explicit `.env` and `.sync` ignore rules reduce accidental staging risk. No credential is copied or logged by this audit.
- Two older V1 presentation PDFs were text-checked and visually reviewed. Their scientific material is covered by canonical V1 reports; their personal narrative is not needed for the research record. The original PDFs remain local and are not published automatically.
- An unfinished new Gate 3C amendment draft is preserved outside the active tree. It is not published as an adopted protocol during this audit.
- Third-party reference source snapshots and redundant temporary success/lint logs remain local. Historical failure logs missing from the canonical record are recovered instead of silently discarded.

Original external files and all transfer bundles remain intact. The existing MIT licence is retained, no licence change or unlicensed author-code vendoring occurs, and no runtime dependency is added.

## 5. Scientific presentation

The README now leads with the ongoing six-part objective and the actual V3 architecture. It reports the two DEV criteria met and the four that failed, alongside the negative absolute R² and poor task angular error. Pooled memory is a leading research candidate, not a validated deployment default. Selective memory, error awareness and reliable autonomous verification are not claimed to work. A neural-residual extension is an unimplemented proposal, not an evaluated component.

The research index links V1, all V2 gates and amendments, V3 data/baseline/replay evidence, mathematics, figures, failed attempts and verification. The original README is retained as a historical snapshot. All original result blobs, study protocols, configuration values, milestone tags and historical attribution are preserved. Raw threshold causality, the task-intention surrogate, the offline-replay limit and published-baseline target/access differences remain explicit.

## 6. Reproducibility and checks

[Reproducibility instructions](REPRODUCIBILITY.md) distinguish metric reconstruction from raw replay and independent validation. Artifact-only readers can write to fresh external scratch directories, avoiding accidental changes to canonical run ledgers. No new raw-model experiment is needed for this publication audit.

A new publication regression checks all accepted result Git blobs, retained ancestry, recovered-file hashes, entrypoint links and exclusion of raw data/credentials/transfer bundles. It supplements the existing causal, artifact and synthetic tests. Final pytest, lint, formatting, type, dependency and exact-revision CI evidence are recorded in the publication verification record. Existing four skips remain disclosed. Engineering-only smoke execution is not described as a scientific experiment.

## 7. Merge plan and approval boundary

Prepare the integration from `experimental/v2` into `main`, retaining every existing commit. A fast-forward is valid because main is already an ancestor; a normal merge commit also preserves ancestry. **Do not squash, rebase, force-push, move tags, or replace main with an unrelated tree.** Recheck the main head and candidate revision immediately before the approved integration. If main advances, repeat mergeability and CI verification instead of overwriting it.

This audit prepares and verifies the candidate and review material. `main` and GitHub's default-branch setting remain unchanged. Merge readiness requires all publication checks and exact-revision CI to pass and the merge tree to match the reviewed full-research tree. The final delivery records candidate commit, CI/PR links and main head. Actual integration waits for the owner's approval.

After approval, the history-preserving integration will make default `main` represent the complete research record. It does not authorize independent validation, evaluation, online-holdout access, a new amendment experiment, hardware work or external submission.

## 8. Completed local verification

The full local suite passed **207 tests**, with **4 pre-existing skips**; lint, formatting, type checking, dependency consistency and the synthetic engineering smoke all passed. Logs, commands, environment and timings: [results/publication/20261207T032459Z_engineering/checks.json](../results/publication/20261207T032459Z_engineering/checks.json). No test was bypassed. The smoke uses the existing synthetic fixture configuration and is not a new research experiment.

[Publication integrity evidence](../results/publication/20261207T032834Z_verification/verification.json) verifies all 1,088 accepted result blobs, 101 archive hashes, 29 frozen protocol/configuration blobs and three tags. Scientific source, benchmark, configuration and submission trees have no changes from the accepted Gate3C checkpoint. The merge-tree dry run matches the complete candidate tree exactly. Exact final-revision push CI and the draft merge proposal are linked in the owner delivery; this committed local record is not itself evidence of a future CI outcome.

## 9. Security-scan scope and limitation

GitGuardian returned neutral on the large draft pull request because its configured size limit prevented scanning. This is not a completed GitGuardian security review. A separate local known-signature scan covered all 1,321 unique historical blobs reachable from publication-checkout refs (570,284,558 bytes) at `a42619bbc8ac353fb36ebcca9140f2b2c863fd43`, including the full tracked tree. No supported credential/private-key signatures or forbidden tracked raw/cache/credential paths were found. The [machine-readable review](publication/SECURITY_REVIEW.json) and [exact scan source snapshot](publication/SECURITY_SCAN_SOURCE.py.txt) retain scope and reproducibility. This scan cannot prove absence of arbitrary passwords or unknown token formats. The subsequent publication change adds only this security evidence and disclosure; it changes no scientific result or executable research code.
