# Phase III review record

## Protocol reviews (Codex CLI, read-only, before running)
- v1.0 draft → **REVISE**: R1 oracle disclosure; R2 freeze MobileSAM inference/post-processing; R3 hard controls/leakage; R4 key-aligned variable-N bootstrap + tests; R5 save all 480 masks + per-file SHA.
- v1.1 revised → **APPROVE** (protocol SHA `bc70f930b975704732121c6fcb2af987f8dfe95bd0665d64a83a87c3fb54e93e`). Explicit approval to create `research/pose-trust-iii` from `research/pose-trust-ii@b077d35`, commit/tag/push protocol+code before running, run 480 MobileSAM + 480 GT control + 480 predicted-mask predictions. Pre-run commit `7ac33fd82fa7f6babfaafbe89ddfb0112a32b21a`, tag `pose-trust-iii-protocol-v1`.

## Independent subagent audit (`independent-audit-iii`, read-only)
- Independently recomputed from CSV/PNG/splits: 480 unique keys/12 scenes; 480 masks SHA/shape/binary/area/bbox all match; mask IoU mean 0.80114456, median 0.87172453, range 0.09013424–0.97088913; GT control 0 mismatch vs Phase II; both-arm metrics and all 10k paired bootstrap draws/reported CIs matched; no GT leakage found; 8 tests passed.
- Raised non-numeric items: working tree at audit time was `research/pose-rerank` (another task's parallel branch; Phase III untouched); post-run point-table export was uncommitted; validator had a no-op check and could be hardened. Branch was switched back to `research/pose-trust-iii` before this commit; export/validator fixes and disclosure are included; no result values changed.
- Numeric/statistical conclusion: all core results reproduced; see `eval/` and REPORT.

## Codex result-stage audit
- First result audit (21:47) → **REQUEST_CHANGES**, **numerical results and leakage compliance all passed**. R1 only: REPORT ΔhitsPer480 *point estimate* was mislabeled −14.16 (bootstrap mean), correct point is **−14.00**; R2 only: remove “显著/明确下降” wording that could imply formal significance. No re-run requested.
- Author fixes: REPORT row changed to −14.00 [−25.44,−3.93]; lines 7/54 rewritten as descriptive hit count 230→216, ΔhitsPer480 CI fully below zero, risk point +1.97pp CI crosses zero, no equivalence/non-inferiority claim; “same 480 images” → “same 480 instances, 334 RGB”; README now says run in an isolated fresh worktree; validator no-op removed and mask shape/missing-zero checks added; final checksum/metadata refreshed.
- Re-review attempt after fixes at 21:51 CST hit the ChatGPT usage limit (reset Dec 23 00:11); **no new Codex verdict is claimed**. The initial result audit stated only R1/R2 were blocking; both were corrected exactly, no numeric or statistical change.

## Scope
Post-hoc on the same 480 Phase I/II instances; not independent validation. Oracle GT instance + known object identity + GT visible-mask bbox prompt; MobileSAM sees RGB+box only. This is a real segmenter prediction but **not** a full de-GT/automatic detector; see REPORT.md and PROTOCOL_CHANGES.md.
