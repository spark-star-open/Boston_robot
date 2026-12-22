# Phase II review record

## Pre-run protocol reviews (Codex CLI, read-only)
- v1.0 draft → **REVISE** (five required changes: stress/predictor precision conflict; exclude dev in C; complete C risk/tie/zero-accept rules; leak test must cover threshold fitting; D validation/missing/tie rules).
- v1.1 revised → **APPROVE** (protocol SHA `0559afb5afa1c4f02458007d126e99ab346da1f62f581562e329dcbd57b73423`). Explicit approval to create `research/pose-trust-ii`, commit/tag/push protocol, run C/D and later commit results. Pre-run commit `135bd5ea00cdb870d5e1f8b1b39bce695725004f`, tag `pose-trust-ii-protocol-v1`.

## Independent result audit (subagent `independent-audit-ii`, read-only)
- Reproduced all C numbers (6,085 non-dev; 68/68 thresholds & per-scene A/C/W match; α=5% 735/685/50 risk 6.8027%, coverage 12.0789%; all four α match) and all D numbers (2,400 complete rows; 0 mismatches vs old preselection; clean precision 480/480; cross-precision max score diff 3.49118e-9, selected/rank/stage/τ acceptance diffs 0; independent complete 10,000-draw scene bootstrap reproduces CIs).
- Initial audit: numeric core all correct; 4 non-numeric protocol-compliance gaps: (1) leak test only one scene/random labels; (2) GT loaded in `frame()` before selection; (3) validator missed empty score and 480-key set checks; (4) report wording "risk did not rise" should say point estimate/CI crosses 0.
- Author fixes: leak test expanded to all 17 scenes×4 α with blank held-out labels and per-key decisions; `observation()` used before choice, GT via `frame()` strictly after; validator assertions added; wording corrected.
- After fixes, reran D main (2,400; 202.9 s) and clean (480; 76.0 s) with final code: all non-timing fields identical (max |Δscore|=0, max |ΔMSSD|=0), validation passed, tests 7 passed. **Final subagent verdict: AUDIT_PASS.**

## Codex result-stage audit
- First attempt at 17:51 CST hit the ChatGPT usage limit (reset 19:09).
- **Retry at 21:02 CST completed: `FINAL_REVIEW_PASS`** for the exploratory main results and protocol compliance of `87e9fc4`. Full prompt/log: `/Users/spark/Documents/ChatGPT/codex_calls_2026-12-22/` (`codex_ii_result_audit_prompt_v2.txt`, `codex_ii_result_audit_out_2.txt`).
- Non-blocking notes: (a) auxiliary `wrong_per480` bootstrap should normalize by each draw's actual request count (was raw W; main risk/coverage/AUROC CIs unaffected) — fixed after the verdict and covered by an unequal-scene-size test; (b) bootstrap pairing depends on key alignment (code already indexes by key; suggestion to add a shuffled-row test); (c) minor validator/README re-run wording. The post-verdict auxiliary fix is in the follow-up docs/results commit; main conclusions unchanged.

## Scope caveats
Post-hoc on previously examined T-LESS; not independent validation; C not a distribution-free/conformal guarantee; D uses artificial GT-mask/depth perturbations (not predicted masks); one drop30 seed; 480 main-test subset. See REPORT.md and PROTOCOL_CHANGES.md.
