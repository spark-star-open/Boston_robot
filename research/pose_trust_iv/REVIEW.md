# Phase IV-A self-review

- User explicitly allowed self-audit after Codex usage limit was reached at 21:51 (reset 00:11); no Codex Phase-IV approval or verdict is claimed.
- Protocol v1.0 frozen before full 480 detection run; the 20-image 12-prompt pilot is disclosed in protocol. No prompt/conf/imgsz changes after full run.
- Gate is pre-specified: target recall@IoU>=0.5 <0.50 => stop before PPF.
- Evaluation uses GT only for target bbox and image-level score diagnostics; GT is not passed to YOLOE. No training; no GT association.
- Protocol/code/tests self-reviewed for input paths, SHA hashes, box IoU math, empty detection and percent-denominator behavior.

## Result self-check

- `detection_summary.json` gate = FAIL_STOP; union target recall@0.5 = 29.375% (141/480), @0.3 34.583%, @0.1 61.25%; best IoU mean .33536.
- Re-derived from `target_detection.csv`: 141 hit@0.5 / 480 = .29375. Box total 1365; 334 unique images; 12 images zero boxes. No PPF run because gate failed. All per-prompt results reported.
