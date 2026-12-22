# Pose-Trust IV-A protocol v1.0 — zero-shot YOLOE proposal feasibility gate (no GT box)

**Status:** post-hoc exploratory feasibility gate; self-reviewed by user instruction after Codex usage limit (Codex next available 00:11; no Codex pre-approval claimed). No model training. Base: `research/pose-trust-iii@35fab9d`, main `bcb7f67`. Old branches/results untouched. Create `research/pose-trust-iv` after freezing this protocol and code.

## 0. Question & scope

Phase III used a **GT visible-mask bbox** prompt (oracle-box MobileSAM). A full Phase IV must remove that prompt. Before spending PPF inference, ask: **do generic zero-shot open-vocabulary object detectors produce boxes that cover T-LESS target instances without GT?**

This is only a **detection feasibility gate**, not a full no-GT pose/risk experiment. If target recall at IoU≥0.5 is low, stop and record that off-the-shelf YOLOE generic prompts are not viable; require CNOS / T-LESS-trained detector / explicit detector training. Do not run PPF as a face-saving extension when the gate fails.

## 1. Detector and data — frozen

- **Model**: Ultralytics `yoloe-11s-seg.pt` SHA `8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3`; text encoder `mobileclip_blt.ts` SHA `a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54`; from `https://github.com/ultralytics/assets/releases/download/v8.4.0/`; root `.venv` Python 3.13.15, torch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.216, CPU, FP32.
- **Data**: same fixed 480 test instances / 334 unique RGB images, 12 scenes 4–15, 20 objects (`ppf_icp/results/reliability/splits.json["test"]`, SHA `ad9c3f2b…`). No new data. GT visible masks are used **only for evaluation** (target bbox; not passed to detector).
- **Frozen prompt set (12 semantically generic prompts)**: `["small object","object","item","component","part","device","tool","hardware","industrial part","appliance","metal object","plastic object"]`. This set was listed from a **20-image pilot** (subset of the same test set) before protocol; no prompt was chosen after looking at the full 480. Pilot indicated generic YOLOE recall was low (e.g. `small object` box/Gt overlap only 4–5/20 by a coarse criterion); that motivates the gate. This is exploratory; not independent validation.
- For each unique test image (334), for each prompt: YOLOE `set_classes([prompt], get_text_pe([prompt]))` then CPU `predict(image, conf=0.1, imgsz=640, device='cpu', verbose=False, max_det default)`; BGR image loaded by cv2 (Ultralytics converts). Use all returned boxes; do not threshold by GT or tune conf/prompt after seeing 480. Save `detections.csv` with `image_key=scene_image,prompt,box_x1,y1,x2,y2,conf`; save model hashes/env.

## 2. Metrics and pre-specified gate

For each of the 480 target instances (target bbox = inclusive bbox of its GT `mask_visib>0`):
- `best_iou` = maximum IoU between target bbox and **any box from any of 12 prompts in the same image**; no box ⇒0. This is an upper-bound for detection; **no GT association** is used to choose a box.
- Report target recall at IoU≥0.5 (primary), ≥0.3, ≥0.1; fraction with any box; distribution of best IoU (mean/median).
- Report per-prompt target recall at IoU≥0.5 and total predicted boxes; image-level: unique images count, mean/median boxes per image, images with 0 boxes. For descriptive precision, match union boxes to all GT instance bboxes in the same image at IoU≥0.5 (one-to-one greedy if needed); report matched boxes / predicted boxes and recall over all visible GT instances. GT instance boxes from all `mask_visib/{image}_{j}.png`; evaluation only.
- **Stop gate:** if primary target recall@0.5 < **0.50** (i.e. <240/480), **do not run Phase IV pose inference**; conclusion: current generic YOLOE proposal quality is insufficient for no-GT Phase IV; next must be CNOS or T-LESS-trained detector. If recall≥0.50, still do not automatically start end-to-end: report gate pass and write a separate new protocol for association/pose; no hidden extension.
- No formal significance tests; all 480/334 reported. No tuning; no post-hoc prompt dropping. All per-prompt results reported.

## 3. Self-review / integrity

- User explicitly allowed self-audit at the time Codex quota was exhausted; protocol is self-reviewed and frozen. Record this. If Codex becomes available later, an independent review can be appended without changing protocol.
- Tests: bbox IoU 0/1/partial; union recall computation; per-prompt denominator; empty detection handling; deterministic sample.
- Pre-run commit/tag/push protocol+code; no old branch/main modification. Output eval CSV/JSON under `research/pose_trust_iv/eval/`, report + figure. No GT prompt is sent to detector. No inference from GT masks for detector input.
