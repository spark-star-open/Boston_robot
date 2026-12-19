#!/usr/bin/env bash
# Run from ppf_icp with the original archive extracted to RELIABILITY_OUT.
set -eu
: "${TLESS_ROOT:?Set TLESS_ROOT}"
: "${RELIABILITY_OUT:?Set RELIABILITY_OUT to the unzipped baseline}"
: "${NEXT_ROOT:?Set NEXT_ROOT to a new results directory}"
export PYTHONPATH=src:experiments
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
workers="${WORKERS:-4}"
python experiments/expand.py
python experiments/diversity.py --step freeze
python experiments/diversity.py --step evaluate
python experiments/adaptive.py --freeze
python experiments/learn_rank.py --freeze
python experiments/learn_rank.py --test
python experiments/stages.py trace3 dev --workers "$workers"
python experiments/progressive.py --tune beta
python experiments/stages.py grid dev --workers "$workers"
python experiments/progressive.py --tune occlusion
for panel in fresh expand; do
    RELIABILITY_OUT="$RELIABILITY_OUT/$panel" python experiments/acquire.py --split test --steps mesh75 --profile 2vox --workers "$workers" --timeout 3600
    RELIABILITY_OUT="$RELIABILITY_OUT/$panel" python experiments/measure_pair.py --split test --config mesh75-s2r5vox --kind visible --top 20 --workers "$workers"
done
panels=(dev test confirm holdout fresh expand)
python experiments/adaptive.py --panel "${panels[@]}"
python experiments/learn_rank.py --fresh
python experiments/transfer_rank.py
for stage in trace3 finish solo; do
    python experiments/stages.py "$stage" "${panels[@]}" --workers "$workers"
done
python experiments/progressive.py --panels "${panels[@]}" --solo
python experiments/cascade.py "${panels[@]}" --workers "$workers"
python experiments/depth_stress.py test confirm holdout fresh --workers "$workers"
python experiments/route_family.py --workers "$workers"
python experiments/rank_control.py
python experiments/panel_audit.py
python experiments/stage_cases.py
python experiments/live_stage.py --benchmark 5
python experiments/stage_report.py
