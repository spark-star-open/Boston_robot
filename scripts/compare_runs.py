"""Compare pre-specified primary and internal-replication summaries side by side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--replication", required=True)
    ap.add_argument("--out", default="artifacts/analysis")
    args = ap.parse_args()
    a = json.loads((Path(args.primary) / "summary.json").read_text(encoding="utf-8"))
    b = json.loads((Path(args.replication) / "summary.json").read_text(encoding="utf-8"))
    rows = []

    def add(label, fn):
        va, vb = fn(a), fn(b)
        rows.append({"metric": label, "primary": va, "replication": vb})

    add("N", lambda s: s["n_cases"])
    def strict_rate(s, v):
        if v == "ppf":
            return s["plain_vs_ppf"]["left_accuracy_pct"]
        return s[f"{v}_vs_ppf"]["right_accuracy_pct"]
    for v in ["ppf", "plain", "trimmed"]:
        add(f"{v} strict correct n", lambda s, v=v: round(strict_rate(s, v) * s["n_cases"] / 100))
        add(f"{v} strict recall %", lambda s, v=v: strict_rate(s, v))
    h = "plain_vs_ppf"
    for k in ["recovered_wrong_to_right", "lost_right_to_wrong", "both_correct", "both_wrong", "net_risk_diff_pp", "net_risk_diff_pp_ci95", "recovery_rate_pct", "loss_rate_pct", "mcnemar_exact_two_sided_p"]:
        add(f"plain_vs_ppf.{k}", lambda s, k=k: s[h][k])
    for k in ["recovered_wrong_to_right", "lost_right_to_wrong", "net_risk_diff_pp", "net_risk_diff_pp_ci95"]:
        add(f"trimmed_vs_ppf.{k}", lambda s, k=k: s["trimmed_vs_ppf"][k])
        add(f"trimmed_vs_plain.{k}", lambda s, k=k: s["trimmed_vs_plain"][k])
    for k in ["n_rms_down", "n_true_mssd_up_strict", "n_decoupled_rms_down_true_up", "decoupled_pct", "median_rms_drop_mm", "median_mssd_delta_mm_among_true_up", "max_mssd_delta_mm", "auroc_final_rms_for_plain_correct", "auroc_final_rms_ci95", "spearman_rms_vs_mssd_after_plain"]:
        add(f"H3.{k}", lambda s, k=k: s["plain_residual_vs_truth"][k])
    for r in a["basin_strata"]:
        add(f"H2.{r['coarse_stratum']}.n", lambda s, st=r["coarse_stratum"]: next(q["n"] for q in s["basin_strata"] if q["coarse_stratum"] == st))
        add(f"H2.{r['coarse_stratum']}.recovered", lambda s, st=r["coarse_stratum"]: next(q["recovered_n"] for q in s["basin_strata"] if q["coarse_stratum"] == st))
        add(f"H2.{r['coarse_stratum']}.recovery_rate_pct", lambda s, st=r["coarse_stratum"]: next(q["recovery_rate_pct_within_coarse_wrong"] for q in s["basin_strata"] if q["coarse_stratum"] == st))
    for key in ["secondary_adds_plain_vs_ppf", "secondary_adds_trimmed_vs_ppf", "secondary_adds_trimmed_vs_plain"]:
        for k in ["left_accuracy_pct", "right_accuracy_pct", "recovered_wrong_to_right", "lost_right_to_wrong", "net_risk_diff_pp", "net_risk_diff_pp_ci95"]:
            add(f"{key}.{k}", lambda s, key=key, k=k: s[key][k])
    for k in ["auroc_plain_oof", "auroc_plain_oof_ci95", "brier_plain_oof", "always_plain_accuracy_pct"]:
        add(f"exploratory_gate.{k}", lambda s, k=k: s["exploratory_gate"].get(k))
    for c in ["at_coverage_ge_0.5", "at_coverage_ge_0.8"]:
        add(f"exploratory_gate.{c}", lambda s, c=c: s["exploratory_gate"].get(c))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "primary_vs_replication.csv", index=False)
    (out / "primary_vs_replication.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
