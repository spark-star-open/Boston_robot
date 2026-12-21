"""Pre-specified paired analysis of one frozen run (primary or replication)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppf_icp.geometry import relative_pose_error, rotation_angle_deg, split_homogeneous  # noqa: E402


def pct(x: float) -> float:
    return float(100.0 * x)


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    if y.all() or (~y).all():
        return float("nan")
    return float(roc_auc_score(y, score))


def cluster_ci(
    df: pd.DataFrame, statistic, *, n_boot: int = 2000, seed: int = 20261220,
    cluster_col: str = "scene_id",
) -> list[float]:
    """Percentile CI from resampling whole scenes with replacement."""
    rng = np.random.default_rng(seed)
    scenes = sorted(df[cluster_col].unique())
    groups = [df.index[df[cluster_col] == s].to_numpy() for s in scenes]
    vals = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(scenes), size=len(scenes))
        idx = np.concatenate([groups[i] for i in picks])
        v = statistic(df.loc[idx])
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_bootstrap(
    w: pd.DataFrame, left: str, right: str, *, n_boot: int, seed: int
) -> dict:
    l = w[left].astype(bool).to_numpy()
    r = w[right].astype(bool).to_numpy()
    scene = w["scene_id"].to_numpy()
    scenes = np.unique(scene)
    counts = np.zeros((len(scenes), 4), dtype=np.int64)
    for i, s in enumerate(scenes):
        m = scene == s
        counts[i, 0] = np.sum(m & l & r)       # both correct
        counts[i, 1] = np.sum(m & ~l & r)      # recovered
        counts[i, 2] = np.sum(m & l & ~r)      # lost
        counts[i, 3] = np.sum(m & ~l & ~r)     # both wrong
    c = counts.sum(axis=0)
    n = int(c.sum())

    def metrics(q: np.ndarray) -> tuple[float, float, float, float]:
        both, rec, lost, wrong = q
        total = both + rec + lost + wrong
        net = (rec - lost) / total * 100.0
        fine_acc = (both + rec) / total * 100.0
        rec_rate = rec / (rec + wrong) * 100.0 if (rec + wrong) > 0 else np.nan
        loss_rate = lost / (both + lost) * 100.0 if (both + lost) > 0 else np.nan
        return net, fine_acc, rec_rate, loss_rate

    point = metrics(c)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scenes), size=(n_boot, len(scenes)))
    boots = counts[idx].sum(axis=1)
    # np.asarray of a list of four-value tuples gives (B, 4).  (Do not use
    # np.column_stack here: with this NumPy version it transposed the tuple
    # rows, which would silently mix up the bootstrap intervals.)
    mat = np.asarray([metrics(q) for q in boots], dtype=float).reshape(len(boots), 4)
    keys = ["net_risk_diff_pp", "right_accuracy_pct", "recovery_rate_pct", "loss_rate_pct"]
    out = {
        "n": n, "both_correct": int(c[0]), "recovered_wrong_to_right": int(c[1]),
        "lost_right_to_wrong": int(c[2]), "both_wrong": int(c[3]),
        "left_accuracy_pct": pct((c[0] + c[2]) / n),
        "right_accuracy_pct": pct((c[0] + c[1]) / n),
        "net_risk_diff_pp": point[0],
        "recovery_rate_pct": point[2], "recovery_denominator_coarse_wrong": int(c[1] + c[3]),
        "loss_rate_pct": point[3], "loss_denominator_coarse_correct": int(c[0] + c[2]),
    }
    for j, k in enumerate(keys):
        out[k + "_ci95"] = [float(np.nanpercentile(mat[:, j], 2.5)), float(np.nanpercentile(mat[:, j], 97.5))]
    if c[1] + c[2] > 0:
        # scipy's default two-sided binomial test is already the exact
        # two-sided McNemar p-value; do not double it again.
        out["mcnemar_exact_two_sided_p"] = float(
            stats.binomtest(int(min(c[1], c[2])), int(c[1] + c[2]), 0.5).pvalue
        )
    else:
        out["mcnemar_exact_two_sided_p"] = 1.0
    return out


def load_run(run: Path):
    tables = run / "tables"
    inst = pd.read_csv(tables / "instances.csv")
    ep = pd.read_csv(tables / "endpoints.csv")
    traj = pd.read_csv(tables / "trajectories.csv")
    recs = [json.loads(x) for x in (run / "records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    vals = {}
    for v in ["ppf", "plain", "trimmed"]:
        q = ep[ep["variant"] == v].set_index("case_id").sort_index()
        vals[v] = q
    ids = inst["case_id"].sort_values().to_numpy()
    for v in vals:
        assert np.array_equal(vals[v].index.to_numpy(), ids)
    w = inst.set_index("case_id").sort_index().copy()
    for v in vals:
        for col in ["mssd_mm", "mssd_norm", "adds_mm", "adds_norm", "te_mm", "re_raw_deg", "correct_mssd"]:
            w[f"{col}_{v}"] = vals[v][col].to_numpy()
    return inst, w, traj, recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/primary.json").read_text(encoding="utf-8"))
    inst, w, traj, recs = load_run(run)
    n = len(w)
    assert n > 0
    # Re-derive boolean success from the continuous endpoint to guard against
    # any serialization inconsistency.
    for v in ["ppf", "plain", "trimmed"]:
        w[f"correct_mssd_{v}"] = w[f"mssd_norm_{v}"] < 0.10
    summary: dict = {
        "run": str(run), "n_cases": int(n), "n_scenes": int(w.scene_id.nunique()),
        "n_objects": int(w.obj_id.nunique()), "bootstrap_replicates": int(args.bootstrap),
        "seed": int(args.seed),
    }
    # H1: paired binary outcomes for ordinary ICP and exploratory trimmed ICP.
    summary["plain_vs_ppf"] = paired_bootstrap(w, "correct_mssd_ppf", "correct_mssd_plain", n_boot=args.bootstrap, seed=args.seed)
    summary["trimmed_vs_ppf"] = paired_bootstrap(w, "correct_mssd_ppf", "correct_mssd_trimmed", n_boot=args.bootstrap, seed=args.seed)
    summary["trimmed_vs_plain"] = paired_bootstrap(w, "correct_mssd_plain", "correct_mssd_trimmed", n_boot=args.bootstrap, seed=args.seed + 1)
    # Secondary metric pre-specified in the protocol: ADD-S / diameter < 0.10.
    # This is not the primary success definition and is reported separately to
    # make metric dependence explicit.
    for v in ["ppf", "plain", "trimmed"]:
        w[f"correct_adds_{v}"] = w[f"adds_norm_{v}"] < 0.10
    summary["secondary_adds_plain_vs_ppf"] = paired_bootstrap(
        w, "correct_adds_ppf", "correct_adds_plain", n_boot=args.bootstrap, seed=args.seed + 4
    )
    summary["secondary_adds_trimmed_vs_ppf"] = paired_bootstrap(
        w, "correct_adds_ppf", "correct_adds_trimmed", n_boot=args.bootstrap, seed=args.seed + 5
    )
    summary["secondary_adds_trimmed_vs_plain"] = paired_bootstrap(
        w, "correct_adds_plain", "correct_adds_trimmed", n_boot=args.bootstrap, seed=args.seed + 6
    )
    trans_rows = []
    for label, a, b in [
        ("plain_vs_ppf", "ppf", "plain"), ("trimmed_vs_ppf", "ppf", "trimmed"),
        ("trimmed_vs_plain", "plain", "trimmed"),
    ]:
        d = summary[label]
        trans_rows.append({"comparison": label, **{k: v for k, v in d.items() if not isinstance(v, list)}})
    pd.DataFrame(trans_rows).to_csv(out / "paired_transitions.csv", index=False)

    # Error distributions and tolerance curves.
    desc_rows = []
    for v in ["ppf", "plain", "trimmed"]:
        x = w[f"mssd_mm_{v}"].to_numpy()
        xn = w[f"mssd_norm_{v}"].to_numpy()
        a = w[f"adds_norm_{v}"].to_numpy()
        desc_rows.append({
            "variant": v, "correct_n": int((xn < 0.1).sum()), "recall_pct": pct((xn < 0.1).mean()),
            "mssd_mm_median": np.median(x), "mssd_mm_q25": np.quantile(x, .25), "mssd_mm_q75": np.quantile(x, .75),
            "mssd_norm_median": np.median(xn), "mssd_norm_q25": np.quantile(xn, .25), "mssd_norm_q75": np.quantile(xn, .75),
            "adds_norm_median": np.median(a), "te_mm_median": np.median(w[f"te_mm_{v}"]),
        })
    pd.DataFrame(desc_rows).to_csv(out / "endpoint_descriptives.csv", index=False)
    threshold_rows = []
    for th in [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30]:
        row = {"mssd_norm_threshold": th}
        for v in ["ppf", "plain", "trimmed"]:
            row[f"{v}_correct_n"] = int((w[f"mssd_norm_{v}"] < th).sum())
            row[f"{v}_recall_pct"] = pct((w[f"mssd_norm_{v}"] < th).mean())
        threshold_rows.append(row)
    pd.DataFrame(threshold_rows).to_csv(out / "tolerance_curve.csv", index=False)
    adds_curve_rows = []
    for th in [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30]:
        row = {"adds_norm_threshold": th}
        for v in ["ppf", "plain", "trimmed"]:
            row[f"{v}_below_n"] = int((w[f"adds_norm_{v}"] < th).sum())
            row[f"{v}_below_pct"] = pct((w[f"adds_norm_{v}"] < th).mean())
        adds_curve_rows.append(row)
    pd.DataFrame(adds_curve_rows).to_csv(out / "adds_tolerance_curve.csv", index=False)

    # H2: where does ordinary ICP recover a wrong coarse pose?
    bins = [-np.inf, 0.10, 0.25, 0.50, np.inf]
    labels = ["coarse_correct_<=0.10", "near_0.10-0.25", "mid_0.25-0.50", "far_>0.50"]
    w["coarse_stratum"] = pd.cut(w["mssd_norm_ppf"], bins=bins, labels=labels, right=True)
    strata_rows = []
    for lab in labels:
        q = w[w.coarse_stratum == lab]
        nn = len(q)
        coarse_wrong = int((~q.correct_mssd_ppf).sum())
        recovered = int((~q.correct_mssd_ppf & q.correct_mssd_plain).sum())
        lost = int((q.correct_mssd_ppf & ~q.correct_mssd_plain).sum())
        strata_rows.append({
            "coarse_stratum": lab, "n": nn,
            "coarse_correct_n": int(q.correct_mssd_ppf.sum()),
            "coarse_wrong_n": coarse_wrong, "recovered_n": recovered,
            "recovery_rate_pct_within_coarse_wrong": pct(recovered / coarse_wrong) if coarse_wrong else np.nan,
            "lost_n": lost,
            "plain_correct_n": int(q.correct_mssd_plain.sum()),
            "plain_recall_pct": pct(q.correct_mssd_plain.mean()) if nn else np.nan,
        })
    pd.DataFrame(strata_rows).to_csv(out / "basin_strata.csv", index=False)
    summary["basin_strata"] = strata_rows

    # H3: alignment residual vs true (symmetry-aware) error.
    def tr_end(variant: str) -> pd.DataFrame:
        q = traj[traj.variant == variant].sort_values(["case_id", "step"])
        first = q.groupby("case_id").first()
        last = q.groupby("case_id").last()
        return pd.DataFrame({
            "rms0_mm": first["rms_mm"], "rmsf_mm": last["rms_mm"],
            "median0_mm": first["median_mm"], "medianf_mm": last["median_mm"],
            "trim0_mm": first["trim_rms_mm"], "trimf_mm": last["trim_rms_mm"],
            "p900_mm": first["corr_distance_p90_mm"], "p90f_mm": last["corr_distance_p90_mm"],
            "steps": last["step"],
        }).sort_index()

    plain_tr = tr_end("plain")
    w = w.join(plain_tr)
    w["rms_drop_mm"] = w.rms0_mm - w.rmsf_mm
    w["mssd_delta_mm"] = w.mssd_mm_plain - w.mssd_mm_ppf
    w["mssd_ratio_plain_over_ppf"] = w.mssd_mm_plain / w.mssd_mm_ppf
    plain_results = {
        "spearman_rms_vs_mssd_at_coarse": stats.spearmanr(w.rms0_mm, w.mssd_mm_ppf),
        "spearman_rms_vs_mssd_after_plain": stats.spearmanr(w.rmsf_mm, w.mssd_mm_plain),
        "spearman_delta_rms_vs_delta_mssd": stats.spearmanr(w.rms_drop_mm, w.mssd_delta_mm),
    }
    plain_results = {k: {"rho": float(v.statistic), "p": float(v.pvalue)} for k, v in plain_results.items()}
    rms_down = w.rmsf_mm < w.rms0_mm - 1e-7
    true_up = w.mssd_mm_plain > w.mssd_mm_ppf + 1e-9
    w["rms_down"] = rms_down
    w["true_mssd_up"] = true_up
    w["decoupled"] = rms_down & true_up
    plain_results.update({
        "n_rms_down": int(rms_down.sum()),
        "n_true_mssd_up_strict": int(true_up.sum()),
        "n_decoupled_rms_down_true_up": int((rms_down & true_up).sum()),
        "decoupled_pct": pct((rms_down & true_up).mean()),
        "median_rms_drop_mm": float(w.rms_drop_mm.median()),
        "median_mssd_delta_mm_all": float(w.mssd_delta_mm.median()),
        "median_mssd_delta_mm_among_true_up": float(w.loc[true_up, "mssd_delta_mm"].median()) if true_up.any() else None,
        "max_mssd_delta_mm": float(w.mssd_delta_mm.max()),
        "all_lost_had_rms_down": bool((rms_down[w.correct_mssd_ppf & ~w.correct_mssd_plain]).all()),
        "auroc_final_rms_for_plain_correct": auroc(w.correct_mssd_plain.to_numpy(), -w.rmsf_mm.to_numpy()),
        "auroc_initial_rms_for_ppf_correct": auroc(w.correct_mssd_ppf.to_numpy(), -w.rms0_mm.to_numpy()),
    })
    plain_results["auroc_final_rms_ci95"] = cluster_ci(
        w.reset_index(), lambda q: auroc(q["correct_mssd_plain"], -q["rmsf_mm"]),
        n_boot=min(args.bootstrap, 2000), seed=args.seed + 2,
    )
    plain_results["spearman_after_ci95"] = cluster_ci(
        w.reset_index(), lambda q: float(stats.spearmanr(q["rmsf_mm"], q["mssd_mm_plain"]).statistic),
        n_boot=min(args.bootstrap, 2000), seed=args.seed + 3,
    )
    summary["plain_residual_vs_truth"] = plain_results

    # Exploratory: trimmed trajectories and endpoints.
    trim_tr = tr_end("trimmed")
    w["trim_rms0_mm"] = trim_tr.rms0_mm
    w["trim_rmsf_mm"] = trim_tr.rmsf_mm
    w["trim_rms_drop_mm"] = w.trim_rms0_mm - w.trim_rmsf_mm
    summary["trimmed_residual_vs_truth"] = {
        "auroc_final_trim_rms_for_trimmed_correct": auroc(w.correct_mssd_trimmed, -w.trim_rmsf_mm),
        "n_trim_rms_down": int((w.trim_rmsf_mm < w.trim_rms0_mm - 1e-7).sum()),
        "n_trim_true_up": int((w.mssd_mm_trimmed > w.mssd_mm_ppf + 1e-9).sum()),
    }

    # Subgroups: symmetry type from official CAD metadata, visibility annotation.
    info = json.loads((ROOT / "data/tless/models_cad/models_info.json").read_text())

    def symtype(oid: int) -> str:
        q = info[str(int(oid))]
        if "symmetries_continuous" in q:
            return "continuous"
        if "symmetries_discrete" in q:
            return "discrete"
        return "none"

    w["symmetry_type"] = [symtype(i) for i in w.obj_id]
    w["visibility_group"] = pd.cut(
        w.visib_fract, [-np.inf, .5, .8, np.inf], labels=["low_<0.5", "mid_0.5-0.8", "high_>=0.8"], right=False
    ).astype(str)
    subgroup_rows = []
    for col in ["symmetry_type", "visibility_group"]:
        for group, q in w.groupby(col, observed=True):
            row = {"dimension": col, "group": group, "n": len(q)}
            for v in ["ppf", "plain", "trimmed"]:
                row[f"{v}_correct_n"] = int(q[f"correct_mssd_{v}"].sum())
                row[f"{v}_recall_pct"] = pct(q[f"correct_mssd_{v}"].mean())
            row["plain_recovered_n"] = int((~q.correct_mssd_ppf & q.correct_mssd_plain).sum())
            row["plain_lost_n"] = int((q.correct_mssd_ppf & ~q.correct_mssd_plain).sum())
            row["plain_net_pp"] = pct(q.correct_mssd_plain.mean() - q.correct_mssd_ppf.mean())
            subgroup_rows.append(row)
    pd.DataFrame(subgroup_rows).to_csv(out / "subgroups.csv", index=False)
    summary["subgroups_note"] = "Exploratory, unadjusted; small cells and correlated instances. Not confirmatory."

    per_object = []
    for oid, q in w.groupby("obj_id"):
        per_object.append({
            "obj_id": int(oid), "symmetry_type": symtype(oid), "n": len(q),
            "ppf_correct_n": int(q.correct_mssd_ppf.sum()), "plain_correct_n": int(q.correct_mssd_plain.sum()),
            "trimmed_correct_n": int(q.correct_mssd_trimmed.sum()),
            "recovered_n": int((~q.correct_mssd_ppf & q.correct_mssd_plain).sum()),
            "lost_n": int((q.correct_mssd_ppf & ~q.correct_mssd_plain).sum()),
            "median_mssd_ppf": float(q.mssd_mm_ppf.median()),
            "median_mssd_plain": float(q.mssd_mm_plain.median()),
        })
    pd.DataFrame(per_object).to_csv(out / "per_object.csv", index=False)

    # Exploratory leave-one-scene-out confidence/action gate.
    # Features use only inputs and ICP diagnostics; no GT pose, mask visibility
    # fraction, MSSD, or correctness label enters the feature matrix.
    rec_by_id = {r["instance"]["case_id"]: r for r in recs}
    rotation_travel, translation_travel = [], []
    for cid in w.index:
        r = rec_by_id[cid]
        p0 = np.asarray(r["poses"]["ppf"], dtype=float)
        pf = np.asarray(r["poses"]["plain"], dtype=float)
        re_raw, te_raw = relative_pose_error(pf, p0)
        rotation_travel.append(re_raw)
        translation_travel.append(te_raw)
    w["rotation_travel_deg"] = rotation_travel
    w["translation_travel_mm"] = translation_travel
    w["continuous_symmetry"] = (w.symmetry_type == "continuous").astype(float)
    w["log_final_rms"] = np.log1p(w.rmsf_mm.clip(lower=0))
    w["log_initial_rms"] = np.log1p(w.rms0_mm.clip(lower=0))
    w["log_rms_drop"] = np.log1p(w.rms_drop_mm.clip(lower=0))
    w["log_final_trim_rms"] = np.log1p(w.trimf_mm.clip(lower=0))
    w["log_final_median"] = np.log1p(w.medianf_mm.clip(lower=0))
    w["log_final_p90"] = np.log1p(w.p90f_mm.clip(lower=0))
    w["log_translation_travel"] = np.log1p(w.translation_travel_mm.clip(lower=0))
    w["log_scene_points"] = np.log1p(w.oriented_cloud_points.astype(float))
    plain_features = [
        "log_initial_rms", "log_rms_drop", "log_final_rms", "log_final_trim_rms",
        "log_final_median", "log_final_p90", "rotation_travel_deg",
        "log_translation_travel", "log_scene_points", "depth_valid_fraction", "continuous_symmetry",
    ]
    scenes = sorted(w.scene_id.unique())
    pred_plain = pd.Series(index=w.index, dtype=float)
    plain_fold_identifiable = True
    for s in scenes:
        te = w.scene_id == s
        tr = ~te
        feats, target = plain_features, "correct_mssd_plain"
        y_train = w.loc[tr, target].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2:
            # Partial diagnostic runs only.  A complete-fold failure is a real
            # non-identifiability and is recorded rather than papered over.
            plain_fold_identifiable = False
            pred_plain.loc[te] = np.nan
            continue
        # In scikit-learn 1.10, alpha=1/C; C=1 and alpha=1 are equivalent.
        model = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=5000, solver="lbfgs"))
        model.fit(w.loc[tr, feats].to_numpy(float), y_train)
        pred_plain.loc[te] = model.predict_proba(w.loc[te, feats].to_numpy(float))[:, 1]
    w["p_plain_oof"] = pred_plain
    gate_curve = []
    if plain_fold_identifiable:
        for tau in sorted(w.p_plain_oof.unique())[::-1]:
            acc = w.p_plain_oof >= tau
            gate_curve.append({
                "probability_threshold": float(tau), "coverage": float(acc.mean()),
                "n_accepted": int(acc.sum()), "selective_accuracy": float(w.loc[acc, "correct_mssd_plain"].mean()),
            })
    pd.DataFrame(gate_curve).to_csv(out / "gate_risk_coverage.csv", index=False)
    gate = {
        "method": "Exploratory abstention-only confidence gate: one leave-one-scene-out L2 logistic regression (alpha=1, equivalent to old C=1) predicts whether the plain-ICP result is correct from GT-free inputs/diagnostics; low probability means abstain. No pose is changed.",
        "plain_fold_identifiable": bool(plain_fold_identifiable),
        "n_features_plain": len(plain_features), "features_plain": plain_features,
        "auroc_plain_oof": auroc(w.correct_mssd_plain.to_numpy(), w.p_plain_oof.to_numpy()) if plain_fold_identifiable else None,
        "brier_plain_oof": float(brier_score_loss(w.correct_mssd_plain.astype(int), w.p_plain_oof)) if plain_fold_identifiable else None,
        "always_ppf_accuracy_pct": pct(w.correct_mssd_ppf.mean()),
        "always_plain_accuracy_pct": pct(w.correct_mssd_plain.mean()),
        "action_gate_with_coarse_fallback_evaluated": False,
        "action_gate_reason": "Only a very small number of coarse poses are correct; the pre-ICP correctness classifier cannot be identified on held-out scenes. No coarse-vs-ICP action policy is claimed.",
    }
    if plain_fold_identifiable:
        gate["auroc_plain_oof_ci95"] = cluster_ci(
            w.reset_index(), lambda q: auroc(q["correct_mssd_plain"], q["p_plain_oof"]),
            n_boot=min(args.bootstrap, 2000), seed=args.seed + 7,
        )
    if plain_fold_identifiable:
        for cov in [0.5, 0.7, 0.8, 0.9, 1.0]:
            eligible = [g for g in gate_curve if g["coverage"] >= cov - 1e-12]
            if eligible:
                # Smallest realised coverage at or above the nominal level.
                g = min(eligible, key=lambda z: z["coverage"])
                gate[f"at_coverage_ge_{cov}"] = g
    summary["exploratory_gate"] = gate
    # Persist per-case derived analysis table (not raw measurements).
    w.reset_index().to_csv(out / "per_case_analysis.csv", index=False, float_format="%.12g")
    summary["trimmed_vs_plain_details"] = {
        "trimmed_recovered_over_plain": int((~w.correct_mssd_plain & w.correct_mssd_trimmed).sum()),
        "trimmed_lost_vs_plain": int((w.correct_mssd_plain & ~w.correct_mssd_trimmed).sum()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # Flat display-friendly high-level table.
    flat = pd.DataFrame([
        {"metric": "PPF only correct n/600", "value": int(w.correct_mssd_ppf.sum())},
        {"metric": "PPF only recall %", "value": pct(w.correct_mssd_ppf.mean())},
        {"metric": "PPF+plain ICP correct n/600", "value": int(w.correct_mssd_plain.sum())},
        {"metric": "PPF+plain ICP recall %", "value": pct(w.correct_mssd_plain.mean())},
        {"metric": "PPF+trimmed ICP correct n/600", "value": int(w.correct_mssd_trimmed.sum())},
        {"metric": "plain recovered", "value": summary["plain_vs_ppf"]["recovered_wrong_to_right"]},
        {"metric": "plain lost", "value": summary["plain_vs_ppf"]["lost_right_to_wrong"]},
        {"metric": "plain net risk difference pp", "value": summary["plain_vs_ppf"]["net_risk_diff_pp"]},
        {"metric": "decoupled residual-down true-up", "value": plain_results["n_decoupled_rms_down_true_up"]},
        {"metric": "AUROC final RMS for plain correctness", "value": plain_results["auroc_final_rms_for_plain_correct"]},
    ])
    flat.to_csv(out / "headline.csv", index=False)
    print(json.dumps({
        "n": n, "ppf_correct": int(w.correct_mssd_ppf.sum()), "plain_correct": int(w.correct_mssd_plain.sum()),
        "trimmed_correct": int(w.correct_mssd_trimmed.sum()), "plain_vs_ppf": summary["plain_vs_ppf"],
        "trimmed_vs_ppf": summary["trimmed_vs_ppf"], "h3": plain_results,
        "gate": {k: v for k, v in gate.items() if not k.startswith("at_coverage") and k not in ("features_plain",)},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
