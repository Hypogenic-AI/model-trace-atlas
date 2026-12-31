#!/usr/bin/env python3
"""
Step 04: Development-Split Validation, Sensitivity Checks & Predictor Freezing.

STRICT SPLIT GUARD:
- Uses ONLY ProgramBench Discovery (for training/fitting frozen mappings & predictors)
  and Development (50 tasks, 48 orgs, 40 in 30-way intersection) for out-of-sample validation
  and sensitivity checks.
- Sealed Confirmation split (50 tasks, 48 orgs) remains STRICTLY UNOPENED!

Sensitivity checks executed on Development:
1. Neighborhood transfer from Discovery -> Development across all 6 views (rank correlation,
   Top-1 neighbor switch rate, bootstrap uncertainty).
2. Feedback window sensitivity: w = 1, 3, 5 decisions pre/post first error vs matched success controls.
3. Resource & Language robustness: UTF-8 bytes vs cl100k_base tokens; template-stripped vs raw prose;
   fixed-prefix tool-vs-prose slopes at t=5 and t=10.
4. Longitudinal & Revisit replication on Development (order-shuffle null, survivors >= 40, post-pass).
5. Out-of-sample Discovery-trained -> Development-evaluated prefix forecasting (t=3, t=10)
   with order-shuffle ablation and low-observation neighbor transfer (k=3, 5, 10 tasks).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code/procgrep/src"))

from atlas_metrics import (
    build_task_view_tensors,
    cluster_bootstrap_neighborhoods,
    compute_view_distance_matrix,
    matrix_spearman,
    normalize_dist,
    sqrt_jsd,
    top1_switch_rate,
)
from atlas_parser import ACTIVITIES
from procgrep.bpe import load_vocab
from step03_discovery_atlas import (
    analyze_capability_decoupling,
    analyze_effort_and_lineage,
    analyze_longitudinal_revisits_postpass,
    analyze_matched_feedback,
    analyze_resources_batching_and_language,
)

SEED = 20261229


def _extract_prefix_df(
    df_split: pd.DataFrame,
    seq_dir: Path,
    models: list[str],
    task_to_org: dict[str, str],
    task_to_ntests: dict[str, int],
    L: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    n_act = len(ACTIVITIES)
    m_to_i = {m: i for i, m in enumerate(models)}
    rows = []
    for sid in models:
        sub = df_split[df_split["submission_id"] == sid]
        npz = np.load(seq_dir / f"{sid}.npz")
        for _, r in sub.iterrows():
            tid = r["instance_id"]
            aseq = npz[f"{tid}__act"]
            bseq = npz[f"{tid}__batch"]
            eseq = npz[f"{tid}__err"]
            cseq = npz[f"{tid}__chk"]
            pseq = npz[f"{tid}__ptok"]
            useq = npz[f"{tid}__nunc"]
            n_d = len(aseq)
            if n_d <= L:
                continue
            pref_a = aseq[:L]
            shuf_a = rng.permutation(pref_a)
            counts = np.bincount(pref_a, minlength=n_act) / L
            last3 = np.zeros(3 * n_act, dtype=np.float64)
            shuf3 = np.zeros(3 * n_act, dtype=np.float64)
            for k_off in range(3):
                last3[k_off * n_act + int(pref_a[L - 1 - k_off])] = 1.0
                shuf3[k_off * n_act + int(shuf_a[L - 1 - k_off])] = 1.0
            rem = int(n_d - L)
            rows.append(
                {
                    "sid": sid,
                    "mi": m_to_i[sid],
                    "tid": tid,
                    "org": task_to_org[tid],
                    "log_ntests": float(np.log1p(task_to_ntests[tid])),
                    "log_calls_pref": float(np.log1p(bseq[:L].sum())),
                    "counts": counts,
                    "last3": last3,
                    "shuf3": shuf3,
                    "err_cnt": float(np.sum(eseq[:L] == 1)) / L,
                    "last_err": float(eseq[L - 1] == 1),
                    "chk_fail": float(np.sum(cseq[:L] == -1)) / L,
                    "log_prose_pref": float(np.log1p(pseq[:L].sum())),
                    "unc_pref": float(useq[:L].sum()) / L,
                    "next_act": int(aseq[L]),
                    "rem_decs": rem,
                    "term_soon": int(rem <= 5),
                }
            )
    return pd.DataFrame(rows)


def evaluate_disc_to_dev_forecasting(
    pb_disc: pd.DataFrame,
    pb_dev: pd.DataFrame,
    seq_dir: Path,
    models: list[str],
    task_to_org: dict[str, str],
    task_to_ntests: dict[str, int],
) -> dict[str, Any]:
    """Train predictors strictly on Discovery, evaluate out-of-sample on Development."""
    rng = np.random.default_rng(SEED)
    n_act = len(ACTIVITIES)
    classes_all = np.arange(n_act)
    out = {}

    for L in (3, 10):
        tr_df = _extract_prefix_df(pb_disc, seq_dir, models, task_to_org, task_to_ntests, L, rng)
        va_df = _extract_prefix_df(pb_dev, seq_dir, models, task_to_org, task_to_ntests, L, rng)

        def build_mats(df: pd.DataFrame) -> dict[str, np.ndarray]:
            M_oh = np.eye(len(models), dtype=np.float64)[df["mi"].to_numpy()]
            X_cnt = np.vstack(df["counts"].to_list())
            X_l3 = np.vstack(df["last3"].to_list())
            X_s3 = np.vstack(df["shuf3"].to_list())
            X_meta = np.column_stack([df["log_ntests"].to_numpy(), df["log_calls_pref"].to_numpy()])
            X_fb = np.column_stack([df["err_cnt"], df["last_err"], df["chk_fail"], df["log_prose_pref"], df["unc_pref"]])
            return {
                "M1_task_model_counts": np.hstack([M_oh, X_meta, X_cnt]),
                "M2_plus_ordered_seq": np.hstack([M_oh, X_meta, X_cnt, X_l3]),
                "M2s_plus_shuffled_seq": np.hstack([M_oh, X_meta, X_cnt, X_s3]),
                "M3_plus_feedback_lang": np.hstack([M_oh, X_meta, X_cnt, X_l3, X_fb]),
            }

        Xtr_map = build_mats(tr_df)
        Xva_map = build_mats(va_df)
        y_act_tr, y_act_va = tr_df["next_act"].to_numpy(), va_df["next_act"].to_numpy()
        y_term_tr, y_term_va = tr_df["term_soon"].to_numpy(), va_df["term_soon"].to_numpy()
        y_rem_tr_log = np.log1p(tr_df["rem_decs"].to_numpy(dtype=np.float64))
        y_rem_va_raw = va_df["rem_decs"].to_numpy(dtype=np.float64)

        p_act0 = normalize_dist(np.bincount(y_act_tr, minlength=n_act) + 1e-3)
        p_t0 = float(np.clip(y_term_tr.mean(), 1e-4, 1 - 1e-4))
        med_r0 = float(np.median(tr_df["rem_decs"].to_numpy()))

        res_L = {
            "n_train": len(tr_df),
            "n_dev": len(va_df),
            "dev_coverage_pct": round(100.0 * len(va_df) / max(len(pb_dev), 1), 2),
            "M0_base_rate": {
                "next_act_logloss": round(float(log_loss(y_act_va, np.tile(p_act0, (len(va_df), 1)), labels=classes_all)), 4),
                "term_soon_logloss": round(float(log_loss(y_term_va, np.full(len(va_df), p_t0), labels=[0, 1])), 4),
                "term_soon_brier": round(float(brier_score_loss(y_term_va, np.full(len(va_df), p_t0))), 4),
                "rem_decs_medae": round(float(np.median(np.abs(y_rem_va_raw - med_r0))), 2),
            },
            "models": {},
        }

        for fname in Xtr_map:
            Xtr = Xtr_map[fname]
            Xva = Xva_map[fname]
            mu = Xtr.mean(axis=0)
            sd = np.maximum(Xtr.std(axis=0), 1e-6)
            Xtr_s = (Xtr - mu) / sd
            Xva_s = (Xva - mu) / sd

            clf_a = LogisticRegression(C=0.5, max_iter=300)
            clf_a.fit(Xtr_s, y_act_tr)
            pa = np.full((len(va_df), n_act), 1e-6)
            probs = clf_a.predict_proba(Xva_s)
            for ci, cl in enumerate(clf_a.classes_):
                pa[:, int(cl)] = probs[:, ci]
            pa /= pa.sum(axis=1, keepdims=True)

            clf_t = LogisticRegression(C=0.5, max_iter=300)
            clf_t.fit(Xtr_s, y_term_tr)
            pt = np.clip(clf_t.predict_proba(Xva_s)[:, 1], 1e-5, 1 - 1e-5)

            reg_r = Ridge(alpha=10.0)
            reg_r.fit(Xtr_s, y_rem_tr_log)
            pred_raw = np.maximum(np.expm1(reg_r.predict(Xva_s)), 0.0)

            res_L["models"][fname] = {
                "next_act_logloss": round(float(log_loss(y_act_va, pa, labels=classes_all)), 4),
                "term_soon_logloss": round(float(log_loss(y_term_va, pt, labels=[0, 1])), 4),
                "term_soon_brier": round(float(brier_score_loss(y_term_va, pt)), 4),
                "rem_decs_medae": round(float(np.median(np.abs(y_rem_va_raw - pred_raw))), 2),
            }

        # Low-observation target-model neighbor transfer on Development (k = 3, 5, 10 Discovery tasks)
        low_obs_res = {}
        for k_obs in (3, 5, 10):
            own_lls, nbr_lls, blend_lls, pop_lls = [], [], [], []
            own_meds, nbr_meds, blend_meds = [], [], []
            for target_m in models:
                tr_m_all = tr_df[tr_df["sid"] == target_m]
                va_m = va_df[va_df["sid"] == target_m]
                if len(tr_m_all) < k_obs or len(va_m) < 5:
                    continue
                # Repeat 10 random k-task draws for stability
                for rep in range(10):
                    r_local = np.random.default_rng(SEED + 100 * k_obs + rep)
                    chosen_idx = r_local.choice(len(tr_m_all), size=k_obs, replace=False)
                    tr_m = tr_m_all.iloc[chosen_idx]
                    obs_tids = set(tr_m["tid"].tolist())
                    p_t_obs = normalize_dist(np.vstack(tr_m["counts"].to_list()).mean(axis=0))

                    # Find nearest neighbor among other 29 models on those k tasks
                    best_nbr, best_d = None, 999.0
                    for cand in models:
                        if cand == target_m:
                            continue
                        c_obs = tr_df[(tr_df["sid"] == cand) & (tr_df["tid"].isin(obs_tids))]
                        if len(c_obs) < max(2, k_obs // 2):
                            continue
                        d_c = sqrt_jsd(p_t_obs, normalize_dist(np.vstack(c_obs["counts"].to_list()).mean(axis=0)))
                        if d_c < best_d:
                            best_d, best_nbr = d_c, cand
                    if best_nbr is None:
                        continue
                    nbr_hist = tr_df[tr_df["sid"] == best_nbr]
                    pop_hist = tr_df[tr_df["sid"] != target_m]

                    p_own = normalize_dist(np.bincount(tr_m["next_act"].to_numpy(), minlength=n_act) + 0.5)
                    p_nbr = normalize_dist(np.bincount(nbr_hist["next_act"].to_numpy(), minlength=n_act) + 0.5)
                    p_pop = normalize_dist(np.bincount(pop_hist["next_act"].to_numpy(), minlength=n_act) + 0.5)
                    p_blend = normalize_dist(0.5 * p_own + 0.5 * p_nbr)

                    y_v = va_m["next_act"].to_numpy()
                    own_lls.append(float(log_loss(y_v, np.tile(p_own, (len(y_v), 1)), labels=classes_all)))
                    nbr_lls.append(float(log_loss(y_v, np.tile(p_nbr, (len(y_v), 1)), labels=classes_all)))
                    blend_lls.append(float(log_loss(y_v, np.tile(p_blend, (len(y_v), 1)), labels=classes_all)))
                    pop_lls.append(float(log_loss(y_v, np.tile(p_pop, (len(y_v), 1)), labels=classes_all)))

                    rv = va_m["rem_decs"].to_numpy()
                    r_own = float(np.median(tr_m["rem_decs"]))
                    r_nbr = float(np.median(nbr_hist["rem_decs"]))
                    own_meds.append(float(np.median(np.abs(rv - r_own))))
                    nbr_meds.append(float(np.median(np.abs(rv - r_nbr))))
                    blend_meds.append(float(np.median(np.abs(rv - 0.5 * (r_own + r_nbr)))))

            low_obs_res[f"k{k_obs}"] = {
                "own_next_act_logloss": round(float(np.mean(own_lls)), 4),
                "neighbor_next_act_logloss": round(float(np.mean(nbr_lls)), 4),
                "blend_next_act_logloss": round(float(np.mean(blend_lls)), 4),
                "population_next_act_logloss": round(float(np.mean(pop_lls)), 4),
                "own_rem_medae": round(float(np.mean(own_meds)), 2),
                "neighbor_rem_medae": round(float(np.mean(nbr_meds)), 2),
                "blend_rem_medae": round(float(np.mean(blend_meds)), 2),
            }
        res_L["low_obs_neighbor_transfer"] = low_obs_res
        out[f"t{L}"] = res_L

    return out


def main() -> None:
    out_dir = ROOT / "results/development"
    out_dir.mkdir(parents=True, exist_ok=True)

    pb_splits = json.loads((ROOT / "results/splits/programbench_splits.json").read_text(encoding="utf-8"))
    task_to_org = {tid: v["org"] for tid, v in pb_splits["tasks"].items()}
    task_to_ntests = {tid: int(v["n_tests"]) for tid, v in pb_splits["tasks"].items()}

    pb_all = pd.read_parquet(ROOT / "results/parsed/programbench_episodes.parquet")
    pb_disc = pb_all[pb_all["split"] == "discovery"].copy()
    pb_dev = pb_all[pb_all["split"] == "development"].copy()
    # STRICT SPLIT GUARD: CONFIRMATION NEVER TOUCHED!
    assert set(pb_dev["split"].unique()) == {"development"}
    assert pb_dev["instance_id"].nunique() == 50

    models = sorted(pb_dev["submission_id"].unique().tolist())
    model_meta = {sid: {"model": str(g["model"].iloc[0]), "provider": str(g["provider"].iloc[0])} for sid, g in pb_dev.groupby("submission_id")}

    # Common 30-way tasks inside Development (40 tasks)
    task_cov = pb_dev.groupby("instance_id")["submission_id"].nunique()
    common_dev_tasks = sorted(task_cov[task_cov == 30].index.tolist())
    common_dev_orgs = [task_to_org[t] for t in common_dev_tasks]
    print(f"Development panel: {len(models)} models x {len(common_dev_tasks)} common tasks ({len(set(common_dev_orgs))} org groups)")

    seq_dir = ROOT / "results/parsed/programbench_seqs"
    ref_stats = json.loads((ROOT / "results/discovery/discovery_ref_stats.json").read_text(encoding="utf-8"))
    bpe_vocab = load_vocab(ROOT / "results/discovery/bpe_vocab_discovery.json")
    disc_nb = json.loads((ROOT / "results/discovery/neighborhoods_discovery.json").read_text(encoding="utf-8"))

    print("[1/5] Building frozen-standardization Development view tensors & Discovery->Dev stability...")
    tensors_dev, _ = build_task_view_tensors(pb_dev, seq_dir, models, common_dev_tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab)
    views = ["activity_mix", "transition_order", "oderinwale_bpe", "resource_profile", "stopping_profile", "schema_only"]
    dev_boot = {}
    D_dev = {}
    disc_to_dev = {}
    for v in views:
        res_v = cluster_bootstrap_neighborhoods(v, tensors_dev[v], models, common_dev_orgs, n_boot=1000, seed=SEED + 1)
        dev_boot[v] = res_v
        D_dev[v] = np.array(res_v["distance_matrix"], dtype=np.float64)
        D_disc = np.array(disc_nb["views"][v]["distance_matrix"], dtype=np.float64)
        disc_to_dev[v] = {
            "spearman_disc_vs_dev": round(matrix_spearman(D_disc, D_dev[v]), 4),
            "switch_rate_disc_vs_dev": round(top1_switch_rate(D_disc, D_dev[v], models), 4),
            "dev_boot_top1_stab": res_v["mean_top1_boot_stability"],
        }

    cross_view_dev = {}
    for i, v1 in enumerate(views):
        for j, v2 in enumerate(views):
            if j <= i:
                continue
            cross_view_dev[f"{v1}__vs__{v2}"] = {
                "spearman": round(matrix_spearman(D_dev[v1], D_dev[v2]), 4),
                "top1_switch_rate": round(top1_switch_rate(D_dev[v1], D_dev[v2], models), 4),
            }

    print("[2/5] Capability decoupling & effort sweeps on Development...")
    D_score_dev = compute_view_distance_matrix("score_vec", tensors_dev["score_vec"])
    cap_dev = analyze_capability_decoupling(D_dev, D_score_dev, tensors_dev, models, model_meta)
    eff_dev = analyze_effort_and_lineage(D_dev, models, model_meta)

    print("[3/5] Feedback window sensitivity (w=1, 3, 5) on Development...")
    fb_sens = {}
    for w in (1, 3, 5):
        fb_sens[f"w{w}"] = analyze_matched_feedback(pb_dev, seq_dir, models, window=w)

    print("[4/5] Resource, Language & Longitudinal replication on Development...")
    res_lang_dev = analyze_resources_batching_and_language(pb_dev, seq_dir, models)
    long_dev = analyze_longitudinal_revisits_postpass(pb_dev, seq_dir)

    print("[5/5] Out-of-sample Discovery->Development prefix forecasting & low-obs neighbor transfer...")
    fc_dev = evaluate_disc_to_dev_forecasting(pb_disc, pb_dev, seq_dir, models, task_to_org, task_to_ntests)

    (out_dir / "development_validation.json").write_text(
        json.dumps(
            {
                "disc_to_dev_stability": disc_to_dev,
                "cross_view_dev": cross_view_dev,
                "capability_dev": cap_dev,
                "effort_dev": eff_dev,
                "feedback_window_sensitivity": fb_sens,
                "resources_language_dev": res_lang_dev,
                "longitudinal_dev": long_dev,
                "forecasting_disc_to_dev": fc_dev,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== DEVELOPMENT VALIDATION HIGHLIGHTS ===")
    print("Disc -> Dev stability:", json.dumps(disc_to_dev))
    print("Feedback w=1,3,5 post JSD:", {k: (v["post_event_jsd_err_vs_ctrl"], v["covariate_balance"]["pre_event_jsd_err_vs_ctrl"], v["neighborhood_reshuffling"].get("switch_rate_pre_vs_post_error")) for k, v in fb_sens.items()})
    print("Tool vs prose landmark t5 (Dev):", json.dumps(res_lang_dev["fixed_prefix_tool_vs_prose"]["landmark_t5"]))
    print("Forecasting Disc->Dev t10:", json.dumps(fc_dev["t10"]))


if __name__ == "__main__":
    main()
