#!/usr/bin/env python3
"""
Step 04b: Targeted Disconfirmation & Mechanism Tests on Development Split
(STRICTLY EXCLUDING Sealed Confirmation Split!).

Tests 5 explicit rival explanations raised at Checkpoint 2:
1. Zero-prose exclusion sensitivity for Tool-vs-Prose Simpson's reversal & Language eta^2.
2. Exact harness-version stratification (mini-v2.2.6 only & mini-v2.4.5 only) to test whether
   provider clustering survives holding minor harness version strictly constant.
3. Revisit-typing (immediate_retry vs return_after_modify vs return_after_explore) comparing
   subsequent error->ok recovery, check-pass transitions, and eventual score at EQUAL remaining
   budget strata (plus model+task FE regression).
4. View-matched vs view-mismatched low-observation neighbor transfer (k=3, 5, 10 Discovery tasks ->
   Development eval): tests whether activity_mix neighbors help next-activity forecasting while
   resource_profile neighbors help remaining-decision forecasting (linking multi-view bifurcation
   directly to predictive utility!).
5. Post-passing-check continuation & regressions: within-model task-FE association with final
   score on ProgramBench Development AND SWE-bench Verified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code/procgrep/src"))

from atlas_metrics import (
    build_task_view_tensors,
    compute_view_distance_matrix,
    nearest_neighbors_from_matrix,
    normalize_dist,
    sqrt_jsd,
)
from atlas_parser import ACTIVITIES
from procgrep.bpe import load_vocab
from step03_discovery_atlas import analyze_resources_batching_and_language

SEED = 20261229


def test_zero_prose_sensitivity(pb_dev: pd.DataFrame, seq_dir: Path, models: list[str]) -> dict[str, Any]:
    """Re-run tool-vs-prose and language eta^2 excluding zero-prose and <2 tok/dec terse models."""
    prose_per_dec = pb_dev.groupby("submission_id").apply(
        lambda g: float(g["tot_prose_tokens"].sum() / max(g["n_decisions"].sum(), 1)),
        include_groups=False,
    )
    nonzero_models = sorted(prose_per_dec[prose_per_dec > 0.01].index.tolist())
    nonterse_models = sorted(prose_per_dec[prose_per_dec >= 2.0].index.tolist())

    res_nz = analyze_resources_batching_and_language(
        pb_dev[pb_dev["submission_id"].isin(nonzero_models)].copy(), seq_dir, nonzero_models
    )
    res_nt = analyze_resources_batching_and_language(
        pb_dev[pb_dev["submission_id"].isin(nonterse_models)].copy(), seq_dir, nonterse_models
    )
    return {
        "n_all_models": len(models),
        "n_nonzero_prose_models": len(nonzero_models),
        "excluded_zero_prose": sorted(set(models) - set(nonzero_models)),
        "n_nonterse_ge2_models": len(nonterse_models),
        "excluded_lt2_tok_dec": sorted(set(models) - set(nonterse_models)),
        "nonzero_prose_subset": {
            "spearman_calls_vs_total_prose": res_nz["batching_summary"]["spearman_calls_vs_total_prose"],
            "spearman_calls_vs_prose_per_dec": res_nz["batching_summary"]["spearman_calls_vs_prose_per_dec"],
            "landmark_t5": res_nz["fixed_prefix_tool_vs_prose"]["landmark_t5"],
            "landmark_t10": res_nz["fixed_prefix_tool_vs_prose"]["landmark_t10"],
            "language_all": res_nz["situation_vs_model_language"]["all_decisions"],
            "language_nonzero": res_nz["situation_vs_model_language"]["nonzero_stripped_prose_only"],
        },
        "nonterse_ge2_subset": {
            "spearman_calls_vs_total_prose": res_nt["batching_summary"]["spearman_calls_vs_total_prose"],
            "spearman_calls_vs_prose_per_dec": res_nt["batching_summary"]["spearman_calls_vs_prose_per_dec"],
            "landmark_t5": res_nt["fixed_prefix_tool_vs_prose"]["landmark_t5"],
            "landmark_t10": res_nt["fixed_prefix_tool_vs_prose"]["landmark_t10"],
            "language_all": res_nt["situation_vs_model_language"]["all_decisions"],
            "language_nonzero": res_nt["situation_vs_model_language"]["nonzero_stripped_prose_only"],
        },
    }


def test_harness_version_controlled_provider_clustering(
    pb_split: pd.DataFrame,
    seq_dir: Path,
    ref_stats: dict[str, Any],
    bpe_vocab: Any,
) -> dict[str, Any]:
    """Hold mini-SWE-agent minor version strictly constant (v2.2.6 alone; v2.4.5 alone) and check provider clustering."""
    out = {}
    for h_ver in ("mini-v2.2.6", "mini-v2.4.5"):
        sub = pb_split[pb_split["submission_id"].str.contains(h_ver, regex=False)].copy()
        sids = sorted(sub["submission_id"].unique().tolist())
        cov = sub.groupby("instance_id")["submission_id"].nunique()
        common_tasks = sorted(cov[cov == len(sids)].index.tolist())
        prov_map = {s: str(g["provider"].iloc[0]) for s, g in sub.groupby("submission_id")}
        # Keep only providers with >=2 models in this minor version when counting same-provider top-1 eligibility
        prov_counts = pd.Series(prov_map).value_counts().to_dict()
        eligible_sids = [s for s in sids if prov_counts[prov_map[s]] >= 2]

        tensors, _ = build_task_view_tensors(sub, seq_dir, sids, common_tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab)
        v_res = {}
        for v in ("activity_mix", "transition_order", "oderinwale_bpe", "resource_profile", "stopping_profile", "schema_only"):
            D = compute_view_distance_matrix(v, tensors[v])
            within, across = [], []
            for i in range(len(sids)):
                for j in range(i + 1, len(sids)):
                    if prov_map[sids[i]] == prov_map[sids[j]]:
                        within.append(float(D[i, j]))
                    else:
                        across.append(float(D[i, j]))
            nn = nearest_neighbors_from_matrix(D, sids)
            same_p_elig = sum(1 for s in eligible_sids if prov_map[nn[s]["nn1"]] == prov_map[s])
            v_res[v] = {
                "within_provider_mean": round(float(np.mean(within)), 4) if within else None,
                "across_provider_mean": round(float(np.mean(across)), 4) if across else None,
                "ratio_within_to_across": round(float(np.mean(within) / np.mean(across)), 4) if (within and across) else None,
                "pct_nn1_same_provider_eligible": round(100.0 * same_p_elig / max(len(eligible_sids), 1), 1),
                "n_eligible_models": len(eligible_sids),
            }
        out[h_ver] = {
            "n_models": len(sids),
            "n_common_tasks": len(common_tasks),
            "provider_counts": prov_counts,
            "views": v_res,
        }
    return out


def test_revisit_equal_remaining_budget(pb_dev: pd.DataFrame, seq_dir: Path) -> dict[str, Any]:
    """
    Separate immediate_retry (1), return_after_modify (2), return_after_explore (3) and compare:
      1. Subsequent status change (when prior event had error: does this revisit turn ok? when check: pass?)
      2. Eventual episode score stratified by EQUAL remaining-budget bins AND residualized for model + task FE!
    """
    rows = []
    for sid, g in pb_dev.groupby("submission_id"):
        npz = np.load(seq_dir / f"{sid}.npz")
        for _, r in g.iterrows():
            tid = r["instance_id"]
            rev = npz[f"{tid}__rev"]
            err = npz[f"{tid}__err"]
            chk = npz[f"{tid}__chk"]
            n_d = len(rev)
            sc = float(r["score"])
            for t in range(1, n_d):
                rt = int(rev[t])
                if rt not in (1, 2, 3):
                    continue
                rem = n_d - 1 - t
                prev_err = int(err[t - 1] == 1)
                curr_ok = int(err[t] == 0)
                next_ok = int(err[t + 1] == 0) if (t + 1 < n_d) else -1
                curr_chk_pass = int(chk[t] == 1)
                curr_chk_fail = int(chk[t] == -1)
                rows.append((sid, tid, rt, rem, sc, prev_err, curr_ok, next_ok, curr_chk_pass, curr_chk_fail))

    df = pd.DataFrame(
        rows,
        columns=["sid", "tid", "rt", "rem", "score", "prev_err", "curr_ok", "next_ok", "curr_chk_pass", "curr_chk_fail"],
    )
    # Residualize episode score for model + task FE (subtract model mean & task mean + grand mean)
    grand = df["score"].mean()
    m_mean = df.groupby("sid")["score"].transform("mean")
    t_mean = df.groupby("tid")["score"].transform("mean")
    df["score_resid_mt"] = df["score"] - m_mean - t_mean + grand

    # Equal remaining-budget strata
    bins = [-1, 19, 59, 149, 100000]
    labels = ["rem_0_19", "rem_20_59", "rem_60_149", "rem_150_plus"]
    df["rem_bin"] = pd.cut(df["rem"], bins=bins, labels=labels)

    rt_names = {1: "immediate_retry", 2: "return_after_modify", 3: "return_after_explore"}
    overall = {}
    by_rem_bin = {b: {} for b in labels}

    for rt, name in rt_names.items():
        sub = df[df["rt"] == rt]
        sub_pe = sub[sub["prev_err"] == 1]
        sub_chk = sub[(sub["curr_chk_pass"] == 1) | (sub["curr_chk_fail"] == 1)]
        overall[name] = {
            "n_events": int(len(sub)),
            "pct_of_revisits": round(100.0 * len(sub) / max(len(df), 1), 2),
            "curr_ok_rate": round(float(sub["curr_ok"].mean()), 4),
            "recovery_after_prev_err_rate": round(float(sub_pe["curr_ok"].mean()), 4) if len(sub_pe) > 0 else None,
            "n_after_prev_err": int(len(sub_pe)),
            "check_pass_rate_when_check": round(float(sub_chk["curr_chk_pass"].mean()), 4) if len(sub_chk) > 0 else None,
            "mean_score_raw": round(float(sub["score"].mean()), 4),
            "mean_score_resid_model_task_FE": round(float(sub["score_resid_mt"].mean()), 4),
            "median_rem_budget": float(sub["rem"].median()),
        }
        for b in labels:
            sb = sub[sub["rem_bin"] == b]
            sb_pe = sb[sb["prev_err"] == 1]
            by_rem_bin[b][name] = {
                "n_events": int(len(sb)),
                "curr_ok_rate": round(float(sb["curr_ok"].mean()), 4) if len(sb) > 0 else None,
                "recovery_after_prev_err_rate": round(float(sb_pe["curr_ok"].mean()), 4) if len(sb_pe) > 0 else None,
                "mean_score_raw": round(float(sb["score"].mean()), 4) if len(sb) > 0 else None,
                "mean_score_resid_mt": round(float(sb["score_resid_mt"].mean()), 4) if len(sb) > 0 else None,
            }

    return {"overall": overall, "equal_remaining_budget_strata": by_rem_bin}


def test_view_matched_neighbor_transfer(
    pb_disc: pd.DataFrame,
    pb_dev: pd.DataFrame,
    seq_dir: Path,
    models: list[str],
    ref_stats: dict[str, Any],
) -> dict[str, Any]:
    """
    Tests whether selecting a low-observation target model's neighbor using the VIEW-MATCHED
    geometry (`activity_mix` for `next_act`; `resource_profile` for `rem_decs` and `term_soon`)
    outperforms view-mismatched neighbors, own-k alone, and population base rate!
    """
    rng = np.random.default_rng(SEED + 404)
    n_act = len(ACTIVITIES)
    classes_all = np.arange(n_act)

    res_mu = np.array(ref_stats["res_mu"], dtype=np.float64)
    res_sd = np.array(ref_stats["res_sd"], dtype=np.float64)

    def build_ep_features(df_in: pd.DataFrame, L: int) -> pd.DataFrame:
        rows = []
        for sid in models:
            sub = df_in[df_in["submission_id"] == sid]
            npz = np.load(seq_dir / f"{sid}.npz")
            for _, r in sub.iterrows():
                tid = r["instance_id"]
                aseq = npz[f"{tid}__act"]
                bseq = npz[f"{tid}__batch"]
                pseq = npz[f"{tid}__ptok"]
                n_d = len(aseq)
                if n_d <= L:
                    continue
                pref_counts = np.bincount(aseq[:L], minlength=n_act) / L
                # Prefix-observable resource vector (available at decision L and whole-run on observed k tasks!)
                rv_whole = (
                    np.log1p(
                        np.maximum(
                            np.array(
                                [
                                    r["n_decisions"],
                                    r["total_tool_calls"],
                                    r["mean_batch_per_tool_dec"],
                                    r["tot_prose_tokens"],
                                    r["tot_prose_tokens"] / max(r["n_decisions"], 1),
                                    r["tot_tool_out_bytes"],
                                ],
                                dtype=np.float64,
                            ),
                            0.0,
                        )
                    )
                    - res_mu
                ) / res_sd
                # Prefix-only resource vector (batch + prose tokens in prefix L)
                rv_pref = np.array(
                    [
                        np.log1p(bseq[:L].sum()),
                        np.log1p(pseq[:L].sum()),
                        float(bseq[:L].mean()),
                    ],
                    dtype=np.float64,
                )
                rem = int(n_d - L)
                rows.append(
                    {
                        "sid": sid,
                        "tid": tid,
                        "pref_counts": pref_counts,
                        "whole_act": normalize_dist(np.array([r[f"act_{a}"] for a in ACTIVITIES], dtype=np.float64)),
                        "whole_res": rv_whole,
                        "pref_res": rv_pref,
                        "next_act": int(aseq[L]),
                        "rem_decs": rem,
                        "term_soon": int(rem <= 5),
                    }
                )
        return pd.DataFrame(rows)

    out = {}
    for L in (3, 10):
        tr_df = build_ep_features(pb_disc, L)
        va_df = build_ep_features(pb_dev, L)

        # Pre-index by sid and tid for O(1) lookup (avoids slow pandas filtering in bootstrap loop)
        tr_by_m = {}
        tr_tid_map = {}
        for m in models:
            gm = tr_df[tr_df["sid"] == m]
            tr_by_m[m] = gm
            tr_tid_map[m] = {
                row["tid"]: (row["whole_act"], row["whole_res"])
                for _, row in gm.iterrows()
            }
        va_by_m = {m: va_df[va_df["sid"] == m] for m in models}
        # Precompute per-model full Discovery next_act dist and median rem_decs
        m_full_p = {
            m: normalize_dist(np.bincount(tr_by_m[m]["next_act"].to_numpy(), minlength=n_act) + 0.5)
            for m in models
        }
        m_full_r = {
            m: float(np.median(tr_by_m[m]["rem_decs"])) if len(tr_by_m[m]) > 0 else 0.0
            for m in models
        }

        out_L = {}
        for k_obs in (3, 5, 10):
            metrics = {
                k: []
                for k in [
                    "own_ll",
                    "pop_ll",
                    "act_nbr_ll",
                    "res_nbr_ll",
                    "blend_act_ll",
                    "blend_res_ll",
                    "own_medae",
                    "pop_medae",
                    "act_nbr_medae",
                    "res_nbr_medae",
                    "blend_act_medae",
                    "blend_res_medae",
                ]
            }
            n_eval_models = 0
            for target_m in models:
                tr_m_all = tr_by_m[target_m]
                va_m = va_by_m[target_m]
                if len(tr_m_all) < k_obs or len(va_m) < 5:
                    continue
                n_eval_models += 1
                y_v = va_m["next_act"].to_numpy()
                r_v = va_m["rem_decs"].to_numpy()
                pop_hist = tr_df[tr_df["sid"] != target_m]
                p_pop = normalize_dist(np.bincount(pop_hist["next_act"].to_numpy(), minlength=n_act) + 0.5)
                r_pop = float(np.median(pop_hist["rem_decs"]))

                tids_all = tr_m_all["tid"].to_numpy()
                nact_all = tr_m_all["next_act"].to_numpy()
                rem_all = tr_m_all["rem_decs"].to_numpy()
                wact_all = np.vstack(tr_m_all["whole_act"].to_list())
                wres_all = np.vstack(tr_m_all["whole_res"].to_list())

                for rep in range(20):
                    r_loc = np.random.default_rng(SEED + 1000 * L + 100 * k_obs + rep)
                    chosen_idx = r_loc.choice(len(tr_m_all), size=k_obs, replace=False)
                    obs_tids = [tids_all[i] for i in chosen_idx]

                    p_t_act = normalize_dist(wact_all[chosen_idx].mean(axis=0))
                    v_t_res = wres_all[chosen_idx].mean(axis=0)

                    best_act_nbr, best_act_d = None, 999.0
                    best_res_nbr, best_res_d = None, 999.0
                    min_overlap = max(2, k_obs // 2)
                    for cand in models:
                        if cand == target_m:
                            continue
                        cmap = tr_tid_map[cand]
                        matched = [cmap[t] for t in obs_tids if t in cmap]
                        if len(matched) < min_overlap:
                            continue
                        c_act = normalize_dist(np.mean([x[0] for x in matched], axis=0))
                        c_res = np.mean([x[1] for x in matched], axis=0)
                        d_a = sqrt_jsd(p_t_act, c_act)
                        d_r = float(np.mean(np.abs(v_t_res - c_res)))
                        if d_a < best_act_d:
                            best_act_d, best_act_nbr = d_a, cand
                        if d_r < best_res_d:
                            best_res_d, best_res_nbr = d_r, cand

                    if best_act_nbr is None or best_res_nbr is None:
                        continue

                    p_own = normalize_dist(np.bincount(nact_all[chosen_idx], minlength=n_act) + 0.5)
                    p_act = m_full_p[best_act_nbr]
                    p_res = m_full_p[best_res_nbr]

                    metrics["own_ll"].append(float(log_loss(y_v, np.tile(p_own, (len(y_v), 1)), labels=classes_all)))
                    metrics["pop_ll"].append(float(log_loss(y_v, np.tile(p_pop, (len(y_v), 1)), labels=classes_all)))
                    metrics["act_nbr_ll"].append(float(log_loss(y_v, np.tile(p_act, (len(y_v), 1)), labels=classes_all)))
                    metrics["res_nbr_ll"].append(float(log_loss(y_v, np.tile(p_res, (len(y_v), 1)), labels=classes_all)))
                    metrics["blend_act_ll"].append(
                        float(log_loss(y_v, np.tile(normalize_dist(0.5 * p_own + 0.5 * p_act), (len(y_v), 1)), labels=classes_all))
                    )
                    metrics["blend_res_ll"].append(
                        float(log_loss(y_v, np.tile(normalize_dist(0.5 * p_own + 0.5 * p_res), (len(y_v), 1)), labels=classes_all))
                    )

                    r_own = float(np.median(rem_all[chosen_idx]))
                    r_act = m_full_r[best_act_nbr]
                    r_res = m_full_r[best_res_nbr]
                    metrics["own_medae"].append(float(np.median(np.abs(r_v - r_own))))
                    metrics["pop_medae"].append(float(np.median(np.abs(r_v - r_pop))))
                    metrics["act_nbr_medae"].append(float(np.median(np.abs(r_v - r_act))))
                    metrics["res_nbr_medae"].append(float(np.median(np.abs(r_v - r_res))))
                    metrics["blend_act_medae"].append(float(np.median(np.abs(r_v - 0.5 * (r_own + r_act)))))
                    metrics["blend_res_medae"].append(float(np.median(np.abs(r_v - 0.5 * (r_own + r_res)))))

            out_L[f"k{k_obs}"] = {
                "n_eval_models": n_eval_models,
                **{k: round(float(np.mean(v)), 4) for k, v in metrics.items()},
            }
        out[f"t{L}"] = out_L
    return out


def test_post_pass_swebench_and_pb_dev(pb_dev: pd.DataFrame, sb_df: pd.DataFrame) -> dict[str, Any]:
    """Compare post-passing-check continuation and regressions on PB Dev vs SWE-bench Verified."""
    res = {}
    for label, df_in, sc_col in [("programbench_dev", pb_dev, "score"), ("swebench_verified", sb_df, "resolved")]:
        has_pass = df_in[df_in["first_pass_idx"] >= 0].copy()
        has_pass["post_pass_decs"] = has_pass["n_decisions"] - 1 - has_pass["first_pass_idx"]
        # Within-model, task-FE residualized correlation between post_pass_decs & final score
        grand_s = has_pass[sc_col].mean()
        s_res = has_pass[sc_col] - has_pass.groupby("submission_id")[sc_col].transform("mean") - has_pass.groupby("instance_id")[sc_col].transform("mean") + grand_s
        grand_p = has_pass["post_pass_decs"].mean()
        p_res = has_pass["post_pass_decs"] - has_pass.groupby("submission_id")["post_pass_decs"].transform("mean") - has_pass.groupby("instance_id")["post_pass_decs"].transform("mean") + grand_p
        rho_mt, p_mt = spearmanr(p_res, s_res)
        reg_yes = has_pass[has_pass["post_pass_regressions"] > 0][sc_col].mean()
        reg_no = has_pass[has_pass["post_pass_regressions"] == 0][sc_col].mean()
        res[label] = {
            "n_total_episodes": int(len(df_in)),
            "n_with_pass": int(len(has_pass)),
            "pct_with_pass": round(100.0 * len(has_pass) / max(len(df_in), 1), 2),
            "median_post_pass_decs": float(has_pass["post_pass_decs"].median()) if len(has_pass) else None,
            "pct_with_post_pass_modify": round(100.0 * (has_pass["post_pass_modifies"] > 0).mean(), 2) if len(has_pass) else None,
            "pct_with_post_pass_regression": round(100.0 * (has_pass["post_pass_regressions"] > 0).mean(), 2) if len(has_pass) else None,
            "mean_score_with_regression": round(float(reg_yes), 4) if pd.notna(reg_yes) else None,
            "mean_score_without_regression": round(float(reg_no), 4) if pd.notna(reg_no) else None,
            "within_model_taskFE_spearman_post_pass_vs_score": round(float(rho_mt), 4) if np.isfinite(rho_mt) else None,
            "within_model_taskFE_p": float(p_mt) if np.isfinite(p_mt) else None,
        }
    return res


def test_strict_same_task_matched_feedback(pb_dev: pd.DataFrame, seq_dir: Path, models: list[str], window: int = 3) -> dict[str, Any]:
    """
    Strict within-(model, task, harness, activity, |t_c - t_e| <= 5) pre-error matching!
    Because ProgramBench has 1 attempt per (model, task), any strict same-task pre-error control
    must occur earlier in the SAME episode before the first error (t_e - 5 <= t_c <= t_e - 1).
    Reports exact match coverage, covariate balance, and post-error shift alongside the broader
    within-(model, harness, activity, progress) match.
    """
    n_states = len(ACTIVITIES) + 1
    TERM_ID = len(ACTIVITIES)
    err_pre, err_post, ctl_pre, ctl_post = [], [], [], []
    n_total, n_matched = 0, 0
    t_diffs = []
    for sid in models:
        sub = pb_dev[pb_dev["submission_id"] == sid]
        npz = np.load(seq_dir / f"{sid}.npz")
        for _, r in sub.iterrows():
            tid = r["instance_id"]
            aseq = npz[f"{tid}__act"]
            eseq = npz[f"{tid}__err"]
            n_d = len(aseq)
            if n_d <= window:
                continue
            first_err_t = -1
            for t in range(window, n_d):
                if int(eseq[t]) == 1:
                    first_err_t = t
                    break
            if first_err_t < window:
                continue
            n_total += 1
            act_e = int(aseq[first_err_t])
            # Look for a strictly pre-error successful call with SAME activity in [first_err_t - 5, first_err_t - 1]
            # Wait: for post-window of control not to overlap error event, require t_c + window < first_err_t (strict non-overlap)
            # AND also report relaxed same-run match |t_e - t_c| <= 5 (where post_c overlaps pre_e).
            best_c = None
            for tc in range(max(window, first_err_t - 10), first_err_t - window):
                if int(eseq[tc]) == 0 and int(aseq[tc]) == act_e:
                    best_c = tc  # latest non-overlapping pre-error match in the same run
            if best_c is None:
                continue
            n_matched += 1
            t_diffs.append(first_err_t - best_c)
            e_pre = np.bincount(aseq[first_err_t - window : first_err_t], minlength=n_states).astype(float) / window
            e_ps = aseq[first_err_t + 1 : first_err_t + 1 + window]
            e_post = np.bincount(e_ps, minlength=n_states).astype(float)
            if len(e_ps) < window:
                e_post[TERM_ID] += (window - len(e_ps))
            e_post /= window

            c_pre = np.bincount(aseq[best_c - window : best_c], minlength=n_states).astype(float) / window
            c_ps = aseq[best_c + 1 : best_c + 1 + window]
            c_post = np.bincount(c_ps, minlength=n_states).astype(float)
            if len(c_ps) < window:
                c_post[TERM_ID] += (window - len(c_ps))
            c_post /= window

            err_pre.append(e_pre); err_post.append(e_post)
            ctl_pre.append(c_pre); ctl_post.append(c_post)

    state_names = list(ACTIVITIES) + ["TERMINATED"]
    if n_matched == 0:
        return {"n_total_first_errors": n_total, "n_matched": 0, "match_rate_pct": 0.0}
    ep_m = np.mean(err_post, axis=0)
    cp_m = np.mean(ctl_post, axis=0)
    epr_m = np.mean(err_pre, axis=0)
    cpr_m = np.mean(ctl_pre, axis=0)
    return {
        "n_total_first_errors": n_total,
        "n_matched": n_matched,
        "n_unmatched": n_total - n_matched,
        "match_rate_pct": round(100.0 * n_matched / max(n_total, 1), 2),
        "mean_t_gap": round(float(np.mean(t_diffs)), 2),
        "pre_event_jsd": round(sqrt_jsd(epr_m, cpr_m), 4),
        "post_event_jsd": round(sqrt_jsd(ep_m, cp_m), 4),
        "post_shift_err_minus_ctrl": {state_names[k]: round(float(ep_m[k] - cp_m[k]), 4) for k in range(n_states)},
    }


def main() -> None:
    out_dir = ROOT / "results/development"
    out_dir.mkdir(parents=True, exist_ok=True)

    pb_all = pd.read_parquet(ROOT / "results/parsed/programbench_episodes.parquet")
    pb_disc = pb_all[pb_all["split"] == "discovery"].copy()
    pb_dev = pb_all[pb_all["split"] == "development"].copy()
    assert set(pb_dev["split"].unique()) == {"development"}

    sb_df = pd.read_parquet(ROOT / "results/parsed/swebench_episodes.parquet")
    models = sorted(pb_dev["submission_id"].unique().tolist())
    seq_dir = ROOT / "results/parsed/programbench_seqs"
    ref_stats = json.loads((ROOT / "results/discovery/discovery_ref_stats.json").read_text(encoding="utf-8"))
    bpe_vocab = load_vocab(ROOT / "results/discovery/bpe_vocab_discovery.json")

    print("[1/6] Zero-prose exclusion sensitivity on Development...")
    zp = test_zero_prose_sensitivity(pb_dev, seq_dir, models)

    print("[2/6] Exact minor-harness-version controlled provider clustering...")
    hv_disc = test_harness_version_controlled_provider_clustering(pb_disc, seq_dir, ref_stats, bpe_vocab)
    hv_dev = test_harness_version_controlled_provider_clustering(pb_dev, seq_dir, ref_stats, bpe_vocab)

    print("[3/6] Revisit typing at equal remaining-budget strata on Development...")
    rev = test_revisit_equal_remaining_budget(pb_dev, seq_dir)

    print("[4/6] View-matched vs view-mismatched low-observation neighbor transfer (Disc->Dev)...")
    vm = test_view_matched_neighbor_transfer(pb_disc, pb_dev, seq_dir, models, ref_stats)

    print("[5/6] Post-pass continuation & regressions on PB Dev vs SWE-bench Verified...")
    pp = test_post_pass_swebench_and_pb_dev(pb_dev, sb_df)

    print("[6/6] Strict same-task (non-overlapping within-episode) matched feedback sensitivity...")
    st_fb = test_strict_same_task_matched_feedback(pb_dev, seq_dir, models, window=3)

    out = {
        "zero_prose_sensitivity_dev": zp,
        "harness_version_controlled_provider_clustering": {"discovery": hv_disc, "development": hv_dev},
        "revisit_equal_remaining_budget_dev": rev,
        "view_matched_neighbor_transfer_disc_to_dev": vm,
        "post_pass_pb_dev_vs_swebench": pp,
        "strict_same_task_matched_feedback_dev": st_fb,
    }
    (out_dir / "disconfirmations_dev.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== DISCONFIRMATION HIGHLIGHTS (DEV) ===")
    print("Zero-prose sensitivity (non-zero / >=2 tok/dec):")
    print("  t10 pooled vs within-FE (nonzero):", zp["nonzero_prose_subset"]["landmark_t10"])
    print("  t10 pooled vs within-FE (>=2 tok/dec):", zp["nonterse_ge2_subset"]["landmark_t10"])
    print("  Language eta2 model/act (nonzero models, all turns):", zp["nonzero_prose_subset"]["language_all"]["log_ptok"])
    print("Harness-version controlled provider clustering (Dev mini-v2.2.6):", json.dumps(hv_dev["mini-v2.2.6"]["views"]))
    print("Revisit equal-remaining-budget overall:", json.dumps(rev["overall"]))
    print("View-matched neighbor transfer t10 k5:", json.dumps(vm["t10"]["k5"]))
    print("Post-pass PB Dev vs SWE-bench:", json.dumps(pp))
    print("Strict same-task feedback (Dev):", json.dumps(st_fb))


if __name__ == "__main__":
    main()
