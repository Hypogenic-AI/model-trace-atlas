#!/usr/bin/env python3
"""
Step 03: Comprehensive Discovery-Split Atlas Analyses (Directions 1, 4, 5, 6, 7, 8, 9).

STRICT SPLIT GUARD:
- Operates ONLY on ProgramBench Discovery split (100 tasks, 86 in 30-way intersection, 90 orgs)
  plus SWE-rebench Multilingual repeated-run noise floor (5 rollouts/task).
- NEVER opens or reads ProgramBench Development (50 tasks) or Sealed Confirmation (50 tasks).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code/procgrep/src"))

from atlas_metrics import (
    build_task_view_tensors,
    cluster_bootstrap_neighborhoods,
    compute_view_distance_matrix,
    matrix_spearman,
    nearest_neighbors_from_matrix,
    normalize_dist,
    pairwise_sqrt_jsd,
    sqrt_jsd,
    top1_switch_rate,
)
from atlas_parser import ACTIVITIES, ACT_TO_ID, ODERINWALE_ATOMS
from procgrep.bpe import fit_bpe, save_vocab

SEED = 20261229


def fit_discovery_bpe_vocab(pb_disc: pd.DataFrame, seq_dir: Path, out_path: Path):
    """Fit Oderinwale BPE vocabulary strictly on Discovery atom sequences."""
    atom_seqs = []
    for sid, grp in pb_disc.groupby("submission_id"):
        npz = np.load(seq_dir / f"{sid}.npz")
        for tid in grp["instance_id"]:
            key_a = f"{tid}__atom"
            key_e = f"{tid}__err"
            if key_a in npz:
                at = npz[key_a]
                er = npz[key_e]
                seq = []
                for a_id, e_val in zip(at, er):
                    seq.append(ODERINWALE_ATOMS[int(a_id)])
                    if int(e_val) == 1:
                        seq.append("error")
                if seq:
                    atom_seqs.append(seq)
    # Use vocab_size=128 (standard compact BPE procedures, fast & well-supported on 3000 discovery runs)
    vocab = fit_bpe(atom_seqs, vocab_size=128, seed=SEED, min_pair_frequency=10, fit_corpus="programbench_discovery")
    save_vocab(vocab, out_path)
    return vocab


def compute_swerebench_noise_floor(sr_df: pd.DataFrame, sr_seq_dir: Path, ref_stats: dict[str, Any]) -> dict[str, Any]:
    """
    Estimate empirical same-model run-to-run variation (split-half A/A null across 5 rollouts/task)
    on SWE-rebench Multilingual, and compare against nearest different-model distances.
    """
    rng = np.random.default_rng(SEED)
    # Focus on the 13 common-scaffold (`swelike`) models for clean same-harness comparison
    swelike = sr_df[sr_df["harness"] == "swelike"].copy()
    models = sorted(swelike["submission_id"].unique().tolist())
    tasks = sorted(swelike["instance_id"].unique().tolist())

    # Precompute per-(model, task, rollout) activity & transition distributions
    n_act = len(ACTIVITIES)
    M, T, R = len(models), len(tasks), 5
    m_i = {m: i for i, m in enumerate(models)}
    t_j = {t: j for j, t in enumerate(tasks)}

    act_r = np.zeros((M, T, R, n_act), dtype=np.float64)
    trans_r = np.zeros((M, T, R, n_act * n_act), dtype=np.float64)

    for sid in models:
        mi = m_i[sid]
        npz = np.load(sr_seq_dir / f"{sid}.npz")
        sub = swelike[swelike["submission_id"] == sid]
        for _, row in sub.iterrows():
            tj = t_j[row["instance_id"]]
            ridx = int(row["rollout_idx"])
            if not (0 <= ridx < R):
                continue
            ac = np.array([row[f"act_{a}"] for a in ACTIVITIES], dtype=np.float64)
            act_r[mi, tj, ridx] = normalize_dist(ac)
            kp = f"{row['instance_id']}__r{ridx}__act"
            if kp in npz and len(npz[kp]) >= 2:
                aseq = npz[kp]
                tm = np.zeros((n_act, n_act), dtype=np.float64)
                np.add.at(tm, (aseq[:-1], aseq[1:]), 1.0)
                trans_r[mi, tj, ridx] = normalize_dist(tm.ravel())
            else:
                trans_r[mi, tj, ridx] = np.full(n_act * n_act, 1.0 / (n_act * n_act))

    # Split-half A/A same-model distance across 50 random 2-vs-3 rollout splits per task
    n_rep = 50
    same_act = np.zeros((n_rep, M))
    same_trans = np.zeros((n_rep, M))
    for rep in range(n_rep):
        # For each task pick 2 rollouts for A, 3 for B
        a_act = np.zeros((M, n_act))
        b_act = np.zeros((M, n_act))
        a_tr = np.zeros((M, n_act * n_act))
        b_tr = np.zeros((M, n_act * n_act))
        for tj in range(T):
            perm = rng.permutation(R)
            a_act += act_r[:, tj, perm[:2], :].mean(axis=1)
            b_act += act_r[:, tj, perm[2:], :].mean(axis=1)
            a_tr += trans_r[:, tj, perm[:2], :].mean(axis=1)
            b_tr += trans_r[:, tj, perm[2:], :].mean(axis=1)
        a_act /= T
        b_act /= T
        a_tr /= T
        b_tr /= T
        for mi in range(M):
            same_act[rep, mi] = sqrt_jsd(a_act[mi], b_act[mi])
            same_trans[rep, mi] = sqrt_jsd(a_tr[mi], b_tr[mi])

    # Between-model distances (using all 5 rollouts)
    D_act = pairwise_sqrt_jsd(act_r.mean(axis=(1, 2)))
    D_tr = pairwise_sqrt_jsd(trans_r.mean(axis=(1, 2)))
    nn_act = nearest_neighbors_from_matrix(D_act, models)
    nn_tr = nearest_neighbors_from_matrix(D_tr, models)

    return {
        "corpus": "SWE-rebench_Multilingual (13 swelike models x 111 tasks x 5 rollouts)",
        "n_models": M,
        "n_tasks": T,
        "activity_mix": {
            "same_model_aa_median": round(float(np.median(same_act)), 4),
            "same_model_aa_p95": round(float(np.quantile(same_act, 0.95)), 4),
            "nearest_diff_model_median": round(float(np.median([v["d1"] for v in nn_act.values()])), 4),
            "nearest_diff_model_min": round(float(np.min([v["d1"] for v in nn_act.values()])), 4),
            "signal_to_noise_ratio": round(float(np.median([v["d1"] for v in nn_act.values()]) / max(np.median(same_act), 1e-6)), 2),
        },
        "transition_order": {
            "same_model_aa_median": round(float(np.median(same_trans)), 4),
            "same_model_aa_p95": round(float(np.quantile(same_trans, 0.95)), 4),
            "nearest_diff_model_median": round(float(np.median([v["d1"] for v in nn_tr.values()])), 4),
            "nearest_diff_model_min": round(float(np.min([v["d1"] for v in nn_tr.values()])), 4),
            "signal_to_noise_ratio": round(float(np.median([v["d1"] for v in nn_tr.values()]) / max(np.median(same_trans), 1e-6)), 2),
        },
    }


def analyze_capability_decoupling(
    D_views: dict[str, np.ndarray],
    D_score: np.ndarray,
    tensors: dict[str, np.ndarray],
    models: list[str],
    model_meta: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Direction 4: Compare behavioral distances with per-task score distances, controlling for budget."""
    idx = np.triu_indices(len(models), k=1)
    s_vec = D_score[idx]
    mean_scores = np.nanmean(tensors["score_vec"], axis=1)
    # Budget distance = |mean log1p(n_decisions)_i - mean log1p(n_decisions)_j|
    mean_log_dec = tensors["resource_profile"][:, :, 0].mean(axis=1)
    b_vec = np.abs(mean_log_dec[idx[0]] - mean_log_dec[idx[1]])

    corrs = {}
    for vname, D in D_views.items():
        d_vec = D[idx]
        rho_raw, p_raw = spearmanr(d_vec, s_vec)
        # Residualize both d_vec and s_vec on budget distance b_vec (rank-based partial Spearman)
        r_d = pd.Series(d_vec).rank().to_numpy()
        r_s = pd.Series(s_vec).rank().to_numpy()
        r_b = pd.Series(b_vec).rank().to_numpy()
        coef_d = np.polyfit(r_b, r_d, 1)
        coef_s = np.polyfit(r_b, r_s, 1)
        res_d = r_d - np.polyval(coef_d, r_b)
        res_s = r_s - np.polyval(coef_s, r_b)
        rho_part, p_part = spearmanr(res_d, res_s)
        corrs[vname] = {
            "spearman_raw": round(float(rho_raw), 4),
            "p_raw": float(p_raw),
            "spearman_budget_adjusted": round(float(rho_part), 4),
            "p_budget_adjusted": float(p_part),
        }

    # Find extreme counterexample pairs on activity_mix & transition_order
    D_act = D_views["activity_mix"]
    D_tr = D_views["transition_order"]
    D_res = D_views["resource_profile"]
    equal_score_divergent = []
    divergent_score_similar = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ms_diff = abs(float(mean_scores[i] - mean_scores[j]))
            per_task_sd = float(D_score[i, j])
            rec = {
                "m1": model_meta[models[i]]["model"],
                "m2": model_meta[models[j]]["model"],
                "sid1": models[i],
                "sid2": models[j],
                "score1": round(float(mean_scores[i]), 4),
                "score2": round(float(mean_scores[j]), 4),
                "mean_score_diff": round(ms_diff, 4),
                "per_task_score_dist": round(per_task_sd, 4),
                "act_jsd": round(float(D_act[i, j]), 4),
                "trans_jsd": round(float(D_tr[i, j]), 4),
                "resource_l1": round(float(D_res[i, j]), 4),
            }
            if ms_diff <= 0.025:
                equal_score_divergent.append(rec)
            if ms_diff >= 0.15:
                divergent_score_similar.append(rec)

    equal_score_divergent.sort(key=lambda r: -(r["act_jsd"] + 0.3 * r["resource_l1"]))
    divergent_score_similar.sort(key=lambda r: r["act_jsd"] + r["trans_jsd"])

    return {
        "distance_correlations_with_score": corrs,
        "top_equal_score_divergent_paths": equal_score_divergent[:10],
        "top_divergent_score_similar_paths": divergent_score_similar[:10],
    }


def analyze_effort_and_lineage(
    D_views: dict[str, np.ndarray],
    models: list[str],
    model_meta: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Direction 7: Within-model reasoning-effort sweeps & provider-lineage clustering."""
    m_i = {m: i for i, m in enumerate(models)}
    effort_pairs = [
        ("GPT-5.5 default -> high", "20260507_mini-v2.2.6_gpt-5-5", "20260507_mini-v2.2.6_gpt-5-5-high"),
        ("GPT-5.5 high -> xhigh", "20260507_mini-v2.2.6_gpt-5-5-high", "20260508_mini-v2.2.6_gpt-5-5-xhigh"),
        ("GPT-5.5 default -> xhigh", "20260507_mini-v2.2.6_gpt-5-5", "20260508_mini-v2.2.6_gpt-5-5-xhigh"),
        ("Opus 4.7 default -> xhigh", "20260429_mini-v2.2.6_opus-4-7", "20260507_mini-v2.2.6_opus-4-7-xhigh"),
        ("GPT-5.6 Sol default -> xhigh", "20260730_mini-v2.2.8_gpt-5-6-sol", "20260802_mini-v2.4.2_gpt-5-6-sol-xhigh"),
        ("Muse Spark 1.3 xhigh -> max", "20260910_mini-v2.4.5_muse-spark-1.3-xhigh", "20260918_mini-v2.4.5_muse-spark-1.3-max"),
    ]
    pair_res = []
    for label, s1, s2 in effort_pairs:
        if s1 not in m_i or s2 not in m_i:
            continue
        i, j = m_i[s1], m_i[s2]
        entry = {"pair": label, "s1": s1, "s2": s2, "views": {}}
        for vname, D in D_views.items():
            d_ij = float(D[i, j])
            # Rank of j among neighbors of i (1 = nearest neighbor)
            row_i = D[i].copy()
            row_i[i] = np.inf
            rank_j_from_i = int(np.sum(row_i < d_ij)) + 1
            nn_i = models[int(np.argmin(row_i))]
            row_j = D[j].copy()
            row_j[j] = np.inf
            rank_i_from_j = int(np.sum(row_j < d_ij)) + 1
            nn_j = models[int(np.argmin(row_j))]
            entry["views"][vname] = {
                "dist": round(d_ij, 4),
                "rank_high_from_low": rank_j_from_i,
                "rank_low_from_high": rank_i_from_j,
                "nn_of_low": model_meta[nn_i]["model"],
                "nn_of_high": model_meta[nn_j]["model"],
                "nn_of_high_same_provider": model_meta[nn_j]["provider"] == model_meta[s2]["provider"],
            }
        pair_res.append(entry)

    # Within-provider vs cross-provider distance summary
    prov_summary = {}
    for vname, D in D_views.items():
        same_p, diff_p = [], []
        nn = nearest_neighbors_from_matrix(D, models)
        same_prov_nn = sum(1 for m in models if model_meta[m]["provider"] == model_meta[nn[m]["nn1"]]["provider"])
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                if model_meta[models[i]]["provider"] == model_meta[models[j]]["provider"]:
                    same_p.append(D[i, j])
                else:
                    diff_p.append(D[i, j])
        prov_summary[vname] = {
            "within_provider_mean": round(float(np.mean(same_p)), 4),
            "across_provider_mean": round(float(np.mean(diff_p)), 4),
            "ratio_within_to_across": round(float(np.mean(same_p) / max(np.mean(diff_p), 1e-6)), 4),
            "pct_nn1_same_provider": round(100.0 * same_prov_nn / len(models), 1),
        }

    return {"effort_sweeps": pair_res, "provider_clustering": prov_summary}


def analyze_resources_batching_and_language(pb_disc: pd.DataFrame, seq_dir: Path, models: list[str]) -> dict[str, Any]:
    """Direction 6: Batching rankings, tool-vs-prose (across vs within model), situation-vs-model language."""
    # 1. Batching ranking comparison
    agg = pb_disc.groupby(["submission_id", "model", "provider"], as_index=False).agg(
        mean_decisions=("n_decisions", "mean"),
        median_decisions=("n_decisions", "median"),
        mean_tool_calls=("total_tool_calls", "mean"),
        mean_tool_decs=("n_dec_with_tools", "mean"),
        mean_batch=("mean_batch_per_tool_dec", "mean"),
        pct_batched_runs=("n_dec_batched", lambda s: 100.0 * (s > 0).mean()),
        mean_prose_tok=("tot_prose_tokens", "mean"),
        mean_prose_bytes=("tot_prose_bytes", "mean"),
        mean_prose_per_dec=("tot_prose_tokens", lambda s: float(np.mean(s))),
        mean_score=("score", "mean"),
    )
    agg["prose_per_dec"] = agg["mean_prose_tok"] / np.maximum(agg["mean_decisions"], 1.0)
    agg["rank_tool_calls"] = agg["mean_tool_calls"].rank(ascending=True)
    agg["rank_tool_decs"] = agg["mean_tool_decs"].rank(ascending=True)
    agg["rank_shift_collapsed"] = agg["rank_tool_decs"] - agg["rank_tool_calls"]
    rho_batch, _ = spearmanr(agg["mean_tool_calls"], agg["mean_tool_decs"])

    # Whole-run across-model correlation: tool calls vs prose total vs prose per decision
    rho_tot_prose, _ = spearmanr(np.log1p(agg["mean_tool_calls"]), np.log1p(agg["mean_prose_tok"]))
    rho_per_dec_prose, _ = spearmanr(np.log1p(agg["mean_tool_calls"]), np.log1p(agg["prose_per_dec"]))
    rho_bytes_check, _ = spearmanr(np.log1p(agg["mean_prose_tok"]), np.log1p(agg["mean_prose_bytes"]))

    # 2. Fixed-prefix landmark (t=5 and t=10): prior-window tool calls -> next-window prose (tokens & bytes)
    # Including zero output after observed normal completion; excluding budget_censored runs!
    landmark_res = {}
    for L in (5, 10):
        rows_L = []
        for sid, grp in pb_disc.groupby("submission_id"):
            npz = np.load(seq_dir / f"{sid}.npz")
            for _, r in grp.iterrows():
                if r["term_class"] == "budget_censored":
                    continue
                tid = r["instance_id"]
                bseq = npz[f"{tid}__batch"]
                pseq = npz[f"{tid}__ptok"]
                bytseq = npz[f"{tid}__pbyt"]
                n_d = len(bseq)
                if n_d <= L:
                    continue
                prior_calls = int(bseq[:L].sum())
                prior_prose = int(pseq[:L].sum())
                prior_bytes = int(bytseq[:L].sum())
                # Next window [L, L+5): zero padded after observed normal completion
                nxt_prose = int(pseq[L : L + 5].sum())
                nxt_bytes = int(bytseq[L : L + 5].sum())
                nxt_active = min(5, max(0, n_d - L))
                nxt_prose_per_dec = nxt_prose / max(nxt_active, 1)
                rows_L.append(
                    {
                        "sid": sid,
                        "tid": tid,
                        "prior_calls": np.log1p(prior_calls),
                        "prior_prose": np.log1p(prior_prose),
                        "prior_bytes": np.log1p(prior_bytes),
                        "nxt_prose": np.log1p(nxt_prose),
                        "nxt_bytes": np.log1p(nxt_bytes),
                        "nxt_prose_per_dec": np.log1p(nxt_prose_per_dec),
                    }
                )
        dfL = pd.DataFrame(rows_L)
        # Pooled across-model slope (OLS controlling for prior_prose)
        X_pool = np.column_stack([np.ones(len(dfL)), dfL["prior_calls"], dfL["prior_prose"]])
        beta_pool = np.linalg.lstsq(X_pool, dfL["nxt_prose"].to_numpy(), rcond=None)[0]
        beta_pool_byt = np.linalg.lstsq(X_pool, dfL["nxt_bytes"].to_numpy(), rcond=None)[0]
        beta_pool_pd = np.linalg.lstsq(X_pool, dfL["nxt_prose_per_dec"].to_numpy(), rcond=None)[0]

        # Within-model + task FE (double-demeaning approximation via OLS with dummies)
        dm = dfL.copy()
        for col in ("prior_calls", "prior_prose", "nxt_prose", "nxt_bytes", "nxt_prose_per_dec"):
            dm[col] = dm[col] - dm.groupby("sid")[col].transform("mean")
            dm[col] = dm[col] - dm.groupby("tid")[col].transform("mean")
        X_fe = np.column_stack([dm["prior_calls"], dm["prior_prose"]])
        beta_fe = np.linalg.lstsq(X_fe, dm["nxt_prose"].to_numpy(), rcond=None)[0]
        beta_fe_byt = np.linalg.lstsq(X_fe, dm["nxt_bytes"].to_numpy(), rcond=None)[0]
        beta_fe_pd = np.linalg.lstsq(X_fe, dm["nxt_prose_per_dec"].to_numpy(), rcond=None)[0]

        # Model-specific slopes (controlling for prior_prose)
        model_slopes = {}
        n_pos, n_neg = 0, 0
        for sid, g in dfL.groupby("sid"):
            if len(g) < 15 or g["prior_calls"].std() < 1e-6:
                continue
            Xm = np.column_stack([np.ones(len(g)), g["prior_calls"], g["prior_prose"]])
            bm = np.linalg.lstsq(Xm, g["nxt_prose"].to_numpy(), rcond=None)[0]
            model_slopes[sid] = round(float(bm[1]), 4)
            if bm[1] > 0:
                n_pos += 1
            else:
                n_neg += 1

        landmark_res[f"landmark_t{L}"] = {
            "n_active_uncensored_runs": len(dfL),
            "pooled_slope_next5_prose_tok": round(float(beta_pool[1]), 4),
            "pooled_slope_next5_prose_bytes": round(float(beta_pool_byt[1]), 4),
            "pooled_slope_next_prose_per_dec": round(float(beta_pool_pd[1]), 4),
            "within_model_taskFE_slope_next5_prose_tok": round(float(beta_fe[0]), 4),
            "within_model_taskFE_slope_next5_prose_bytes": round(float(beta_fe_byt[0]), 4),
            "within_model_taskFE_slope_next_prose_per_dec": round(float(beta_fe_pd[0]), 4),
            "n_models_positive_slope": n_pos,
            "n_models_negative_slope": n_neg,
            "median_model_slope": round(float(np.median(list(model_slopes.values()))), 4) if model_slopes else 0.0,
        }

    # 3. Situation vs. Model Language Decomposition (Tan & Lee)
    # Sample up to 60 decisions per episode to keep memory tight while covering all 30 models x 100 tasks
    rng = np.random.default_rng(SEED)
    lang_rows = []
    core_acts = [ACT_TO_ID[a] for a in ("inspect", "modify", "check", "build_env", "git_vcs", "finish")]
    core_set = set(core_acts)
    for sid, grp in pb_disc.groupby("submission_id"):
        npz = np.load(seq_dir / f"{sid}.npz")
        for tid in grp["instance_id"]:
            aseq = npz[f"{tid}__act"]
            pseq = npz[f"{tid}__ptok"]
            sseq = npz[f"{tid}__stok"]
            bseq = npz[f"{tid}__pbyt"]
            qseq = npz[f"{tid}__nq"]
            useq = npz[f"{tid}__nunc"]
            n_d = len(aseq)
            if n_d == 0:
                continue
            idxs = np.arange(n_d) if n_d <= 60 else rng.choice(n_d, size=60, replace=False)
            for k in idxs:
                aid = int(aseq[k])
                if aid not in core_set:
                    continue
                lang_rows.append((sid, aid, float(np.log1p(pseq[k])), float(np.log1p(sseq[k])), float(np.log1p(bseq[k])), int(qseq[k] > 0), int(useq[k] > 0)))

    ldf = pd.DataFrame(lang_rows, columns=["sid", "aid", "log_ptok", "log_stok", "log_pbyt", "has_q", "has_unc"])

    def eta_sq(df_in: pd.DataFrame, col: str, grp_col: str) -> float:
        y = df_in[col].to_numpy(dtype=np.float64)
        tot_ss = float(np.sum((y - y.mean()) ** 2))
        if tot_ss <= 1e-12:
            return 0.0
        g_means = df_in.groupby(grp_col)[col].transform("mean").to_numpy(dtype=np.float64)
        between_ss = float(np.sum((g_means - y.mean()) ** 2))
        return round(between_ss / tot_ss, 4)

    # Also compute eta^2 restricted to decisions WITH non-zero visible prose (template/verbosity robustness)
    ldf_nz = ldf[ldf["log_stok"] > 0].copy()

    lang_decomp = {}
    for label_df, dsub in [("all_decisions", ldf), ("nonzero_stripped_prose_only", ldf_nz)]:
        lang_decomp[label_df] = {}
        for col in ("log_ptok", "log_stok", "log_pbyt", "has_q", "has_unc"):
            e_model = eta_sq(dsub, col, "sid")
            e_act = eta_sq(dsub, col, "aid")
            # Within-model SD across activity means vs across-model SD within each activity
            cell = dsub.groupby(["sid", "aid"])[col].mean().unstack()
            within_model_act_sd = float(cell.std(axis=1).mean())
            across_model_within_act_sd = float(cell.std(axis=0).mean())
            lang_decomp[label_df][col] = {
                "eta2_model": e_model,
                "eta2_activity": e_act,
                "ratio_model_to_activity_eta2": round(e_model / max(e_act, 1e-6), 2),
                "within_model_across_activity_sd": round(within_model_act_sd, 4),
                "across_model_within_activity_sd": round(across_model_within_act_sd, 4),
            }

    return {
        "batching_summary": {
            "spearman_calls_vs_tool_decisions": round(float(rho_batch), 4),
            "spearman_calls_vs_total_prose": round(float(rho_tot_prose), 4),
            "spearman_calls_vs_prose_per_dec": round(float(rho_per_dec_prose), 4),
            "spearman_prose_tokens_vs_bytes": round(float(rho_bytes_check), 4),
            "top_batchers": agg.sort_values("mean_batch", ascending=False).head(8)[
                ["submission_id", "model", "mean_decisions", "mean_tool_calls", "mean_batch", "pct_batched_runs", "rank_shift_collapsed"]
            ].to_dict(orient="records"),
            "all_models_resource_table": agg.sort_values("mean_decisions")[
                ["submission_id", "model", "provider", "mean_decisions", "mean_tool_calls", "mean_batch", "mean_prose_tok", "prose_per_dec", "mean_score"]
            ].to_dict(orient="records"),
        },
        "fixed_prefix_tool_vs_prose": landmark_res,
        "situation_vs_model_language": lang_decomp,
    }


def analyze_matched_feedback(pb_disc: pd.DataFrame, seq_dir: Path, models: list[str], window: int = 3) -> dict[str, Any]:
    """
    Direction 5: Matched pre/post first-error analysis & neighborhood reshuffling.
    Matches each run's first eligible error at t_e >= window (separating general tool errors from
    failing checks) to a pre-error successful control within the exact same (model, primary_activity)
    and similar prior progress (|t_c - t_e| <= 2) using ONLY pre-event information!
    Includes TERMINATED as explicit state index 9 in the post-event window.
    """
    n_states = len(ACTIVITIES) + 1  # 9 activities + index 9 = TERMINATED
    TERM_ID = len(ACTIVITIES)

    # Collect error events and candidate pre-error success controls per model
    err_events = []
    ctrl_pool = defaultdict(list)  # (sid, act_id) -> list of (t, prior_err, prior_prose, pre_dist, post_dist, tid)

    for sid in models:
        sub = pb_disc[pb_disc["submission_id"] == sid]
        npz = np.load(seq_dir / f"{sid}.npz")
        for _, r in sub.iterrows():
            tid = r["instance_id"]
            aseq = npz[f"{tid}__act"]
            eseq = npz[f"{tid}__err"]
            cseq = npz[f"{tid}__chk"]
            pseq = npz[f"{tid}__ptok"]
            n_d = len(aseq)
            if n_d <= window:
                continue

            # Find first eligible error at t >= window
            first_err_t = -1
            for t in range(window, n_d):
                if int(eseq[t]) == 1:
                    first_err_t = t
                    break

            # Register eligible pre-error success controls (strictly before any error in this run!)
            limit_ctrl = first_err_t if first_err_t >= 0 else n_d
            for t in range(window, min(limit_ctrl, n_d)):
                if int(eseq[t]) == 0:
                    pre_v = np.bincount(aseq[t - window : t], minlength=n_states).astype(np.float64)
                    post_slice = aseq[t + 1 : t + 1 + window]
                    post_v = np.bincount(post_slice, minlength=n_states).astype(np.float64)
                    if len(post_slice) < window:
                        post_v[TERM_ID] += (window - len(post_slice))
                    ctrl_pool[(sid, int(aseq[t]))].append(
                        (t, int(pseq[:t].sum()), pre_v / window, post_v / window, tid)
                    )

            if first_err_t >= window:
                t = first_err_t
                pre_v = np.bincount(aseq[t - window : t], minlength=n_states).astype(np.float64) / window
                post_slice = aseq[t + 1 : t + 1 + window]
                post_v = np.bincount(post_slice, minlength=n_states).astype(np.float64)
                if len(post_slice) < window:
                    post_v[TERM_ID] += (window - len(post_slice))
                post_v /= window
                err_type = "check_fail" if int(cseq[t]) == -1 else "tool_error_noncheck"
                err_events.append(
                    {
                        "sid": sid,
                        "tid": tid,
                        "t": t,
                        "act": int(aseq[t]),
                        "err_type": err_type,
                        "prior_prose": int(pseq[:t].sum()),
                        "pre": pre_v,
                        "post": post_v,
                    }
                )

    # Match each error event to closest control in (sid, act) with |t_c - t_e| <= 2
    matched_err_pre, matched_err_post = [], []
    matched_ctl_pre, matched_ctl_post = [], []
    by_model_pre_err = defaultdict(list)
    by_model_post_err = defaultdict(list)
    by_model_post_ctl = defaultdict(list)
    by_type = defaultdict(lambda: {"err_post": [], "ctl_post": [], "err_pre": [], "ctl_pre": []})

    n_matched = 0
    n_unmatched = 0
    t_diffs = []
    prose_diffs = []

    for ev in err_events:
        cands = ctrl_pool.get((ev["sid"], ev["act"]), [])
        # Filter to |t_c - t_e| <= 2 and different task if possible (or same run pre-error)
        near = [c for c in cands if abs(c[0] - ev["t"]) <= 2]
        if not near:
            n_unmatched += 1
            continue
        # Pick closest in (|t_c - t_e|, |log1p(prose_c) - log1p(prose_e)|)
        best = min(near, key=lambda c: (abs(c[0] - ev["t"]), abs(np.log1p(c[1]) - np.log1p(ev["prior_prose"]))))
        n_matched += 1
        t_diffs.append(abs(best[0] - ev["t"]))
        prose_diffs.append(abs(np.log1p(best[1]) - np.log1p(ev["prior_prose"])))

        matched_err_pre.append(ev["pre"])
        matched_err_post.append(ev["post"])
        matched_ctl_pre.append(best[2])
        matched_ctl_post.append(best[3])

        by_model_pre_err[ev["sid"]].append(ev["pre"])
        by_model_post_err[ev["sid"]].append(ev["post"])
        by_model_post_ctl[ev["sid"]].append(best[3])

        bt = by_type[ev["err_type"]]
        bt["err_pre"].append(ev["pre"])
        bt["err_post"].append(ev["post"])
        bt["ctl_pre"].append(best[2])
        bt["ctl_post"].append(best[3])

    state_names = list(ACTIVITIES) + ["TERMINATED"]
    err_post_mean = np.mean(matched_err_post, axis=0)
    ctl_post_mean = np.mean(matched_ctl_post, axis=0)
    err_pre_mean = np.mean(matched_err_pre, axis=0)
    ctl_pre_mean = np.mean(matched_ctl_pre, axis=0)

    shift_post = {state_names[k]: round(float(err_post_mean[k] - ctl_post_mean[k]), 4) for k in range(n_states)}
    shift_pre_placebo = {state_names[k]: round(float(err_pre_mean[k] - ctl_pre_mean[k]), 4) for k in range(n_states)}

    # Neighborhood reshuffling across models with >= 15 matched error pairs
    elig_models = [m for m in models if len(by_model_post_err[m]) >= 15]
    reshuffle = {}
    if len(elig_models) >= 5:
        M_pre = np.array([np.mean(by_model_pre_err[m], axis=0) for m in elig_models])
        M_post_err = np.array([np.mean(by_model_post_err[m], axis=0) for m in elig_models])
        M_post_ctl = np.array([np.mean(by_model_post_ctl[m], axis=0) for m in elig_models])
        D_pre = pairwise_sqrt_jsd(M_pre)
        D_post_err = pairwise_sqrt_jsd(M_post_err)
        D_post_ctl = pairwise_sqrt_jsd(M_post_ctl)
        reshuffle = {
            "n_eligible_models": len(elig_models),
            "spearman_pre_vs_post_error": round(matrix_spearman(D_pre, D_post_err), 4),
            "spearman_pre_vs_post_success_placebo": round(matrix_spearman(D_pre, D_post_ctl), 4),
            "spearman_post_error_vs_post_success": round(matrix_spearman(D_post_err, D_post_ctl), 4),
            "switch_rate_pre_vs_post_error": round(top1_switch_rate(D_pre, D_post_err, elig_models), 4),
            "switch_rate_pre_vs_post_success_placebo": round(top1_switch_rate(D_pre, D_post_ctl, elig_models), 4),
            "switch_rate_post_error_vs_post_success": round(top1_switch_rate(D_post_err, D_post_ctl, elig_models), 4),
        }

    type_summary = {}
    for etype, d in by_type.items():
        if len(d["err_post"]) >= 10:
            ep = np.mean(d["err_post"], axis=0)
            cp = np.mean(d["ctl_post"], axis=0)
            type_summary[etype] = {
                "n_matched": len(d["err_post"]),
                "jsd_err_vs_ctrl_post": round(sqrt_jsd(ep, cp), 4),
                "delta_modify": round(float(ep[ACT_TO_ID["modify"]] - cp[ACT_TO_ID["modify"]]), 4),
                "delta_inspect": round(float(ep[ACT_TO_ID["inspect"]] - cp[ACT_TO_ID["inspect"]]), 4),
                "delta_check": round(float(ep[ACT_TO_ID["check"]] - cp[ACT_TO_ID["check"]]), 4),
                "delta_build_env": round(float(ep[ACT_TO_ID["build_env"]] - cp[ACT_TO_ID["build_env"]]), 4),
                "delta_terminated": round(float(ep[TERM_ID] - cp[TERM_ID]), 4),
            }

    return {
        "window": window,
        "n_total_first_errors": len(err_events),
        "n_matched": n_matched,
        "n_unmatched": n_unmatched,
        "match_rate_pct": round(100.0 * n_matched / max(len(err_events), 1), 2),
        "covariate_balance": {
            "mean_abs_t_diff": round(float(np.mean(t_diffs)), 3) if t_diffs else None,
            "mean_abs_log_prose_diff": round(float(np.mean(prose_diffs)), 3) if prose_diffs else None,
            "pre_event_jsd_err_vs_ctrl": round(sqrt_jsd(err_pre_mean, ctl_pre_mean), 4),
        },
        "post_event_jsd_err_vs_ctrl": round(sqrt_jsd(err_post_mean, ctl_post_mean), 4),
        "post_event_shift_err_minus_ctrl": shift_post,
        "pre_event_placebo_diff": shift_pre_placebo,
        "by_error_type": type_summary,
        "neighborhood_reshuffling": reshuffle,
    }


def analyze_longitudinal_revisits_postpass(pb_disc: pd.DataFrame, seq_dir: Path) -> dict[str, Any]:
    """
    Direction 8:
    - Fixed decision windows vs retrospective run-fraction quintiles (Tan & Lee)
    - Order-shuffle null preserving exact per-run activity counts + survivorship control (runs >= 40)
    - Revisit types (immediate retry vs post-modify return vs post-explore return) vs status & score
    - Post-passing-check continuation, regressions, and final score
    """
    rng = np.random.default_rng(SEED)
    windows = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 80)]

    def eval_window_curves(min_len: int) -> dict[str, Any]:
        obs_first = defaultdict(list)
        shuf_first = defaultdict(list)
        obs_jump = defaultdict(list)
        shuf_jump = defaultdict(list)
        obs_ent = defaultdict(list)
        obs_inspect = defaultdict(list)
        obs_modify = defaultdict(list)
        obs_check = defaultdict(list)

        for sid, grp in pb_disc.groupby("submission_id"):
            npz = np.load(seq_dir / f"{sid}.npz")
            for tid in grp["instance_id"]:
                aseq = npz[f"{tid}__act"]
                sseq = npz[f"{tid}__sig"]
                n_d = len(aseq)
                if n_d < min_len:
                    continue
                shuf_a = rng.permutation(aseq)
                shuf_s = rng.permutation(sseq)

                seen_obs = set()
                seen_shuf = set()
                for wi, (a, b) in enumerate(windows):
                    if n_d <= a:
                        break
                    sl_a = aseq[a : min(b, n_d)]
                    sl_s = sseq[a : min(b, n_d)]
                    sh_a = shuf_a[a : min(b, n_d)]
                    sh_s = shuf_s[a : min(b, n_d)]
                    if len(sl_a) < 2:
                        continue
                    # First-visit fraction of valid signatures in this window
                    fv_o = [int(x not in seen_obs) for x in sl_s if x >= 0]
                    for x in sl_s:
                        if x >= 0:
                            seen_obs.add(int(x))
                    fv_s = [int(x not in seen_shuf) for x in sh_s if x >= 0]
                    for x in sh_s:
                        if x >= 0:
                            seen_shuf.add(int(x))
                    if fv_o:
                        obs_first[wi].append(float(np.mean(fv_o)))
                    if fv_s:
                        shuf_first[wi].append(float(np.mean(fv_s)))
                    obs_jump[wi].append(float(np.mean(sl_a[1:] != sl_a[:-1])))
                    shuf_jump[wi].append(float(np.mean(sh_a[1:] != sh_a[:-1])))
                    p = normalize_dist(np.bincount(sl_a, minlength=len(ACTIVITIES)))
                    obs_ent[wi].append(float(-np.sum(p[p > 0] * np.log2(p[p > 0]))))
                    obs_inspect[wi].append(float(np.mean(sl_a == ACT_TO_ID["inspect"])))
                    obs_modify[wi].append(float(np.mean(sl_a == ACT_TO_ID["modify"])))
                    obs_check[wi].append(float(np.mean(sl_a == ACT_TO_ID["check"])))

        rows = []
        for wi, (a, b) in enumerate(windows):
            rows.append(
                {
                    "window": f"[{a},{b})",
                    "n_runs": len(obs_jump[wi]),
                    "first_visit_obs": round(float(np.mean(obs_first[wi])), 4) if obs_first[wi] else None,
                    "first_visit_shuffle": round(float(np.mean(shuf_first[wi])), 4) if shuf_first[wi] else None,
                    "jump_rate_obs": round(float(np.mean(obs_jump[wi])), 4) if obs_jump[wi] else None,
                    "jump_rate_shuffle": round(float(np.mean(shuf_jump[wi])), 4) if shuf_jump[wi] else None,
                    "entropy_bits": round(float(np.mean(obs_ent[wi])), 4) if obs_ent[wi] else None,
                    "inspect_share": round(float(np.mean(obs_inspect[wi])), 4) if obs_inspect[wi] else None,
                    "modify_share": round(float(np.mean(obs_modify[wi])), 4) if obs_modify[wi] else None,
                    "check_share": round(float(np.mean(obs_check[wi])), 4) if obs_check[wi] else None,
                }
            )
        return {"min_len": min_len, "windows": rows}

    # Revisit type outcome analysis (controlling for remaining budget / elapsed decile)
    revisit_records = []
    for sid, grp in pb_disc.groupby("submission_id"):
        npz = np.load(seq_dir / f"{sid}.npz")
        for _, r in grp.iterrows():
            tid = r["instance_id"]
            rev = npz[f"{tid}__rev"]
            err = npz[f"{tid}__err"]
            n_d = len(rev)
            if n_d < 5:
                continue
            sc = float(r["score"]) if pd.notna(r["score"]) else np.nan
            for t in range(1, n_d):
                rt = int(rev[t])
                if rt == 0:
                    continue
                prev_err = int(err[t - 1])
                cur_err = int(err[t])
                recovered = int(prev_err == 1 and cur_err == 0)
                cur_ok = int(cur_err == 0) if cur_err >= 0 else np.nan
                prog_bin = min(4, int(5 * t / max(n_d, 1)))
                revisit_records.append((rt, cur_ok, recovered, sc, prog_bin))

    rdf = pd.DataFrame(revisit_records, columns=["rev_type", "cur_ok", "recovered_from_err", "score", "prog_bin"])
    rev_names = {1: "immediate_retry", 2: "return_after_modify", 3: "return_after_explore"}
    revisit_summary = {}
    for rt, rname in rev_names.items():
        sub = rdf[rdf["rev_type"] == rt]
        revisit_summary[rname] = {
            "n_events": int(len(sub)),
            "pct_of_all_revisits": round(100.0 * len(sub) / max(len(rdf), 1), 2),
            "current_ok_rate": round(float(sub["cur_ok"].mean()), 4) if len(sub) else None,
            "mean_episode_score": round(float(sub["score"].mean()), 4) if len(sub) else None,
            "mean_score_mid_run_prog2": round(float(sub[sub["prog_bin"] == 2]["score"].mean()), 4) if len(sub[sub["prog_bin"] == 2]) else None,
        }

    # Episode-level revisit-share correlation with score (within model)
    ep_rev = pb_disc.copy()
    ep_rev["imm_retry_rate"] = ep_rev["n_imm_retry"] / np.maximum(ep_rev["n_decisions"], 1)
    ep_rev["ret_mod_rate"] = ep_rev["n_ret_after_mod"] / np.maximum(ep_rev["n_decisions"], 1)
    ep_rev["ret_exp_rate"] = ep_rev["n_ret_after_exp"] / np.maximum(ep_rev["n_decisions"], 1)
    # Within-model demeaned correlations with score
    for c in ("imm_retry_rate", "ret_mod_rate", "ret_exp_rate", "score"):
        ep_rev[f"{c}_dm"] = ep_rev[c] - ep_rev.groupby("submission_id")[c].transform("mean")
    rev_score_corrs = {
        "imm_retry_vs_score_within_model": round(float(spearmanr(ep_rev["imm_retry_rate_dm"], ep_rev["score_dm"], nan_policy="omit")[0]), 4),
        "ret_after_mod_vs_score_within_model": round(float(spearmanr(ep_rev["ret_mod_rate_dm"], ep_rev["score_dm"], nan_policy="omit")[0]), 4),
        "ret_after_exp_vs_score_within_model": round(float(spearmanr(ep_rev["ret_exp_rate_dm"], ep_rev["score_dm"], nan_policy="omit")[0]), 4),
    }

    # Post-passing-check continuation
    has_pass = pb_disc[pb_disc["first_pass_idx"] >= 0].copy()
    has_pass["post_pass_frac"] = has_pass["post_pass_decisions"] / np.maximum(has_pass["n_decisions"], 1)
    has_pass["had_regression"] = (has_pass["post_pass_regressions"] > 0).astype(int)
    post_pass_by_model = has_pass.groupby(["submission_id", "model"], as_index=False).agg(
        n_with_pass=("instance_id", "count"),
        median_post_pass_decs=("post_pass_decisions", "median"),
        mean_post_pass_modifies=("post_pass_modifies", "mean"),
        pct_with_regression=("had_regression", lambda s: round(100.0 * s.mean(), 1)),
        mean_score=("score", "mean"),
    )
    rho_pp_score, _ = spearmanr(
        has_pass["post_pass_decisions"] - has_pass.groupby("submission_id")["post_pass_decisions"].transform("mean"),
        has_pass["score"] - has_pass.groupby("submission_id")["score"].transform("mean"),
        nan_policy="omit",
    )

    return {
        "fixed_windows_all_runs": eval_window_curves(min_len=2),
        "fixed_windows_survivors_ge40": eval_window_curves(min_len=40),
        "revisit_typing": revisit_summary,
        "revisit_within_model_score_corrs": rev_score_corrs,
        "post_passing_check": {
            "n_episodes_with_pass": int(len(has_pass)),
            "pct_episodes_with_pass": round(100.0 * len(has_pass) / max(len(pb_disc), 1), 2),
            "overall_median_post_pass_decisions": float(has_pass["post_pass_decisions"].median()) if len(has_pass) else None,
            "overall_pct_with_post_pass_modify": round(100.0 * (has_pass["post_pass_modifies"] > 0).mean(), 2) if len(has_pass) else None,
            "overall_pct_with_post_pass_regression": round(100.0 * has_pass["had_regression"].mean(), 2) if len(has_pass) else None,
            "within_model_corr_post_pass_decs_vs_score": round(float(rho_pp_score), 4) if np.isfinite(rho_pp_score) else None,
            "by_model_top10_longest_post_pass": post_pass_by_model.sort_values("median_post_pass_decs", ascending=False).head(10).to_dict(orient="records"),
        },
    }


def analyze_prefix_forecasting_discovery(
    pb_disc: pd.DataFrame,
    seq_dir: Path,
    models: list[str],
    task_to_org: dict[str, str],
    task_to_ntests: dict[str, int],
    D_act_disc: np.ndarray,
) -> dict[str, Any]:
    """
    Direction 9: Prefix forecasting at landmarks t=3 and t=10 using 5-fold org-grouped CV on Discovery.
    Compares M0 base rate, M1 task+model+counts, M2 +ordered sequence vs M2s shuffled sequence,
    M3 +feedback+language, and low-observation target model neighbor transfer (k=3, 5, 10 tasks).
    """
    rng = np.random.default_rng(SEED)
    n_act = len(ACTIVITIES)
    m_to_i = {m: i for i, m in enumerate(models)}

    # Build nearest neighbor lookup strictly from Discovery activity distance (and recomputed inside CV for transfer!)
    res_by_landmark = {}
    for L in (3, 10):
        rows = []
        cov_by_model = Counter()
        tot_by_model = Counter()
        for sid in models:
            sub = pb_disc[pb_disc["submission_id"] == sid]
            npz = np.load(seq_dir / f"{sid}.npz")
            for _, r in sub.iterrows():
                tid = r["instance_id"]
                tot_by_model[sid] += 1
                aseq = npz[f"{tid}__act"]
                bseq = npz[f"{tid}__batch"]
                eseq = npz[f"{tid}__err"]
                cseq = npz[f"{tid}__chk"]
                pseq = npz[f"{tid}__ptok"]
                useq = npz[f"{tid}__nunc"]
                n_d = len(aseq)
                if n_d <= L:
                    continue
                cov_by_model[sid] += 1
                pref_a = aseq[:L]
                shuf_a = rng.permutation(pref_a)
                counts = np.bincount(pref_a, minlength=n_act) / L
                # Ordered last-3 activity one-hot vs shuffled last-3
                last3 = np.zeros(3 * n_act, dtype=np.float64)
                shuf3 = np.zeros(3 * n_act, dtype=np.float64)
                for k_off in range(3):
                    last3[k_off * n_act + int(pref_a[L - 1 - k_off])] = 1.0
                    shuf3[k_off * n_act + int(shuf_a[L - 1 - k_off])] = 1.0

                next_act = int(aseq[L])
                rem_decs = int(n_d - L)
                term_soon = int(rem_decs <= 5)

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
                        "next_act": next_act,
                        "rem_decs": rem_decs,
                        "term_soon": term_soon,
                    }
                )

        df = pd.DataFrame(rows)
        y_act = df["next_act"].to_numpy(dtype=np.int64)
        y_term = df["term_soon"].to_numpy(dtype=np.int64)
        y_rem = np.log1p(df["rem_decs"].to_numpy(dtype=np.float64))
        y_rem_raw = df["rem_decs"].to_numpy(dtype=np.float64)
        groups = df["org"].to_numpy()
        n_rows = len(df)

        # Build feature matrices
        M_oh = np.eye(len(models), dtype=np.float64)[df["mi"].to_numpy()]
        X_cnt = np.vstack(df["counts"].to_list())
        X_last3 = np.vstack(df["last3"].to_list())
        X_shuf3 = np.vstack(df["shuf3"].to_list())
        X_base_meta = np.column_stack([df["log_ntests"].to_numpy(), df["log_calls_pref"].to_numpy()])
        X_fb_lang = np.column_stack([df["err_cnt"], df["last_err"], df["chk_fail"], df["log_prose_pref"], df["unc_pref"]])

        feat_sets = {
            "M1_task_model_counts": np.hstack([M_oh, X_base_meta, X_cnt]),
            "M2_plus_ordered_seq": np.hstack([M_oh, X_base_meta, X_cnt, X_last3]),
            "M2s_plus_shuffled_seq": np.hstack([M_oh, X_base_meta, X_cnt, X_shuf3]),
            "M3_plus_feedback_lang": np.hstack([M_oh, X_base_meta, X_cnt, X_last3, X_fb_lang]),
        }

        gkf = GroupKFold(n_splits=5)
        classes_all = np.arange(n_act)

        # Base rate M0
        m0_act_ll, m0_term_ll, m0_rem_medae = [], [], []
        model_scores = {k: {"act_ll": [], "term_ll": [], "rem_medae": []} for k in feat_sets}

        for tr, va in gkf.split(np.zeros(n_rows), y_act, groups):
            # M0 training-set base rates
            p_act0 = normalize_dist(np.bincount(y_act[tr], minlength=n_act) + 1e-3)
            m0_act_ll.append(float(log_loss(y_act[va], np.tile(p_act0, (len(va), 1)), labels=classes_all)))
            p_t0 = np.clip(y_term[tr].mean(), 1e-4, 1 - 1e-4)
            m0_term_ll.append(float(log_loss(y_term[va], np.full(len(va), p_t0), labels=[0, 1])))
            med_r0 = float(np.median(y_rem_raw[tr]))
            m0_rem_medae.append(float(np.median(np.abs(y_rem_raw[va] - med_r0))))

            for fname, X in feat_sets.items():
                # Standardize continuous cols on train only
                mu = X[tr].mean(axis=0)
                sd = np.maximum(X[tr].std(axis=0), 1e-6)
                Xtr = (X[tr] - mu) / sd
                Xva = (X[va] - mu) / sd

                clf_a = LogisticRegression(C=0.5, max_iter=300)
                clf_a.fit(Xtr, y_act[tr])
                pa = np.full((len(va), n_act), 1e-6)
                probs = clf_a.predict_proba(Xva)
                for ci, cl in enumerate(clf_a.classes_):
                    pa[:, int(cl)] = probs[:, ci]
                pa /= pa.sum(axis=1, keepdims=True)
                model_scores[fname]["act_ll"].append(float(log_loss(y_act[va], pa, labels=classes_all)))

                if len(np.unique(y_term[tr])) == 2:
                    clf_t = LogisticRegression(C=0.5, max_iter=300)
                    clf_t.fit(Xtr, y_term[tr])
                    pt = clf_t.predict_proba(Xva)[:, 1]
                else:
                    pt = np.full(len(va), float(y_term[tr].mean()))
                model_scores[fname]["term_ll"].append(float(log_loss(y_term[va], np.clip(pt, 1e-5, 1 - 1e-5), labels=[0, 1])))

                reg_r = Ridge(alpha=10.0)
                reg_r.fit(Xtr, y_rem[tr])
                pred_raw = np.maximum(np.expm1(reg_r.predict(Xva)), 0.0)
                model_scores[fname]["rem_medae"].append(float(np.median(np.abs(y_rem_raw[va] - pred_raw))))

        # Low-observation target-model neighbor transfer test (k = 5 training tasks for target model!)
        # For each target model m, give it ONLY k=5 Discovery tasks to estimate its own action distribution
        # AND identify its nearest behavioral neighbor among the other 29 models on those SAME 5 tasks!
        # Evaluate next-activity log-loss & remaining-decisions MedAE on the remaining Discovery tasks.
        low_obs_own_ll, low_obs_nbr_ll, low_obs_blend_ll, low_obs_task_ll = [], [], [], []
        low_obs_own_med, low_obs_nbr_med, low_obs_blend_med = [], [], []
        # Precompute per-model full-sample next-act distribution and median remaining on non-eval tasks
        for target_m in models:
            df_t = df[df["sid"] == target_m]
            if len(df_t) < 20:
                continue
            unique_orgs_m = sorted(df_t["org"].unique().tolist())
            if len(unique_orgs_m) < 12:
                continue
            obs_orgs = set(rng.choice(unique_orgs_m, size=5, replace=False).tolist())
            tr_m = df_t[df_t["org"].isin(obs_orgs)]
            te_m = df_t[~df_t["org"].isin(obs_orgs)]
            if len(tr_m) < 3 or len(te_m) < 10:
                continue

            # Find nearest neighbor among other 29 models using ONLY the 5 observed tasks' activity distributions!
            obs_tids = set(tr_m["tid"].tolist())
            p_target_obs = normalize_dist(np.vstack(tr_m["counts"].to_list()).mean(axis=0))
            best_nbr = None
            best_d = 999.0
            for cand in models:
                if cand == target_m:
                    continue
                c_obs = df[(df["sid"] == cand) & (df["tid"].isin(obs_tids))]
                if len(c_obs) < 3:
                    continue
                p_cand_obs = normalize_dist(np.vstack(c_obs["counts"].to_list()).mean(axis=0))
                d_c = sqrt_jsd(p_target_obs, p_cand_obs)
                if d_c < best_d:
                    best_d = d_c
                    best_nbr = cand
            if best_nbr is None:
                continue

            # Neighbor's empirical next-act dist & median remaining on NON-test tasks (all other orgs)
            nbr_hist = df[(df["sid"] == best_nbr) & (~df["org"].isin(set(te_m["org"])))]
            all_other_hist = df[(df["sid"] != target_m) & (~df["org"].isin(set(te_m["org"])))]
            if len(nbr_hist) < 10:
                continue

            p_own = normalize_dist(np.bincount(tr_m["next_act"].to_numpy(), minlength=n_act) + 0.5)
            p_nbr = normalize_dist(np.bincount(nbr_hist["next_act"].to_numpy(), minlength=n_act) + 0.5)
            p_pop = normalize_dist(np.bincount(all_other_hist["next_act"].to_numpy(), minlength=n_act) + 0.5)
            p_blend = normalize_dist(0.5 * p_own + 0.5 * p_nbr)

            y_te = te_m["next_act"].to_numpy()
            low_obs_own_ll.append(float(log_loss(y_te, np.tile(p_own, (len(y_te), 1)), labels=classes_all)))
            low_obs_nbr_ll.append(float(log_loss(y_te, np.tile(p_nbr, (len(y_te), 1)), labels=classes_all)))
            low_obs_blend_ll.append(float(log_loss(y_te, np.tile(p_blend, (len(y_te), 1)), labels=classes_all)))
            low_obs_task_ll.append(float(log_loss(y_te, np.tile(p_pop, (len(y_te), 1)), labels=classes_all)))

            r_te = te_m["rem_decs"].to_numpy()
            r_own = float(np.median(tr_m["rem_decs"]))
            r_nbr = float(np.median(nbr_hist["rem_decs"]))
            low_obs_own_med.append(float(np.median(np.abs(r_te - r_own))))
            low_obs_nbr_med.append(float(np.median(np.abs(r_te - r_nbr))))
            low_obs_blend_med.append(float(np.median(np.abs(r_te - 0.5 * (r_own + r_nbr)))))

        cov_pcts = [100.0 * cov_by_model[m] / max(tot_by_model[m], 1) for m in models]
        res_by_landmark[f"t{L}"] = {
            "n_active_runs": n_rows,
            "coverage_pct_overall": round(100.0 * n_rows / max(len(pb_disc), 1), 2),
            "coverage_pct_min_model": round(float(np.min(cov_pcts)), 1),
            "coverage_pct_max_model": round(float(np.max(cov_pcts)), 1),
            "M0_base_rate": {
                "next_act_logloss": round(float(np.mean(m0_act_ll)), 4),
                "term_soon_logloss": round(float(np.mean(m0_term_ll)), 4),
                "rem_decs_medae": round(float(np.mean(m0_rem_medae)), 2),
            },
            "models": {
                k: {
                    "next_act_logloss": round(float(np.mean(v["act_ll"])), 4),
                    "term_soon_logloss": round(float(np.mean(v["term_ll"])), 4),
                    "rem_decs_medae": round(float(np.mean(v["rem_medae"])), 2),
                }
                for k, v in model_scores.items()
            },
            "low_obs_k5_neighbor_transfer": {
                "n_eval_models": len(low_obs_own_ll),
                "own_k5_next_act_logloss": round(float(np.mean(low_obs_own_ll)), 4) if low_obs_own_ll else None,
                "neighbor_next_act_logloss": round(float(np.mean(low_obs_nbr_ll)), 4) if low_obs_nbr_ll else None,
                "blend_own_nbr_next_act_logloss": round(float(np.mean(low_obs_blend_ll)), 4) if low_obs_blend_ll else None,
                "population_base_next_act_logloss": round(float(np.mean(low_obs_task_ll)), 4) if low_obs_task_ll else None,
                "own_k5_rem_medae": round(float(np.mean(low_obs_own_med)), 2) if low_obs_own_med else None,
                "neighbor_rem_medae": round(float(np.mean(low_obs_nbr_med)), 2) if low_obs_nbr_med else None,
                "blend_own_nbr_rem_medae": round(float(np.mean(low_obs_blend_med)), 2) if low_obs_blend_med else None,
            },
        }
    return res_by_landmark


def main() -> None:
    out_dir = ROOT / "results/discovery"
    out_dir.mkdir(parents=True, exist_ok=True)

    pb_splits = json.loads((ROOT / "results/splits/programbench_splits.json").read_text(encoding="utf-8"))
    task_to_org = {tid: v["org"] for tid, v in pb_splits["tasks"].items()}
    task_to_ntests = {tid: int(v["n_tests"]) for tid, v in pb_splits["tasks"].items()}

    pb_all = pd.read_parquet(ROOT / "results/parsed/programbench_episodes.parquet")
    # STRICT SPLIT GUARD: DISCOVERY ONLY!
    pb_disc = pb_all[pb_all["split"] == "discovery"].copy()
    assert set(pb_disc["split"].unique()) == {"discovery"}, "SPLIT LEAKAGE DETECTED!"
    assert pb_disc["instance_id"].nunique() == 100

    models = sorted(pb_disc["submission_id"].unique().tolist())
    assert len(models) == 30
    model_meta = {}
    for sid, g in pb_disc.groupby("submission_id"):
        model_meta[sid] = {"model": str(g["model"].iloc[0]), "provider": str(g["provider"].iloc[0])}

    # Common 30-way tasks inside Discovery (86 tasks)
    task_cov = pb_disc.groupby("instance_id")["submission_id"].nunique()
    common_disc_tasks = sorted(task_cov[task_cov == 30].index.tolist())
    common_disc_orgs = [task_to_org[t] for t in common_disc_tasks]
    print(f"Discovery panel: {len(models)} models x {len(common_disc_tasks)} common tasks ({len(set(common_disc_orgs))} org groups)")

    seq_dir = ROOT / "results/parsed/programbench_seqs"

    print("[1/7] Fitting Oderinwale BPE vocabulary strictly on Discovery split...")
    bpe_vocab = fit_discovery_bpe_vocab(pb_disc, seq_dir, out_dir / "bpe_vocab_discovery.json")
    print(f"  BPE vocab fitted: size={bpe_vocab.size}, hash={bpe_vocab.spec.compact()}")

    print("[2/7] Building 6-view Discovery task tensors & 1,000-bootstrap neighborhoods...")
    tensors, ref_stats = build_task_view_tensors(
        pb_disc, seq_dir, models, common_disc_tasks, ref_stats=None, bpe_vocab=bpe_vocab
    )
    (out_dir / "discovery_ref_stats.json").write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")

    views = ["activity_mix", "transition_order", "oderinwale_bpe", "resource_profile", "stopping_profile", "schema_only"]
    boot_results = {}
    D_views = {}
    for v in views:
        res_v = cluster_bootstrap_neighborhoods(v, tensors[v], models, common_disc_orgs, n_boot=1000, seed=SEED)
        boot_results[v] = res_v
        D_views[v] = np.array(res_v["distance_matrix"], dtype=np.float64)
        print(
            f"  View={v:17s} | boot_top1_stab={res_v['mean_top1_boot_stability']:.3f} | "
            f"split_half_rho={res_v['split_half_spearman_mean']:.3f} | split_half_switch={res_v['split_half_switch_rate_mean']:.3f}"
        )

    # Cross-view agreement matrix
    cross_view = {}
    for i, v1 in enumerate(views):
        for j, v2 in enumerate(views):
            if j <= i:
                continue
            rho = matrix_spearman(D_views[v1], D_views[v2])
            sw = top1_switch_rate(D_views[v1], D_views[v2], models)
            cross_view[f"{v1}__vs__{v2}"] = {
                "spearman": round(rho, 4),
                "top1_switch_rate": round(sw, 4),
                "v1_split_half_switch": boot_results[v1]["split_half_switch_rate_mean"],
                "v2_split_half_switch": boot_results[v2]["split_half_switch_rate_mean"],
            }

    print("[3/7] Computing SWE-rebench 5-rollout same-model noise floor...")
    sr_df = pd.read_parquet(ROOT / "results/parsed/swerebench_episodes.parquet")
    noise_floor = compute_swerebench_noise_floor(sr_df, ROOT / "results/parsed/swerebench_seqs", ref_stats)

    print("[4/7] Analyzing Capability vs. Behavioral Decoupling (Direction 4) & Effort/Lineage (Direction 7)...")
    D_score = compute_view_distance_matrix("score_vec", tensors["score_vec"])
    cap_res = analyze_capability_decoupling(D_views, D_score, tensors, models, model_meta)
    eff_res = analyze_effort_and_lineage(D_views, models, model_meta)

    print("[5/7] Analyzing Resource Accounting, Batching & Situation-vs-Model Language (Direction 6)...")
    res_lang = analyze_resources_batching_and_language(pb_disc, seq_dir, models)

    print("[6/7] Analyzing Matched Pre/Post-Error Feedback (Direction 5) & Longitudinal Dynamics (Direction 8)...")
    fb_res = analyze_matched_feedback(pb_disc, seq_dir, models, window=3)
    long_res = analyze_longitudinal_revisits_postpass(pb_disc, seq_dir)

    print("[7/7] Running Discovery Prefix Forecasting & Low-Obs Neighbor Transfer (Direction 9)...")
    fc_res = analyze_prefix_forecasting_discovery(pb_disc, seq_dir, models, task_to_org, task_to_ntests, D_views["activity_mix"])

    # Save structured outputs
    (out_dir / "neighborhoods_discovery.json").write_text(
        json.dumps({"views": boot_results, "cross_view": cross_view, "swerebench_noise_floor": noise_floor}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "capability_and_effort_discovery.json").write_text(
        json.dumps({"capability_decoupling": cap_res, "effort_and_lineage": eff_res}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "resources_and_language_discovery.json").write_text(json.dumps(res_lang, indent=2), encoding="utf-8")
    (out_dir / "feedback_and_longitudinal_discovery.json").write_text(
        json.dumps({"feedback": fb_res, "longitudinal": long_res}, indent=2), encoding="utf-8"
    )
    (out_dir / "forecasting_discovery.json").write_text(json.dumps(fc_res, indent=2), encoding="utf-8")

    print("\n=== DISCOVERY KEY HIGHLIGHTS ===")
    print("Cross-view vs split-half switch rates:")
    for k, v in cross_view.items():
        if "activity_mix" in k or "oderinwale_bpe" in k:
            print(f"  {k}: rho={v['spearman']:.3f}, switch={v['top1_switch_rate']:.3f} (within-view split-half: {v['v1_split_half_switch']:.3f} / {v['v2_split_half_switch']:.3f})")
    print("SWE-rebench 5-rollout A/A SNR:", json.dumps(noise_floor["activity_mix"]))
    print("Capability vs behavioral corr (raw / budget-adj):", json.dumps(cap_res["distance_correlations_with_score"]))
    print("Feedback matched:", fb_res["n_matched"], "/", fb_res["n_total_first_errors"], "reshuffle:", json.dumps(fb_res["neighborhood_reshuffling"]))
    print("Tool vs prose landmark t5:", json.dumps(res_lang["fixed_prefix_tool_vs_prose"]["landmark_t5"]))
    print("Language eta2 (all):", json.dumps({k: (v["eta2_model"], v["eta2_activity"]) for k, v in res_lang["situation_vs_model_language"]["all_decisions"].items()}))
    print("Forecasting t10:", json.dumps(fc_res["t10"]))


if __name__ == "__main__":
    main()
