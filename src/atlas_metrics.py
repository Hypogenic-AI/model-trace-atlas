#!/usr/bin/env python3
"""
Core Statistical, Distance, Bootstrap, Feedback, Longitudinal & Forecasting Engine
for The Model Trace Atlas.

Implements all quantitative definitions from `idea.md` (v2):
- Square-root Jensen-Shannon distance (`sqrt_jsd`, true metric in [0, 1])
- Multi-view behavioral distance matrices (activity mix, Markov transitions, Oderinwale BPE,
  Discovery-standardized log-resource L1, stopping profile, tool-schema-only profile)
- Paired task-group bootstrap resampling (org/repo cluster bootstrap) for neighbor stability,
  distance gaps, 95% CIs, and split-half noise calibration
- Mantel / Spearman rank correlation & Top-1 neighbor switch rate
- Holm-Bonferroni multiplicity correction
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "code/procgrep/src"))

from atlas_parser import ACTIVITIES, ODERINWALE_ATOMS


def normalize_dist(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    v = np.maximum(v, 0.0)
    s = float(v.sum())
    if s <= 0.0:
        return np.full(v.shape, 1.0 / max(v.size, 1), dtype=np.float64)
    return v / s


def sqrt_jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Metric square-root Jensen-Shannon distance (log base 2), bounded in [0, 1]."""
    p = normalize_dist(p)
    q = normalize_dist(q)
    m = 0.5 * (p + q)
    mask_p = p > 0
    mask_q = q > 0
    kl_pm = float(np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p]))) if np.any(mask_p) else 0.0
    kl_qm = float(np.sum(q[mask_q] * np.log2(q[mask_q] / m[mask_q]))) if np.any(mask_q) else 0.0
    val = 0.5 * (kl_pm + kl_qm)
    return float(np.sqrt(max(val, 0.0)))


def pairwise_sqrt_jsd(mat: np.ndarray) -> np.ndarray:
    """Compute (M, M) pairwise sqrt(JSD) matrix across rows of `mat` (M, K)."""
    M = mat.shape[0]
    D = np.zeros((M, M), dtype=np.float64)
    normed = np.array([normalize_dist(mat[i]) for i in range(M)])
    for i in range(M):
        for j in range(i + 1, M):
            d = sqrt_jsd(normed[i], normed[j])
            D[i, j] = D[j, i] = d
    return D


def pairwise_l1(mat: np.ndarray) -> np.ndarray:
    """Compute (M, M) mean absolute difference (L1 / K) across rows of `mat` (M, K)."""
    M, K = mat.shape
    D = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            d = float(np.mean(np.abs(mat[i] - mat[j])))
            D[i, j] = D[j, i] = d
    return D


def upper_tri_vec(D: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(D.shape[0], k=1)
    return D[idx]


def matrix_spearman(D1: np.ndarray, D2: np.ndarray) -> float:
    v1 = upper_tri_vec(D1)
    v2 = upper_tri_vec(D2)
    if np.std(v1) < 1e-12 or np.std(v2) < 1e-12:
        return 0.0
    rho, _ = spearmanr(v1, v2)
    return float(rho) if np.isfinite(rho) else 0.0


def nearest_neighbors_from_matrix(D: np.ndarray, labels: list[str]) -> dict[str, dict[str, Any]]:
    """For each model i, return nearest neighbor, second nearest, distances, and gap."""
    M = len(labels)
    out = {}
    for i, lab in enumerate(labels):
        order = np.argsort(D[i])
        others = [j for j in order if j != i]
        n1 = others[0]
        n2 = others[1] if len(others) > 1 else others[0]
        d1 = float(D[i, n1])
        d2 = float(D[i, n2])
        out[lab] = {
            "nn1": labels[n1],
            "d1": d1,
            "nn2": labels[n2],
            "d2": d2,
            "gap_12": d2 - d1,
        }
    return out


def top1_switch_rate(D1: np.ndarray, D2: np.ndarray, labels: list[str]) -> float:
    nn1 = nearest_neighbors_from_matrix(D1, labels)
    nn2 = nearest_neighbors_from_matrix(D2, labels)
    switches = sum(1 for lab in labels if nn1[lab]["nn1"] != nn2[lab]["nn1"])
    return float(switches / max(len(labels), 1))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        mult = m - rank
        val = min(1.0, float(pvals[idx]) * mult)
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


# ---------------------------------------------------------------------------
# Per-Task Tensor Builders (Equal Task Weight; Averages Repeated Runs Within Task)
# ---------------------------------------------------------------------------
def build_task_view_tensors(
    ep_df: pd.DataFrame,
    seq_dir: Path,
    models: list[str],
    tasks: list[str],
    ref_stats: dict[str, Any] | None = None,
    bpe_vocab: Any | None = None,
    has_rollout_key: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    Build per-(model, task) feature arrays for all 6 views:
      - activity_mix:    (M, T, 9) normalized activity probabilities per task
      - transition_order:(M, T, 81) normalized 9x9 Markov transitions per task
      - oderinwale_bpe:  (M, T, V) normalized BPE procedure probabilities per task (if bpe_vocab given)
      - resource_profile:(M, T, 6) Discovery-standardized log resource vectors per task
      - stopping_profile:(M, T, 12) one-hot/avg (3 term_class x 4 Discovery length quartiles)
      - schema_only:     (M, T, 6) tool-schema-only features (no shell-command parsing!)
      - score_vec:       (M, T) per-task score (continuous or binary resolve)

    When `ref_stats is None`, fits resource standardization mean/std and length quartiles on this
    sample (Discovery split) and returns `ref_stats` for frozen reuse on Dev/Confirm/Transfer!
    """
    M = len(models)
    T = len(tasks)
    m_to_i = {m: i for i, m in enumerate(models)}
    t_to_j = {t: j for j, t in enumerate(tasks)}

    sub = ep_df[ep_df["submission_id"].isin(m_to_i) & ep_df["instance_id"].isin(t_to_j)].copy()

    # Compute raw resource & schema-only columns
    sub["prose_per_dec"] = sub["tot_prose_tokens"] / np.maximum(sub["n_decisions"], 1)
    sub["err_rate"] = sub["n_err_decs"] / np.maximum(sub["n_dec_with_tools"], 1)
    sub["batch_ratio"] = sub["total_tool_calls"] / np.maximum(sub["n_dec_with_tools"], 1)
    sub["term_is_submit"] = (sub["term_class"] == "normal_submit").astype(float)

    res_cols = [
        "n_decisions",
        "total_tool_calls",
        "mean_batch_per_tool_dec",
        "tot_prose_tokens",
        "prose_per_dec",
        "tot_tool_out_bytes",
    ]
    schema_cols = [
        "n_decisions",
        "total_tool_calls",
        "batch_ratio",
        "err_rate",
        "tot_prose_tokens",
        "term_is_submit",
    ]

    if ref_stats is None:
        log_res = np.log1p(np.maximum(sub[res_cols].to_numpy(dtype=np.float64), 0.0))
        res_mu = log_res.mean(axis=0)
        res_sd = np.maximum(log_res.std(axis=0), 1e-6)

        log_sch = np.column_stack(
            [
                np.log1p(np.maximum(sub["n_decisions"].to_numpy(dtype=np.float64), 0.0)),
                np.log1p(np.maximum(sub["total_tool_calls"].to_numpy(dtype=np.float64), 0.0)),
                np.log1p(np.maximum(sub["batch_ratio"].to_numpy(dtype=np.float64), 0.0)),
                sub["err_rate"].to_numpy(dtype=np.float64),
                np.log1p(np.maximum(sub["tot_prose_tokens"].to_numpy(dtype=np.float64), 0.0)),
                sub["term_is_submit"].to_numpy(dtype=np.float64),
            ]
        )
        sch_mu = log_sch.mean(axis=0)
        sch_sd = np.maximum(log_sch.std(axis=0), 1e-6)
        len_qs = np.quantile(sub["n_decisions"].to_numpy(dtype=np.float64), [0.25, 0.50, 0.75]).tolist()
        ref_stats = {
            "res_cols": res_cols,
            "res_mu": res_mu.tolist(),
            "res_sd": res_sd.tolist(),
            "schema_cols": schema_cols,
            "sch_mu": sch_mu.tolist(),
            "sch_sd": sch_sd.tolist(),
            "len_qs": len_qs,
        }

    res_mu = np.array(ref_stats["res_mu"], dtype=np.float64)
    res_sd = np.array(ref_stats["res_sd"], dtype=np.float64)
    sch_mu = np.array(ref_stats["sch_mu"], dtype=np.float64)
    sch_sd = np.array(ref_stats["sch_sd"], dtype=np.float64)
    len_qs = ref_stats["len_qs"]

    n_act = len(ACTIVITIES)
    act_tensor = np.zeros((M, T, n_act), dtype=np.float64)
    trans_tensor = np.zeros((M, T, n_act * n_act), dtype=np.float64)
    res_tensor = np.zeros((M, T, len(res_cols)), dtype=np.float64)
    sch_tensor = np.zeros((M, T, len(schema_cols)), dtype=np.float64)
    stop_tensor = np.zeros((M, T, 12), dtype=np.float64)
    score_tensor = np.full((M, T), np.nan, dtype=np.float64)
    count_mat = np.zeros((M, T), dtype=np.float64)

    V_bpe = bpe_vocab.size if bpe_vocab is not None else 0
    bpe_tensor = np.zeros((M, T, V_bpe), dtype=np.float64) if V_bpe > 0 else None
    if bpe_vocab is not None:
        from procgrep.bpe import apply_vocab
        tok_to_idx = bpe_vocab.index()

    # Pre-index episode rows by (submission_id, instance_id)
    score_col = "score" if "score" in sub.columns else "resolved"
    term_map = {"normal_submit": 0, "budget_censored": 1}

    for sid in models:
        mi = m_to_i[sid]
        npz_path = seq_dir / f"{sid}.npz"
        npz = np.load(npz_path) if npz_path.exists() else None
        sub_m = sub[sub["submission_id"] == sid]

        for _, row in sub_m.iterrows():
            tid = row["instance_id"]
            tj = t_to_j[tid]
            ridx = int(row.get("rollout_idx", 0))
            key_pfx = f"{tid}__r{ridx}" if has_rollout_key else tid

            # Activity distribution
            ac = np.array([row[f"act_{a}"] for a in ACTIVITIES], dtype=np.float64)
            act_tensor[mi, tj] += normalize_dist(ac)

            # Resource profile
            rv = np.log1p(np.maximum(np.array([row[c] for c in res_cols], dtype=np.float64), 0.0))
            res_tensor[mi, tj] += (rv - res_mu) / res_sd

            # Schema-only profile
            sv = np.array(
                [
                    np.log1p(max(float(row["n_decisions"]), 0.0)),
                    np.log1p(max(float(row["total_tool_calls"]), 0.0)),
                    np.log1p(max(float(row["batch_ratio"]), 0.0)),
                    float(row["err_rate"]),
                    np.log1p(max(float(row["tot_prose_tokens"]), 0.0)),
                    float(row["term_is_submit"]),
                ],
                dtype=np.float64,
            )
            sch_tensor[mi, tj] += (sv - sch_mu) / sch_sd

            # Stopping profile (3 term classes x 4 length quartiles)
            tc = term_map.get(str(row["term_class"]), 2)
            nd = float(row["n_decisions"])
            lq = 0 if nd <= len_qs[0] else (1 if nd <= len_qs[1] else (2 if nd <= len_qs[2] else 3))
            stop_tensor[mi, tj, tc * 4 + lq] += 1.0

            # Score
            sc = float(row[score_col]) if pd.notna(row[score_col]) else np.nan
            if np.isnan(score_tensor[mi, tj]):
                score_tensor[mi, tj] = sc
            elif not np.isnan(sc):
                score_tensor[mi, tj] += sc

            # Transitions + BPE from sequence NPZ
            if npz is not None and f"{key_pfx}__act" in npz:
                aseq = npz[f"{key_pfx}__act"]
                if len(aseq) >= 2:
                    tmat = np.zeros((n_act, n_act), dtype=np.float64)
                    np.add.at(tmat, (aseq[:-1], aseq[1:]), 1.0)
                    trans_tensor[mi, tj] += normalize_dist(tmat.ravel())
                else:
                    trans_tensor[mi, tj] += np.full(n_act * n_act, 1.0 / (n_act * n_act))

                if bpe_vocab is not None and f"{key_pfx}__atom" in npz:
                    atseq = npz[f"{key_pfx}__atom"]
                    errseq = npz[f"{key_pfx}__err"]
                    atom_strs = []
                    for a_id, e_val in zip(atseq, errseq):
                        atom_strs.append(ODERINWALE_ATOMS[int(a_id)])
                        if int(e_val) == 1:
                            atom_strs.append("error")
                    if atom_strs:
                        toks = apply_vocab(atom_strs, bpe_vocab)
                        bvec = np.zeros(V_bpe, dtype=np.float64)
                        for tk in toks:
                            if tk in tok_to_idx:
                                bvec[tok_to_idx[tk]] += 1.0
                        bpe_tensor[mi, tj] += normalize_dist(bvec)
                    else:
                        bpe_tensor[mi, tj] += np.full(V_bpe, 1.0 / V_bpe)

            count_mat[mi, tj] += 1.0

    # Average repeated rollouts within each (model, task) cell
    denom = np.maximum(count_mat, 1.0)
    act_tensor /= denom[:, :, None]
    trans_tensor /= denom[:, :, None]
    res_tensor /= denom[:, :, None]
    sch_tensor /= denom[:, :, None]
    stop_tensor /= denom[:, :, None]
    score_tensor /= denom
    if bpe_tensor is not None:
        bpe_tensor /= denom[:, :, None]

    tensors = {
        "activity_mix": act_tensor,
        "transition_order": trans_tensor,
        "resource_profile": res_tensor,
        "stopping_profile": stop_tensor,
        "schema_only": sch_tensor,
        "score_vec": score_tensor,
        "counts": count_mat,
    }
    if bpe_tensor is not None:
        tensors["oderinwale_bpe"] = bpe_tensor
    return tensors, ref_stats


def compute_view_distance_matrix(view_name: str, tensor: np.ndarray, task_indices: np.ndarray | None = None) -> np.ndarray:
    """Compute (M, M) distance matrix for a given view over selected task indices (equal task weight)."""
    sub = tensor if task_indices is None else tensor[:, task_indices, :]
    if view_name in {"activity_mix", "transition_order", "oderinwale_bpe", "stopping_profile"}:
        # Equal task weight mean distribution per model
        mean_dist = sub.mean(axis=1)
        return pairwise_sqrt_jsd(mean_dist)
    elif view_name in {"resource_profile", "schema_only"}:
        mean_vec = sub.mean(axis=1)
        return pairwise_l1(mean_vec)
    elif view_name == "score_vec":
        # Per-task mean absolute score difference
        s = tensor if task_indices is None else tensor[:, task_indices]
        M = s.shape[0]
        D = np.zeros((M, M), dtype=np.float64)
        for i in range(M):
            for j in range(i + 1, M):
                diff = np.abs(s[i] - s[j])
                val = float(np.nanmean(diff))
                D[i, j] = D[j, i] = val
        return D
    raise ValueError(f"Unknown view: {view_name}")


def cluster_bootstrap_neighborhoods(
    view_name: str,
    tensor: np.ndarray,
    models: list[str],
    task_groups: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired task-group (org/repo cluster) bootstrap for uncertainty-aware neighbor tables
    and split-half within-view instability calibration.
    """
    rng = np.random.default_rng(seed)
    D_full = compute_view_distance_matrix(view_name, tensor)
    nn_full = nearest_neighbors_from_matrix(D_full, models)

    # Map group -> list of task indices
    grp_to_idx: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(task_groups):
        grp_to_idx[g].append(idx)
    unique_grps = sorted(grp_to_idx.keys())
    G = len(unique_grps)

    M = len(models)
    nn_boot_counts = [Counter() for _ in range(M)]
    d1_boots = np.zeros((n_boot, M), dtype=np.float64)
    gap_boots = np.zeros((n_boot, M), dtype=np.float64)

    for b in range(n_boot):
        chosen_g = rng.integers(0, G, size=G)
        t_idx = np.array([ti for gi in chosen_g for ti in grp_to_idx[unique_grps[gi]]], dtype=np.int64)
        Db = compute_view_distance_matrix(view_name, tensor, t_idx)
        for i in range(M):
            row = Db[i].copy()
            row[i] = np.inf
            order = np.argsort(row)
            nn_boot_counts[i][models[order[0]]] += 1
            d1_boots[b, i] = row[order[0]]
            gap_boots[b, i] = row[order[1]] - row[order[0]] if M > 2 else 0.0

    # Within-view split-half calibration (200 disjoint half splits of org groups)
    n_splits = 200
    split_rhos = []
    split_switches = []
    for _ in range(n_splits):
        perm = rng.permutation(G)
        half = G // 2
        idx_a = np.array([ti for gi in perm[:half] for ti in grp_to_idx[unique_grps[gi]]], dtype=np.int64)
        idx_b = np.array([ti for gi in perm[half:] for ti in grp_to_idx[unique_grps[gi]]], dtype=np.int64)
        Da = compute_view_distance_matrix(view_name, tensor, idx_a)
        Db = compute_view_distance_matrix(view_name, tensor, idx_b)
        split_rhos.append(matrix_spearman(Da, Db))
        split_switches.append(top1_switch_rate(Da, Db, models))

    neighbor_table = {}
    for i, lab in enumerate(models):
        n1_lab = nn_full[lab]["nn1"]
        freq_map = {k: round(v / n_boot, 3) for k, v in nn_boot_counts[i].most_common(5)}
        neighbor_table[lab] = {
            **nn_full[lab],
            "top1_boot_freq": round(nn_boot_counts[i][n1_lab] / n_boot, 3),
            "top_candidates_boot": freq_map,
            "d1_ci95": [round(float(np.quantile(d1_boots[:, i], 0.025)), 4), round(float(np.quantile(d1_boots[:, i], 0.975)), 4)],
            "gap12_ci95": [round(float(np.quantile(gap_boots[:, i], 0.025)), 4), round(float(np.quantile(gap_boots[:, i], 0.975)), 4)],
        }

    return {
        "view": view_name,
        "n_models": M,
        "n_tasks": tensor.shape[1],
        "n_groups": G,
        "distance_matrix": D_full.tolist(),
        "models": models,
        "neighbor_table": neighbor_table,
        "mean_top1_boot_stability": round(float(np.mean([v["top1_boot_freq"] for v in neighbor_table.values()])), 4),
        "split_half_spearman_mean": round(float(np.mean(split_rhos)), 4),
        "split_half_spearman_ci95": [round(float(np.quantile(split_rhos, 0.025)), 4), round(float(np.quantile(split_rhos, 0.975)), 4)],
        "split_half_switch_rate_mean": round(float(np.mean(split_switches)), 4),
        "split_half_switch_rate_ci95": [round(float(np.quantile(split_switches, 0.025)), 4), round(float(np.quantile(split_switches, 0.975)), 4)],
    }
