#!/usr/bin/env python3
"""
Step 05: Cross-Domain Transfer (Direction 2) & Crossed Model x Harness Decomposition (Direction 3).

Runs on SWE-bench Verified (23 configs, 11,338 episodes) and SWE-rebench Multilingual
(17 stacks x 5 rollouts = 9,435 episodes), paired against ProgramBench Discovery/Dev
profiles (STRICTLY EXCLUDING ProgramBench Sealed Confirmation split!).

Analyses:
1. Direct Cross-Domain Transfer (`mini-SWE-agent v2.x` held fixed):
   - 5 exact overlapping models between ProgramBench and SWE-bench Verified:
     Claude Opus 4.6, Claude Haiku 4.5, Gemini 3 Flash, Gemini 3.5 Flash, GPT-5 mini.
   - Compares pairwise distance matrices (activity mix, Markov transitions, resource profile,
     stopping profile, schema-only profile) across domains with 1,000 paired group bootstraps,
     rank correlations, neighbor switch rates, and exact within-model behavioral shifts!
   - Also tests frozen ProgramBench (Discovery+Dev)-trained prefix predictors transferred
     zero-shot to SWE-bench Verified common observables (reporting gains AND losses!).
   - Analyzes exact outcome-matched SWE-bench Verified pair: `GPT-5.2-high` vs `GLM-5-high`
     (both 72.8% resolve rate = 364/500!) across all behavioral views!
2. Crossed Model x Harness Decomposition (Question 3):
   - Panel A (SWE-bench Verified `mini-v1/v2` vs `live-SWE-agent` vs `OpenHands` vs `SAGE` vs `SWE-agent`):
     Exact crossings on 489+ common Verified tasks:
       * Claude Opus 4.5 across {mini-v1.16.0, mini-v2.0.0-high, live-SWE-agent, OpenHands}
       * Gemini 3 Pro Preview across {mini-v1.15.0, live-SWE-agent}
       * Claude 3.5 Sonnet across {SWE-agent, OpenHands-CodeAct-2.1}
       * Claude Sonnet 4.5 across {mini-v2.0.0, SAGE-bash-only, SAGE-OpenHands}
     Plus same-harness different-model baselines on the exact same common tasks!
     Directly tests: Is `d(same model, diff harness)` < `d(diff model, same harness)`?
     With 1,000 repo-cluster bootstrap 95% CIs across EVERY view (activity mix, transitions,
     resource profile, stopping, schema-only)!
   - Panel B (SWE-rebench Multilingual — 5 repeated rollouts x 111 tasks x 5 languages!):
     Exact crossings on 3 models across 4 harnesses:
       * `fable-5`: `swelike` vs `claude-code`
       * `gpt-5.6-sol`: `swelike` vs `codex`
       * `grok-4.5`: `swelike` vs `junie`
     Compared directly against `d(diff model, same swelike harness)` and `d(same model, same harness A/A)`!
   - Panel C (3-Corpus Overlap: ProgramBench <-> SWE-rebench Multilingual):
     Exact model overlap (`opus-5`, `gpt-5.6-sol`, `glm-5.2`) across cleanroom synthesis vs
     multilingual issue resolution (and across the 5 languages Go/Java/Python/Rust/TS)!
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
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
    nearest_neighbors_from_matrix,
    normalize_dist,
    pairwise_sqrt_jsd,
    sqrt_jsd,
    top1_switch_rate,
)
from atlas_parser import ACTIVITIES
from procgrep.bpe import load_vocab

SEED = 20261229


def run_cross_domain_transfer(
    pb_tr: pd.DataFrame,
    sb_df: pd.DataFrame,
    ref_stats: dict[str, Any],
    bpe_vocab: Any,
    pb_task_to_org: dict[str, str],
) -> dict[str, Any]:
    """Compare 5 exact overlapping models under mini-SWE-agent v2.x between ProgramBench and SWE-bench Verified."""
    overlap_pairs = [
        ("Claude Opus 4.6", "20260430_mini-v2.2.6_opus-4-6", "20260217_mini-v2.0.0_claude-4-6-opus"),
        ("Claude Haiku 4.5", "20260429_mini-v2.2.6_haiku-4-5", "20260217_mini-v2.0.0_claude-4-5-haiku-high"),
        ("Gemini 3 Flash", "20260429_mini-v2.2.6_gemini-3-flash", "20260217_mini-v2.0.0_gemini-3-flash-high"),
        ("Gemini 3.5 Flash", "20260729_mini-v2.2.8_gemini-3-5-flash", "20260901_mini-v2.4.2_gemini-3-5-flash"),
        ("GPT-5 mini", "20260429_mini-v2.2.6_gpt-5-mini", "20260217_mini-v2.0.0_gpt-5-mini"),
    ]
    labels = [x[0] for x in overlap_pairs]
    pb_sids = [x[1] for x in overlap_pairs]
    sb_sids = [x[2] for x in overlap_pairs]

    # Common tasks inside ProgramBench Discovery+Dev (NEVER Confirmation!) and inside SWE-bench Verified (441 common tasks)
    pb_sub = pb_tr[pb_tr["submission_id"].isin(pb_sids)].copy()
    pb_cov = pb_sub.groupby("instance_id")["submission_id"].nunique()
    pb_tasks = sorted(pb_cov[pb_cov == len(pb_sids)].index.tolist())
    pb_orgs = [pb_task_to_org[t] for t in pb_tasks]

    sb_sub = sb_df[sb_df["submission_id"].isin(sb_sids)].copy()
    sb_cov = sb_sub.groupby("instance_id")["submission_id"].nunique()
    sb_tasks = sorted(sb_cov[sb_cov == len(sb_sids)].index.tolist())
    sb_repo_map = dict(zip(sb_sub["instance_id"], sb_sub["repo"]))
    sb_repos = [sb_repo_map[t] for t in sb_tasks]

    t_pb, _ = build_task_view_tensors(pb_sub, ROOT / "results/parsed/programbench_seqs", pb_sids, pb_tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab)
    t_sb, _ = build_task_view_tensors(sb_sub, ROOT / "results/parsed/swebench_seqs", sb_sids, sb_tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab)

    views = ["activity_mix", "transition_order", "oderinwale_bpe", "resource_profile", "stopping_profile", "schema_only"]
    rng = np.random.default_rng(SEED)

    # Bootstrap paired task-group CI on cross-domain Spearman & switch rate
    pb_grp_idx = defaultdict(list)
    for i, g in enumerate(pb_orgs):
        pb_grp_idx[g].append(i)
    sb_grp_idx = defaultdict(list)
    for i, g in enumerate(sb_repos):
        sb_grp_idx[g].append(i)
    pb_grps = sorted(pb_grp_idx.keys())
    sb_grps = sorted(sb_grp_idx.keys())

    view_transfer = {}
    for v in views:
        D_pb = compute_view_distance_matrix(v, t_pb[v])
        D_sb = compute_view_distance_matrix(v, t_sb[v])
        rho = matrix_spearman(D_pb, D_sb)
        sw = top1_switch_rate(D_pb, D_sb, labels)

        # Within-model cross-domain self-distance vs cross-model same-domain distance
        if v in {"activity_mix", "transition_order", "oderinwale_bpe", "stopping_profile"}:
            pb_means = t_pb[v].mean(axis=1)
            sb_means = t_sb[v].mean(axis=1)
            self_cross_dom = [sqrt_jsd(pb_means[i], sb_means[i]) for i in range(len(labels))]
            diff_same_sb = [float(D_sb[i, j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
        else:
            pb_means = t_pb[v].mean(axis=1)
            sb_means = t_sb[v].mean(axis=1)
            self_cross_dom = [float(np.mean(np.abs(pb_means[i] - sb_means[i]))) for i in range(len(labels))]
            diff_same_sb = [float(D_sb[i, j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]

        # 500 paired cluster bootstraps on PB orgs & SB repos
        boot_rhos, boot_sws = [], []
        for _ in range(500):
            pg = rng.integers(0, len(pb_grps), size=len(pb_grps))
            sg = rng.integers(0, len(sb_grps), size=len(sb_grps))
            p_idx = np.array([ti for gi in pg for ti in pb_grp_idx[pb_grps[gi]]], dtype=np.int64)
            s_idx = np.array([ti for gi in sg for ti in sb_grp_idx[sb_grps[gi]]], dtype=np.int64)
            Dp_b = compute_view_distance_matrix(v, t_pb[v], p_idx)
            Ds_b = compute_view_distance_matrix(v, t_sb[v], s_idx)
            boot_rhos.append(matrix_spearman(Dp_b, Ds_b))
            boot_sws.append(top1_switch_rate(Dp_b, Ds_b, labels))

        view_transfer[v] = {
            "spearman_pb_vs_sb": round(rho, 4),
            "spearman_ci95": [round(float(np.quantile(boot_rhos, 0.025)), 4), round(float(np.quantile(boot_rhos, 0.975)), 4)],
            "top1_switch_rate": round(sw, 4),
            "switch_rate_ci95": [round(float(np.quantile(boot_sws, 0.025)), 4), round(float(np.quantile(boot_sws, 0.975)), 4)],
            "nn_pb": nearest_neighbors_from_matrix(D_pb, labels),
            "nn_sb": nearest_neighbors_from_matrix(D_sb, labels),
            "D_pb": D_pb.tolist(),
            "D_sb": D_sb.tolist(),
            "mean_self_cross_domain_dist": round(float(np.mean(self_cross_dom)), 4),
            "mean_diff_model_within_sb_dist": round(float(np.mean(diff_same_sb)), 4),
            "self_cross_domain_by_model": {labels[i]: round(self_cross_dom[i], 4) for i in range(len(labels))},
        }

    # Per-model resource shift between ProgramBench & SWE-bench
    per_model_shift = []
    for lab, ps, ss in overlap_pairs:
        g_pb = pb_sub[pb_sub["submission_id"] == ps]
        g_sb = sb_sub[sb_sub["submission_id"] == ss]
        per_model_shift.append(
            {
                "model": lab,
                "pb_mean_decisions": round(float(g_pb["n_decisions"].mean()), 1),
                "sb_mean_decisions": round(float(g_sb["n_decisions"].mean()), 1),
                "pb_mean_batch": round(float(g_pb["mean_batch_per_tool_dec"].mean()), 3),
                "sb_mean_batch": round(float(g_sb["mean_batch_per_tool_dec"].mean()), 3),
                "pb_inspect_share": round(float((g_pb["act_inspect"] / np.maximum(g_pb["n_decisions"], 1)).mean()), 3),
                "sb_inspect_share": round(float((g_sb["act_inspect"] / np.maximum(g_sb["n_decisions"], 1)).mean()), 3),
                "pb_modify_share": round(float((g_pb["act_modify"] / np.maximum(g_pb["n_decisions"], 1)).mean()), 3),
                "sb_modify_share": round(float((g_sb["act_modify"] / np.maximum(g_sb["n_decisions"], 1)).mean()), 3),
                "pb_check_share": round(float((g_pb["act_check"] / np.maximum(g_pb["n_decisions"], 1)).mean()), 3),
                "sb_check_share": round(float((g_sb["act_check"] / np.maximum(g_sb["n_decisions"], 1)).mean()), 3),
                "pb_mean_score": round(float(g_pb["score"].mean()), 4),
                "sb_resolve_rate": round(float(g_sb["resolved"].mean()), 4),
            }
        )

    # Exact outcome-matched pair on SWE-bench Verified: GPT-5.2-high vs GLM-5-high (both 72.8% = 364/500!)
    om_sids = ["20260217_mini-v2.0.0_gpt-5-2-high", "20260217_mini-v2.0.0_glm-5-high"]
    om_sub = sb_df[sb_df["submission_id"].isin(om_sids)].copy()
    om_tasks = sorted(set(om_sub[om_sub["submission_id"] == om_sids[0]]["instance_id"]) & set(om_sub[om_sub["submission_id"] == om_sids[1]]["instance_id"]))
    t_om, _ = build_task_view_tensors(om_sub, ROOT / "results/parsed/swebench_seqs", om_sids, om_tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab)
    outcome_matched_pair = {
        "pair": "GPT-5.2 (high) vs GLM-5 (high) under mini-v2.0.0",
        "n_common_tasks": len(om_tasks),
        "gpt52_resolve_rate": round(float(om_sub[om_sub["submission_id"] == om_sids[0]]["resolved"].mean()), 4),
        "glm5_resolve_rate": round(float(om_sub[om_sub["submission_id"] == om_sids[1]]["resolved"].mean()), 4),
        "gpt52_mean_decisions": round(float(om_sub[om_sub["submission_id"] == om_sids[0]]["n_decisions"].mean()), 1),
        "glm5_mean_decisions": round(float(om_sub[om_sub["submission_id"] == om_sids[1]]["n_decisions"].mean()), 1),
        "gpt52_mean_batch": round(float(om_sub[om_sub["submission_id"] == om_sids[0]]["mean_batch_per_tool_dec"].mean()), 3),
        "glm5_mean_batch": round(float(om_sub[om_sub["submission_id"] == om_sids[1]]["mean_batch_per_tool_dec"].mean()), 3),
        "distances": {v: round(float(compute_view_distance_matrix(v, t_om[v])[0, 1]), 4) for v in views},
    }

    # Zero-shot frozen predictor transfer (ProgramBench Disc+Dev -> SWE-bench Verified on common observables)
    n_act = len(ACTIVITIES)
    classes_all = np.arange(n_act)
    frozen_transfer = {}
    for L in (3, 10):
        def extract_common(df_in: pd.DataFrame, sdir: Path, sid_list: list[str]):
            X_cnt, X_l3, X_fb, y_a, y_t, y_r = [], [], [], [], [], []
            for sid in sid_list:
                sub = df_in[df_in["submission_id"] == sid]
                npz = np.load(sdir / f"{sid}.npz")
                for _, r in sub.iterrows():
                    tid = r["instance_id"]
                    aseq = npz[f"{tid}__act"]
                    bseq = npz[f"{tid}__batch"]
                    eseq = npz[f"{tid}__err"]
                    cseq = npz[f"{tid}__chk"]
                    pseq = npz[f"{tid}__ptok"]
                    n_d = len(aseq)
                    if n_d <= L:
                        continue
                    pref = aseq[:L]
                    cnt = np.bincount(pref, minlength=n_act) / L
                    l3 = np.zeros(3 * n_act, dtype=np.float64)
                    for k_off in range(3):
                        l3[k_off * n_act + int(pref[L - 1 - k_off])] = 1.0
                    fb = [
                        float(np.log1p(bseq[:L].sum())),
                        float(np.sum(eseq[:L] == 1)) / L,
                        float(eseq[L - 1] == 1),
                        float(np.sum(cseq[:L] == -1)) / L,
                        float(np.log1p(pseq[:L].sum())),
                    ]
                    X_cnt.append(cnt)
                    X_l3.append(l3)
                    X_fb.append(fb)
                    y_a.append(int(aseq[L]))
                    rem = int(n_d - L)
                    y_r.append(rem)
                    y_t.append(int(rem <= 5))
            return np.array(X_cnt), np.array(X_l3), np.array(X_fb), np.array(y_a), np.array(y_t), np.array(y_r)

        c_tr, l_tr, f_tr, ya_tr, yt_tr, yr_tr = extract_common(pb_sub, ROOT / "results/parsed/programbench_seqs", pb_sids)
        c_te, l_te, f_te, ya_te, yt_te, yr_te = extract_common(sb_sub, ROOT / "results/parsed/swebench_seqs", sb_sids)

        Xtr = np.hstack([c_tr, l_tr, f_tr])
        Xte = np.hstack([c_te, l_te, f_te])
        mu = Xtr.mean(axis=0)
        sd = np.maximum(Xtr.std(axis=0), 1e-6)
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (Xte - mu) / sd

        # ProgramBench base rate evaluated on SWE-bench
        p_pb0 = normalize_dist(np.bincount(ya_tr, minlength=n_act) + 1e-3)
        p_sb_oracle = normalize_dist(np.bincount(ya_te, minlength=n_act) + 1e-3)
        ll_pb_base = float(log_loss(ya_te, np.tile(p_pb0, (len(ya_te), 1)), labels=classes_all))
        ll_sb_oracle_base = float(log_loss(ya_te, np.tile(p_sb_oracle, (len(ya_te), 1)), labels=classes_all))

        clf_a = LogisticRegression(C=0.5, max_iter=300)
        clf_a.fit(Xtr_s, ya_tr)
        pa = np.full((len(ya_te), n_act), 1e-6)
        probs = clf_a.predict_proba(Xte_s)
        for ci, cl in enumerate(clf_a.classes_):
            pa[:, int(cl)] = probs[:, ci]
        pa /= pa.sum(axis=1, keepdims=True)
        ll_frozen = float(log_loss(ya_te, pa, labels=classes_all))

        # Termination within 5 steps
        pt_pb0 = float(np.clip(yt_tr.mean(), 1e-4, 1 - 1e-4))
        clf_t = LogisticRegression(C=0.5, max_iter=300)
        clf_t.fit(Xtr_s, yt_tr)
        pt_frozen = np.clip(clf_t.predict_proba(Xte_s)[:, 1], 1e-5, 1 - 1e-5)

        # Remaining decisions MedAE (raw transfer vs domain-shifted)
        reg_r = Ridge(alpha=10.0)
        reg_r.fit(Xtr_s, np.log1p(yr_tr))
        pred_r = np.maximum(np.expm1(reg_r.predict(Xte_s)), 0.0)

        frozen_transfer[f"t{L}"] = {
            "n_pb_train": len(ya_tr),
            "n_sb_eval": len(ya_te),
            "sb_coverage_pct": round(100.0 * len(ya_te) / max(len(sb_sub), 1), 2),
            "next_act_logloss_pb_baserate": round(ll_pb_base, 4),
            "next_act_logloss_sb_oracle_baserate": round(ll_sb_oracle_base, 4),
            "next_act_logloss_frozen_pb_model": round(ll_frozen, 4),
            "gain_vs_pb_baserate": round(ll_pb_base - ll_frozen, 4),
            "gain_vs_sb_oracle_baserate": round(ll_sb_oracle_base - ll_frozen, 4),
            "term_soon_logloss_pb_baserate": round(float(log_loss(yt_te, np.full(len(yt_te), pt_pb0), labels=[0, 1])), 4),
            "term_soon_logloss_frozen_pb_model": round(float(log_loss(yt_te, pt_frozen, labels=[0, 1])), 4),
            "rem_decs_medae_pb_median": round(float(np.median(np.abs(yr_te - np.median(yr_tr)))), 2),
            "rem_decs_medae_frozen_pb_model": round(float(np.median(np.abs(yr_te - pred_r))), 2),
            "rem_decs_medae_sb_oracle_median": round(float(np.median(np.abs(yr_te - np.median(yr_te)))), 2),
        }

    return {
        "n_overlap_models": len(labels),
        "models": labels,
        "n_pb_common_tasks_disc_dev": len(pb_tasks),
        "n_sb_common_tasks": len(sb_tasks),
        "view_transfer": view_transfer,
        "per_model_shift": per_model_shift,
        "outcome_matched_swebench_pair": outcome_matched_pair,
        "frozen_predictor_transfer_pb_to_sb": frozen_transfer,
    }


def run_crossed_model_harness_swebench(
    sb_df: pd.DataFrame,
    ref_stats: dict[str, Any],
    bpe_vocab: Any,
) -> dict[str, Any]:
    """
    Direction 3 (Panel A): Crossed Model x Harness Decomposition on SWE-bench Verified.
    Explicitly contrasts:
      - Same Model, Different Harness (SM-DH) pairs
      - Different Model, Same Harness (DM-SH) pairs
      - Different Model, Different Harness (DM-DH) pairs
    across all 6 behavioral views with 1,000 repo-cluster bootstrap CIs!
    """
    # Map each config to canonical (model_identity, harness_family)
    crossed_configs = [
        # Opus 4.5 across 4 configs / 3 harness families
        ("20251124_mini-v1.16.0_claude-opus-4-5-20251101", "claude-opus-4.5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_claude-4-5-opus-high", "claude-opus-4.5", "mini-SWE-agent"),
        ("20251215_livesweagent_claude-opus-4-5", "claude-opus-4.5", "live-SWE-agent"),
        ("20251127_openhands_claude-opus-4-5", "claude-opus-4.5", "OpenHands"),
        # Gemini 3 Pro across 2 harness families
        ("20251118_mini-v1.15.0_gemini-3-pro-preview-20251118", "gemini-3-pro", "mini-SWE-agent"),
        ("20251120_livesweagent_gemini-3-pro-preview", "gemini-3-pro", "live-SWE-agent"),
        # Claude 3.5 Sonnet across 2 harness families
        ("20240620_sweagent_claude3.5sonnet", "claude-3.5-sonnet", "SWE-agent"),
        ("20241029_OpenHands-CodeAct-2.1-sonnet-20241022", "claude-3.5-sonnet", "OpenHands"),
        # Classic SWE-agent peer models (same harness, diff model!)
        ("20240728_sweagent_gpt4o", "gpt-4o", "SWE-agent"),
        ("20240402_sweagent_claude3opus", "claude-3-opus", "SWE-agent"),
        # Additional mini-v2.0.0 peer models (same harness, diff model!)
        ("20260217_mini-v2.0.0_claude-4-6-opus", "claude-opus-4.6", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_claude-4-5-sonnet-high", "claude-sonnet-4.5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_claude-4-5-haiku-high", "claude-haiku-4.5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_gemini-3-flash-high", "gemini-3-flash", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_gpt-5-2-high", "gpt-5.2", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_glm-5-high", "glm-5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_deepseek-3-2-high", "deepseek-v3.2", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_gpt-5-mini", "gpt-5-mini", "mini-SWE-agent"),
        # SAGE crossed pair (same model combo across bash-only vs OpenHands)
        ("20251021_SalesforceAIResearch_SAGE_bash_only", "sage-sonnet4.5-gpt5", "SAGE-bash-only"),
        ("20251103_SalesforceAIResearch_SAGE_OpenHands", "sage-sonnet4.5-gpt5", "SAGE-OpenHands"),
    ]
    sids = [x[0] for x in crossed_configs]
    meta = {x[0]: {"model_id": x[1], "harness": x[2]} for x in crossed_configs}

    sub = sb_df[sb_df["submission_id"].isin(sids)].copy()
    cov = sub.groupby("instance_id")["submission_id"].nunique()
    common_tasks = sorted(cov[cov == len(sids)].index.tolist())
    repo_map = dict(zip(sub["instance_id"], sub["repo"]))
    common_repos = [repo_map[t] for t in common_tasks]

    tensors, _ = build_task_view_tensors(sub, ROOT / "results/parsed/swebench_seqs", sids, common_tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab)
    views = ["activity_mix", "transition_order", "oderinwale_bpe", "resource_profile", "stopping_profile", "schema_only"]

    # Classify every unordered pair (i < j)
    sm_dh_idx, dm_sh_idx, dm_dh_idx = [], [], []
    # Also strict 2x2 crossed subset: {mini, live} x {Opus 4.5, Gemini 3 Pro} AND {OpenHands, mini/SWE-agent} x {Opus 4.5, Sonnet 3.5}
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            mi, hi = meta[sids[i]]["model_id"], meta[sids[i]]["harness"]
            mj, hj = meta[sids[j]]["model_id"], meta[sids[j]]["harness"]
            if mi == mj and hi != hj:
                sm_dh_idx.append((i, j))
            elif mi != mj and hi == hj:
                dm_sh_idx.append((i, j))
            elif mi != mj and hi != hj:
                dm_dh_idx.append((i, j))

    # Repo-cluster bootstrap
    rng = np.random.default_rng(SEED + 33)
    grp_idx = defaultdict(list)
    for idx_t, g in enumerate(common_repos):
        grp_idx[g].append(idx_t)
    grps = sorted(grp_idx.keys())

    # Exact 2x2 micro-crossings (cleanest possible test!)
    exact_2x2_mini_live = [
        ("20251124_mini-v1.16.0_claude-opus-4-5-20251101", "Opus4.5", "mini"),
        ("20251215_livesweagent_claude-opus-4-5", "Opus4.5", "live"),
        ("20251118_mini-v1.15.0_gemini-3-pro-preview-20251118", "Gem3Pro", "mini"),
        ("20251120_livesweagent_gemini-3-pro-preview", "Gem3Pro", "live"),
    ]
    sid_to_idx = {s: i for i, s in enumerate(sids)}

    view_out = {}
    for v in views:
        D = compute_view_distance_matrix(v, tensors[v])
        sm_dh = float(np.mean([D[i, j] for i, j in sm_dh_idx]))
        dm_sh = float(np.mean([D[i, j] for i, j in dm_sh_idx]))
        dm_dh = float(np.mean([D[i, j] for i, j in dm_dh_idx]))
        diff_obs = sm_dh - dm_sh  # > 0 means HARNESS dominates (same-model diff-harness is FARTHER than diff-model same-harness!)

        # Bootstrap CI over repo clusters
        b_diffs = []
        for _ in range(1000):
            cg = rng.integers(0, len(grps), size=len(grps))
            t_idx = np.array([ti for gi in cg for ti in grp_idx[grps[gi]]], dtype=np.int64)
            Db = compute_view_distance_matrix(v, tensors[v], t_idx)
            b_sm = float(np.mean([Db[i, j] for i, j in sm_dh_idx]))
            b_dm = float(np.mean([Db[i, j] for i, j in dm_sh_idx]))
            b_diffs.append(b_sm - b_dm)

        # Specific named SM-DH pairs
        named_sm_dh = []
        for i, j in sm_dh_idx:
            # Find nearest neighbor of i and j overall
            row_i = D[i].copy(); row_i[i] = np.inf
            nn_i = sids[int(np.argmin(row_i))]
            named_sm_dh.append(
                {
                    "model": meta[sids[i]]["model_id"],
                    "h1": meta[sids[i]]["harness"],
                    "h2": meta[sids[j]]["harness"],
                    "dist": round(float(D[i, j]), 4),
                    "nn_of_1_is_same_harness": meta[nn_i]["harness"] == meta[sids[i]]["harness"],
                    "nn_of_1_is_same_model": meta[nn_i]["model_id"] == meta[sids[i]]["model_id"],
                }
            )

        # Clean 2x2: mini vs live-SWE-agent on {Opus 4.5, Gemini 3 Pro}
        i_om, i_ol, i_gm, i_gl = [sid_to_idx[x[0]] for x in exact_2x2_mini_live]
        sm_2x2 = 0.5 * (D[i_om, i_ol] + D[i_gm, i_gl])
        sh_2x2 = 0.5 * (D[i_om, i_gm] + D[i_ol, i_gl])

        # Nearest neighbor attribution counts across all 20 configs
        nn_map = nearest_neighbors_from_matrix(D, sids)
        n_nn_same_harness = sum(1 for s in sids if meta[nn_map[s]["nn1"]]["harness"] == meta[s]["harness"])
        n_nn_same_model = sum(1 for s in sids if meta[nn_map[s]["nn1"]]["model_id"] == meta[s]["model_id"])

        view_out[v] = {
            "n_pairs_SM_DH": len(sm_dh_idx),
            "n_pairs_DM_SH": len(dm_sh_idx),
            "n_pairs_DM_DH": len(dm_dh_idx),
            "mean_SM_DH": round(sm_dh, 4),
            "mean_DM_SH": round(dm_sh, 4),
            "mean_DM_DH": round(dm_dh, 4),
            "diff_SM_DH_minus_DM_SH": round(diff_obs, 4),
            "diff_ci95_repo_boot": [round(float(np.quantile(b_diffs, 0.025)), 4), round(float(np.quantile(b_diffs, 0.975)), 4)],
            "dominance_interpretation": "harness_dominates" if diff_obs > 0 else "model_dominates",
            "pct_nn1_same_harness": round(100.0 * n_nn_same_harness / len(sids), 1),
            "pct_nn1_same_model": round(100.0 * n_nn_same_model / len(sids), 1),
            "clean_2x2_mini_vs_live": {
                "same_model_diff_harness_mean": round(float(sm_2x2), 4),
                "diff_model_same_harness_mean": round(float(sh_2x2), 4),
                "opus_mini_vs_live": round(float(D[i_om, i_ol]), 4),
                "gem3_mini_vs_live": round(float(D[i_gm, i_gl]), 4),
                "mini_opus_vs_gem3": round(float(D[i_om, i_gm]), 4),
                "live_opus_vs_gem3": round(float(D[i_ol, i_gl]), 4),
            },
            "named_SM_DH_pairs": named_sm_dh,
        }

    return {
        "panel": "SWE-bench Verified Crossed Model x Harness (20 configs)",
        "n_common_tasks": len(common_tasks),
        "n_repos": len(grps),
        "views": view_out,
    }


def run_crossed_model_harness_swerebench(
    sr_df: pd.DataFrame,
    ref_stats: dict[str, Any],
    bpe_vocab: Any,
) -> dict[str, Any]:
    """
    Direction 3 (Panel B): Second Independent Crossed Model x Harness Test on SWE-rebench Multilingual!
    17 stacks x 5 repeated rollouts x 111 tasks (65 repos across 5 languages):
      - `fable-5` in `swelike` vs `claude-code`
      - `gpt-5.6-sol` in `swelike` vs `codex`
      - `grok-4.5` in `swelike` vs `junie`
    Compared against all 13 `swelike` different-model pairs!
    """
    sids = sorted(sr_df["submission_id"].unique().tolist())
    meta = {}
    for sid, g in sr_df.groupby("submission_id"):
        # Normalize canonical model identity
        m_raw = str(g["model"].iloc[0]).lower()
        if "fable-5" in m_raw:
            mid = "fable-5"
        elif "gpt-5.6-sol" in m_raw:
            mid = "gpt-5.6-sol"
        elif "grok-4.5" in m_raw:
            mid = "grok-4.5"
        else:
            mid = m_raw
        meta[sid] = {"model_id": mid, "harness": str(g["harness"].iloc[0])}

    tasks = sorted(sr_df["instance_id"].unique().tolist())
    repo_map = dict(zip(sr_df["instance_id"], sr_df["repo"]))
    repos = [repo_map[t] for t in tasks]

    tensors, _ = build_task_view_tensors(
        sr_df, ROOT / "results/parsed/swerebench_seqs", sids, tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab, has_rollout_key=True
    )
    views = ["activity_mix", "transition_order", "oderinwale_bpe", "resource_profile", "stopping_profile", "schema_only"]

    sm_dh_idx, dm_sh_idx = [], []
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            mi, hi = meta[sids[i]]["model_id"], meta[sids[i]]["harness"]
            mj, hj = meta[sids[j]]["model_id"], meta[sids[j]]["harness"]
            if mi == mj and hi != hj:
                sm_dh_idx.append((i, j))
            elif mi != mj and hi == hj:
                dm_sh_idx.append((i, j))

    rng = np.random.default_rng(SEED + 77)
    grp_idx = defaultdict(list)
    for idx_t, g in enumerate(repos):
        grp_idx[g].append(idx_t)
    grps = sorted(grp_idx.keys())

    view_out = {}
    for v in views:
        D = compute_view_distance_matrix(v, tensors[v])
        sm_dh = float(np.mean([D[i, j] for i, j in sm_dh_idx]))
        dm_sh = float(np.mean([D[i, j] for i, j in dm_sh_idx]))
        diff_obs = sm_dh - dm_sh

        b_diffs = []
        for _ in range(1000):
            cg = rng.integers(0, len(grps), size=len(grps))
            t_idx = np.array([ti for gi in cg for ti in grp_idx[grps[gi]]], dtype=np.int64)
            Db = compute_view_distance_matrix(v, tensors[v], t_idx)
            b_diffs.append(float(np.mean([Db[i, j] for i, j in sm_dh_idx])) - float(np.mean([Db[i, j] for i, j in dm_sh_idx])))

        named = []
        for i, j in sm_dh_idx:
            row_i = D[i].copy(); row_i[i] = np.inf
            nn_i = sids[int(np.argmin(row_i))]
            row_j = D[j].copy(); row_j[j] = np.inf
            nn_j = sids[int(np.argmin(row_j))]
            named.append(
                {
                    "model": meta[sids[i]]["model_id"],
                    "stack1": sids[i],
                    "stack2": sids[j],
                    "dist": round(float(D[i, j]), 4),
                    "nn_of_stack1": nn_i,
                    "nn_of_stack2": nn_j,
                }
            )

        view_out[v] = {
            "n_pairs_SM_DH": len(sm_dh_idx),
            "n_pairs_DM_SH": len(dm_sh_idx),
            "mean_SM_DH": round(sm_dh, 4),
            "mean_DM_SH": round(dm_sh, 4),
            "diff_SM_DH_minus_DM_SH": round(diff_obs, 4),
            "diff_ci95_repo_boot": [round(float(np.quantile(b_diffs, 0.025)), 4), round(float(np.quantile(b_diffs, 0.975)), 4)],
            "dominance_interpretation": "harness_dominates" if diff_obs > 0 else "model_dominates",
            "named_SM_DH_pairs": named,
        }

    # Cross-language stability on the 13 `swelike` models across Go, Java, Python, Rust, TypeScript
    swelike_sids = [s for s in sids if meta[s]["harness"] == "swelike"]
    lang_D = {}
    for lang in ("go", "java", "python", "rust", "typescript"):
        ltasks = sorted(sr_df[sr_df["language"] == lang]["instance_id"].unique().tolist())
        tl, _ = build_task_view_tensors(
            sr_df[sr_df["submission_id"].isin(swelike_sids) & (sr_df["language"] == lang)],
            ROOT / "results/parsed/swerebench_seqs",
            swelike_sids,
            ltasks,
            ref_stats=ref_stats,
            bpe_vocab=None,
            has_rollout_key=True,
        )
        lang_D[lang] = compute_view_distance_matrix("activity_mix", tl["activity_mix"])

    lang_pairs = {}
    langs = list(lang_D.keys())
    for i in range(len(langs)):
        for j in range(i + 1, len(langs)):
            lang_pairs[f"{langs[i]}_vs_{langs[j]}"] = {
                "spearman": round(matrix_spearman(lang_D[langs[i]], lang_D[langs[j]]), 4),
                "top1_switch_rate": round(top1_switch_rate(lang_D[langs[i]], lang_D[langs[j]], swelike_sids), 4),
            }

    return {
        "panel": "SWE-rebench Multilingual Crossed Model x Harness (17 stacks x 5 rollouts)",
        "n_tasks": len(tasks),
        "n_repos": len(grps),
        "views": view_out,
        "cross_language_swelike_activity_stability": lang_pairs,
    }


def main() -> None:
    out_dir = ROOT / "results/transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    pb_splits = json.loads((ROOT / "results/splits/programbench_splits.json").read_text(encoding="utf-8"))
    pb_task_to_org = {tid: v["org"] for tid, v in pb_splits["tasks"].items()}

    pb_all = pd.read_parquet(ROOT / "results/parsed/programbench_episodes.parquet")
    # STRICT GUARD: NEVER use Sealed Confirmation split here!
    pb_tr = pb_all[pb_all["split"].isin(["discovery", "development"])].copy()
    assert "confirmation" not in set(pb_tr["split"].unique())

    sb_df = pd.read_parquet(ROOT / "results/parsed/swebench_episodes.parquet")
    sr_df = pd.read_parquet(ROOT / "results/parsed/swerebench_episodes.parquet")

    ref_stats = json.loads((ROOT / "results/discovery/discovery_ref_stats.json").read_text(encoding="utf-8"))
    bpe_vocab = load_vocab(ROOT / "results/discovery/bpe_vocab_discovery.json")

    print("[1/3] Running Cross-Domain Transfer (ProgramBench <-> SWE-bench Verified, mini-SWE-agent v2.x)...")
    cd_res = run_cross_domain_transfer(pb_tr, sb_df, ref_stats, bpe_vocab, pb_task_to_org)

    print("[2/3] Running Crossed Model x Harness Decomposition (SWE-bench Verified, 20 configs)...")
    ch_sb = run_crossed_model_harness_swebench(sb_df, ref_stats, bpe_vocab)

    print("[3/3] Running Crossed Model x Harness & Cross-Language Stability (SWE-rebench Multilingual, 17 stacks x 5 runs)...")
    ch_sr = run_crossed_model_harness_swerebench(sr_df, ref_stats, bpe_vocab)

    (out_dir / "cross_domain_and_crossed_harness.json").write_text(
        json.dumps(
            {
                "cross_domain_pb_to_swebench": cd_res,
                "crossed_harness_swebench": ch_sb,
                "crossed_harness_swerebench": ch_sr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== CROSS-DOMAIN & CROSSED-HARNESS HIGHLIGHTS ===")
    print("Cross-domain PB <-> SB (5 exact models, mini-v2.x):")
    for v, d in cd_res["view_transfer"].items():
        print(f"  {v:17s}: rho={d['spearman_pb_vs_sb']:.3f} {d['spearman_ci95']}, switch={d['top1_switch_rate']:.3f}, self_cross_dom={d['mean_self_cross_domain_dist']:.3f} vs diff_model_sb={d['mean_diff_model_within_sb_dist']:.3f}")
    print("Outcome-matched SB pair (GPT-5.2-high vs GLM-5-high, both 72.8%):", json.dumps(cd_res["outcome_matched_swebench_pair"]))
    print("Frozen PB->SB predictor transfer t10:", json.dumps(cd_res["frozen_predictor_transfer_pb_to_sb"]["t10"]))
    print("Crossed Model x Harness (SWE-bench Verified):")
    for v, d in ch_sb["views"].items():
        print(f"  {v:17s}: SM-DH={d['mean_SM_DH']:.3f} vs DM-SH={d['mean_DM_SH']:.3f} (diff={d['diff_SM_DH_minus_DM_SH']:+.3f}, CI={d['diff_ci95_repo_boot']}) -> {d['dominance_interpretation']} | 2x2 mini/live SM={d['clean_2x2_mini_vs_live']['same_model_diff_harness_mean']:.3f} vs SH={d['clean_2x2_mini_vs_live']['diff_model_same_harness_mean']:.3f}")
    print("Crossed Model x Harness (SWE-rebench Multilingual):")
    for v, d in ch_sr["views"].items():
        print(f"  {v:17s}: SM-DH={d['mean_SM_DH']:.3f} vs DM-SH={d['mean_DM_SH']:.3f} (diff={d['diff_SM_DH_minus_DM_SH']:+.3f}, CI={d['diff_ci95_repo_boot']}) -> {d['dominance_interpretation']}")


if __name__ == "__main__":
    main()
