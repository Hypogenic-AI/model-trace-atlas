#!/usr/bin/env python3
"""
Step 06: Single-Pass Sealed Confirmation Split Evaluation (ProgramBench 25% Confirmation Split).

STRICT CONFIRMATORY PROTOCOL:
- Opened ONCE after freezing `results/checkpoints/frozen_confirmatory_plan.json` (v1.0).
- Evaluates all 8 pre-registered confirmatory claims (C1..C8) on the sealed 50-task / 48-org
  ProgramBench Confirmation split (40 common 30-way tasks / 38 org groups; 0 org overlap with
  Discovery or Development).
- All normalizations, BPE vocab, and predictive models are frozen strictly on Discovery (or
  Discovery+Development for C8) with ZERO fitting on Confirmation!
- Computes paired org-cluster bootstrap 95% CIs (B = 2,000), exact one-sided bootstrap p-values,
  Holm-Bonferroni adjusted p-values across all 8 primary tests, practical effect thresholds,
  and explicit verdicts (REPLICATED / REPLICATED_BELOW_THRESHOLD / PRACTICAL_EQUIVALENCE /
  INSUFFICIENT_PRECISION / REVERSED).
- Also records full secondary diagnostics (including the pre-registered placebo null check on
  post-error neighborhood reshuffling and UTF-8 byte robustness checks).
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
    holm_bonferroni,
    matrix_spearman,
    normalize_dist,
    pairwise_sqrt_jsd,
    sqrt_jsd,
    top1_switch_rate,
)
from atlas_parser import ACT_TO_ID, ACTIVITIES
from procgrep.bpe import load_vocab
from step03_discovery_atlas import (
    analyze_capability_decoupling,
    analyze_effort_and_lineage,
    analyze_longitudinal_revisits_postpass,
    analyze_matched_feedback,
    analyze_resources_batching_and_language,
)
from step04_development_refinement import _extract_prefix_df

SEED = 20261229
N_BOOT = 2000


def _boot_p_gt0(samples: np.ndarray) -> float:
    """Conservative one-sided bootstrap p-value for H0: theta <= 0 vs H1: theta > 0."""
    return float((np.sum(samples <= 0.0) + 1) / (len(samples) + 1))


def _classify_verdict(est: float, ci_lo: float, ci_hi: float, p_holm: float, thresh: float) -> str:
    if ci_hi < 0.0:
        return "REVERSED"
    if p_holm < 0.05 and ci_lo > 0.0:
        if est >= thresh:
            return "REPLICATED"
        return "REPLICATED_BELOW_THRESHOLD"
    if abs(ci_lo) <= thresh and abs(ci_hi) <= thresh:
        return "PRACTICAL_EQUIVALENCE"
    return "INSUFFICIENT_PRECISION"


def main() -> None:
    plan_path = ROOT / "results/checkpoints/frozen_confirmatory_plan.json"
    assert plan_path.exists(), "Frozen confirmatory plan MUST exist before opening sealed Confirmation!"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    out_dir = ROOT / "results/confirmation"
    out_dir.mkdir(parents=True, exist_ok=True)

    pb_splits = json.loads((ROOT / "results/splits/programbench_splits.json").read_text(encoding="utf-8"))
    task_to_org = {tid: v["org"] for tid, v in pb_splits["tasks"].items()}
    task_to_ntests = {tid: int(v["n_tests"]) for tid, v in pb_splits["tasks"].items()}

    pb_all = pd.read_parquet(ROOT / "results/parsed/programbench_episodes.parquet")
    pb_disc = pb_all[pb_all["split"] == "discovery"].copy()
    pb_dev = pb_all[pb_all["split"] == "development"].copy()
    pb_tr = pb_all[pb_all["split"].isin(["discovery", "development"])].copy()
    pb_conf = pb_all[pb_all["split"] == "confirmation"].copy()

    # Verify zero org leakage
    tr_orgs = {task_to_org[t] for t in pb_tr["instance_id"].unique()}
    conf_orgs_all = {task_to_org[t] for t in pb_conf["instance_id"].unique()}
    assert len(tr_orgs & conf_orgs_all) == 0, "Org leakage detected!"
    assert pb_conf["instance_id"].nunique() == 50

    models = sorted(pb_conf["submission_id"].unique().tolist())
    model_meta = {sid: {"model": str(g["model"].iloc[0]), "provider": str(g["provider"].iloc[0])} for sid, g in pb_conf.groupby("submission_id")}
    seq_dir = ROOT / "results/parsed/programbench_seqs"

    task_cov = pb_conf.groupby("instance_id")["submission_id"].nunique()
    common_tasks = sorted(task_cov[task_cov == len(models)].index.tolist())
    common_orgs = [task_to_org[t] for t in common_tasks]
    print(f"OPENING SEALED CONFIRMATION ONCE: {len(models)} models x {len(common_tasks)} common tasks ({len(set(common_orgs))} org groups; {len(conf_orgs_all)} total orgs)")

    ref_stats = json.loads((ROOT / "results/discovery/discovery_ref_stats.json").read_text(encoding="utf-8"))
    bpe_vocab = load_vocab(ROOT / "results/discovery/bpe_vocab_discovery.json")
    disc_nb = json.loads((ROOT / "results/discovery/neighborhoods_discovery.json").read_text(encoding="utf-8"))

    # Build frozen-standardized Confirmation view tensors
    print("[1/8] Building Confirmation 6-view tensors & C1 Multi-View Bifurcation...")
    tensors_c, _ = build_task_view_tensors(pb_conf, seq_dir, models, common_tasks, ref_stats=ref_stats, bpe_vocab=bpe_vocab)
    views = ["activity_mix", "transition_order", "oderinwale_bpe", "resource_profile", "stopping_profile", "schema_only"]
    conf_nb = {}
    D_c = {}
    disc_to_conf = {}
    for v in views:
        res_v = cluster_bootstrap_neighborhoods(v, tensors_c[v], models, common_orgs, n_boot=1000, seed=SEED + 600)
        conf_nb[v] = res_v
        D_c[v] = np.array(res_v["distance_matrix"], dtype=np.float64)
        D_disc = np.array(disc_nb["views"][v]["distance_matrix"], dtype=np.float64)
        disc_to_conf[v] = {
            "spearman_disc_vs_conf": round(matrix_spearman(D_disc, D_c[v]), 4),
            "switch_rate_disc_vs_conf": round(top1_switch_rate(D_disc, D_c[v], models), 4),
            "conf_boot_top1_stab": res_v["mean_top1_boot_stability"],
            "conf_split_half_switch": res_v["split_half_switch_rate_mean"],
            "conf_split_half_rho": res_v["split_half_spearman_mean"],
        }

    # Common org-cluster bootstrap index helper (38 common orgs)
    grp38 = defaultdict(list)
    for ti, g in enumerate(common_orgs):
        grp38[g].append(ti)
    ugrp38 = sorted(grp38.keys())
    G38 = len(ugrp38)

    # All-50 Confirmation org-cluster helper (48 orgs)
    all50_tasks = sorted(pb_conf["instance_id"].unique().tolist())
    grp48 = defaultdict(list)
    for tid in all50_tasks:
        grp48[task_to_org[tid]].append(tid)
    ugrp48 = sorted(grp48.keys())
    G48 = len(ugrp48)

    rng = np.random.default_rng(SEED + 606)
    boot_idx38 = [
        np.array([ti for gi in rng.integers(0, G38, size=G38) for ti in grp38[ugrp38[gi]]], dtype=np.int64)
        for _ in range(N_BOOT)
    ]

    # --- C1: Multi-View Neighborhood Bifurcation ---
    sw_act_res_obs = top1_switch_rate(D_c["activity_mix"], D_c["resource_profile"], models)
    sh_act_obs = conf_nb["activity_mix"]["split_half_switch_rate_mean"]
    c1_est = sw_act_res_obs - sh_act_obs
    D_disc_act = np.array(disc_nb["views"]["activity_mix"]["distance_matrix"], dtype=np.float64)
    c1_rho_diff_obs = matrix_spearman(D_disc_act, D_c["activity_mix"]) - matrix_spearman(D_c["activity_mix"], D_c["resource_profile"])

    c1_boots = np.zeros(N_BOOT)
    c1_rho_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        idx = boot_idx38[b]
        Da = compute_view_distance_matrix("activity_mix", tensors_c["activity_mix"], idx)
        Dr = compute_view_distance_matrix("resource_profile", tensors_c["resource_profile"], idx)
        c1_boots[b] = top1_switch_rate(Da, Dr, models) - sh_act_obs
        c1_rho_boots[b] = matrix_spearman(D_disc_act, Da) - matrix_spearman(Da, Dr)

    # --- C2: Capability vs. Behavioral Decoupling ---
    print("[2/8] Evaluating C2 Capability Decoupling & C3 Reasoning-Effort Asymmetry...")
    D_score_c = compute_view_distance_matrix("score_vec", tensors_c["score_vec"])
    cap_c = analyze_capability_decoupling(D_c, D_score_c, tensors_c, models, model_meta)
    NOISE_P95 = 0.0331

    def score_matched_med_d(Da: np.ndarray, sc_mat: np.ndarray) -> float:
        ms = np.nanmean(sc_mat, axis=1)
        ds = [float(Da[i, j]) for i in range(len(models)) for j in range(i + 1, len(models)) if abs(ms[i] - ms[j]) <= 0.03]
        return float(np.median(ds)) if ds else 0.0

    c2_med_obs = score_matched_med_d(D_c["activity_mix"], tensors_c["score_vec"])
    c2_est = c2_med_obs - NOISE_P95
    c2_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        idx = boot_idx38[b]
        Da = compute_view_distance_matrix("activity_mix", tensors_c["activity_mix"], idx)
        c2_boots[b] = score_matched_med_d(Da, tensors_c["score_vec"][:, idx]) - NOISE_P95

    # --- C3: Reasoning-Effort Asymmetry ---
    eff_c = analyze_effort_and_lineage(D_c, models, model_meta)
    m_i = {m: i for i, m in enumerate(models)}
    effort_pairs_4 = [
        ("20260507_mini-v2.2.6_gpt-5-5", "20260508_mini-v2.2.6_gpt-5-5-xhigh"),
        ("20260429_mini-v2.2.6_opus-4-7", "20260507_mini-v2.2.6_opus-4-7-xhigh"),
        ("20260730_mini-v2.2.8_gpt-5-6-sol", "20260802_mini-v2.4.2_gpt-5-6-sol-xhigh"),
        ("20260910_mini-v2.4.5_muse-spark-1.3-xhigh", "20260918_mini-v2.4.5_muse-spark-1.3-max"),
    ]
    ep_idx = [(m_i[a], m_i[b]) for a, b in effort_pairs_4]

    def mean_sym_rank(D: np.ndarray) -> float:
        vals = []
        for i, j in ep_idx:
            dij = D[i, j]
            ri = D[i].copy(); ri[i] = np.inf
            rj = D[j].copy(); rj[j] = np.inf
            vals.append(0.5 * ((int(np.sum(ri < dij)) + 1) + (int(np.sum(rj < dij)) + 1)))
        return float(np.mean(vals))

    c3_rank_act = mean_sym_rank(D_c["activity_mix"])
    c3_rank_res = mean_sym_rank(D_c["resource_profile"])
    c3_est = c3_rank_res - c3_rank_act
    c3_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        idx = boot_idx38[b]
        Da = compute_view_distance_matrix("activity_mix", tensors_c["activity_mix"], idx)
        Dr = compute_view_distance_matrix("resource_profile", tensors_c["resource_profile"], idx)
        c3_boots[b] = mean_sym_rank(Dr) - mean_sym_rank(Da)

    # --- C4: Tool-vs-Prose Decomposition & Simpson's Reversal at t=10 ---
    print("[3/8] Evaluating C4 Tool-vs-Prose Simpson's Reversal & C5 Language Decomposition...")
    res_lang_c = analyze_resources_batching_and_language(pb_conf, seq_dir, models)

    # Extract per-episode t=10 rows with org group for org-cluster bootstrap
    rows_t10 = []
    for sid, grp in pb_conf.groupby("submission_id"):
        npz = np.load(seq_dir / f"{sid}.npz")
        for _, r in grp.iterrows():
            if r["term_class"] == "budget_censored":
                continue
            tid = r["instance_id"]
            bseq = npz[f"{tid}__batch"]
            pseq = npz[f"{tid}__ptok"]
            bytseq = npz[f"{tid}__pbyt"]
            if len(bseq) <= 10:
                continue
            rows_t10.append(
                (
                    sid,
                    tid,
                    task_to_org[tid],
                    float(np.log1p(bseq[:10].sum())),
                    float(np.log1p(pseq[:10].sum())),
                    float(np.log1p(pseq[10:15].sum())),
                    float(np.log1p(bytseq[10:15].sum())),
                )
            )
    df_t10 = pd.DataFrame(rows_t10, columns=["sid", "tid", "org", "prior_calls", "prior_prose", "nxt_prose", "nxt_bytes"])

    def compute_c4_diff(df_in: pd.DataFrame, ycol: str = "nxt_prose") -> tuple[float, float, float]:
        X_p = np.column_stack([np.ones(len(df_in)), df_in["prior_calls"], df_in["prior_prose"]])
        b_pool = float(np.linalg.lstsq(X_p, df_in[ycol].to_numpy(), rcond=None)[0][1])
        dm = df_in[["sid", "tid", "prior_calls", "prior_prose", ycol]].copy()
        for col in ("prior_calls", "prior_prose", ycol):
            dm[col] = dm[col] - dm.groupby("sid")[col].transform("mean")
            dm[col] = dm[col] - dm.groupby("tid")[col].transform("mean")
        X_f = np.column_stack([dm["prior_calls"], dm["prior_prose"]])
        b_fe = float(np.linalg.lstsq(X_f, dm[ycol].to_numpy(), rcond=None)[0][0])
        return b_fe - b_pool, b_pool, b_fe

    c4_est, c4_bpool, c4_bfe = compute_c4_diff(df_t10, "nxt_prose")
    c4_byt_est, c4_byt_pool, c4_byt_fe = compute_c4_diff(df_t10, "nxt_bytes")

    # Pre-split df_t10 by org for fast bootstrap
    t10_by_org = {o: g for o, g in df_t10.groupby("org")}
    t10_orgs = sorted(t10_by_org.keys())
    c4_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        chosen = rng.integers(0, len(t10_orgs), size=len(t10_orgs))
        parts = []
        for k_i, oi in enumerate(chosen):
            g = t10_by_org[t10_orgs[oi]].copy()
            g["tid"] = g["tid"] + f"__b{k_i}"  # preserve distinct resampled task FE
            parts.append(g)
        db = pd.concat(parts, ignore_index=True)
        c4_boots[b] = compute_c4_diff(db, "nxt_prose")[0]

    # --- C5: Model-Dominant Linguistic Style on Nonzero Template-Stripped Prose ---
    # Pre-aggregate sufficient stats per (org, sid, aid) for ultra-fast exact org-cluster bootstrap!
    core_acts = {ACT_TO_ID[a] for a in ("inspect", "modify", "check", "build_env", "git_vcs", "finish")}
    rng_lang = np.random.default_rng(SEED + 55)
    lrows = []
    for sid, grp in pb_conf.groupby("submission_id"):
        npz = np.load(seq_dir / f"{sid}.npz")
        for tid in grp["instance_id"]:
            aseq = npz[f"{tid}__act"]
            sseq = npz[f"{tid}__stok"]
            bseq = npz[f"{tid}__pbyt"]
            n_d = len(aseq)
            if n_d == 0:
                continue
            idxs = np.arange(n_d) if n_d <= 60 else rng_lang.choice(n_d, size=60, replace=False)
            org = task_to_org[tid]
            for k in idxs:
                aid = int(aseq[k])
                if aid in core_acts and sseq[k] > 0:
                    lrows.append((org, sid, aid, float(np.log1p(sseq[k])), float(np.log1p(bseq[k]))))
    ldf_nz = pd.DataFrame(lrows, columns=["org", "sid", "aid", "log_stok", "log_pbyt"])

    # Sufficient stats per (org, sid, aid): count, sum_y, sum_y2
    suff = ldf_nz.groupby(["org", "sid", "aid"], as_index=False).agg(
        n=("log_stok", "count"),
        sy=("log_stok", "sum"),
        sy2=("log_stok", lambda s: float(np.sum(s.to_numpy() ** 2))),
        sby=("log_pbyt", "sum"),
        sby2=("log_pbyt", lambda s: float(np.sum(s.to_numpy() ** 2))),
    )
    suff_orgs = sorted(suff["org"].unique().tolist())
    # Pre-index per org into arrays for fast vectorized bootstrap
    m_map = {m: i for i, m in enumerate(models)}
    n_m = len(models)
    n_a = len(ACTIVITIES)
    org_n = np.zeros((len(suff_orgs), n_m, n_a))
    org_sy = np.zeros((len(suff_orgs), n_m, n_a))
    org_sy2 = np.zeros((len(suff_orgs), n_m, n_a))
    org_sby = np.zeros((len(suff_orgs), n_m, n_a))
    org_sby2 = np.zeros((len(suff_orgs), n_m, n_a))
    o_map = {o: i for i, o in enumerate(suff_orgs)}
    for _, r in suff.iterrows():
        oi, mi, ai = o_map[r["org"]], m_map[r["sid"]], int(r["aid"])
        org_n[oi, mi, ai] = r["n"]
        org_sy[oi, mi, ai] = r["sy"]
        org_sy2[oi, mi, ai] = r["sy2"]
        org_sby[oi, mi, ai] = r["sby"]
        org_sby2[oi, mi, ai] = r["sby2"]

    def eta2_diff_from_weights(w: np.ndarray, sy_arr: np.ndarray, sy2_arr: np.ndarray) -> tuple[float, float, float]:
        N_ma = np.tensordot(w, org_n, axes=1)
        SY_ma = np.tensordot(w, sy_arr, axes=1)
        SY2_ma = np.tensordot(w, sy2_arr, axes=1)
        N_tot = N_ma.sum()
        SY_tot = SY_ma.sum()
        mu = SY_tot / N_tot
        ss_tot = SY2_ma.sum() - N_tot * mu * mu
        N_m = N_ma.sum(axis=1); SY_m = SY_ma.sum(axis=1)
        ss_m = np.sum(np.where(N_m > 0, (SY_m / np.maximum(N_m, 1) - mu) ** 2 * N_m, 0.0))
        N_a = N_ma.sum(axis=0); SY_a = SY_ma.sum(axis=0)
        ss_a = np.sum(np.where(N_a > 0, (SY_a / np.maximum(N_a, 1) - mu) ** 2 * N_a, 0.0))
        em, ea = float(ss_m / ss_tot), float(ss_a / ss_tot)
        return em - ea, em, ea

    w_one = np.ones(len(suff_orgs))
    c5_est, c5_em, c5_ea = eta2_diff_from_weights(w_one, org_sy, org_sy2)
    c5_byt_est, c5_byt_em, c5_byt_ea = eta2_diff_from_weights(w_one, org_sby, org_sby2)
    c5_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        ch = rng.integers(0, len(suff_orgs), size=len(suff_orgs))
        wb = np.bincount(ch, minlength=len(suff_orgs)).astype(float)
        c5_boots[b] = eta2_diff_from_weights(wb, org_sy, org_sy2)[0]

    # --- C6: Matched Post-Error Action Shift (w=1 primary, w=3 secondary + placebo reshuffling check) ---
    print("[4/8] Evaluating C6 Matched Post-Error Feedback (w=1, w=3) & Placebo Reshuffling Check...")
    fb_w1 = analyze_matched_feedback(pb_conf, seq_dir, models, window=1)
    fb_w3 = analyze_matched_feedback(pb_conf, seq_dir, models, window=3)

    # Re-collect matched pairs tagged with org for exact org-cluster bootstrap of Delta_fb(w=1)
    def collect_matched_pairs_w(w: int):
        n_states = len(ACTIVITIES) + 1
        TERM_ID = len(ACTIVITIES)
        err_ev = []
        ctrl_pool = defaultdict(list)
        for sid in models:
            sub = pb_conf[pb_conf["submission_id"] == sid]
            npz = np.load(seq_dir / f"{sid}.npz")
            for _, r in sub.iterrows():
                tid = r["instance_id"]
                aseq = npz[f"{tid}__act"]
                eseq = npz[f"{tid}__err"]
                pseq = npz[f"{tid}__ptok"]
                n_d = len(aseq)
                if n_d <= w:
                    continue
                fe = -1
                for t in range(w, n_d):
                    if int(eseq[t]) == 1:
                        fe = t
                        break
                lim = fe if fe >= 0 else n_d
                for t in range(w, min(lim, n_d)):
                    if int(eseq[t]) == 0:
                        pre_v = np.bincount(aseq[t - w : t], minlength=n_states).astype(float) / w
                        ps = aseq[t + 1 : t + 1 + w]
                        post_v = np.bincount(ps, minlength=n_states).astype(float)
                        if len(ps) < w:
                            post_v[TERM_ID] += (w - len(ps))
                        ctrl_pool[(sid, int(aseq[t]))].append((t, int(pseq[:t].sum()), pre_v, post_v / w))
                if fe >= w:
                    t = fe
                    pre_v = np.bincount(aseq[t - w : t], minlength=n_states).astype(float) / w
                    ps = aseq[t + 1 : t + 1 + w]
                    post_v = np.bincount(ps, minlength=n_states).astype(float)
                    if len(ps) < w:
                        post_v[TERM_ID] += (w - len(ps))
                    err_ev.append((task_to_org[tid], sid, t, int(aseq[t]), int(pseq[:t].sum()), pre_v, post_v / w))
        by_org = defaultdict(list)
        for org, sid, t, act, pp, e_pre, e_post in err_ev:
            cands = [c for c in ctrl_pool.get((sid, act), []) if abs(c[0] - t) <= 2]
            if not cands:
                continue
            best = min(cands, key=lambda c: (abs(c[0] - t), abs(np.log1p(c[1]) - np.log1p(pp))))
            by_org[org].append((e_pre, e_post, best[2], best[3]))
        return by_org

    fb1_by_org = collect_matched_pairs_w(1)
    fb1_orgs = sorted(fb1_by_org.keys())
    # Sum vectors per org for fast vectorized bootstrap
    n_st = len(ACTIVITIES) + 1
    o_cnt = np.array([len(fb1_by_org[o]) for o in fb1_orgs], dtype=float)
    o_epre = np.array([np.sum([x[0] for x in fb1_by_org[o]], axis=0) for o in fb1_orgs])
    o_epost = np.array([np.sum([x[1] for x in fb1_by_org[o]], axis=0) for o in fb1_orgs])
    o_cpre = np.array([np.sum([x[2] for x in fb1_by_org[o]], axis=0) for o in fb1_orgs])
    o_cpost = np.array([np.sum([x[3] for x in fb1_by_org[o]], axis=0) for o in fb1_orgs])

    c6_post_obs = sqrt_jsd(o_epost.sum(axis=0), o_cpost.sum(axis=0))
    c6_pre_obs = sqrt_jsd(o_epre.sum(axis=0), o_cpre.sum(axis=0))
    c6_est = c6_post_obs - c6_pre_obs
    c6_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        ch = rng.integers(0, len(fb1_orgs), size=len(fb1_orgs))
        wb = np.bincount(ch, minlength=len(fb1_orgs)).astype(float)
        j_post = sqrt_jsd(wb @ o_epost, wb @ o_cpost)
        j_pre = sqrt_jsd(wb @ o_epre, wb @ o_cpre)
        c6_boots[b] = j_post - j_pre

    # --- C7: Revisit Error-Recovery Hierarchy & Longitudinal Phase Persistence ---
    print("[5/8] Evaluating C7 Revisit Error-Recovery Hierarchy & Longitudinal Order-Shuffle...")
    long_c = analyze_longitudinal_revisits_postpass(pb_conf, seq_dir)

    # Aggregate per-org counts for post-error immediate_retry vs return_after_modify (overall + equal remaining budget)
    rev_org = defaultdict(lambda: [0, 0, 0, 0])  # [imm_ok, imm_n, mod_ok, mod_n]
    rem_bins_stats = {b: [0, 0, 0, 0] for b in ("rem_0_19", "rem_20_59", "rem_60_149", "rem_150_plus")}
    jump_org = defaultdict(lambda: [0.0, 0.0, 0])  # [sum_obs_j, sum_shuf_j, n_runs]
    rng_sh = np.random.default_rng(SEED + 777)

    for sid, grp in pb_conf.groupby("submission_id"):
        npz = np.load(seq_dir / f"{sid}.npz")
        for _, r in grp.iterrows():
            tid = r["instance_id"]
            org = task_to_org[tid]
            aseq = npz[f"{tid}__act"]
            rev = npz[f"{tid}__rev"]
            err = npz[f"{tid}__err"]
            n_d = len(rev)
            for t in range(1, n_d):
                if int(err[t - 1]) != 1:
                    continue
                rt = int(rev[t])
                ok = int(err[t] == 0)
                rem = n_d - 1 - t
                rb = "rem_0_19" if rem <= 19 else ("rem_20_59" if rem <= 59 else ("rem_60_149" if rem <= 149 else "rem_150_plus"))
                if rt == 1:
                    rev_org[org][0] += ok
                    rev_org[org][1] += 1
                    rem_bins_stats[rb][0] += ok
                    rem_bins_stats[rb][1] += 1
                elif rt == 2:
                    rev_org[org][2] += ok
                    rev_org[org][3] += 1
                    rem_bins_stats[rb][2] += ok
                    rem_bins_stats[rb][3] += 1
            if n_d >= 40:
                sl = aseq[10:40]
                sh = rng_sh.permutation(aseq)[10:40]
                jump_org[org][0] += float(np.mean(sl[1:] != sl[:-1]))
                jump_org[org][1] += float(np.mean(sh[1:] != sh[:-1]))
                jump_org[org][2] += 1

    r_orgs = sorted(rev_org.keys())
    r_mat = np.array([rev_org[o] for o in r_orgs], dtype=float)
    p_imm_obs = r_mat[:, 0].sum() / r_mat[:, 1].sum()
    p_mod_obs = r_mat[:, 2].sum() / r_mat[:, 3].sum()
    c7_est = float(p_mod_obs - p_imm_obs)
    c7_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        ch = rng.integers(0, len(r_orgs), size=len(r_orgs))
        wb = np.bincount(ch, minlength=len(r_orgs)).astype(float)
        s = wb @ r_mat
        c7_boots[b] = (s[2] / max(s[3], 1.0)) - (s[0] / max(s[1], 1.0))

    j_orgs = sorted(jump_org.keys())
    j_mat = np.array([jump_org[o] for o in j_orgs], dtype=float)
    c7_jump_obs = float((j_mat[:, 1].sum() - j_mat[:, 0].sum()) / max(j_mat[:, 2].sum(), 1.0))
    c7_jump_boots = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        ch = rng.integers(0, len(j_orgs), size=len(j_orgs))
        wb = np.bincount(ch, minlength=len(j_orgs)).astype(float)
        s = wb @ j_mat
        c7_jump_boots[b] = (s[1] - s[0]) / max(s[2], 1.0)

    rem_strata_out = {}
    for rb, vals in rem_bins_stats.items():
        rem_strata_out[rb] = {
            "imm_retry_rec": round(vals[0] / max(vals[1], 1), 4),
            "imm_retry_n": int(vals[1]),
            "ret_mod_rec": round(vals[2] / max(vals[3], 1), 4),
            "ret_mod_n": int(vals[3]),
            "delta_mod_minus_imm": round((vals[2] / max(vals[3], 1)) - (vals[0] / max(vals[1], 1)), 4),
        }

    # --- C8: Out-of-Sample Prefix Sequence Value & View-Matched Low-Obs Neighbor Transfer ---
    print("[6/8] Evaluating C8 Frozen (Disc+Dev -> Conf) Prefix Forecasting & View-Matched Neighbor Transfer...")
    rng_fc = np.random.default_rng(SEED + 888)
    n_act = len(ACTIVITIES)
    classes_all = np.arange(n_act)

    fc_conf = {}
    c8_est = 0.0
    c8_boots = np.zeros(N_BOOT)
    for L in (3, 10):
        tr_df = _extract_prefix_df(pb_tr, seq_dir, models, task_to_org, task_to_ntests, L, rng_fc)
        te_df = _extract_prefix_df(pb_conf, seq_dir, models, task_to_org, task_to_ntests, L, rng_fc)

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
        Xte_map = build_mats(te_df)
        y_act_tr, y_act_te = tr_df["next_act"].to_numpy(), te_df["next_act"].to_numpy()
        y_term_tr, y_term_te = tr_df["term_soon"].to_numpy(), te_df["term_soon"].to_numpy()
        y_rem_tr_log = np.log1p(tr_df["rem_decs"].to_numpy(dtype=np.float64))
        y_rem_te_raw = te_df["rem_decs"].to_numpy(dtype=np.float64)

        p_act0 = normalize_dist(np.bincount(y_act_tr, minlength=n_act) + 1e-3)
        p_t0 = float(np.clip(y_term_tr.mean(), 1e-4, 1 - 1e-4))
        med_r0 = float(np.median(tr_df["rem_decs"].to_numpy()))

        res_L = {
            "n_train_disc_dev": len(tr_df),
            "n_conf": len(te_df),
            "conf_coverage_pct": round(100.0 * len(te_df) / max(len(pb_conf), 1), 2),
            "M0_base_rate": {
                "next_act_logloss": round(float(log_loss(y_act_te, np.tile(p_act0, (len(te_df), 1)), labels=classes_all)), 4),
                "term_soon_logloss": round(float(log_loss(y_term_te, np.full(len(te_df), p_t0), labels=[0, 1])), 4),
                "term_soon_brier": round(float(brier_score_loss(y_term_te, np.full(len(te_df), p_t0))), 4),
                "rem_decs_medae": round(float(np.median(np.abs(y_rem_te_raw - med_r0))), 2),
            },
            "models": {},
        }
        per_sample_ll = {}
        for fname in Xtr_map:
            Xtr, Xte = Xtr_map[fname], Xte_map[fname]
            mu = Xtr.mean(axis=0); sd = np.maximum(Xtr.std(axis=0), 1e-6)
            Xtr_s, Xte_s = (Xtr - mu) / sd, (Xte - mu) / sd

            clf_a = LogisticRegression(C=0.5, max_iter=300)
            clf_a.fit(Xtr_s, y_act_tr)
            pa = np.full((len(te_df), n_act), 1e-6)
            probs = clf_a.predict_proba(Xte_s)
            for ci, cl in enumerate(clf_a.classes_):
                pa[:, int(cl)] = probs[:, ci]
            pa /= pa.sum(axis=1, keepdims=True)
            # Per-episode negative log-likelihood for exact org-cluster bootstrap!
            per_sample_ll[fname] = -np.log(np.clip(pa[np.arange(len(te_df)), y_act_te], 1e-12, 1.0))

            clf_t = LogisticRegression(C=0.5, max_iter=300)
            clf_t.fit(Xtr_s, y_term_tr)
            pt = np.clip(clf_t.predict_proba(Xte_s)[:, 1], 1e-5, 1 - 1e-5)

            reg_r = Ridge(alpha=10.0)
            reg_r.fit(Xtr_s, y_rem_tr_log)
            pred_raw = np.maximum(np.expm1(reg_r.predict(Xte_s)), 0.0)

            res_L["models"][fname] = {
                "next_act_logloss": round(float(np.mean(per_sample_ll[fname])), 4),
                "term_soon_logloss": round(float(log_loss(y_term_te, pt, labels=[0, 1])), 4),
                "term_soon_brier": round(float(brier_score_loss(y_term_te, pt)), 4),
                "rem_decs_medae": round(float(np.median(np.abs(y_rem_te_raw - pred_raw))), 2),
            }

        if L == 10:
            diff_ll = per_sample_ll["M2s_plus_shuffled_seq"] - per_sample_ll["M2_plus_ordered_seq"]
            c8_est = float(np.mean(diff_ll))
            te_orgs = te_df["org"].to_numpy()
            u_fc_orgs = sorted(set(te_orgs.tolist()))
            fc_sum = np.array([diff_ll[te_orgs == o].sum() for o in u_fc_orgs])
            fc_cnt = np.array([(te_orgs == o).sum() for o in u_fc_orgs], dtype=float)
            for b in range(N_BOOT):
                ch = rng.integers(0, len(u_fc_orgs), size=len(u_fc_orgs))
                wb = np.bincount(ch, minlength=len(u_fc_orgs)).astype(float)
                c8_boots[b] = float((wb @ fc_sum) / max(wb @ fc_cnt, 1.0))

        fc_conf[f"t{L}"] = res_L

    # Co-primary C8b: View-Matched Low-Obs Neighbor Transfer (Disc+Dev k=3,5,10 -> Sealed Conf)
    from step04b_disconfirmations import test_view_matched_neighbor_transfer
    vm_conf = test_view_matched_neighbor_transfer(pb_tr, pb_conf, seq_dir, models, ref_stats)

    # --- Assemble 8-Test Confirmatory Portfolio + Holm-Bonferroni Correction ---
    print("[7/8] Applying Holm-Bonferroni correction across the 8 frozen confirmatory tests...")
    raw_tests = [
        ("C1", "Multi-View Neighborhood Bifurcation (Switch_act_res - SplitHalf_act)", c1_est, c1_boots, 0.25,
         {"sw_act_res": round(sw_act_res_obs, 4), "split_half_act": round(sh_act_obs, 4), "delta_rho_within_minus_cross": round(c1_rho_diff_obs, 4),
          "delta_rho_ci95": [round(float(np.quantile(c1_rho_boots, 0.025)), 4), round(float(np.quantile(c1_rho_boots, 0.975)), 4)]}),
        ("C2", "Capability vs. Behavior Decoupling (Median d_act[score-matched] - AA_p95)", c2_est, c2_boots, 0.15,
         {"median_d_act_score_matched": round(c2_med_obs, 4), "noise_p95": NOISE_P95, "cap_corrs_conf": cap_c["distance_correlations_with_score"]}),
        ("C3", "Reasoning-Effort Asymmetry (MeanSymRank_res - MeanSymRank_act)", c3_est, c3_boots, 3.0,
         {"mean_rank_act": round(c3_rank_act, 2), "mean_rank_res": round(c3_rank_res, 2)}),
        ("C4", "Tool-vs.-Prose Simpson's Reversal at t=10 (beta_withinFE - beta_pooled)", c4_est, c4_boots, 0.15,
         {"beta_pooled_tok": round(c4_bpool, 4), "beta_withinFE_tok": round(c4_bfe, 4),
          "beta_pooled_bytes": round(c4_byt_pool, 4), "beta_withinFE_bytes": round(c4_byt_fe, 4), "delta_beta_bytes": round(c4_byt_est, 4),
          "cross_model_rho_total": res_lang_c["batching_summary"]["spearman_calls_vs_total_prose"],
          "cross_model_rho_per_dec": res_lang_c["batching_summary"]["spearman_calls_vs_prose_per_dec"]}),
        ("C5", "Model-Dominant Linguistic Style (eta2_model - eta2_act, nonzero stripped)", c5_est, c5_boots, 0.25,
         {"eta2_model_tok": round(c5_em, 4), "eta2_act_tok": round(c5_ea, 4), "ratio_tok": round(c5_em / max(c5_ea, 1e-6), 2),
          "eta2_model_bytes": round(c5_byt_em, 4), "eta2_act_bytes": round(c5_byt_ea, 4), "delta_eta2_bytes": round(c5_byt_est, 4)}),
        ("C6", "Matched Post-Error Action Shift at w=1 (JSD_post - JSD_pre)", c6_est, c6_boots, 0.03,
         {"jsd_post_w1": round(c6_post_obs, 4), "jsd_pre_w1": round(c6_pre_obs, 4), "n_matched_w1": fb_w1["n_matched"],
          "jsd_post_w3": fb_w3["post_event_jsd_err_vs_ctrl"], "jsd_pre_w3": fb_w3["covariate_balance"]["pre_event_jsd_err_vs_ctrl"],
          "placebo_null_reshuffle_w1": fb_w1["neighborhood_reshuffling"], "placebo_null_reshuffle_w3": fb_w3["neighborhood_reshuffling"]}),
        ("C7", "Revisit Error-Recovery Hierarchy (P_ok[ret_mod] - P_ok[imm_retry])", c7_est, c7_boots, 0.15,
         {"p_ok_ret_mod": round(float(p_mod_obs), 4), "p_ok_imm_retry": round(float(p_imm_obs), 4),
          "equal_remaining_budget_strata": rem_strata_out,
          "secondary_jump_shuffle_minus_obs_ge40": round(c7_jump_obs, 4),
          "secondary_jump_ci95": [round(float(np.quantile(c7_jump_boots, 0.025)), 4), round(float(np.quantile(c7_jump_boots, 0.975)), 4)]}),
        ("C8", "Prefix Ordered-Sequence Value at t=10 (LL_M2s_shuf - LL_M2_ord) + View-Matched Transfer", c8_est, c8_boots, 0.03,
         {"M2_ord_ll_t10": fc_conf["t10"]["models"]["M2_plus_ordered_seq"]["next_act_logloss"],
          "M2s_shuf_ll_t10": fc_conf["t10"]["models"]["M2s_plus_shuffled_seq"]["next_act_logloss"],
          "view_matched_transfer_t10_k5": vm_conf["t10"]["k5"],
          "view_matched_transfer_t3_k3": vm_conf["t3"]["k3"]}),
    ]

    p_raw_list = [_boot_p_gt0(x[3]) for x in raw_tests]
    p_holm_list = holm_bonferroni(p_raw_list)

    confirmatory_table = []
    for (cid, desc, est, boots, thresh, extra), pr, ph in zip(raw_tests, p_raw_list, p_holm_list):
        lo = float(np.quantile(boots, 0.025))
        hi = float(np.quantile(boots, 0.975))
        verdict = _classify_verdict(est, lo, hi, ph, thresh)
        confirmatory_table.append(
            {
                "id": cid,
                "description": desc,
                "estimate": round(float(est), 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "practical_threshold": thresh,
                "p_raw_boot": round(pr, 5),
                "p_holm": round(ph, 5),
                "verdict": verdict,
                "details": extra,
            }
        )

    print("[8/8] Saving immutable Sealed Confirmation results...")
    full_out = {
        "confirmation_status": "OPENED_ONCE_SEALED_COMPLETE",
        "plan_version": plan["plan_version"],
        "n_models": len(models),
        "n_common_tasks": len(common_tasks),
        "n_common_orgs": G38,
        "n_total_tasks": 50,
        "n_total_orgs": G48,
        "n_boot": N_BOOT,
        "confirmatory_portfolio_results": confirmatory_table,
        "disc_to_conf_stability": disc_to_conf,
        "capability_conf": cap_c,
        "effort_conf": eff_c,
        "feedback_conf_w1": fb_w1,
        "feedback_conf_w3": fb_w3,
        "resources_language_conf": res_lang_c,
        "longitudinal_conf": long_c,
        "forecasting_conf": fc_conf,
        "view_matched_neighbor_transfer_conf": vm_conf,
    }
    (out_dir / "sealed_confirmation_results.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    print("\n================ SEALED CONFIRMATION PORTFOLIO (HOLM-CORRECTED) ================")
    for row in confirmatory_table:
        print(f"  {row['id']}: est={row['estimate']:+.4f} CI95={row['ci95']} thr={row['practical_threshold']} p_holm={row['p_holm']:.5f} -> {row['verdict']} | {row['description']}")
    print("Disc->Conf stability:", json.dumps(disc_to_conf))
    print("View-matched transfer Conf t10 k5:", json.dumps(vm_conf["t10"]["k5"]))
    print("View-matched transfer Conf t3 k3:", json.dumps(vm_conf["t3"]["k3"]))


if __name__ == "__main__":
    main()
