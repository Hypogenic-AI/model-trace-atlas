#!/usr/bin/env python3
"""
Step 05b: Measurement Audit — Shell-Boilerplate (`cd /testbed && ...`, `export`, `pwd`, `ulimit`)
Sensitivity Analysis (`parser_v1.1` vs `parser_v1.0`).

Preserves all `parser_v1.0` files on disk untouched. Re-evaluates passive activity parsing on:
1. ProgramBench Discovery + Development (30 models x 126 common tasks; Confirmation UNOPENED!)
2. SWE-bench Verified Cross-Domain 5-model overlap + exact outcome-matched GPT-5.2-high vs GLM-5-high
3. SWE-bench Verified 20-config Crossed Model x Harness panel

Answers a critical rival explanation uncovered during our Step 05 audit:
When `cd /testbed && <inspect/git_vcs>` is no longer hijacked by `cd` inside `_BUILD_CMDS`:
  - Does Multi-View Bifurcation (activity_mix vs resource_profile) survive?
  - Does Cross-Domain PB <-> SB neighborhood collapse survive, or was it an artifact of `cd`?
  - Does GPT-5.2-high vs GLM-5-high (both 72.8%) still diverge in workflow, or did `cd` create it?
  - Does Crossed Model x Harness dominance (Harness dominates workflow vs Model dominates stopping/schema) survive?
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import atlas_parser as ap
from atlas_metrics import (
    compute_view_distance_matrix,
    matrix_spearman,
    nearest_neighbors_from_matrix,
    normalize_dist,
    pairwise_sqrt_jsd,
    sqrt_jsd,
    top1_switch_rate,
)

BOILERPLATE_PREFIX_CMDS = {"cd", "export", "pwd", "ulimit", "set", "source", "."}
_ORIG_CLASSIFY = ap.classify_shell_command


def classify_shell_command_v1_1(cmd: str) -> tuple[str, str, bool, str]:
    """Strip leading shell-boilerplate segments (cd/export/pwd/ulimit) when substantive segments follow."""
    if not cmd or not cmd.strip():
        return _ORIG_CLASSIFY(cmd)
    segs = ap._first_cmd_segments(cmd)
    if len(segs) > 1:
        kept = []
        for s in segs:
            head, _ = ap._extract_cmd_head(s)
            if head in BOILERPLATE_PREFIX_CMDS:
                continue
            kept.append(s)
        if kept and len(kept) < len(segs):
            # Re-run original classifier on substantive segments joined by ` && `
            return _ORIG_CLASSIFY(" && ".join(kept))
    return _ORIG_CLASSIFY(cmd)


def _parse_gz_file_v1_1(args: tuple[str, str, set[str] | None]) -> tuple[str, dict[str, dict[str, Any]]]:
    """Worker: passively parse allowed trajectories in one .jsonl.gz using parser_v1.1."""
    ap.classify_shell_command = classify_shell_command_v1_1
    sid, gz_path, allowed_tids = args
    n_act = len(ap.ACTIVITIES)
    out: dict[str, dict[str, Any]] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tid = rec.get("instance_id")
            if allowed_tids is not None and tid not in allowed_tids:
                continue
            traj = rec.get("trajectory", rec)
            parsed = ap.parse_trajectory(traj)
            decs = parsed["decisions"]
            ac = np.zeros(n_act, dtype=np.float64)
            tmat = np.zeros((n_act, n_act), dtype=np.float64)
            aids = [d.primary_activity_id for d in decs]
            for a in aids:
                ac[a] += 1.0
            for k in range(len(aids) - 1):
                tmat[aids[k], aids[k + 1]] += 1.0
            out[tid] = {
                "act": normalize_dist(ac),
                "trans": normalize_dist(tmat.ravel()) if len(aids) >= 2 else np.full(n_act * n_act, 1.0 / (n_act * n_act)),
                "n_dec": len(aids),
            }
    return sid, out


def main() -> None:
    out_dir = ROOT / "results/transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    pb_all = pd.read_parquet(ROOT / "results/parsed/programbench_episodes.parquet")
    pb_tr = pb_all[pb_all["split"].isin(["discovery", "development"])].copy()
    assert "confirmation" not in set(pb_tr["split"].unique())
    pb_models = sorted(pb_tr["submission_id"].unique().tolist())
    pb_cov = pb_tr.groupby("instance_id")["submission_id"].nunique()
    pb_common_tasks = sorted(pb_cov[pb_cov == len(pb_models)].index.tolist())
    pb_allowed = set(pb_common_tasks)

    # 1. Re-parse ProgramBench Disc+Dev 30 models on 126 common tasks under v1.1
    print(f"[1/3] Re-parsing ProgramBench Disc+Dev ({len(pb_models)} models x {len(pb_common_tasks)} common tasks) under parser_v1.1...")
    pb_jobs = [(sid, str(ROOT / f"datasets/programbench_trajs/{sid}.jsonl.gz"), pb_allowed) for sid in pb_models]
    pb_v11: dict[str, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for sid, res in ex.map(_parse_gz_file_v1_1, pb_jobs):
            pb_v11[sid] = res

    # Build v1.1 PB tensors (30 x 126) and compare to v1.0
    n_act = len(ap.ACTIVITIES)
    pb_act_11 = np.zeros((len(pb_models), len(pb_common_tasks), n_act))
    pb_tr_11 = np.zeros((len(pb_models), len(pb_common_tasks), n_act * n_act))
    for i, sid in enumerate(pb_models):
        for j, tid in enumerate(pb_common_tasks):
            pb_act_11[i, j] = pb_v11[sid][tid]["act"]
            pb_tr_11[i, j] = pb_v11[sid][tid]["trans"]

    D_pb_act_11 = pairwise_sqrt_jsd(pb_act_11.mean(axis=1))
    D_pb_tr_11 = pairwise_sqrt_jsd(pb_tr_11.mean(axis=1))

    # Compare against v1.0 PB activity_mix & resource_profile on exact same 126 tasks
    ref_stats = json.loads((ROOT / "results/discovery/discovery_ref_stats.json").read_text(encoding="utf-8"))
    from atlas_metrics import build_task_view_tensors
    t_pb_10, _ = build_task_view_tensors(pb_tr, ROOT / "results/parsed/programbench_seqs", pb_models, pb_common_tasks, ref_stats=ref_stats)
    D_pb_act_10 = compute_view_distance_matrix("activity_mix", t_pb_10["activity_mix"])
    D_pb_res_10 = compute_view_distance_matrix("resource_profile", t_pb_10["resource_profile"])
    D_pb_stop_10 = compute_view_distance_matrix("stopping_profile", t_pb_10["stopping_profile"])

    # Check how much build_env dropped for previously high-build models
    pb_build_shift = {}
    for sid in ["20260731_mini-v2.4.2_opus-5-xhigh", "20261007_mini-v2.4.5_fable-5.1-xhigh", "20261005_mini-v2.4.5_opus-5.5-xhigh", "20260717_mini-v2.4.5_opus-4.8-xhigh", "20260430_mini-v2.2.6_opus-4-6"]:
        i = pb_models.index(sid)
        m10 = t_pb_10["activity_mix"][i].mean(axis=0)
        m11 = pb_act_11[i].mean(axis=0)
        pb_build_shift[sid] = {
            "v10_build": round(float(m10[3]), 3), "v11_build": round(float(m11[3]), 3),
            "v10_inspect": round(float(m10[0]), 3), "v11_inspect": round(float(m11[0]), 3),
            "v10_modify": round(float(m10[1]), 3), "v11_modify": round(float(m11[1]), 3),
        }

    # Provider clustering under v1.1
    prov_map = {s: str(g["provider"].iloc[0]) for s, g in pb_tr.groupby("submission_id")}
    nn_11 = nearest_neighbors_from_matrix(D_pb_act_11, pb_models)
    same_prov_11 = round(100.0 * sum(1 for s in pb_models if prov_map[nn_11[s]["nn1"]] == prov_map[s]) / len(pb_models), 1)

    # 2. Re-parse SWE-bench Verified 21 configs (20 crossed + Gemini 3.5 Flash) under v1.1
    sb_df = pd.read_parquet(ROOT / "results/parsed/swebench_episodes.parquet")
    crossed_configs = [
        ("20251124_mini-v1.16.0_claude-opus-4-5-20251101", "claude-opus-4.5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_claude-4-5-opus-high", "claude-opus-4.5", "mini-SWE-agent"),
        ("20251215_livesweagent_claude-opus-4-5", "claude-opus-4.5", "live-SWE-agent"),
        ("20251127_openhands_claude-opus-4-5", "claude-opus-4.5", "OpenHands"),
        ("20251118_mini-v1.15.0_gemini-3-pro-preview-20251118", "gemini-3-pro", "mini-SWE-agent"),
        ("20251120_livesweagent_gemini-3-pro-preview", "gemini-3-pro", "live-SWE-agent"),
        ("20240620_sweagent_claude3.5sonnet", "claude-3.5-sonnet", "SWE-agent"),
        ("20241029_OpenHands-CodeAct-2.1-sonnet-20241022", "claude-3.5-sonnet", "OpenHands"),
        ("20240728_sweagent_gpt4o", "gpt-4o", "SWE-agent"),
        ("20240402_sweagent_claude3opus", "claude-3-opus", "SWE-agent"),
        ("20260217_mini-v2.0.0_claude-4-6-opus", "claude-opus-4.6", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_claude-4-5-sonnet-high", "claude-sonnet-4.5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_claude-4-5-haiku-high", "claude-haiku-4.5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_gemini-3-flash-high", "gemini-3-flash", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_gpt-5-2-high", "gpt-5.2", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_glm-5-high", "glm-5", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_deepseek-3-2-high", "deepseek-v3.2", "mini-SWE-agent"),
        ("20260217_mini-v2.0.0_gpt-5-mini", "gpt-5-mini", "mini-SWE-agent"),
        ("20251021_SalesforceAIResearch_SAGE_bash_only", "sage-sonnet4.5-gpt5", "SAGE-bash-only"),
        ("20251103_SalesforceAIResearch_SAGE_OpenHands", "sage-sonnet4.5-gpt5", "SAGE-OpenHands"),
    ]
    sb_sids_all = sorted(set([x[0] for x in crossed_configs] + ["20260901_mini-v2.4.2_gemini-3-5-flash"]))
    sb_valid_tids = set(sb_df["instance_id"].unique().tolist())

    print(f"[2/3] Re-parsing SWE-bench Verified ({len(sb_sids_all)} configs) under parser_v1.1...")
    sb_jobs = [(sid, str(ROOT / f"datasets/swebench_trajs/{sid}.jsonl.gz"), sb_valid_tids) for sid in sb_sids_all]
    sb_v11: dict[str, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for sid, res in ex.map(_parse_gz_file_v1_1, sb_jobs):
            sb_v11[sid] = res

    print("[3/3] Recomputing Cross-Domain PB<->SB, Outcome-Matched Pair, and Crossed Model x Harness under v1.1...")
    # A) Cross-domain 5 exact models
    overlap_pairs = [
        ("Claude Opus 4.6", "20260430_mini-v2.2.6_opus-4-6", "20260217_mini-v2.0.0_claude-4-6-opus"),
        ("Claude Haiku 4.5", "20260429_mini-v2.2.6_haiku-4-5", "20260217_mini-v2.0.0_claude-4-5-haiku-high"),
        ("Gemini 3 Flash", "20260429_mini-v2.2.6_gemini-3-flash", "20260217_mini-v2.0.0_gemini-3-flash-high"),
        ("Gemini 3.5 Flash", "20260729_mini-v2.2.8_gemini-3-5-flash", "20260901_mini-v2.4.2_gemini-3-5-flash"),
        ("GPT-5 mini", "20260429_mini-v2.2.6_gpt-5-mini", "20260217_mini-v2.0.0_gpt-5-mini"),
    ]
    labels = [x[0] for x in overlap_pairs]
    pb_ov_sids = [x[1] for x in overlap_pairs]
    sb_ov_sids = [x[2] for x in overlap_pairs]
    sb_ov_tasks = sorted(set.intersection(*[set(sb_v11[s].keys()) for s in sb_ov_sids]))

    pb_ov_act = np.array([[pb_v11[s][t]["act"] for t in pb_common_tasks] for s in pb_ov_sids])
    sb_ov_act = np.array([[sb_v11[s][t]["act"] for t in sb_ov_tasks] for s in sb_ov_sids])
    pb_ov_tr = np.array([[pb_v11[s][t]["trans"] for t in pb_common_tasks] for s in pb_ov_sids])
    sb_ov_tr = np.array([[sb_v11[s][t]["trans"] for t in sb_ov_tasks] for s in sb_ov_sids])

    D_pb_ov_act = pairwise_sqrt_jsd(pb_ov_act.mean(axis=1))
    D_sb_ov_act = pairwise_sqrt_jsd(sb_ov_act.mean(axis=1))
    D_pb_ov_tr = pairwise_sqrt_jsd(pb_ov_tr.mean(axis=1))
    D_sb_ov_tr = pairwise_sqrt_jsd(sb_ov_tr.mean(axis=1))

    # Activity breakdown under v1.1 for key SWE-bench models
    sb_v11_shares = {}
    for sid in sb_ov_sids + ["20260217_mini-v2.0.0_gpt-5-2-high", "20260217_mini-v2.0.0_glm-5-high"]:
        tids = sorted(sb_v11[sid].keys())
        m = np.mean([sb_v11[sid][t]["act"] for t in tids], axis=0)
        sb_v11_shares[sid] = {ap.ACTIVITIES[k]: round(float(m[k]), 3) for k in range(n_act)}

    # B) Outcome-matched pair GPT-5.2-high vs GLM-5-high under v1.1
    om_tids = sorted(set(sb_v11["20260217_mini-v2.0.0_gpt-5-2-high"].keys()) & set(sb_v11["20260217_mini-v2.0.0_glm-5-high"].keys()))
    om_a1 = np.mean([sb_v11["20260217_mini-v2.0.0_gpt-5-2-high"][t]["act"] for t in om_tids], axis=0)
    om_a2 = np.mean([sb_v11["20260217_mini-v2.0.0_glm-5-high"][t]["act"] for t in om_tids], axis=0)
    om_t1 = np.mean([sb_v11["20260217_mini-v2.0.0_gpt-5-2-high"][t]["trans"] for t in om_tids], axis=0)
    om_t2 = np.mean([sb_v11["20260217_mini-v2.0.0_glm-5-high"][t]["trans"] for t in om_tids], axis=0)

    # C) Crossed Model x Harness (20 configs) under v1.1
    c_sids = [x[0] for x in crossed_configs]
    c_meta = {x[0]: {"model_id": x[1], "harness": x[2]} for x in crossed_configs}
    c_tasks = sorted(set.intersection(*[set(sb_v11[s].keys()) for s in c_sids]))
    repo_map = dict(zip(sb_df["instance_id"], sb_df["repo"]))
    c_repos = [repo_map[t] for t in c_tasks]

    c_act = np.array([[sb_v11[s][t]["act"] for t in c_tasks] for s in c_sids])
    c_tr = np.array([[sb_v11[s][t]["trans"] for t in c_tasks] for s in c_sids])
    sm_dh_idx, dm_sh_idx = [], []
    for i in range(len(c_sids)):
        for j in range(i + 1, len(c_sids)):
            mi, hi = c_meta[c_sids[i]]["model_id"], c_meta[c_sids[i]]["harness"]
            mj, hj = c_meta[c_sids[j]]["model_id"], c_meta[c_sids[j]]["harness"]
            if mi == mj and hi != hj:
                sm_dh_idx.append((i, j))
            elif mi != mj and hi == hj:
                dm_sh_idx.append((i, j))

    rng = np.random.default_rng(20261229)
    grp_idx = defaultdict(list)
    for idx_t, g in enumerate(c_repos):
        grp_idx[g].append(idx_t)
    grps = sorted(grp_idx.keys())

    crossed_v11 = {}
    for vname, arr in [("activity_mix", c_act), ("transition_order", c_tr)]:
        D = pairwise_sqrt_jsd(arr.mean(axis=1))
        sm_dh = float(np.mean([D[i, j] for i, j in sm_dh_idx]))
        dm_sh = float(np.mean([D[i, j] for i, j in dm_sh_idx]))
        b_diffs = []
        for _ in range(1000):
            cg = rng.integers(0, len(grps), size=len(grps))
            t_idx = np.array([ti for gi in cg for ti in grp_idx[grps[gi]]], dtype=np.int64)
            Db = pairwise_sqrt_jsd(arr[:, t_idx, :].mean(axis=1))
            b_diffs.append(float(np.mean([Db[i, j] for i, j in sm_dh_idx])) - float(np.mean([Db[i, j] for i, j in dm_sh_idx])))
        crossed_v11[vname] = {
            "mean_SM_DH": round(sm_dh, 4),
            "mean_DM_SH": round(dm_sh, 4),
            "diff_SM_DH_minus_DM_SH": round(sm_dh - dm_sh, 4),
            "diff_ci95_repo_boot": [round(float(np.quantile(b_diffs, 0.025)), 4), round(float(np.quantile(b_diffs, 0.975)), 4)],
            "dominance_interpretation": "harness_dominates" if (sm_dh - dm_sh) > 0 else "model_dominates",
        }

    result = {
        "parser_version": "v1.1_cd_boilerplate_stripped_sensitivity",
        "programbench_disc_dev_v11": {
            "n_models": len(pb_models),
            "n_common_tasks": len(pb_common_tasks),
            "spearman_act_v10_vs_v11": round(matrix_spearman(D_pb_act_10, D_pb_act_11), 4),
            "switch_act_v10_vs_v11": round(top1_switch_rate(D_pb_act_10, D_pb_act_11, pb_models), 4),
            "bifurcation_act_v11_vs_res_rho": round(matrix_spearman(D_pb_act_11, D_pb_res_10), 4),
            "bifurcation_act_v11_vs_res_switch": round(top1_switch_rate(D_pb_act_11, D_pb_res_10, pb_models), 4),
            "bifurcation_act_v11_vs_stop_rho": round(matrix_spearman(D_pb_act_11, D_pb_stop_10), 4),
            "bifurcation_act_v11_vs_stop_switch": round(top1_switch_rate(D_pb_act_11, D_pb_stop_10, pb_models), 4),
            "act_v11_vs_trans_v11_rho": round(matrix_spearman(D_pb_act_11, D_pb_tr_11), 4),
            "pct_nn1_same_provider_v11": same_prov_11,
            "build_env_shift_examples": pb_build_shift,
        },
        "swebench_v11_activity_shares": sb_v11_shares,
        "cross_domain_pb_to_sb_v11": {
            "activity_mix_spearman": round(matrix_spearman(D_pb_ov_act, D_sb_ov_act), 4),
            "activity_mix_switch": round(top1_switch_rate(D_pb_ov_act, D_sb_ov_act, labels), 4),
            "transition_order_spearman": round(matrix_spearman(D_pb_ov_tr, D_sb_ov_tr), 4),
            "transition_order_switch": round(top1_switch_rate(D_pb_ov_tr, D_sb_ov_tr, labels), 4),
            "nn_pb_v11": nearest_neighbors_from_matrix(D_pb_ov_act, labels),
            "nn_sb_v11": nearest_neighbors_from_matrix(D_sb_ov_act, labels),
        },
        "outcome_matched_gpt52_vs_glm5_v11": {
            "n_common_tasks": len(om_tids),
            "act_jsd_v11": round(sqrt_jsd(om_a1, om_a2), 4),
            "trans_jsd_v11": round(sqrt_jsd(om_t1, om_t2), 4),
        },
        "crossed_harness_swebench_v11": crossed_v11,
    }
    (out_dir / "cd_boilerplate_sensitivity_v1_1.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== PARSER v1.1 (`cd` BOILERPLATE STRIPPED) SENSITIVITY RESULTS ===")
    print("PB Disc+Dev v1.1:", json.dumps(result["programbench_disc_dev_v11"], indent=2))
    print("SWE-bench v1.1 shares:", json.dumps(sb_v11_shares, indent=2))
    print("Cross-domain PB<->SB v1.1:", json.dumps({k: v for k, v in result["cross_domain_pb_to_sb_v11"].items() if not k.startswith("nn_")}))
    print("GPT-5.2-high vs GLM-5-high v1.1:", json.dumps(result["outcome_matched_gpt52_vs_glm5_v11"]))
    print("Crossed Model x Harness (SB) v1.1:", json.dumps(crossed_v11))


if __name__ == "__main__":
    main()
