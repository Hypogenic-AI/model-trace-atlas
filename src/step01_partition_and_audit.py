#!/usr/bin/env python3
"""
Step 01: Partition Before Exploration + Passive Structural Schema Audit & Coverage Matrix.

Rules enforced:
- Group related tasks by GitHub org (ProgramBench) or repository (SWE-bench, SWE-rebench).
- Stratify ProgramBench org groups into exact 50% Discovery (100 tasks), 25% Development (50 tasks),
  and 25% Sealed Confirmation (50 tasks) using ONLY design metadata (org, n_tests quartile,
  public config coverage count). Zero peeking at outcomes or trajectories during partitioning.
- Audit all 70 public configurations (30 ProgramBench + 23 SWE-bench Verified + 17 SWE-rebench)
  reading ONLY allowlisted structural keys (no raw text, commands, payloads, or hidden reasoning).
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path.cwd()
SEED = 20261229


def make_programbench_splits() -> dict[str, Any]:
    """Deterministically assign ProgramBench 200 tasks into 50/25/25 org-grouped splits."""
    tasks_path = ROOT / "datasets/samples/programbench_tasks_index.json"
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    assert len(tasks) == 200, f"Expected 200 tasks, got {len(tasks)}"

    # Design-only coverage count: how many of the 30 public trajectory repos contain each task_id
    pb_trajs_dir = ROOT / "datasets/programbench_trajs"
    pb_files = sorted(pb_trajs_dir.glob("*.jsonl.gz"))
    assert len(pb_files) == 30, f"Expected 30 ProgramBench traj files, got {len(pb_files)}"

    # Read task presence from _stats/calls.json (design coverage only, no outcomes!)
    sub_dir = ROOT / "datasets/programbench_submissions/submissions"
    pub_sub_ids = [p.name.replace(".jsonl.gz", "") for p in pb_files]
    task_config_cov = Counter()
    for sid in pub_sub_ids:
        calls_path = sub_dir / sid / "_stats/calls.json"
        if calls_path.exists():
            calls_map = json.loads(calls_path.read_text(encoding="utf-8"))
            for tid in calls_map:
                task_config_cov[tid] += 1

    # Group by org (preserving forks / multi-repo orgs together)
    org_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        t_rec = dict(t)
        t_rec["public_config_coverage"] = int(task_config_cov.get(t["instance_id"], 0))
        t_rec["in_30way_intersection"] = t_rec["public_config_coverage"] == 30
        org_groups[t["org"]].append(t_rec)

    # Sort org groups deterministically and stratify by:
    # (1) full 30-way coverage vs partial, (2) median n_tests quartile
    n_tests_all = [t["n_tests"] for t in tasks]
    q25, q50, q75 = np.quantile(n_tests_all, [0.25, 0.50, 0.75])

    def test_quartile(nt: float) -> int:
        if nt <= q25:
            return 0
        if nt <= q50:
            return 1
        if nt <= q75:
            return 2
        return 3

    rng = random.Random(SEED)
    group_items = []
    for org in sorted(org_groups.keys()):
        members = sorted(org_groups[org], key=lambda x: x["instance_id"])
        med_tests = float(np.median([m["n_tests"] for m in members]))
        all_30 = all(m["in_30way_intersection"] for m in members)
        stratum = (int(all_30), test_quartile(med_tests))
        group_items.append(
            {
                "org": org,
                "size": len(members),
                "stratum": stratum,
                "members": members,
                "n_in_30way": sum(1 for m in members if m["in_30way_intersection"]),
                "tie_break": rng.random(),
            }
        )

    # Sort largest groups first within each stratum so greedy balanced assignment hits exact 100/50/50
    targets = {"discovery": 100, "development": 50, "confirmation": 50}
    target_frac = {"discovery": 0.50, "development": 0.25, "confirmation": 0.25}
    assigned_counts = {"discovery": 0, "development": 0, "confirmation": 0}
    stratum_counts = defaultdict(lambda: {"discovery": 0, "development": 0, "confirmation": 0})
    org_to_split: dict[str, str] = {}

    # Order groups: multi-task orgs first (randomized within size), then singletons shuffled within stratum
    group_items.sort(key=lambda g: (-g["size"], g["stratum"], g["tie_break"]))

    for g in group_items:
        sz = g["size"]
        st = g["stratum"]
        candidates = [sp for sp in ("discovery", "development", "confirmation") if assigned_counts[sp] + sz <= targets[sp]]
        if not candidates:
            candidates = ["discovery", "development", "confirmation"]
        # Score each candidate by deficit in stratum proportion + overall proportion deficit
        def score_sp(sp: str) -> tuple[float, float, float]:
            tot_st = sum(stratum_counts[st].values()) + sz
            st_ratio_err = (stratum_counts[st][sp] + sz) / max(tot_st, 1) - target_frac[sp]
            overall_ratio_err = (assigned_counts[sp] + sz) / 200.0 - target_frac[sp]
            return (st_ratio_err, overall_ratio_err, rng.random())

        best_sp = min(candidates, key=score_sp)
        org_to_split[g["org"]] = best_sp
        assigned_counts[best_sp] += sz
        stratum_counts[st][best_sp] += sz

    assert assigned_counts == targets, f"Split counts mismatch: {assigned_counts}"

    task_to_split = {}
    split_summary = defaultdict(lambda: {"n_tasks": 0, "n_orgs": 0, "n_30way": 0, "median_tests": []})
    for g in group_items:
        sp = org_to_split[g["org"]]
        split_summary[sp]["n_orgs"] += 1
        for m in g["members"]:
            task_to_split[m["instance_id"]] = {
                "split": sp,
                "org": g["org"],
                "repo": m["repo"],
                "n_tests": m["n_tests"],
                "public_config_coverage": m["public_config_coverage"],
                "in_30way_intersection": m["in_30way_intersection"],
            }
            split_summary[sp]["n_tasks"] += 1
            split_summary[sp]["n_30way"] += int(m["in_30way_intersection"])
            split_summary[sp]["median_tests"].append(m["n_tests"])

    summary_clean = {}
    for sp, d in split_summary.items():
        summary_clean[sp] = {
            "n_tasks": d["n_tasks"],
            "n_orgs": d["n_orgs"],
            "n_30way_intersection": d["n_30way"],
            "median_n_tests": float(np.median(d["median_tests"])),
        }

    # Verify zero org leakage across splits
    for org, members in org_groups.items():
        sps = {task_to_split[m["instance_id"]]["split"] for m in members}
        assert len(sps) == 1, f"Org leakage for {org}: {sps}"

    out = {
        "seed": SEED,
        "protocol": "50/25/25 org-grouped stratified partition (design metadata only)",
        "n_total_tasks": 200,
        "n_unique_orgs": len(org_groups),
        "n_multi_task_orgs": sum(1 for v in org_groups.values() if len(v) > 1),
        "summary": summary_clean,
        "tasks": task_to_split,
    }
    return out


def make_swebench_and_swerebench_splits() -> tuple[dict[str, Any], dict[str, Any]]:
    """Create repo-grouped metadata indices for SWE-bench Verified and SWE-rebench Multilingual."""
    sb_tasks = json.loads((ROOT / "datasets/samples/swebench_tasks_index.json").read_text(encoding="utf-8"))
    if isinstance(sb_tasks, dict) and "tasks" in sb_tasks:
        sb_list = sb_tasks["tasks"]
    elif isinstance(sb_tasks, list):
        sb_list = sb_tasks
    else:
        sb_list = []

    repo_counts = Counter()
    sb_map = {}
    for item in sb_list:
        if isinstance(item, str):
            tid = item
            repo = tid.rsplit("-", 1)[0]
        else:
            tid = item["instance_id"]
            repo = item.get("repo", tid.rsplit("-", 1)[0])
        repo_counts[repo] += 1
        sb_map[tid] = {"repo": repo, "role": "cross_domain_and_crossed_harness_transfer"}

    sb_out = {
        "n_total_tasks": len(sb_map),
        "n_unique_repos": len(repo_counts),
        "repo_counts": dict(sorted(repo_counts.items(), key=lambda x: -x[1])),
        "tasks": sb_map,
    }

    # SWE-rebench Multilingual index: shard summary from index.jsonl + task list from first participant's run_0
    idx_path = ROOT / "datasets/swe_rebench_multilingual/index.jsonl"
    sr_participants = Counter()
    shard_rows = []
    with idx_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            shard_rows.append(rec)
            sr_participants[rec["participant_key"]] += int(rec["rows"])

    sr_tasks = {}
    sr_lang = Counter()
    sr_repos = Counter()
    first_shard = ROOT / "datasets/swe_rebench_multilingual" / shard_rows[0]["path"]
    with gzip.open(first_shard, "rt", encoding="utf-8") as gz:
        for line in gz:
            rec = json.loads(line)
            tid = rec["instance_id"]
            lang = rec.get("language", "unknown")
            repo = rec.get("repository") or tid.split("__")[0]
            if tid not in sr_tasks:
                sr_tasks[tid] = {"language": lang, "repository": repo, "role": "repeated_run_noise_floor_and_multilingual_transfer"}
                sr_lang[lang] += 1
                sr_repos[repo] += 1

    sr_out = {
        "n_total_tasks": len(sr_tasks),
        "n_unique_repos": len(sr_repos),
        "language_counts": dict(sr_lang),
        "participant_traj_counts": dict(sorted(sr_participants.items())),
        "tasks": sr_tasks,
    }
    return sb_out, sr_out


def audit_one_programbench(args: tuple[str, set[str], set[str]]) -> dict[str, Any]:
    """Passively audit one ProgramBench submission archive (allowlisted structural keys only)."""
    sid, discovery_ids, common_30_ids = args
    gz_path = ROOT / "datasets/programbench_trajs" / f"{sid}.jsonl.gz"
    sub_dir = ROOT / "datasets/programbench_submissions/submissions" / sid
    manifest = yaml.safe_load((sub_dir / "submission.yaml").read_text(encoding="utf-8"))
    pointer = yaml.safe_load((sub_dir / "pointer.yaml").read_text(encoding="utf-8"))

    stats_dir = sub_dir / "_stats"
    calls_map = json.loads((stats_dir / "calls.json").read_text(encoding="utf-8")) if (stats_dir / "calls.json").exists() else {}
    cost_map = json.loads((stats_dir / "cost.json").read_text(encoding="utf-8")) if (stats_dir / "cost.json").exists() else {}
    tokens_map = json.loads((stats_dir / "tokens.json").read_text(encoding="utf-8")) if (stats_dir / "tokens.json").exists() else {}
    score_exists = (stats_dir / "score.json").exists()

    n_trajs = 0
    seen_ids = set()
    dup_ids = 0
    exit_statuses = Counter()
    traj_formats = Counter()
    schema_types = Counter()
    tool_names = Counter()
    has_usage = 0
    has_cache_tokens = 0
    has_returncode = 0
    has_parallel_batch = 0
    has_visible_prose = 0
    has_hidden_reasoning_field = 0
    local_zero_cost = 0
    local_missing_cost = 0
    api_calls_match = 0
    api_calls_checked = 0
    discovery_pilot_samples = []

    with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            rec = json.loads(line)
            tid = rec["instance_id"]
            if tid in seen_ids:
                dup_ids += 1
                continue
            seen_ids.add(tid)
            n_trajs += 1
            traj = rec["trajectory"]
            traj_formats[str(traj.get("trajectory_format", "unknown"))] += 1
            info = traj.get("info") or {}
            exit_statuses[str(info.get("exit_status", "missing"))] += 1

            mstats = info.get("model_stats") or {}
            icost = mstats.get("instance_cost")
            if icost is None:
                local_missing_cost += 1
            elif float(icost) == 0.0:
                local_zero_cost += 1

            if tid in calls_map and "api_calls" in mstats:
                api_calls_checked += 1
                if int(mstats["api_calls"]) == int(calls_map[tid]):
                    api_calls_match += 1

            # Inspect message structure passively (only on discovery tasks for pilot detail + counts on all)
            msgs = traj.get("messages") or []
            n_resp_obj = 0
            n_asst_role = 0
            n_fc_out = 0
            n_tool_role = 0
            n_user_obs = 0
            saw_usage = False
            saw_cache = False
            saw_rc = False
            saw_batch_gt1 = False
            saw_prose = False
            saw_hidden = False

            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                mtype = m.get("type")
                mobj = m.get("object")
                extra = m.get("extra") if isinstance(m.get("extra"), dict) else {}

                if mobj == "response":
                    n_resp_obj += 1
                    if isinstance(m.get("usage"), dict) or isinstance(extra.get("response"), dict):
                        saw_usage = True
                        u = m.get("usage") or (extra.get("response") or {}).get("usage") or {}
                        if any("cached" in str(k) or "cache" in str(k) for k in u.keys()) or isinstance(u.get("input_tokens_details"), dict):
                            saw_cache = True
                    acts = extra.get("actions")
                    if isinstance(acts, list) and len(acts) > 1:
                        saw_batch_gt1 = True
                    out_items = m.get("output") or []
                    if isinstance(out_items, list):
                        n_fc_here = 0
                        for oi in out_items:
                            if isinstance(oi, dict):
                                ot = oi.get("type")
                                if ot == "function_call":
                                    n_fc_here += 1
                                    tool_names[str(oi.get("name", "unknown"))] += 1
                                elif ot == "reasoning":
                                    saw_hidden = True
                                elif ot == "message":
                                    saw_prose = True
                        if n_fc_here > 1:
                            saw_batch_gt1 = True
                elif mtype == "function_call_output":
                    n_fc_out += 1
                    if "returncode" in extra:
                        saw_rc = True
                elif role == "assistant":
                    n_asst_role += 1
                    if m.get("reasoning_content") is not None:
                        saw_hidden = True
                    tcs = m.get("tool_calls")
                    if isinstance(tcs, list):
                        if len(tcs) > 1:
                            saw_batch_gt1 = True
                        for tc in tcs:
                            if isinstance(tc, dict):
                                fn = tc.get("function") or {}
                                tool_names[str(fn.get("name", tc.get("name", "unknown")))] += 1
                    content = m.get("content")
                    if isinstance(content, str) and content.strip():
                        saw_prose = True
                    elif isinstance(content, list):
                        n_tu = 0
                        for blk in content:
                            if isinstance(blk, dict):
                                bt = blk.get("type")
                                if bt == "thinking":
                                    saw_hidden = True
                                elif bt == "text" and str(blk.get("text", "")).strip():
                                    saw_prose = True
                                elif bt == "tool_use":
                                    n_tu += 1
                                    tool_names[str(blk.get("name", "unknown"))] += 1
                        if n_tu > 1:
                            saw_batch_gt1 = True
                    resp = extra.get("response") if isinstance(extra.get("response"), dict) else {}
                    u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
                    if u:
                        saw_usage = True
                        if any("cache" in str(k) for k in u.keys()) or isinstance(u.get("prompt_tokens_details"), dict):
                            saw_cache = True
                elif role == "tool":
                    n_tool_role += 1
                    if "returncode" in extra:
                        saw_rc = True
                elif role == "user":
                    if "returncode" in extra:
                        n_user_obs += 1
                        saw_rc = True

            if n_resp_obj > 0:
                schema_types["openai_responses"] += 1
            elif n_tool_role > 0:
                schema_types["litellm_chat_tool"] += 1
            elif n_user_obs > 0 or n_asst_role > 0:
                schema_types["anthropic_messages"] += 1
            else:
                schema_types["other_or_empty"] += 1

            has_usage += int(saw_usage)
            has_cache_tokens += int(saw_cache)
            has_returncode += int(saw_rc)
            has_parallel_batch += int(saw_batch_gt1)
            has_visible_prose += int(saw_prose)
            has_hidden_reasoning_field += int(saw_hidden)

            if tid in discovery_ids and len(discovery_pilot_samples) < 3:
                discovery_pilot_samples.append(
                    {
                        "n_messages": len(msgs),
                        "api_calls_info": mstats.get("api_calls"),
                        "n_resp_obj": n_resp_obj,
                        "n_asst_role": n_asst_role,
                        "n_fc_out": n_fc_out,
                        "n_tool_role": n_tool_role,
                        "n_user_obs": n_user_obs,
                        "exit_status": str(info.get("exit_status", "missing")),
                    }
                )

    reg_cost_vals = [v for v in cost_map.values() if v is not None and not (isinstance(v, float) and np.isnan(v))]
    sys_info = manifest.get("system") or {}
    # Extract harness version from submission_id
    parts = sid.split("_")
    harness_ver = parts[1] if len(parts) > 1 else "unknown"
    dominant_schema = schema_types.most_common(1)[0][0] if schema_types else "unknown"

    return {
        "corpus": "ProgramBench",
        "submission_id": sid,
        "model": sys_info.get("model", sid),
        "provider": sys_info.get("provider", "unknown"),
        "agent_harness": sys_info.get("agent", "mini-SWE-agent"),
        "harness_version": harness_ver,
        "pinned_commit": str(pointer.get("commit", ""))[:12],
        "n_tasks_attempted": n_trajs,
        "n_tasks_in_common_panel": len(seen_ids & common_30_ids),
        "duplicate_task_ids": dup_ids,
        "attempts_per_task": 1,
        "completeness_pct": round(100.0 * n_trajs / 200.0, 2),
        "detected_schema_family": dominant_schema,
        "tool_vocabulary": dict(tool_names.most_common(10)),
        "generic_shell_only": set(tool_names.keys()).issubset({"bash", "execute_bash", ""}) or len(tool_names) == 0,
        "outcome_coverage_n": n_trajs if score_exists else 0,
        "api_calls_reconciled_pct": round(100.0 * api_calls_match / max(api_calls_checked, 1), 2),
        "pct_with_usage": round(100.0 * has_usage / max(n_trajs, 1), 1),
        "pct_with_cache_tokens": round(100.0 * has_cache_tokens / max(n_trajs, 1), 1),
        "pct_with_returncode": round(100.0 * has_returncode / max(n_trajs, 1), 1),
        "pct_with_parallel_batch": round(100.0 * has_parallel_batch / max(n_trajs, 1), 1),
        "pct_with_visible_prose": round(100.0 * has_visible_prose / max(n_trajs, 1), 1),
        "pct_with_hidden_reasoning_excluded": round(100.0 * has_hidden_reasoning_field / max(n_trajs, 1), 1),
        "local_zero_cost_n": local_zero_cost,
        "local_missing_cost_n": local_missing_cost,
        "registry_cost_available_n": len(reg_cost_vals),
        "registry_tokens_available_n": len(tokens_map),
        "termination_reasons": dict(exit_statuses.most_common(10)),
        "discovery_pilot_counts": discovery_pilot_samples,
    }


def audit_one_swebench(args: tuple[str, set[str]]) -> dict[str, Any]:
    """Passively audit one SWE-bench Verified submission archive."""
    sid, official_ids = args
    gz_path = ROOT / "datasets/swebench_trajs" / f"{sid}.jsonl.gz"
    eval_dir = ROOT / "datasets/swebench_experiments/evaluation/verified" / sid
    meta = yaml.safe_load((eval_dir / "metadata.yaml").read_text(encoding="utf-8")) if (eval_dir / "metadata.yaml").exists() else {}

    # Load outcomes
    resolved_set = set()
    eval_n = 0
    pid_path = eval_dir / "per_instance_details.json"
    res_path = eval_dir / "results/results.json"
    if pid_path.exists():
        pid_data = json.loads(pid_path.read_text(encoding="utf-8"))
        eval_n = len(pid_data)
        resolved_set = {k for k, v in pid_data.items() if isinstance(v, dict) and v.get("resolved")}
    elif res_path.exists():
        res_data = json.loads(res_path.read_text(encoding="utf-8"))
        resolved_set = set(res_data.get("resolved", []))
        eval_n = 500

    n_valid = 0
    n_non_task_filtered = 0
    dup_ids = 0
    seen_ids = set()
    top_key_sigs = Counter()
    exit_statuses = Counter()
    tool_names = Counter()
    has_returncode = 0
    has_parallel_batch = 0
    has_visible_prose = 0
    has_hidden_reasoning = 0

    with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            rec = json.loads(line)
            tid = str(rec.get("instance_id", ""))
            if "__" not in tid or (official_ids and tid not in official_ids):
                n_non_task_filtered += 1
                continue
            if tid in seen_ids:
                dup_ids += 1
                continue
            seen_ids.add(tid)
            n_valid += 1
            traj = rec.get("trajectory")
            if isinstance(traj, dict):
                tkeys = tuple(sorted(k for k in traj.keys() if k in {"messages", "trajectory", "history", "info", "trajectory_format", "events"}))
                top_key_sigs[str(tkeys)] += 1
                info = traj.get("info") if isinstance(traj.get("info"), dict) else {}
                if info.get("exit_status"):
                    exit_statuses[str(info["exit_status"])] += 1
                elif traj.get("exit_status"):
                    exit_statuses[str(traj["exit_status"])] += 1
                else:
                    exit_statuses["unspecified"] += 1

                # Inspect messages / trajectory / history passively
                msgs = traj.get("messages") or traj.get("history") or []
                steps = traj.get("trajectory") if isinstance(traj.get("trajectory"), list) else []
                saw_rc = False
                saw_batch = False
                saw_prose = False
                saw_hidden = False

                if isinstance(msgs, list) and msgs:
                    for m in msgs:
                        if not isinstance(m, dict):
                            continue
                        extra = m.get("extra") if isinstance(m.get("extra"), dict) else {}
                        if "returncode" in extra:
                            saw_rc = True
                        if m.get("object") == "response":
                            outs = m.get("output") or []
                            fc_n = 0
                            for oi in outs:
                                if isinstance(oi, dict):
                                    if oi.get("type") == "function_call":
                                        fc_n += 1
                                        tool_names[str(oi.get("name", "unknown"))] += 1
                                    elif oi.get("type") == "reasoning":
                                        saw_hidden = True
                                    elif oi.get("type") == "message":
                                        saw_prose = True
                            if fc_n > 1:
                                saw_batch = True
                        elif m.get("role") == "assistant":
                            if m.get("reasoning_content") is not None:
                                saw_hidden = True
                            tcs = m.get("tool_calls") or []
                            if isinstance(tcs, list):
                                if len(tcs) > 1:
                                    saw_batch = True
                                for tc in tcs:
                                    if isinstance(tc, dict):
                                        fn = tc.get("function") or {}
                                        tool_names[str(fn.get("name", tc.get("name", "unknown")))] += 1
                            c = m.get("content")
                            if isinstance(c, str) and c.strip():
                                saw_prose = True
                            elif isinstance(c, list):
                                tu_n = 0
                                for blk in c:
                                    if isinstance(blk, dict):
                                        if blk.get("type") == "thinking":
                                            saw_hidden = True
                                        elif blk.get("type") == "text" and str(blk.get("text", "")).strip():
                                            saw_prose = True
                                        elif blk.get("type") == "tool_use":
                                            tu_n += 1
                                            tool_names[str(blk.get("name", "unknown"))] += 1
                                if tu_n > 1:
                                    saw_batch = True
                        # OpenHands event list inside history
                        if "action" in m and isinstance(m.get("action"), str):
                            tool_names[str(m["action"])] += 1
                            if m.get("message") or (isinstance(m.get("args"), dict) and m["args"].get("thought")):
                                saw_prose = True
                        if "observation" in m and isinstance(m.get("extras"), dict) and "exit_code" in m["extras"]:
                            saw_rc = True
                elif steps:
                    for st in steps:
                        if isinstance(st, dict):
                            if st.get("thought"):
                                saw_prose = True
                            if st.get("action"):
                                head = str(st["action"]).strip().split()[0] if str(st["action"]).strip() else "empty"
                                # Only keep safe tool-like verb token if SWE-agent command
                                if head in {"open", "goto", "scroll_down", "scroll_up", "edit", "create", "submit", "search_dir", "search_file", "find_file", "str_replace_editor", "bash"}:
                                    tool_names[head] += 1
                                else:
                                    tool_names["shell_command"] += 1
                has_returncode += int(saw_rc)
                has_parallel_batch += int(saw_batch)
                has_visible_prose += int(saw_prose)
                has_hidden_reasoning += int(saw_hidden)
            elif isinstance(traj, list):
                top_key_sigs["event_list"] += 1
                exit_statuses["event_list_unlabeled"] += 1
                saw_rc = False
                saw_prose = False
                for ev in traj:
                    if isinstance(ev, dict):
                        if "action" in ev and isinstance(ev["action"], str):
                            tool_names[str(ev["action"])] += 1
                            if ev.get("message") or (isinstance(ev.get("args"), dict) and ev["args"].get("thought")):
                                saw_prose = True
                        if "observation" in ev and isinstance(ev.get("extras"), dict) and "exit_code" in ev["extras"]:
                            saw_rc = True
                has_returncode += int(saw_rc)
                has_visible_prose += int(saw_prose)

    # Infer harness label
    sl = sid.lower()
    if "mini-" in sl:
        harness = "mini-SWE-agent"
    elif "livesweagent" in sl:
        harness = "live-SWE-agent"
    elif "openhands" in sl and "sage" in sl:
        harness = "SAGE-OpenHands"
    elif "sage_bash_only" in sl:
        harness = "SAGE-bash-only"
    elif "openhands" in sl:
        harness = "OpenHands"
    elif "sweagent" in sl:
        harness = "SWE-agent"
    else:
        harness = "other"

    return {
        "corpus": "SWE-bench_Verified",
        "submission_id": sid,
        "model": str(meta.get("name", sid)),
        "agent_harness": harness,
        "n_tasks_attempted": n_valid,
        "non_task_records_filtered": n_non_task_filtered,
        "duplicate_task_ids": dup_ids,
        "attempts_per_task": 1,
        "completeness_pct": round(100.0 * n_valid / 500.0, 2),
        "outcome_coverage_n": eval_n,
        "n_resolved": len(resolved_set),
        "resolve_rate_pct": round(100.0 * len(resolved_set) / max(eval_n, 1), 2),
        "detected_schema_sig": top_key_sigs.most_common(1)[0][0] if top_key_sigs else "unknown",
        "tool_vocabulary": dict(tool_names.most_common(12)),
        "pct_with_returncode": round(100.0 * has_returncode / max(n_valid, 1), 1),
        "pct_with_parallel_batch": round(100.0 * has_parallel_batch / max(n_valid, 1), 1),
        "pct_with_visible_prose": round(100.0 * has_visible_prose / max(n_valid, 1), 1),
        "pct_with_hidden_reasoning_excluded": round(100.0 * has_hidden_reasoning / max(n_valid, 1), 1),
        "termination_reasons": dict(exit_statuses.most_common(10)),
    }


def audit_swerebench() -> list[dict[str, Any]]:
    """Audit SWE-rebench Multilingual via index.jsonl + shard structural counts."""
    idx_path = ROOT / "datasets/swe_rebench_multilingual/index.jsonl"
    by_part = defaultdict(lambda: {"n_trajs": 0, "n_runs": 0, "resolved": 0, "exit": Counter(), "scaffold": "", "model": "", "effort": None, "type": "", "first_shard": ""})
    with idx_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            k = rec["participant_key"]
            d = by_part[k]
            d["n_trajs"] += int(rec["rows"])
            d["n_runs"] += 1
            d["resolved"] += int(rec["resolved"])
            for st, cnt in (rec.get("evaluation_statuses") or {}).items():
                d["exit"][str(st)] += int(cnt)
            if not d["first_shard"]:
                d["first_shard"] = rec["path"]

    tool_by_part = defaultdict(Counter)
    event_types_by_part = defaultdict(Counter)
    for k, d in sorted(by_part.items()):
        shard_path = ROOT / "datasets/swe_rebench_multilingual" / d["first_shard"]
        with gzip.open(shard_path, "rt", encoding="utf-8") as gz:
            for i, line in enumerate(gz):
                rec = json.loads(line)
                if i == 0:
                    p = rec.get("participant") or {}
                    d["scaffold"] = p.get("scaffold", "unknown")
                    d["model"] = p.get("model", k)
                    d["effort"] = p.get("reasoning_effort")
                    d["type"] = p.get("type", "unknown")
                if i >= 25:
                    break
                for ev in rec.get("events") or []:
                    et = str(ev.get("type", "unknown"))
                    event_types_by_part[k][et] += 1
                    if et == "tool_call":
                        tool_by_part[k][str(ev.get("tool", "unknown"))] += 1

    rows = []
    for k in sorted(by_part.keys()):
        d = by_part[k]
        n_tasks = d["n_trajs"] // max(d["n_runs"], 1)
        rows.append(
            {
                "corpus": "SWE-rebench_Multilingual",
                "submission_id": k,
                "model": d["model"],
                "agent_harness": d["scaffold"],
                "participant_type": d["type"],
                "reasoning_effort": d["effort"],
                "n_trajectories": d["n_trajs"],
                "n_unique_tasks": n_tasks,
                "attempts_per_task": d["n_runs"],
                "n_resolved": d["resolved"],
                "resolve_rate_pct": round(100.0 * d["resolved"] / max(d["n_trajs"], 1), 2),
                "tool_vocabulary_sample": dict(tool_by_part[k].most_common(12)),
                "event_types_sample": dict(event_types_by_part[k].most_common(10)),
                "termination_reasons": dict(d["exit"].most_common(8)),
            }
        )
    return rows


def main() -> None:
    (ROOT / "results/splits").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/coverage").mkdir(parents=True, exist_ok=True)

    print("[1/4] Creating reproducible org/repo-grouped splits (design metadata only)...")
    pb_splits = make_programbench_splits()
    sb_splits, sr_splits = make_swebench_and_swerebench_splits()

    (ROOT / "results/splits/programbench_splits.json").write_text(json.dumps(pb_splits, indent=2), encoding="utf-8")
    (ROOT / "results/splits/swebench_splits.json").write_text(json.dumps(sb_splits, indent=2), encoding="utf-8")
    (ROOT / "results/splits/swerebench_splits.json").write_text(json.dumps(sr_splits, indent=2), encoding="utf-8")
    print("ProgramBench split summary:", json.dumps(pb_splits["summary"]))

    discovery_ids = {tid for tid, v in pb_splits["tasks"].items() if v["split"] == "discovery"}
    common_30_ids = {tid for tid, v in pb_splits["tasks"].items() if v["in_30way_intersection"]}
    print(f"Discovery tasks: {len(discovery_ids)}, 30-way common tasks: {len(common_30_ids)}")

    print("[2/4] Auditing all 30 public ProgramBench configurations...")
    pb_files = sorted((ROOT / "datasets/programbench_trajs").glob("*.jsonl.gz"))
    pb_sids = [p.name.replace(".jsonl.gz", "") for p in pb_files]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        pb_rows = list(ex.map(audit_one_programbench, [(sid, discovery_ids, common_30_ids) for sid in pb_sids]))

    print("[3/4] Auditing all 23 SWE-bench Verified configurations...")
    sb_files = sorted((ROOT / "datasets/swebench_trajs").glob("*.jsonl.gz"))
    sb_sids = [p.name.replace(".jsonl.gz", "") for p in sb_files]
    official_sb_ids = set(sb_splits["tasks"].keys())
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        sb_rows = list(ex.map(audit_one_swebench, [(sid, official_sb_ids) for sid in sb_sids]))

    print("[4/4] Auditing all 17 SWE-rebench Multilingual stacks...")
    sr_rows = audit_swerebench()

    # Write CSVs and combined JSON
    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        fields = [k for k in rows[0].keys() if k != "discovery_pilot_counts"]
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                row_clean = {k: (json.dumps(r[k]) if isinstance(r[k], (dict, list)) else r[k]) for k in fields}
                w.writerow(row_clean)

    write_csv(ROOT / "results/coverage/coverage_matrix_programbench.csv", pb_rows)
    write_csv(ROOT / "results/coverage/coverage_matrix_swebench.csv", sb_rows)
    write_csv(ROOT / "results/coverage/coverage_matrix_swerebench.csv", sr_rows)

    combined = {
        "generated_by": "src/step01_partition_and_audit.py",
        "programbench_n_public_configs": len(pb_rows),
        "programbench_n_private_excluded": 18,
        "swebench_n_configs": len(sb_rows),
        "swerebench_n_configs": len(sr_rows),
        "programbench_splits_summary": pb_splits["summary"],
        "programbench": pb_rows,
        "swebench_verified": sb_rows,
        "swerebench_multilingual": sr_rows,
    }
    (ROOT / "results/coverage/coverage_matrix.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    # Print concise audit digest
    print("\n=== COVERAGE AUDIT SUMMARY ===")
    print(f"ProgramBench: {len(pb_rows)} configs audited")
    schema_counts = Counter(r["detected_schema_family"] for r in pb_rows)
    print(f"  Schemas: {dict(schema_counts)}")
    print(f"  API-calls exact reconciliation min/max: {min(r['api_calls_reconciled_pct'] for r in pb_rows)}% / {max(r['api_calls_reconciled_pct'] for r in pb_rows)}%")
    print(f"  Configs with parallel batching (>0% runs): {sum(1 for r in pb_rows if r['pct_with_parallel_batch'] > 0)}")
    print(f"  Configs with excluded hidden reasoning: {sum(1 for r in pb_rows if r['pct_with_hidden_reasoning_excluded'] > 0)}")
    print(f"SWE-bench Verified: {len(sb_rows)} configs audited")
    sb_sigs = Counter(r["detected_schema_sig"] for r in sb_rows)
    print(f"  Schema sigs: {dict(sb_sigs)}")
    print(f"  Non-task records filtered total: {sum(r['non_task_records_filtered'] for r in sb_rows)}")
    print(f"SWE-rebench Multilingual: {len(sr_rows)} stacks audited ({sum(r['n_trajectories'] for r in sr_rows)} trajectories)")


if __name__ == "__main__":
    main()
