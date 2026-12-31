#!/usr/bin/env python3
"""
Step 02: Full Passive Trajectory Parsing, Counter Reconciliation, Outcome Joining & Sanitized Coverage.

Runs on Slurm across 16 CPUs:
1. Parses all 30 public ProgramBench repos (5,955 trajectories), reconciling n_decisions against
   registry `_stats/calls.json`, joining `ignored_tests.json`-filtered continuous scores, cost,
   and provider tokens.
2. Parses all 23 SWE-bench Verified archives (11,355 task trajectories, filtering non-task JSONs),
   joining binary resolve outcomes from `SWE-bench/experiments`.
3. Parses all 17 x 5 SWE-rebench Multilingual stacks (9,435 trajectories), preserving rollout index
   and language metadata.
4. Writes strictly text-free, allowlisted numeric/categorical Parquet + compressed NPZ sequence
   stores into `results/parsed/` plus `results/coverage/parser_reconciliation.json`,
   `results/coverage/exclusions.csv`, `results/coverage/data_dictionary_v1.json`, and a sanitized
   `results/coverage/coverage_matrix_swebench.csv`.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from atlas_parser import ACTIVITIES, ODERINWALE_ATOMS, PARSER_VERSION, parse_trajectory


def _pack_decisions(decisions) -> dict[str, np.ndarray]:
    """Pack DecisionRecords into compact typed numpy arrays (zero text!)."""
    n = len(decisions)
    if n == 0:
        return {
            "act": np.zeros(0, dtype=np.uint8),
            "atom": np.zeros(0, dtype=np.uint8),
            "batch": np.zeros(0, dtype=np.uint16),
            "err": np.zeros(0, dtype=np.int8),
            "chk": np.zeros(0, dtype=np.int8),
            "rev": np.zeros(0, dtype=np.uint8),
            "ptok": np.zeros(0, dtype=np.int32),
            "pbyt": np.zeros(0, dtype=np.int32),
            "stok": np.zeros(0, dtype=np.int32),
            "nq": np.zeros(0, dtype=np.uint16),
            "nunc": np.zeros(0, dtype=np.uint16),
            "sig": np.zeros(0, dtype=np.int32),
            "nmod": np.zeros(0, dtype=np.uint16),
            "nchk": np.zeros(0, dtype=np.uint16),
            "nins": np.zeros(0, dtype=np.uint16),
            "nerr": np.zeros(0, dtype=np.uint16),
        }
    return {
        "act": np.array([d.primary_activity_id for d in decisions], dtype=np.uint8),
        "atom": np.array([d.oderinwale_atom_id for d in decisions], dtype=np.uint8),
        "batch": np.array([min(d.batch_size, 65535) for d in decisions], dtype=np.uint16),
        "err": np.array([d.any_tool_error for d in decisions], dtype=np.int8),
        "chk": np.array([d.check_outcome for d in decisions], dtype=np.int8),
        "rev": np.array([d.revisit_type for d in decisions], dtype=np.uint8),
        "ptok": np.array([d.prose_tokens for d in decisions], dtype=np.int32),
        "pbyt": np.array([d.prose_bytes for d in decisions], dtype=np.int32),
        "stok": np.array([d.stripped_prose_tokens for d in decisions], dtype=np.int32),
        "nq": np.array([min(d.n_questions, 65535) for d in decisions], dtype=np.uint16),
        "nunc": np.array([min(d.n_uncertainty, 65535) for d in decisions], dtype=np.uint16),
        "sig": np.array([d.sig_id for d in decisions], dtype=np.int32),
        "nmod": np.array([min(d.n_modify, 65535) for d in decisions], dtype=np.uint16),
        "nchk": np.array([min(d.n_check, 65535) for d in decisions], dtype=np.uint16),
        "nins": np.array([min(d.n_inspect, 65535) for d in decisions], dtype=np.uint16),
        "nerr": np.array([min(d.n_tool_errors, 65535) for d in decisions], dtype=np.uint16),
    }


def _compute_pb_scores(score_path: Path, ignored_map: dict[str, set[str]]) -> dict[str, float]:
    """Reproduce official ProgramBench ignored-test-filtered per-instance scores."""
    if not score_path.exists():
        return {}
    raw = json.loads(score_path.read_text(encoding="utf-8"))
    out = {}
    for tid, val in raw.items():
        if isinstance(val, dict):
            ign = ignored_map.get(tid, set())
            kept = [bool(passed) for tname, passed in val.items() if tname not in ign]
            out[tid] = float(sum(kept) / len(kept)) if kept else 0.0
        elif val is not None:
            out[tid] = float(val)
    return out


def parse_one_programbench(args: tuple[str, dict[str, str], dict[str, set[str]]]) -> dict[str, Any]:
    sid, split_map, ignored_map = args
    gz_path = ROOT / "datasets/programbench_trajs" / f"{sid}.jsonl.gz"
    sub_dir = ROOT / "datasets/programbench_submissions/submissions" / sid
    manifest = yaml.safe_load((sub_dir / "submission.yaml").read_text(encoding="utf-8"))
    sys_info = manifest.get("system") or {}

    stats_dir = sub_dir / "_stats"
    calls_map = json.loads((stats_dir / "calls.json").read_text(encoding="utf-8")) if (stats_dir / "calls.json").exists() else {}
    cost_map = json.loads((stats_dir / "cost.json").read_text(encoding="utf-8")) if (stats_dir / "cost.json").exists() else {}
    tokens_map = json.loads((stats_dir / "tokens.json").read_text(encoding="utf-8")) if (stats_dir / "tokens.json").exists() else {}
    score_map = _compute_pb_scores(stats_dir / "score.json", ignored_map)

    ep_rows = []
    seq_store: dict[str, np.ndarray] = {}
    seen = set()
    n_exact_dec_match = 0
    n_within1_dec_match = 0
    n_info_match = 0
    n_checked = 0
    dec_diffs = []
    schema_counts = Counter()

    with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            rec = json.loads(line)
            tid = rec["instance_id"]
            if tid in seen:
                continue
            seen.add(tid)
            parsed = parse_trajectory(rec["trajectory"], corpus_hint="programbench")
            schema_counts[parsed["schema_detected"]] += 1

            reg_calls = int(calls_map[tid]) if tid in calls_map and calls_map[tid] is not None else -1
            reg_cost = float(cost_map[tid]) if tid in cost_map and cost_map[tid] is not None and not np.isnan(cost_map[tid]) else np.nan
            reg_tokens = float(tokens_map[tid]) if tid in tokens_map and tokens_map[tid] is not None else np.nan
            score = float(score_map[tid]) if tid in score_map else np.nan

            if reg_calls >= 0:
                n_checked += 1
                diff = parsed["n_decisions"] - reg_calls
                dec_diffs.append(diff)
                if diff == 0:
                    n_exact_dec_match += 1
                if abs(diff) <= 1:
                    n_within1_dec_match += 1
                if parsed["info_api_calls"] == reg_calls:
                    n_info_match += 1

            row = {
                "corpus": "ProgramBench",
                "submission_id": sid,
                "model": sys_info.get("model", sid),
                "provider": sys_info.get("provider", "unknown"),
                "harness": sys_info.get("agent", "mini-SWE-agent"),
                "harness_version": sid.split("_")[1] if "_" in sid else "unknown",
                "instance_id": tid,
                "split": split_map.get(tid, "unknown"),
                "rollout_idx": 0,
                "score": score,
                "resolved": int(score >= 1.0) if not np.isnan(score) else -1,
                "reg_calls": reg_calls,
                "reg_cost": reg_cost,
                "reg_tokens_out": reg_tokens,
                "local_cost": parsed["local_cost"] if parsed["local_cost"] is not None else np.nan,
                "schema_detected": parsed["schema_detected"],
                "exit_status": parsed["exit_status"],
                "term_class": parsed["term_class"],
                "info_api_calls": parsed["info_api_calls"],
                "n_decisions": parsed["n_decisions"],
                "total_tool_calls": parsed["total_tool_calls"],
                "n_dec_with_tools": parsed["n_dec_with_tools"],
                "n_dec_batched": parsed["n_dec_batched"],
                "max_batch_size": parsed["max_batch_size"],
                "mean_batch_per_tool_dec": parsed["mean_batch_per_tool_dec"],
                "n_err_calls": parsed["n_err_calls"],
                "n_err_decs": parsed["n_err_decs"],
                "n_ok_decs": parsed["n_ok_decs"],
                "n_unk_status_decs": parsed["n_unk_status_decs"],
                "n_check_decs": parsed["n_check_decs"],
                "n_check_pass": parsed["n_check_pass"],
                "n_check_fail": parsed["n_check_fail"],
                "first_pass_idx": parsed["first_pass_idx"],
                "post_pass_decisions": parsed["post_pass_decisions"],
                "post_pass_modifies": parsed["post_pass_modifies"],
                "post_pass_regressions": parsed["post_pass_regressions"],
                "n_imm_retry": parsed["n_imm_retry"],
                "n_ret_after_mod": parsed["n_ret_after_mod"],
                "n_ret_after_exp": parsed["n_ret_after_exp"],
                "max_err_streak": parsed["max_err_streak"],
                "n_consec_same_sig_fail": parsed["n_consec_same_sig_fail"],
                "tot_prose_tokens": parsed["tot_prose_tokens"],
                "tot_prose_bytes": parsed["tot_prose_bytes"],
                "tot_stripped_prose_tokens": parsed["tot_stripped_prose_tokens"],
                "tot_questions": parsed["tot_questions"],
                "tot_uncertainty": parsed["tot_uncertainty"],
                "tot_tool_out_bytes": parsed["tot_tool_out_bytes"],
                "provider_tokens_in": parsed["provider_tokens_in"],
                "provider_tokens_out": parsed["provider_tokens_out"],
                "provider_tokens_cached": parsed["provider_tokens_cached"],
            }
            for ai, aname in enumerate(ACTIVITIES):
                row[f"act_{aname}"] = parsed["act_dec_counts"][ai]
            ep_rows.append(row)

            packed = _pack_decisions(parsed["decisions"])
            for k, arr in packed.items():
                seq_store[f"{tid}__{k}"] = arr

    seq_path = ROOT / "results/parsed/programbench_seqs" / f"{sid}.npz"
    seq_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(seq_path, **seq_store)

    return {
        "submission_id": sid,
        "rows": ep_rows,
        "reconcile": {
            "submission_id": sid,
            "n_parsed": len(ep_rows),
            "n_checked_calls": n_checked,
            "info_api_calls_exact_pct": round(100.0 * n_info_match / max(n_checked, 1), 2),
            "parsed_decisions_exact_pct": round(100.0 * n_exact_dec_match / max(n_checked, 1), 2),
            "parsed_decisions_within1_pct": round(100.0 * n_within1_dec_match / max(n_checked, 1), 2),
            "median_dec_minus_reg_calls": float(np.median(dec_diffs)) if dec_diffs else 0.0,
            "schema_counts": dict(schema_counts),
        },
    }


def parse_one_swebench(args: tuple[str, set[str], dict[str, str]]) -> dict[str, Any]:
    sid, official_ids, repo_map = args
    gz_path = ROOT / "datasets/swebench_trajs" / f"{sid}.jsonl.gz"
    eval_dir = ROOT / "datasets/swebench_experiments/evaluation/verified" / sid
    meta = yaml.safe_load((eval_dir / "metadata.yaml").read_text(encoding="utf-8")) if (eval_dir / "metadata.yaml").exists() else {}

    resolved_set = set()
    eval_calls = {}
    eval_cost = {}
    pid_path = eval_dir / "per_instance_details.json"
    res_path = eval_dir / "results/results.json"
    if pid_path.exists():
        pid_data = json.loads(pid_path.read_text(encoding="utf-8"))
        for k, v in pid_data.items():
            if isinstance(v, dict):
                if v.get("resolved"):
                    resolved_set.add(k)
                if v.get("api_calls") is not None:
                    eval_calls[k] = int(v["api_calls"])
                if v.get("cost") is not None:
                    eval_cost[k] = float(v["cost"])
    elif res_path.exists():
        res_data = json.loads(res_path.read_text(encoding="utf-8"))
        resolved_set = set(res_data.get("resolved", []))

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

    ep_rows = []
    seq_store: dict[str, np.ndarray] = {}
    seen = set()
    n_filtered = 0
    schema_counts = Counter()

    with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            rec = json.loads(line)
            tid = str(rec.get("instance_id", ""))
            if "__" not in tid or (official_ids and tid not in official_ids):
                n_filtered += 1
                continue
            if tid in seen:
                continue
            seen.add(tid)
            parsed = parse_trajectory(rec["trajectory"], corpus_hint="swebench")
            schema_counts[parsed["schema_detected"]] += 1

            is_res = int(tid in resolved_set)
            row = {
                "corpus": "SWE-bench_Verified",
                "submission_id": sid,
                "model": str(meta.get("name", sid)),
                "harness": harness,
                "instance_id": tid,
                "repo": repo_map.get(tid, tid.rsplit("-", 1)[0]),
                "rollout_idx": 0,
                "resolved": is_res,
                "reg_calls": eval_calls.get(tid, -1),
                "reg_cost": eval_cost.get(tid, np.nan),
                "local_cost": parsed["local_cost"] if parsed["local_cost"] is not None else np.nan,
                "schema_detected": parsed["schema_detected"],
                "exit_status": parsed["exit_status"],
                "term_class": parsed["term_class"],
                "info_api_calls": parsed["info_api_calls"],
                "n_decisions": parsed["n_decisions"],
                "total_tool_calls": parsed["total_tool_calls"],
                "n_dec_with_tools": parsed["n_dec_with_tools"],
                "n_dec_batched": parsed["n_dec_batched"],
                "max_batch_size": parsed["max_batch_size"],
                "mean_batch_per_tool_dec": parsed["mean_batch_per_tool_dec"],
                "n_err_calls": parsed["n_err_calls"],
                "n_err_decs": parsed["n_err_decs"],
                "n_ok_decs": parsed["n_ok_decs"],
                "n_unk_status_decs": parsed["n_unk_status_decs"],
                "n_check_decs": parsed["n_check_decs"],
                "n_check_pass": parsed["n_check_pass"],
                "n_check_fail": parsed["n_check_fail"],
                "first_pass_idx": parsed["first_pass_idx"],
                "post_pass_decisions": parsed["post_pass_decisions"],
                "post_pass_modifies": parsed["post_pass_modifies"],
                "post_pass_regressions": parsed["post_pass_regressions"],
                "n_imm_retry": parsed["n_imm_retry"],
                "n_ret_after_mod": parsed["n_ret_after_mod"],
                "n_ret_after_exp": parsed["n_ret_after_exp"],
                "max_err_streak": parsed["max_err_streak"],
                "n_consec_same_sig_fail": parsed["n_consec_same_sig_fail"],
                "tot_prose_tokens": parsed["tot_prose_tokens"],
                "tot_prose_bytes": parsed["tot_prose_bytes"],
                "tot_stripped_prose_tokens": parsed["tot_stripped_prose_tokens"],
                "tot_questions": parsed["tot_questions"],
                "tot_uncertainty": parsed["tot_uncertainty"],
                "tot_tool_out_bytes": parsed["tot_tool_out_bytes"],
                "provider_tokens_in": parsed["provider_tokens_in"],
                "provider_tokens_out": parsed["provider_tokens_out"],
                "provider_tokens_cached": parsed["provider_tokens_cached"],
            }
            for ai, aname in enumerate(ACTIVITIES):
                row[f"act_{aname}"] = parsed["act_dec_counts"][ai]
            ep_rows.append(row)

            packed = _pack_decisions(parsed["decisions"])
            for k, arr in packed.items():
                seq_store[f"{tid}__{k}"] = arr

    seq_path = ROOT / "results/parsed/swebench_seqs" / f"{sid}.npz"
    seq_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(seq_path, **seq_store)

    return {
        "submission_id": sid,
        "rows": ep_rows,
        "reconcile": {
            "submission_id": sid,
            "harness": harness,
            "n_parsed": len(ep_rows),
            "n_non_task_filtered": n_filtered,
            "schema_counts": dict(schema_counts),
        },
    }


def parse_one_swerebench_participant(part_key: str) -> dict[str, Any]:
    pdir = ROOT / "datasets/swe_rebench_multilingual/trajectories" / part_key
    shards = sorted(pdir.glob("*.jsonl.gz"))
    ep_rows = []
    seq_store: dict[str, np.ndarray] = {}

    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as gz:
            for line in gz:
                rec = json.loads(line)
                tid = rec["instance_id"]
                p = rec.get("participant") or {}
                run_info = rec.get("run") or {}
                ridx = int(run_info.get("index", 0))
                ev = rec.get("evaluation") or {}
                parsed = parse_trajectory(rec, corpus_hint="swerebench")

                row = {
                    "corpus": "SWE-rebench_Multilingual",
                    "submission_id": part_key,
                    "model": str(p.get("model", part_key)),
                    "harness": str(p.get("scaffold", "unknown")),
                    "participant_type": str(p.get("type", "unknown")),
                    "reasoning_effort": str(p.get("reasoning_effort") or ""),
                    "instance_id": tid,
                    "language": str(rec.get("language", "unknown")),
                    "repo": str(rec.get("repository") or tid.split("__")[0]),
                    "rollout_idx": ridx,
                    "resolved": int(bool(ev.get("resolved", False))),
                    "schema_detected": parsed["schema_detected"],
                    "exit_status": parsed["exit_status"],
                    "term_class": parsed["term_class"],
                    "n_decisions": parsed["n_decisions"],
                    "total_tool_calls": parsed["total_tool_calls"],
                    "n_dec_with_tools": parsed["n_dec_with_tools"],
                    "n_dec_batched": parsed["n_dec_batched"],
                    "max_batch_size": parsed["max_batch_size"],
                    "mean_batch_per_tool_dec": parsed["mean_batch_per_tool_dec"],
                    "n_err_calls": parsed["n_err_calls"],
                    "n_err_decs": parsed["n_err_decs"],
                    "n_ok_decs": parsed["n_ok_decs"],
                    "n_unk_status_decs": parsed["n_unk_status_decs"],
                    "n_check_decs": parsed["n_check_decs"],
                    "n_check_pass": parsed["n_check_pass"],
                    "n_check_fail": parsed["n_check_fail"],
                    "first_pass_idx": parsed["first_pass_idx"],
                    "post_pass_decisions": parsed["post_pass_decisions"],
                    "post_pass_modifies": parsed["post_pass_modifies"],
                    "post_pass_regressions": parsed["post_pass_regressions"],
                    "n_imm_retry": parsed["n_imm_retry"],
                    "n_ret_after_mod": parsed["n_ret_after_mod"],
                    "n_ret_after_exp": parsed["n_ret_after_exp"],
                    "max_err_streak": parsed["max_err_streak"],
                    "n_consec_same_sig_fail": parsed["n_consec_same_sig_fail"],
                    "tot_prose_tokens": parsed["tot_prose_tokens"],
                    "tot_prose_bytes": parsed["tot_prose_bytes"],
                    "tot_stripped_prose_tokens": parsed["tot_stripped_prose_tokens"],
                    "tot_questions": parsed["tot_questions"],
                    "tot_uncertainty": parsed["tot_uncertainty"],
                    "tot_tool_out_bytes": parsed["tot_tool_out_bytes"],
                }
                for ai, aname in enumerate(ACTIVITIES):
                    row[f"act_{aname}"] = parsed["act_dec_counts"][ai]
                ep_rows.append(row)

                packed = _pack_decisions(parsed["decisions"])
                key_prefix = f"{tid}__r{ridx}"
                for k in ("act", "atom", "batch", "err", "chk", "rev", "ptok", "sig"):
                    seq_store[f"{key_prefix}__{k}"] = packed[k]

    seq_path = ROOT / "results/parsed/swerebench_seqs" / f"{part_key}.npz"
    seq_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(seq_path, **seq_store)

    return {"submission_id": part_key, "rows": ep_rows, "n_parsed": len(ep_rows)}


def sanitize_swebench_coverage_csv() -> None:
    """Remove any raw command strings from SWE-bench coverage_matrix_swebench.csv."""
    p = ROOT / "results/coverage/coverage_matrix_swebench.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    # Replace tool_vocabulary with strictly safe allowlisted schema label
    safe_vocab = []
    for _, r in df.iterrows():
        h = str(r["agent_harness"])
        if h == "mini-SWE-agent" or h == "live-SWE-agent" or h == "SAGE-bash-only":
            safe_vocab.append('{"bash": "generic_shell_only"}')
        elif h == "SWE-agent":
            safe_vocab.append('{"aci_tools": ["open","goto","scroll","search","edit","create","submit","shell"]}')
        elif "OpenHands" in h:
            safe_vocab.append('{"openhands_tools": ["terminal/execute_bash","file_editor/str_replace_editor","think","finish"]}')
        else:
            safe_vocab.append('{"shell": "generic"}')
    df["tool_vocabulary"] = safe_vocab
    df.to_csv(p, index=False)


def main() -> None:
    (ROOT / "results/parsed").mkdir(parents=True, exist_ok=True)
    n_workers = min(16, os.cpu_count() or 8)
    print(f"Using {n_workers} parallel workers | Parser version: {PARSER_VERSION}")

    # Load splits & ignored_tests
    pb_splits = json.loads((ROOT / "results/splits/programbench_splits.json").read_text(encoding="utf-8"))
    pb_split_map = {tid: v["split"] for tid, v in pb_splits["tasks"].items()}
    ignored_raw = json.loads((ROOT / "datasets/programbench_submissions/ignored_tests.json").read_text(encoding="utf-8"))
    ignored_map = {k: set(v) for k, v in ignored_raw.items()}

    sb_splits = json.loads((ROOT / "results/splits/swebench_splits.json").read_text(encoding="utf-8"))
    official_sb_ids = set(sb_splits["tasks"].keys())
    sb_repo_map = {tid: v["repo"] for tid, v in sb_splits["tasks"].items()}

    # 1. ProgramBench (30 public configs)
    pb_sids = sorted(p.name.replace(".jsonl.gz", "") for p in (ROOT / "datasets/programbench_trajs").glob("*.jsonl.gz"))
    print(f"[1/3] Parsing {len(pb_sids)} ProgramBench submissions...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        pb_res = list(ex.map(parse_one_programbench, [(sid, pb_split_map, ignored_map) for sid in pb_sids]))

    pb_rows = [r for res in pb_res for r in res["rows"]]
    pb_df = pd.DataFrame(pb_rows)
    pb_df.to_parquet(ROOT / "results/parsed/programbench_episodes.parquet", index=False)
    print(f"  ProgramBench parsed: {len(pb_df)} episodes | mean decisions={pb_df['n_decisions'].mean():.1f}")

    # 2. SWE-bench Verified (23 configs)
    sb_sids = sorted(p.name.replace(".jsonl.gz", "") for p in (ROOT / "datasets/swebench_trajs").glob("*.jsonl.gz"))
    print(f"[2/3] Parsing {len(sb_sids)} SWE-bench Verified submissions...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        sb_res = list(ex.map(parse_one_swebench, [(sid, official_sb_ids, sb_repo_map) for sid in sb_sids]))

    sb_rows = [r for res in sb_res for r in res["rows"]]
    sb_df = pd.DataFrame(sb_rows)
    sb_df.to_parquet(ROOT / "results/parsed/swebench_episodes.parquet", index=False)
    print(f"  SWE-bench Verified parsed: {len(sb_df)} episodes | mean decisions={sb_df['n_decisions'].mean():.1f}")

    # 3. SWE-rebench Multilingual (17 stacks x 5 rollouts)
    sr_parts = sorted(p.name for p in (ROOT / "datasets/swe_rebench_multilingual/trajectories").iterdir() if p.is_dir())
    print(f"[3/3] Parsing {len(sr_parts)} SWE-rebench Multilingual stacks...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        sr_res = list(ex.map(parse_one_swerebench_participant, sr_parts))

    sr_rows = [r for res in sr_res for r in res["rows"]]
    sr_df = pd.DataFrame(sr_rows)
    sr_df.to_parquet(ROOT / "results/parsed/swerebench_episodes.parquet", index=False)
    print(f"  SWE-rebench Multilingual parsed: {len(sr_df)} episodes | mean decisions={sr_df['n_decisions'].mean():.1f}")

    # Save reconciliation report, exclusions table, and versioned data dictionary
    reconcile = {
        "parser_version": PARSER_VERSION,
        "tokenizer": "tiktoken:cl100k_base",
        "activities": list(ACTIVITIES),
        "oderinwale_atoms": list(ODERINWALE_ATOMS),
        "totals": {
            "programbench_episodes": len(pb_df),
            "swebench_episodes": len(sb_df),
            "swerebench_episodes": len(sr_df),
            "total_public_episodes": len(pb_df) + len(sb_df) + len(sr_df),
        },
        "programbench_reconciliation": [r["reconcile"] for r in pb_res],
        "swebench_reconciliation": [r["reconcile"] for r in sb_res],
        "swerebench_counts": {r["submission_id"]: r["n_parsed"] for r in sr_res},
    }
    (ROOT / "results/coverage/parser_reconciliation.json").write_text(json.dumps(reconcile, indent=2), encoding="utf-8")

    exclusions = [
        {"corpus": "ProgramBench", "item": "18 private registry submissions (20260911-20261222)", "n_records": 18, "reason": "Summary _stats only; no public trajectory repositories"},
        {"corpus": "ProgramBench", "item": "34 tasks missing from >=1 of 30 public configs", "n_records": 34, "reason": "Excluded from strict 30-way common-task panel (166 common tasks retained); retained in pairwise/full analyses where noted"},
        {"corpus": "ProgramBench", "item": "20261007_mini-v2.4.6_muse-wonder-full cost field", "n_records": 200, "reason": "Missing registry cost telemetry (NaN); excluded from cost-specific comparisons only (not treated as zero)"},
        {"corpus": "SWE-bench_Verified", "item": "Non-task S3 summary JSON files (preds.json, exit_statuses, etc.)", "n_records": sum(r["reconcile"]["n_non_task_filtered"] for r in sb_res), "reason": "Summary metadata files inside S3 trajs/ prefixes, filtered via official 500 Verified task IDs"},
        {"corpus": "SWE-bench_Verified", "item": "Classic SWE-agent 1-shot history field", "n_records": 1408, "reason": "Contains static few-shot demo prompt; strictly ignored in favor of `trajectory` steps"},
        {"corpus": "All_Corpora", "item": "Hidden reasoning fields (thinking, reasoning, reasoning_content, assistant_analysis)", "n_records": -1, "reason": "Strictly excluded per passive-data and visible-prose policy"},
        {"corpus": "SAI_Incident_Index", "item": "Gated sailabs/sai-incident-index-traces", "n_records": -1, "reason": "Excluded from discovery/training/predictor fitting/general profiling; isolated to separate restricted external safety replication per SCOPE_AMENDMENT_V2.md"},
    ]
    pd.DataFrame(exclusions).to_csv(ROOT / "results/coverage/exclusions.csv", index=False)

    data_dict = {
        "version": PARSER_VERSION,
        "decision_unit": "One assistant model request/turn; unordered parallel tool calls within a single request are aggregated into batch_size and per-activity counts while preserving primary_activity.",
        "activities": {a: i for i, a in enumerate(ACTIVITIES)},
        "oderinwale_atoms": {a: i for i, a in enumerate(ODERINWALE_ATOMS)},
        "revisit_types": {0: "first_visit", 1: "immediate_retry (same opaque sig as t-1)", 2: "return_after_modify (seen before with intervening modify)", 3: "return_after_explore (seen before without intervening modify)"},
        "tool_error_codes": {1: "explicit nonzero returncode or documented tool error", 0: "explicit zero returncode / ok", -1: "missing or unknown telemetry"},
        "check_outcomes": {1: "explicit passing test/verification check", -1: "explicit failing test/verification check", 0: "not a check or unknown"},
        "prose_accounting": "Pinned tiktoken cl100k_base over permitted visible assistant prose ONLY (hidden reasoning excluded); UTF-8 bytes and template-stripped counts stored separately; provider token/cost usage stored separately with -1/NaN for missing telemetry.",
        "generic_shell_limitation": "mini-SWE-agent, live-SWE-agent, and SAGE-bash-only expose a single generic bash tool; activity labels are derived conservatively from shell command heads only, and tool-schema-only observables (decisions, batch size, return status, prose tokens) are analyzed alongside.",
    }
    (ROOT / "results/coverage/data_dictionary_v1.json").write_text(json.dumps(data_dict, indent=2), encoding="utf-8")

    # Sanitize SWE-bench coverage CSV and regenerate coverage_matrix.json without raw command strings
    sanitize_swebench_coverage_csv()
    cov_json_path = ROOT / "results/coverage/coverage_matrix.json"
    if cov_json_path.exists():
        cj = json.loads(cov_json_path.read_text(encoding="utf-8"))
        for row in cj.get("swebench_verified", []):
            h = row.get("agent_harness", "")
            if h == "SWE-agent":
                row["tool_vocabulary"] = {"aci_tools": ["open", "goto", "scroll", "search", "edit", "create", "submit", "shell"]}
        cov_json_path.write_text(json.dumps(cj, indent=2), encoding="utf-8")

    # Print reconciliation digest
    pb_exact = [r["reconcile"]["parsed_decisions_exact_pct"] for r in pb_res]
    pb_w1 = [r["reconcile"]["parsed_decisions_within1_pct"] for r in pb_res]
    print(f"\n=== PARSER RECONCILIATION SUMMARY ===")
    print(f"ProgramBench n_decisions vs registry calls.json: exact median={np.median(pb_exact):.1f}%, within-1 median={np.median(pb_w1):.1f}%, min within-1={np.min(pb_w1):.1f}%")
    for r in pb_res:
        rc = r["reconcile"]
        if rc["parsed_decisions_within1_pct"] < 98.0:
            print(f"  DISCREPANCY: {rc['submission_id']} exact={rc['parsed_decisions_exact_pct']}% within1={rc['parsed_decisions_within1_pct']}% med_diff={rc['median_dec_minus_reg_calls']}")
    print(f"Total episodes parsed across 3 public corpora: {reconcile['totals']['total_public_episodes']}")


if __name__ == "__main__":
    main()
