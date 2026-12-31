#!/usr/bin/env python3
"""
Synthetic Fixture Unit Tests for `src/atlas_parser.py`.

Validates:
1. OpenAI Responses API with parallel tool batching, hidden `reasoning` exclusion, and `returncode`.
2. Anthropic Messages API with `thinking` exclusion, `tool_result`, `<returncode>`, and cache usage.
3. LiteLLM ChatCompletions with `reasoning_content` exclusion and `role="tool"`.
4. SWE-bench mini-v1 fenced ```bash``` + `<returncode>` + check pass/fail precedence.
5. Classic SWE-agent 1-shot `history` exclusion (counts ONLY `trajectory` steps).
6. OpenHands 2025 bracket-tagged alternating Action/[tool] schema (avoids double-counting).
7. SWE-rebench normalized events with `assistant_analysis` exclusion and `tool_call_id` pairing.
8. Within-run revisit typing (first_visit, immediate_retry, return_after_modify, return_after_explore).
9. Post-passing-check continuation and regression tracking.
10. Zero raw text / command / secret leakage in serialized outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atlas_parser import ACT_TO_ID, parse_trajectory


def test_openai_responses_parallel_batch_and_reasoning_exclusion():
    secret_reasoning = "SECRET_HIDDEN_REASONING_SHOULD_NEVER_BE_COUNTED " * 50
    traj = {
        "info": {"exit_status": "Submitted", "model_stats": {"api_calls": 2, "instance_cost": 0.12}},
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "object": "response",
                "output": [
                    {"type": "reasoning", "summary": [{"text": secret_reasoning}]},
                    {"type": "message", "content": [{"type": "output_text", "text": "Let me check two files? Maybe."}]},
                    {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": json.dumps({"command": "cat a.rs"})},
                    {"type": "function_call", "call_id": "c2", "name": "bash", "arguments": json.dumps({"command": "grep foo src/main.rs"})},
                ],
                "usage": {"input_tokens": 1000, "output_tokens": 200, "input_tokens_details": {"cached_tokens": 400}},
            },
            {"type": "function_call_output", "call_id": "c1", "output": "ok", "extra": {"returncode": 0}},
            {"type": "function_call_output", "call_id": "c2", "output": "not found", "extra": {"returncode": 1}},
            {
                "object": "response",
                "output": [
                    {"type": "function_call", "call_id": "c3", "name": "bash", "arguments": json.dumps({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})},
                ],
                "usage": {"input_tokens": 1500, "output_tokens": 50},
            },
            {"type": "function_call_output", "call_id": "c3", "output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "extra": {"returncode": 0}},
        ],
    }
    res = parse_trajectory(traj)
    assert res["schema_detected"] == "openai_responses"
    assert res["n_decisions"] == 2
    assert res["total_tool_calls"] == 3
    assert res["n_dec_batched"] == 1
    assert res["max_batch_size"] == 2
    assert res["n_err_calls"] == 1
    assert res["n_err_decs"] == 1
    assert res["provider_tokens_in"] == 2500
    assert res["provider_tokens_cached"] == 400
    # Hidden reasoning must NOT inflate prose tokens!
    assert 0 < res["tot_prose_tokens"] < 20
    assert res["tot_questions"] == 1
    assert res["tot_uncertainty"] >= 1
    assert res["term_class"] == "normal_submit"


def test_anthropic_messages_thinking_excluded_and_returncode_extracted():
    traj = {
        "info": {"exit_status": "Submitted", "model_stats": {"api_calls": 2, "instance_cost": 0.5}},
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "HIDDEN_THINKING_TOKEN " * 100},
                    {"type": "text", "text": "Running tests now."},
                    {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "cargo test"}},
                ],
                "extra": {"response": {"usage": {"input_tokens": 500, "output_tokens": 80, "cache_read_input_tokens": 300}}},
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "<returncode>101</returncode>\ntest result: FAILED. 0 passed; 2 failed"}],
                "extra": {"observations": [{"returncode": 101}]},
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t2", "name": "bash", "input": {"command": "cargo test"}},
                ],
                "extra": {"response": {"usage": {"input_tokens": 600, "output_tokens": 40, "cache_read_input_tokens": 400}}},
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "<returncode>0</returncode>\ntest result: ok. 2 passed; 0 failed"}],
                "extra": {"observations": [{"returncode": 0}]},
            },
        ],
    }
    res = parse_trajectory(traj)
    assert res["schema_detected"] == "anthropic_messages"
    assert res["n_decisions"] == 2
    assert res["tot_prose_tokens"] < 15  # thinking block completely excluded
    assert res["n_check_decs"] == 2
    assert res["n_check_fail"] == 1
    assert res["n_check_pass"] == 1
    assert res["n_imm_retry"] == 1  # second cargo test is immediate retry!
    assert res["first_pass_idx"] == 1
    assert res["post_pass_decisions"] == 0
    assert res["provider_tokens_cached"] == 700


def test_litellm_reasoning_content_excluded_and_revisit_types():
    traj = {
        "info": {"exit_status": "TimeExceeded", "model_stats": {"api_calls": 5, "instance_cost": 0.0}},
        "messages": [
            # d0: pytest (fail) -> first_visit (0)
            {"role": "assistant", "content": "Check tests", "reasoning_content": "SECRET " * 80,
             "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "pytest tests/test_a.py"})}}]},
            {"role": "tool", "content": "1 failed", "extra": {"returncode": 1}},
            # d1: pytest (fail) -> immediate_retry (1)
            {"role": "assistant", "content": None,
             "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "pytest tests/test_a.py"})}}]},
            {"role": "tool", "content": "1 failed", "extra": {"returncode": 1}},
            # d2: cat file -> inspect (0)
            {"role": "assistant", "content": "Read file",
             "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "cat src/a.py"})}}]},
            {"role": "tool", "content": "code", "extra": {"returncode": 0}},
            # d3: pytest (pass!) -> return_after_explore (3) because NO modify between d1 and d3!
            {"role": "assistant", "content": "Recheck",
             "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "pytest tests/test_a.py"})}}]},
            {"role": "tool", "content": "3 passed", "extra": {"returncode": 0}},
            # d4: sed -i edit -> modify (0), then d5 pytest (fail) -> return_after_modify (2) & post-pass regression!
            {"role": "assistant", "content": "Edit",
             "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "sed -i 's/a/b/' src/a.py"})}}]},
            {"role": "tool", "content": "", "extra": {"returncode": 0}},
            {"role": "assistant", "content": "Verify again",
             "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "pytest tests/test_a.py"})}}]},
            {"role": "tool", "content": "1 failed", "extra": {"returncode": 1}},
        ],
    }
    res = parse_trajectory(traj)
    assert res["n_decisions"] == 6
    assert res["tot_prose_tokens"] < 25  # reasoning_content excluded
    assert res["term_class"] == "budget_censored"
    rtypes = [d.revisit_type for d in res["decisions"]]
    assert rtypes == [0, 1, 0, 3, 0, 2], f"Unexpected revisit types: {rtypes}"
    assert res["first_pass_idx"] == 3
    assert res["post_pass_decisions"] == 2
    assert res["post_pass_modifies"] == 1
    assert res["post_pass_regressions"] == 1
    assert res["n_consec_same_sig_fail"] == 1
    assert res["max_err_streak"] == 2


def test_sweagent_classic_excludes_oneshot_history():
    traj = {
        "info": {"exit_status": "submitted"},
        "history": [
            {"role": "assistant", "content": "DEMO edit marshmallow/fields.py"},
            {"role": "assistant", "content": "DEMO submit"},
            {"role": "assistant", "content": "DEMO extra"},
        ],
        "trajectory": [
            {"thought": "Inspect repo", "action": "find_file foo.py src", "observation": "src/foo.py"},
            {"thought": "Edit file", "action": "edit 10:12\nx = 1\nend_of_edit", "observation": "File updated"},
            {"thought": "Done", "action": "submit", "observation": "Submitted"},
        ],
    }
    res = parse_trajectory(traj)
    assert res["schema_detected"] == "sweagent_classic"
    assert res["n_decisions"] == 3
    assert [d.primary_activity_id for d in res["decisions"]] == [
        ACT_TO_ID["inspect"],
        ACT_TO_ID["modify"],
        ACT_TO_ID["finish"],
    ]


def test_openhands_bracket_does_not_double_count():
    traj = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "issue"},
        {"role": "assistant", "content": "Action: unknown\n<command>pytest tests/</command>"},
        {"role": "assistant", "content": "[terminal]\nexit code: 0\n5 passed"},
        {"role": "assistant", "content": "Action: unknown\nview src/a.py"},
        {"role": "assistant", "content": "[file_editor]\ncontents"},
        {"role": "assistant", "content": "Action: unknown\ndone"},
        {"role": "assistant", "content": "[finish]\nok"},
    ]
    res = parse_trajectory(traj)
    assert res["schema_detected"] == "openhands_bracket"
    assert res["n_decisions"] == 3  # NOT 6!
    assert [d.primary_activity_id for d in res["decisions"]] == [
        ACT_TO_ID["check"],
        ACT_TO_ID["inspect"],
        ACT_TO_ID["finish"],
    ]
    assert res["n_check_pass"] == 1


def test_swerebench_events_excludes_analysis_and_pairs_ids():
    traj = {
        "evaluation": {"resolved": True, "status": "resolved", "agent_exit_status": "submitted"},
        "events": [
            {"seq": 0, "type": "prompt", "messages": []},
            {"seq": 1, "type": "assistant_analysis", "content": "HIDDEN_ANALYSIS " * 100},
            {"seq": 2, "type": "assistant_message", "content": "Checking code."},
            {"seq": 3, "type": "tool_call", "tool": "Read", "tool_call_id": "id1", "input": {"file_path": "a.go"}},
            {"seq": 4, "type": "tool_call", "tool": "Grep", "tool_call_id": "id2", "input": {"pattern": "foo"}},
            {"seq": 5, "type": "tool_result", "tool_call_id": "id1", "exit_code": 0, "content": "file body"},
            {"seq": 6, "type": "tool_result", "tool_call_id": "id2", "exit_code": 1, "content": ""},
            {"seq": 7, "type": "final_message", "content": "Fixed."},
        ],
    }
    res = parse_trajectory(traj, corpus_hint="swerebench")
    assert res["schema_detected"] == "swerebench_events"
    assert res["n_decisions"] == 2
    assert res["decisions"][0].batch_size == 2
    assert res["decisions"][0].n_tool_errors == 1
    assert res["tot_prose_tokens"] < 15  # assistant_analysis excluded!
    assert res["decisions"][1].primary_activity_id == ACT_TO_ID["finish"]


def test_zero_raw_text_in_serialized_output():
    sentinel = "UNIQUE_RAW_PAYLOAD_TOKEN_XYZ_999"
    traj = {
        "info": {"exit_status": "Submitted"},
        "messages": [
            {"role": "assistant", "content": f"Thinking about {sentinel}\n```bash\ncat {sentinel}.py\n```"},
            {"role": "user", "content": f"<returncode>0</returncode>\n{sentinel}"},
        ],
    }
    res = parse_trajectory(traj)
    # Serialize everything except dataclass objects (converted to __dict__)
    payload = {k: ([d.__dict__ for d in v] if k == "decisions" else v) for k, v in res.items()}
    dumped = json.dumps(payload)
    assert sentinel not in dumped, "Raw trace text leaked into parsed output!"
