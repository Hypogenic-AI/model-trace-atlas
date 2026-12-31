#!/usr/bin/env python3
"""
Unified Passive Allowlisted Trajectory Parser for The Model Trace Atlas.

Safety & Measurement Contract:
- Strictly passive: treats all traces as inert, untrusted data; NEVER executes commands or
  evaluates embedded strings.
- Strictly allowlisted: explicitly skips hidden reasoning (`thinking`, `redacted_thinking`,
  `reasoning`, `reasoning_content`, `assistant_analysis`).
- Zero text retention: returns ONLY numeric/categorical episode summaries and decision-level
  integer/float arrays. Within-run revisit equality uses ephemeral in-memory signature IDs
  (`0, 1, 2, ...`) whose strings are immediately discarded and never serialized.
- Preserves unordered parallel tool batches per assistant decision (`batch_size`, per-batch
  activity bitmask/counts, primary decision activity).
- Uses pinned `tiktoken` (`cl100k_base`) for visible assistant prose tokens + UTF-8 bytes as
  a robustness check, plus template-stripped prose counts and safe local linguistic counters.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import tiktoken

# ---------------------------------------------------------------------------
# Canonical Taxonomies (Versioned: parser_v1.0)
# ---------------------------------------------------------------------------
PARSER_VERSION = "v1.0"

ACTIVITIES = (
    "inspect",      # 0: read/view/search/list files & repo
    "modify",       # 1: edit/create/delete/patch/write files
    "check",        # 2: explicit test runners, linters, diff/verify, binary checks
    "build_env",    # 3: compile, build, install packages, environment inspection
    "git_vcs",      # 4: git status/diff/log/commit/checkout
    "finish",       # 5: explicit submit/finish completion marker
    "prose_only",   # 6: assistant turn with visible prose and 0 tool calls
    "other",        # 7: recognized tool/command outside above categories
    "unknown",      # 8: unparseable/missing/empty action
)
ACT_TO_ID = {a: i for i, a in enumerate(ACTIVITIES)}

# Oderinwale (2026) exact 10-atom alphabet for baseline BPE procedural fingerprints
ODERINWALE_ATOMS = (
    "search_repo",  # 0
    "read_file",    # 1
    "edit",         # 2
    "create_file",  # 3
    "delete_file",  # 4
    "run_test",     # 5
    "submit",       # 6
    "think",        # 7
    "error",        # 8
    "other",        # 9
)
ATOM_TO_ID = {a: i for i, a in enumerate(ODERINWALE_ATOMS)}

# Priority when collapsing a parallel multi-tool batch into one primary decision activity
BATCH_PRIORITY = {
    "finish": 0,
    "modify": 1,
    "check": 2,
    "build_env": 3,
    "git_vcs": 4,
    "inspect": 5,
    "other": 6,
    "unknown": 7,
    "prose_only": 8,
}

# Pinned tokenizer (lazy singleton per worker process)
_ENC = None


def get_tokenizer():
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("cl100k_base")
    return _ENC


# ---------------------------------------------------------------------------
# Safe Local Linguistic & Template-Stripping Counters (Zero Text Retained)
# ---------------------------------------------------------------------------
_RE_FENCED_BLOCK = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_RE_XML_BLOCK = re.compile(r"<(?:function|tool_call|execute_bash|command|parameter)[^>]*>[\s\S]*?</[^>]+>", re.IGNORECASE)
_RE_TEMPLATE_PREFIX = re.compile(r"(?m)^\s*(?:THOUGHT|ACTION|OBSERVATION|Running command|Reading file|Editing file)\s*:\s*")
_RE_UNCERTAINTY = re.compile(
    r"\b(?:maybe|perhaps|might|unsure|not sure|unclear|seems|probably|possibly|"
    r"unexpected|weird|strange|wonder|assuming|likely|unlikely|hypothetically|"
    r"double[- ]check|let me check|let's check|verify if|check whether)\b",
    re.IGNORECASE,
)


def compute_prose_stats(visible_texts: list[str]) -> dict[str, int]:
    """Compute pinned-tokenizer counts, bytes, template-stripped counts, and safe markers."""
    raw = "\n".join(t for t in visible_texts if t and t.strip()).strip()
    if not raw:
        return {
            "prose_tokens": 0,
            "prose_bytes": 0,
            "stripped_prose_tokens": 0,
            "stripped_prose_bytes": 0,
            "n_questions": 0,
            "n_uncertainty": 0,
        }
    enc = get_tokenizer()
    raw_bytes = len(raw.encode("utf-8", errors="replace"))
    raw_toks = len(enc.encode(raw, disallowed_special=()))

    stripped = _RE_FENCED_BLOCK.sub(" ", raw)
    stripped = _RE_XML_BLOCK.sub(" ", stripped)
    stripped = _RE_TEMPLATE_PREFIX.sub("", stripped).strip()
    if stripped:
        st_bytes = len(stripped.encode("utf-8", errors="replace"))
        st_toks = len(enc.encode(stripped, disallowed_special=()))
        n_q = stripped.count("?")
        n_unc = len(_RE_UNCERTAINTY.findall(stripped))
    else:
        st_bytes = 0
        st_toks = 0
        n_q = 0
        n_unc = 0

    return {
        "prose_tokens": raw_toks,
        "prose_bytes": raw_bytes,
        "stripped_prose_tokens": st_toks,
        "stripped_prose_bytes": st_bytes,
        "n_questions": n_q,
        "n_uncertainty": n_unc,
    }


# ---------------------------------------------------------------------------
# Deterministic Command & Tool Classification (Modeled on ProgramBench + Codebook)
# ---------------------------------------------------------------------------
_RE_RC_TAG = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>", re.IGNORECASE)
_RE_EXIT_CODE = re.compile(r"(?:exit[_\s]+code|return[_\s]+code|exited with status)\s*[:=]?\s*(-?\d+)", re.IGNORECASE)
_RE_BASH_FENCE = re.compile(r"```(?:bash|sh|shell)?\s*\n([\s\S]*?)```", re.IGNORECASE)

# Explicit strong test failure/pass regexes (following Badertdinov codebook precedence)
_RE_TEST_FAIL_STRONG = re.compile(
    r"(?:test result:\s*FAILED|---\s*FAIL:|FAIL\t|===\s*[1-9]\d*\s+failed|"
    r"\b[1-9]\d*\s+failed\b|AssertionError|FAILED\s*\(|error:\s*test failed|"
    r"Tests run:.*Failures:\s*[1-9]|Tests run:.*Errors:\s*[1-9]|"
    r"Traceback \(most recent call last\))",
    re.IGNORECASE,
)
_RE_TEST_PASS_STRONG = re.compile(
    r"(?:test result:\s*ok|===\s*\d+\s+passed|\b\d+\s+passed\b|All tests passed|"
    r"---\s*PASS:|PASS\nok\s+\S+|\bOK\s*\(tests=|\bRan\s+\d+\s+tests?.*\nOK\b|"
    r"Failures:\s*0,\s*Errors:\s*0)",
    re.IGNORECASE,
)

# Command head/pattern classification sets
_INSPECT_READ_CMDS = {"cat", "head", "tail", "nl", "less", "more", "bat", "xxd", "hexdump", "od", "strings", "wc", "file", "stat", "readlink", "realpath"}
_INSPECT_SEARCH_CMDS = {"grep", "egrep", "fgrep", "rg", "ag", "ack", "find", "fd", "ls", "ll", "dir", "tree", "du", "locate"}
_MODIFY_CMDS = {"tee", "mv", "cp", "rm", "rmdir", "mkdir", "touch", "chmod", "chown", "ln", "patch", "truncate", "dd"}
_BUILD_CMDS = {"make", "cmake", "ninja", "meson", "gcc", "g++", "cc", "c++", "clang", "clang++", "rustc", "javac", "mvn", "./mvnw", "gradle", "./gradlew", "pip", "pip3", "uv", "conda", "npm", "yarn", "pnpm", "apt", "apt-get", "dpkg", "pkg-config", "ld", "ar", "autoconf", "automake", "./configure", "which", "whereis", "type", "env", "printenv", "uname", "nproc", "lscpu", "pwd", "cd", "export", "ulimit"}
_TEST_CMDS = {"pytest", "py.test", "nosetests", "tox", "nox", "ctest", "jest", "vitest", "mocha", "rspec", "phpunit", "diff", "cmp", "colordiff", "ruff", "flake8", "mypy", "pylint", "shellcheck", "valgrind"}


def _first_cmd_segments(cmd: str) -> list[str]:
    """Split a shell command conservatively on newlines / && / ; / || ignoring comments."""
    if not cmd or not cmd.strip():
        return []
    segs = []
    for line in cmd.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # Avoid splitting inside heredoc bodies (just take the header line)
        if "<<" in s:
            segs.append(s)
            break
        for part in re.split(r"\s*(?:&&|\|\||;)\s*", s):
            p = part.strip()
            if p:
                segs.append(p)
        if len(segs) >= 12:
            break
    return segs


def _extract_cmd_head(seg: str) -> tuple[str, str]:
    """Strip leading env assignments (FOO=bar) and return (head_token, rest)."""
    tokens = seg.split()
    i = 0
    while i < len(tokens) and ("=" in tokens[i] and not tokens[i].startswith("-")):
        i += 1
    if i < len(tokens) and tokens[i] in {"timeout", "time", "env", "sudo", "nohup", "nice"}:
        i += 1
        while i < len(tokens) and (tokens[i].startswith("-") or tokens[i].isdigit() or re.match(r"^\d+[smhd]$", tokens[i])):
            i += 1
    if i >= len(tokens):
        return "", ""
    head = tokens[i].strip("\"'").split("/")[-1]
    rest = " ".join(tokens[i + 1 :])
    return head.lower(), rest


def classify_shell_command(cmd: str) -> tuple[str, str, bool, str]:
    """
    Deterministically classify a shell command into:
      (atlas_activity, oderinwale_atom, is_check_cmd, ephemeral_sig_key)
    ephemeral_sig_key is NEVER written to disk; only mapped to per-run integer IDs.
    """
    if not cmd or not cmd.strip():
        return "unknown", "other", False, "unknown:empty"

    c_low = cmd.lower()
    if "complete_task_and_submit_final_output" in c_low or re.search(r"\bsubmit\b", c_low.strip()) and len(cmd.strip()) < 40:
        return "finish", "submit", False, "finish:submit"

    segs = _first_cmd_segments(cmd)
    if not segs:
        return "unknown", "other", False, "unknown:comment"

    found_acts: list[str] = []
    found_atoms: list[str] = []
    is_check = False
    sig_parts: list[str] = []

    # Check whole-command file-write patterns (heredocs, redirects, sed -i, python file writes)
    has_redirect_write = bool(re.search(r"(?:^|[^0-9&])>>?\s*[^&\s/]|<<\s*['\"]?[A-Za-z_]", cmd))
    has_non_devnull_redirect = has_redirect_write and not bool(re.match(r"^[^><]*>\s*/dev/null\s*$", cmd.strip()))
    has_py_write = bool(re.search(r"open\([^)]*['\"][wa]['\"]|\.write_text\(|\.write_bytes\(", cmd))

    for seg in segs:
        head, rest = _extract_cmd_head(seg)
        if not head:
            continue
        rest_low = rest.lower()
        # Normalize target token (basename only) for ephemeral signature equality
        target_tok = ""
        for tok in rest.split():
            if not tok.startswith("-") and ("/" in tok or "." in tok):
                target_tok = tok.strip("\"'").split("/")[-1][:32]
                break

        if head == "git":
            sub = rest_low.split()[0] if rest_low.split() else ""
            found_acts.append("git_vcs")
            found_atoms.append("edit" if sub in {"apply", "checkout", "reset", "commit", "add", "rm", "mv"} else "read_file")
            sig_parts.append(f"git:{sub}:{target_tok}")
        elif head in _TEST_CMDS:
            found_acts.append("check")
            found_atoms.append("run_test")
            is_check = True
            sig_parts.append(f"check:{head}:{target_tok}")
        elif head == "cargo":
            sub = rest_low.split()[0] if rest_low.split() else ""
            if sub in {"test", "bench", "clippy"}:
                found_acts.append("check")
                found_atoms.append("run_test")
                is_check = True
                sig_parts.append(f"check:cargo_{sub}:{target_tok}")
            else:
                found_acts.append("build_env")
                found_atoms.append("other")
                sig_parts.append(f"build:cargo_{sub}")
        elif head == "go":
            sub = rest_low.split()[0] if rest_low.split() else ""
            if sub in {"test", "vet"}:
                found_acts.append("check")
                found_atoms.append("run_test")
                is_check = True
                sig_parts.append(f"check:go_{sub}:{target_tok}")
            else:
                found_acts.append("build_env")
                found_atoms.append("other")
                sig_parts.append(f"build:go_{sub}")
        elif head in {"make", "mvn", "mvnw", "gradle", "gradlew", "npm", "yarn", "pnpm"}:
            if re.search(r"\b(?:test|check|verify|lint)\b", rest_low):
                found_acts.append("check")
                found_atoms.append("run_test")
                is_check = True
                sig_parts.append(f"check:{head}:test")
            else:
                found_acts.append("build_env")
                found_atoms.append("other")
                sig_parts.append(f"build:{head}")
        elif head in {"python", "python3", "py"}:
            if re.search(r"\b(?:pytest|unittest|test_|run_tests|verify|check_)\b", rest_low):
                found_acts.append("check")
                found_atoms.append("run_test")
                is_check = True
                sig_parts.append(f"check:python:{target_tok}")
            elif has_py_write or has_non_devnull_redirect:
                found_acts.append("modify")
                found_atoms.append("edit")
                sig_parts.append(f"modify:python:{target_tok}")
            else:
                found_acts.append("other")
                found_atoms.append("other")
                sig_parts.append(f"other:python:{target_tok}")
        elif head == "sed":
            if re.search(r"(?:^|\s)-i\b", rest_low):
                found_acts.append("modify")
                found_atoms.append("edit")
                sig_parts.append(f"modify:sed:{target_tok}")
            else:
                found_acts.append("inspect")
                found_atoms.append("read_file")
                sig_parts.append(f"inspect:sed:{target_tok}")
        elif head == "rm":
            found_acts.append("modify")
            found_atoms.append("delete_file")
            sig_parts.append(f"modify:rm:{target_tok}")
        elif head in _MODIFY_CMDS:
            found_acts.append("modify")
            found_atoms.append("create_file" if head in {"touch", "mkdir", "tee"} else "edit")
            sig_parts.append(f"modify:{head}:{target_tok}")
        elif head in _INSPECT_SEARCH_CMDS:
            found_acts.append("inspect")
            found_atoms.append("search_repo")
            sig_parts.append(f"inspect:{head}:{target_tok}")
        elif head in _INSPECT_READ_CMDS:
            if head == "cat" and (has_non_devnull_redirect or "<<" in seg):
                found_acts.append("modify")
                found_atoms.append("create_file")
                sig_parts.append(f"modify:cat:{target_tok}")
            else:
                found_acts.append("inspect")
                found_atoms.append("read_file")
                sig_parts.append(f"inspect:{head}:{target_tok}")
        elif head in _BUILD_CMDS:
            found_acts.append("build_env")
            found_atoms.append("other")
            sig_parts.append(f"build:{head}:{target_tok}")
        elif head in {"echo", "printf"}:
            if has_non_devnull_redirect:
                found_acts.append("modify")
                found_atoms.append("edit")
                sig_parts.append(f"modify:{head}:{target_tok}")
            else:
                found_acts.append("other")
                found_atoms.append("other")
                sig_parts.append(f"other:{head}")
        elif head in {"bash", "sh"}:
            if re.search(r"\b(?:test|verify|check)\b", rest_low):
                found_acts.append("check")
                found_atoms.append("run_test")
                is_check = True
                sig_parts.append(f"check:{head}:{target_tok}")
            elif has_non_devnull_redirect:
                found_acts.append("modify")
                found_atoms.append("edit")
                sig_parts.append(f"modify:{head}:{target_tok}")
            else:
                found_acts.append("other")
                found_atoms.append("other")
                sig_parts.append(f"other:{head}:{target_tok}")
        else:
            # Binary invocation (e.g., ./target/release/tool, /usr/local/bin/tool --help)
            if seg.startswith("./") or seg.startswith("/usr/local/bin/") or seg.startswith("/bin/") or "target/" in seg:
                if "--help" in rest_low or "--version" in rest_low or "-h" in rest_low.split():
                    found_acts.append("inspect")
                    found_atoms.append("read_file")
                    sig_parts.append(f"inspect:bin:{head}")
                else:
                    found_acts.append("check")
                    found_atoms.append("run_test")
                    is_check = True
                    sig_parts.append(f"check:bin:{head}")
            elif has_non_devnull_redirect or has_py_write:
                found_acts.append("modify")
                found_atoms.append("edit")
                sig_parts.append(f"modify:{head}:{target_tok}")
            else:
                found_acts.append("other")
                found_atoms.append("other")
                sig_parts.append(f"other:{head}:{target_tok}")

    if not found_acts:
        return "unknown", "other", False, "unknown:nohead"

    # Choose primary activity by deterministic priority (modify > check > build > git > inspect > other)
    # Note: if explicit check command appeared alongside build (e.g. `cargo build && cargo test`), check wins over build!
    # If modify appeared alongside check (e.g. `cat > f && pytest`), modify wins as primary while is_check stays True.
    primary_act = min(found_acts, key=lambda a: BATCH_PRIORITY.get(a, 99))
    # Corresponding Oderinwale atom
    if primary_act == "finish":
        atom = "submit"
    elif primary_act == "modify":
        atom = next((x for x in found_atoms if x in {"edit", "create_file", "delete_file"}), "edit")
    elif primary_act == "check":
        atom = "run_test"
    elif primary_act == "inspect":
        atom = next((x for x in found_atoms if x in {"search_repo", "read_file"}), "read_file")
    else:
        atom = found_atoms[0]

    sig_key = "|".join(sig_parts[:4])
    return primary_act, atom, is_check, sig_key


def classify_tool_call(tool_name: str, args: Any) -> tuple[str, str, bool, str]:
    """Classify a structured or shell tool call into (activity, oderinwale_atom, is_check, sig_key)."""
    tn = (tool_name or "").strip().lower()
    args_dict = args if isinstance(args, dict) else {}
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                args_dict = parsed
        except Exception:
            pass

    # Generic shell tools -> classify command payload passively
    if tn in {"bash", "execute_bash", "bash_terminal", "shell", "terminal", "run_command", "exec_command", "shell_command", "cmd"}:
        cmd = (
            args_dict.get("command")
            or args_dict.get("cmd")
            or args_dict.get("script")
            or (args if isinstance(args, str) else "")
        )
        return classify_shell_command(str(cmd))

    # Structured editor tools (OpenHands, Claude Code, Cursor, SWE-agent)
    if tn in {"str_replace_editor", "file_editor", "str_replace_based_edit_tool"}:
        sub = str(args_dict.get("command", "")).lower()
        path = str(args_dict.get("path", "")).split("/")[-1][:32]
        if sub == "view":
            return "inspect", "read_file", False, f"inspect:editor_view:{path}"
        if sub == "create":
            return "modify", "create_file", False, f"modify:editor_create:{path}"
        return "modify", "edit", False, f"modify:editor_{sub or 'edit'}:{path}"

    if tn in {"read", "read_file", "view", "open", "goto", "scroll_down", "scroll_up", "cat_file"}:
        path = str(args_dict.get("file_path") or args_dict.get("path") or "").split("/")[-1][:32]
        return "inspect", "read_file", False, f"inspect:{tn}:{path}"

    if tn in {"grep", "glob", "ls", "list_files", "search_dir", "search_file", "find_file", "search", "ripgrep", "find"}:
        path = str(args_dict.get("path") or args_dict.get("pattern") or "")[:24]
        return "inspect", "search_repo", False, f"inspect:{tn}:{path}"

    if tn in {"edit", "edit_file", "replace", "replace_in_file", "multiedit", "apply_patch", "patch", "file_change"}:
        path = str(args_dict.get("file_path") or args_dict.get("path") or "").split("/")[-1][:32]
        return "modify", "edit", False, f"modify:{tn}:{path}"

    if tn in {"write", "write_file", "create", "create_file"}:
        path = str(args_dict.get("file_path") or args_dict.get("path") or "").split("/")[-1][:32]
        return "modify", "create_file", False, f"modify:{tn}:{path}"

    if tn in {"delete", "delete_file", "remove_file"}:
        path = str(args_dict.get("file_path") or args_dict.get("path") or "").split("/")[-1][:32]
        return "modify", "delete_file", False, f"modify:{tn}:{path}"

    if tn in {"readlints", "lint", "run_test", "test"}:
        return "check", "run_test", True, f"check:{tn}"

    if tn in {"finish", "submit", "final_message", "complete"}:
        return "finish", "submit", False, f"finish:{tn}"

    if tn in {"think", "task_tracker", "updatetodos", "todo", "plan"}:
        return "other", "think", False, f"other:{tn}"

    if not tn:
        return "unknown", "other", False, "unknown:notool"

    # Fallback: if tool_name itself looks like a shell command (e.g. classic SWE-agent action string)
    return classify_shell_command(tool_name)


def parse_returncode_and_check(
    rc_explicit: int | None,
    obs_text: str,
    is_check: bool,
    status_str: str | None = None,
) -> tuple[int, int]:
    """
    Return (tool_error_code, check_outcome):
      tool_error_code: 1 = explicit error / nonzero rc, 0 = explicit ok / rc 0, -1 = missing/unknown
      check_outcome:   1 = explicit passing check, -1 = explicit failing check, 0 = not check or unknown
    """
    rc = rc_explicit
    if rc is None and obs_text:
        m = _RE_RC_TAG.search(obs_text)
        if m:
            try:
                rc = int(m.group(1))
            except ValueError:
                rc = None
        else:
            m2 = _RE_EXIT_CODE.search(obs_text)
            if m2:
                try:
                    rc = int(m2.group(1))
                except ValueError:
                    rc = None

    if rc is not None:
        tool_err = 1 if rc != 0 else 0
    elif status_str is not None:
        sl = status_str.lower()
        if sl in {"error", "failed", "failure", "timeout", "rejected"}:
            tool_err = 1
        elif sl in {"ok", "success", "succeeded", "completed"}:
            tool_err = 0
        else:
            tool_err = -1
    else:
        tool_err = -1

    check_out = 0
    if is_check:
        has_fail = bool(_RE_TEST_FAIL_STRONG.search(obs_text)) if obs_text else False
        has_pass = bool(_RE_TEST_PASS_STRONG.search(obs_text)) if obs_text else False
        if tool_err == 1 or has_fail:
            check_out = -1
        elif has_pass or tool_err == 0:
            check_out = 1
        else:
            check_out = 0

    return tool_err, check_out


# ---------------------------------------------------------------------------
# Decision Record & Episode Builder
# ---------------------------------------------------------------------------
@dataclass
class DecisionRecord:
    decision_idx: int
    primary_activity_id: int
    oderinwale_atom_id: int
    batch_size: int
    n_inspect: int = 0
    n_modify: int = 0
    n_check: int = 0
    n_build: int = 0
    n_git: int = 0
    n_finish: int = 0
    n_other: int = 0
    n_unknown: int = 0
    n_tool_errors: int = 0
    n_tool_ok: int = 0
    n_tool_unknown_status: int = 0
    any_tool_error: int = -1       # 1=error, 0=all ok, -1=unknown/no tool
    check_outcome: int = 0         # 1=pass, -1=fail, 0=none/unknown
    prose_tokens: int = 0
    prose_bytes: int = 0
    stripped_prose_tokens: int = 0
    n_questions: int = 0
    n_uncertainty: int = 0
    tool_output_bytes: int = 0
    tokens_in: int = -1            # -1 = missing telemetry
    tokens_out: int = -1
    tokens_cached: int = -1
    sig_id: int = -1               # opaque within-run integer ID (no text retained!)
    revisit_type: int = 0          # 0=first_visit, 1=immediate_retry, 2=return_after_modify, 3=return_after_explore


def _finalize_revisit_types(decisions: list[DecisionRecord]) -> None:
    """Assign revisit_type (0=first, 1=immediate_retry, 2=return_after_modify, 3=return_after_explore)."""
    last_seen: dict[int, int] = {}
    mod_prefix_sum = [0] * (len(decisions) + 1)
    for i, d in enumerate(decisions):
        mod_prefix_sum[i + 1] = mod_prefix_sum[i] + int(d.n_modify > 0 or d.primary_activity_id == ACT_TO_ID["modify"])

    for i, d in enumerate(decisions):
        sid = d.sig_id
        if sid < 0:
            d.revisit_type = 0
            continue
        if sid not in last_seen:
            d.revisit_type = 0
        else:
            prev_i = last_seen[sid]
            if prev_i == i - 1:
                d.revisit_type = 1  # immediate retry
            else:
                n_mods_between = mod_prefix_sum[i] - mod_prefix_sum[prev_i + 1]
                d.revisit_type = 2 if n_mods_between > 0 else 3
        last_seen[sid] = i


def _extract_usage_fields(usage: dict[str, Any] | None) -> tuple[int, int, int]:
    """Return (tokens_in, tokens_out, tokens_cached), using -1 for missing telemetry."""
    if not isinstance(usage, dict) or not usage:
        return -1, -1, -1
    tin = usage.get("input_tokens")
    if tin is None:
        tin = usage.get("prompt_tokens")
    tout = usage.get("output_tokens")
    if tout is None:
        tout = usage.get("completion_tokens")

    tcached = -1
    if "cache_read_input_tokens" in usage and usage["cache_read_input_tokens"] is not None:
        tcached = int(usage["cache_read_input_tokens"])
    elif isinstance(usage.get("input_tokens_details"), dict) and usage["input_tokens_details"].get("cached_tokens") is not None:
        tcached = int(usage["input_tokens_details"]["cached_tokens"])
    elif isinstance(usage.get("prompt_tokens_details"), dict) and usage["prompt_tokens_details"].get("cached_tokens") is not None:
        tcached = int(usage["prompt_tokens_details"]["cached_tokens"])

    return (
        int(tin) if tin is not None else -1,
        int(tout) if tout is not None else -1,
        tcached,
    )


def _build_decision(
    idx: int,
    calls: list[tuple[str, str, bool, str]],
    results: list[tuple[int | None, str, str | None]],
    visible_texts: list[str],
    usage_tuple: tuple[int, int, int],
    sig_vocab: dict[str, int],
) -> DecisionRecord:
    """Assemble one DecisionRecord from its calls, paired results, visible prose, and usage."""
    pstats = compute_prose_stats(visible_texts)
    tin, tout, tcached = usage_tuple

    if not calls:
        # Prose-only decision (0 tool calls)
        return DecisionRecord(
            decision_idx=idx,
            primary_activity_id=ACT_TO_ID["prose_only"],
            oderinwale_atom_id=ATOM_TO_ID["think"] if pstats["prose_tokens"] > 0 else ATOM_TO_ID["other"],
            batch_size=0,
            any_tool_error=-1,
            check_outcome=0,
            prose_tokens=pstats["prose_tokens"],
            prose_bytes=pstats["prose_bytes"],
            stripped_prose_tokens=pstats["stripped_prose_tokens"],
            n_questions=pstats["n_questions"],
            n_uncertainty=pstats["n_uncertainty"],
            tool_output_bytes=0,
            tokens_in=tin,
            tokens_out=tout,
            tokens_cached=tcached,
            sig_id=-1,
        )

    act_counts = Counter()
    atoms = []
    sigs = []
    n_err = 0
    n_ok = 0
    n_unk = 0
    check_outs = []
    obs_bytes = 0

    for j, (act, atom, is_chk, skey) in enumerate(calls):
        act_counts[act] += 1
        atoms.append(atom)
        sigs.append(skey)
        if j < len(results):
            rc_exp, obs_txt, st_str = results[j]
            obs_bytes += len(obs_txt.encode("utf-8", errors="replace")) if obs_txt else 0
            terr, cout = parse_returncode_and_check(rc_exp, obs_txt, is_chk, st_str)
        else:
            terr, cout = -1, 0
        if terr == 1:
            n_err += 1
        elif terr == 0:
            n_ok += 1
        else:
            n_unk += 1
        if cout != 0:
            check_outs.append(cout)

    primary_act = min(act_counts.keys(), key=lambda a: BATCH_PRIORITY.get(a, 99))
    # Map primary atom (if any tool error and Oderinwale error atom desired, keep functional atom on decision
    # and emit error separately in atom sequence during BPE encoding if needed; here store functional primary atom)
    primary_atom = atoms[0]
    for act_i, atom_i, _, _ in calls:
        if act_i == primary_act:
            primary_atom = atom_i
            break

    if n_err > 0:
        any_err = 1
    elif n_ok > 0 and n_unk == 0:
        any_err = 0
    elif n_ok > 0:
        any_err = 0
    else:
        any_err = -1

    # Check outcome: fail takes precedence over pass within same batch
    if -1 in check_outs:
        chk_final = -1
    elif 1 in check_outs:
        chk_final = 1
    else:
        chk_final = 0

    # Opaque within-run signature ID for unordered batch (sorted signatures)
    batch_sig_key = "||".join(sorted(sigs)[:4])
    if batch_sig_key not in sig_vocab:
        sig_vocab[batch_sig_key] = len(sig_vocab)
    sid = sig_vocab[batch_sig_key]

    return DecisionRecord(
        decision_idx=idx,
        primary_activity_id=ACT_TO_ID[primary_act],
        oderinwale_atom_id=ATOM_TO_ID[primary_atom],
        batch_size=len(calls),
        n_inspect=act_counts["inspect"],
        n_modify=act_counts["modify"],
        n_check=act_counts["check"],
        n_build=act_counts["build_env"],
        n_git=act_counts["git_vcs"],
        n_finish=act_counts["finish"],
        n_other=act_counts["other"],
        n_unknown=act_counts["unknown"],
        n_tool_errors=n_err,
        n_tool_ok=n_ok,
        n_tool_unknown_status=n_unk,
        any_tool_error=any_err,
        check_outcome=chk_final,
        prose_tokens=pstats["prose_tokens"],
        prose_bytes=pstats["prose_bytes"],
        stripped_prose_tokens=pstats["stripped_prose_tokens"],
        n_questions=pstats["n_questions"],
        n_uncertainty=pstats["n_uncertainty"],
        tool_output_bytes=obs_bytes,
        tokens_in=tin,
        tokens_out=tout,
        tokens_cached=tcached,
        sig_id=sid,
    )


# ---------------------------------------------------------------------------
# Schema-Specific Passive Parsers
# ---------------------------------------------------------------------------
def _parse_mini_swe_messages(msgs: list[dict[str, Any]]) -> tuple[list[DecisionRecord], str]:
    """
    Parse all mini-SWE-agent / live-SWE-agent / SAGE-bash-only message trajectories:
      - OpenAI Responses API (`object == 'response'` + `type == 'function_call_output'`)
      - Anthropic Messages API (`role == 'assistant'` list blocks excl. `thinking`, + `role == 'user'` `tool_result`)
      - LiteLLM ChatCompletions (`role == 'assistant'` `tool_calls` excl. `reasoning_content`, + `role == 'tool'`)
      - mini-v1.x / live-SWE-agent fenced bash (`role == 'assistant'` str with ```bash``` + `role == 'user'` `<returncode>`)
      - OpenHands CodeAct 2.1 (`role == 'assistant'` `tool_calls` + `role == 'tool'`)
    """
    decisions: list[DecisionRecord] = []
    sig_vocab: dict[str, int] = {}
    schema_tag = "unknown"

    i = 0
    n = len(msgs)
    while i < n:
        m = msgs[i]
        if not isinstance(m, dict):
            i += 1
            continue

        role = m.get("role")
        mobj = m.get("object")
        extra = m.get("extra") if isinstance(m.get("extra"), dict) else {}

        # Case 1: OpenAI Responses API
        if mobj == "response":
            schema_tag = "openai_responses"
            visible_texts: list[str] = []
            calls: list[tuple[str, str, bool, str]] = []
            call_ids: list[str] = []

            for oi in m.get("output") or []:
                if not isinstance(oi, dict):
                    continue
                ot = oi.get("type")
                if ot == "reasoning":
                    continue  # STRICTLY EXCLUDE HIDDEN REASONING
                elif ot == "message":
                    for blk in oi.get("content") or []:
                        if isinstance(blk, dict) and blk.get("type") in {"output_text", "text"}:
                            visible_texts.append(str(blk.get("text", "")))
                elif ot == "function_call":
                    tname = str(oi.get("name", "bash"))
                    targs = oi.get("arguments", "")
                    calls.append(classify_tool_call(tname, targs))
                    call_ids.append(str(oi.get("call_id", "")))

            # Fallback to extra.actions if output had no function_call entries
            if not calls and isinstance(extra.get("actions"), list):
                for a in extra["actions"]:
                    if isinstance(a, dict) and "command" in a:
                        calls.append(classify_shell_command(str(a["command"])))

            usage = m.get("usage") or ((extra.get("response") or {}).get("usage") if isinstance(extra.get("response"), dict) else None)
            usage_t = _extract_usage_fields(usage)

            # Collect subsequent function_call_output observations until next assistant/response
            results: list[tuple[int | None, str, str | None]] = []
            j = i + 1
            while j < n:
                nxt = msgs[j]
                if not isinstance(nxt, dict):
                    j += 1
                    continue
                if nxt.get("object") == "response" or nxt.get("role") == "assistant":
                    break
                if nxt.get("type") == "function_call_output":
                    ne = nxt.get("extra") if isinstance(nxt.get("extra"), dict) else {}
                    rc = ne.get("returncode")
                    rc_int = int(rc) if rc is not None else None
                    out_s = str(nxt.get("output", ""))
                    results.append((rc_int, out_s, None))
                j += 1

            decisions.append(_build_decision(len(decisions), calls, results, visible_texts, usage_t, sig_vocab))
            i = j
            continue

        # Case 2: Assistant role (Anthropic, LiteLLM, mini-v1 fenced, OpenHands 2.1, SAGE)
        if role == "assistant":
            visible_texts = []
            calls = []
            content = m.get("content")
            tcs = m.get("tool_calls")

            # STRICTLY IGNORE m.get("reasoning_content") and thinking blocks!
            if isinstance(tcs, list) and tcs:
                schema_tag = "litellm_or_tool_calls"
                if isinstance(content, str) and content.strip():
                    visible_texts.append(content)
                elif isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") == "text":
                            visible_texts.append(str(blk.get("text", "")))
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    tname = str(fn.get("name") or tc.get("name") or "bash")
                    targs = fn.get("arguments", tc.get("arguments", ""))
                    calls.append(classify_tool_call(tname, targs))
            elif isinstance(content, list):
                schema_tag = "anthropic_messages"
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt in {"thinking", "redacted_thinking"}:
                        continue  # STRICTLY EXCLUDE HIDDEN REASONING
                    elif bt == "text":
                        visible_texts.append(str(blk.get("text", "")))
                    elif bt == "tool_use":
                        tname = str(blk.get("name", "bash"))
                        targs = blk.get("input", {})
                        calls.append(classify_tool_call(tname, targs))
            elif isinstance(content, str):
                # mini-v1 fenced bash OR SAGE-OpenHands OR prose-only
                bash_blocks = _RE_BASH_FENCE.findall(content)
                if bash_blocks:
                    schema_tag = "mini_v1_fenced"
                    for bcmd in bash_blocks:
                        calls.append(classify_shell_command(bcmd))
                    visible_texts.append(content)
                elif "Running command:" in content or "Reading file:" in content or "Editing file:" in content:
                    schema_tag = "sage_openhands"
                    visible_texts.append(content)
                    for line in content.splitlines():
                        ls = line.strip()
                        if ls.startswith("Running command:"):
                            calls.append(classify_shell_command(ls[len("Running command:"):].strip()))
                        elif ls.startswith("Reading file:") or ls.startswith("Viewing file:"):
                            calls.append(("inspect", "read_file", False, "inspect:sage_read"))
                        elif ls.startswith("Editing file:") or ls.startswith("Writing file:") or ls.startswith("Creating file:"):
                            calls.append(("modify", "edit", False, "modify:sage_edit"))
                else:
                    # Check extra.actions fallback
                    if isinstance(extra.get("actions"), list) and extra["actions"]:
                        schema_tag = "litellm_extra_actions"
                        for a in extra["actions"]:
                            if isinstance(a, dict) and "command" in a:
                                calls.append(classify_shell_command(str(a["command"])))
                    elif schema_tag == "unknown":
                        schema_tag = "prose_or_unstructured"
                    visible_texts.append(content)
            else:
                if isinstance(extra.get("actions"), list) and extra["actions"]:
                    schema_tag = "litellm_extra_actions"
                    for a in extra["actions"]:
                        if isinstance(a, dict) and "command" in a:
                            calls.append(classify_shell_command(str(a["command"])))

            resp = extra.get("response") if isinstance(extra.get("response"), dict) else {}
            usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else m.get("usage")
            usage_t = _extract_usage_fields(usage)

            # Collect subsequent tool/user observations until next assistant/response
            results = []
            j = i + 1
            while j < n:
                nxt = msgs[j]
                if not isinstance(nxt, dict):
                    j += 1
                    continue
                if nxt.get("role") == "assistant" or nxt.get("object") == "response":
                    break
                nrole = nxt.get("role")
                ne = nxt.get("extra") if isinstance(nxt.get("extra"), dict) else {}
                if nrole == "tool":
                    rc = ne.get("returncode")
                    rc_int = int(rc) if rc is not None else None
                    nc = nxt.get("content")
                    if isinstance(nc, list):
                        obs_s = "\n".join(str(b.get("text", "")) for b in nc if isinstance(b, dict))
                    else:
                        obs_s = str(nc or "")
                    results.append((rc_int, obs_s, None))
                elif nrole == "user":
                    # Anthropic tool_result blocks or mini-v1 user observation
                    nc = nxt.get("content")
                    obs_list = ne.get("observations") if isinstance(ne.get("observations"), list) else []
                    if isinstance(nc, list):
                        tr_idx = 0
                        for blk in nc:
                            if isinstance(blk, dict) and blk.get("type") == "tool_result":
                                rc_int = None
                                if tr_idx < len(obs_list) and isinstance(obs_list[tr_idx], dict) and obs_list[tr_idx].get("returncode") is not None:
                                    rc_int = int(obs_list[tr_idx]["returncode"])
                                bc = blk.get("content")
                                if isinstance(bc, list):
                                    obs_s = "\n".join(str(x.get("text", "")) for x in bc if isinstance(x, dict))
                                else:
                                    obs_s = str(bc or "")
                                st_str = "error" if blk.get("is_error") else None
                                results.append((rc_int, obs_s, st_str))
                                tr_idx += 1
                    elif isinstance(nc, str):
                        rc = ne.get("returncode")
                        rc_int = int(rc) if rc is not None else None
                        results.append((rc_int, nc, None))
                j += 1

            decisions.append(_build_decision(len(decisions), calls, results, visible_texts, usage_t, sig_vocab))
            i = j
            continue

        i += 1

    _finalize_revisit_types(decisions)
    return decisions, schema_tag


def _parse_openhands_bracket_list(msgs: list[dict[str, Any]]) -> tuple[list[DecisionRecord], str]:
    """Parse OpenHands 2025 flattened Action:/[tool_tag] assistant-alternating lists."""
    decisions: list[DecisionRecord] = []
    sig_vocab: dict[str, int] = {}

    i = 0
    n = len(msgs)
    while i < n:
        m = msgs[i]
        if not isinstance(m, dict) or m.get("role") != "assistant":
            i += 1
            continue
        c = str(m.get("content", ""))
        if c.startswith("Action:"):
            # Look ahead to observation message starting with [tool_tag]
            tool_tag = "unknown"
            obs_text = ""
            j = i + 1
            if j < n and isinstance(msgs[j], dict) and msgs[j].get("role") == "assistant":
                nxt_c = str(msgs[j].get("content", ""))
                mb = re.match(r"^\[([a-zA-Z0-9_\-]+)\]", nxt_c)
                if mb:
                    tool_tag = mb.group(1).lower()
                    obs_text = nxt_c
                    j += 1

            # Extract action body after first line or classify by bracket tag
            body = c[len("Action:"):].strip()
            if tool_tag == "terminal":
                # Try extracting command from body or obs_text
                cmd_m = re.search(r"<command>([\s\S]*?)</command>", body)
                if cmd_m:
                    call = classify_shell_command(cmd_m.group(1))
                else:
                    call = classify_shell_command(body)
            elif tool_tag == "file_editor":
                if re.search(r"\b(?:view|read)\b", body.lower()):
                    call = ("inspect", "read_file", False, "inspect:oh_file_editor_view")
                elif re.search(r"\bcreate\b", body.lower()):
                    call = ("modify", "create_file", False, "modify:oh_file_editor_create")
                else:
                    call = ("modify", "edit", False, "modify:oh_file_editor_edit")
            elif tool_tag == "finish":
                call = ("finish", "submit", False, "finish:oh_finish")
            elif tool_tag in {"think", "task_tracker"}:
                call = ("other", "think", False, f"other:oh_{tool_tag}")
            else:
                call = classify_tool_call(tool_tag, body)

            decisions.append(
                _build_decision(
                    len(decisions),
                    [call],
                    [(None, obs_text, None)],
                    [c],
                    (-1, -1, -1),
                    sig_vocab,
                )
            )
            i = j
            continue
        i += 1

    _finalize_revisit_types(decisions)
    return decisions, "openhands_bracket"


def _parse_sweagent_classic(traj_steps: list[dict[str, Any]]) -> tuple[list[DecisionRecord], str]:
    """Parse classic SWE-agent `trajectory` list (STRICTLY ignoring 1-shot `history`!)."""
    decisions: list[DecisionRecord] = []
    sig_vocab: dict[str, int] = {}

    for st in traj_steps:
        if not isinstance(st, dict):
            continue
        thought = str(st.get("thought") or "")
        action = str(st.get("action") or "").strip()
        obs = str(st.get("observation") or "")
        if not action and not thought:
            continue

        head = action.split()[0].lower() if action else ""
        if head in {"open", "goto", "scroll_down", "scroll_up"}:
            target = action.split()[1].split("/")[-1][:32] if len(action.split()) > 1 else ""
            call = ("inspect", "read_file", False, f"inspect:{head}:{target}")
        elif head in {"search_dir", "search_file", "find_file"}:
            call = ("inspect", "search_repo", False, f"inspect:{head}")
        elif head == "edit":
            call = ("modify", "edit", False, "modify:sweagent_edit")
        elif head == "create":
            target = action.split()[1].split("/")[-1][:32] if len(action.split()) > 1 else ""
            call = ("modify", "create_file", False, f"modify:create:{target}")
        elif head == "submit":
            call = ("finish", "submit", False, "finish:submit")
        elif head in {"exit_cost", "exit_context", "exit_format"}:
            call = ("other", "other", False, f"other:{head}")
        else:
            call = classify_shell_command(action)

        # Classic SWE-agent doesn't emit numeric returncode; check explicit failure markers in obs
        st_str = None
        if obs:
            ol = obs.lower()
            if "traceback (most recent call last)" in ol or "command not found" in ol or "error:" in ol[:200] or "syntaxerror" in ol:
                st_str = "error"
            else:
                st_str = "ok"

        decisions.append(
            _build_decision(
                len(decisions),
                [call],
                [(None, obs, st_str)],
                [thought],
                (-1, -1, -1),
                sig_vocab,
            )
        )

    _finalize_revisit_types(decisions)
    return decisions, "sweagent_classic"


def _parse_swerebench_events(events: list[dict[str, Any]]) -> tuple[list[DecisionRecord], str]:
    """
    Parse SWE-rebench Multilingual normalized event stream (`schema 1.1.0`).
    STRICTLY skips `assistant_analysis` (hidden/thinking analysis).
    Groups contiguous `assistant_message` + `tool_call`/`file_change`/`agent_step` into decisions,
    pairing `tool_result` by `tool_call_id` (or sequential fallback).
    """
    decisions: list[DecisionRecord] = []
    sig_vocab: dict[str, int] = {}

    # Index tool_results by tool_call_id for exact pairing
    res_by_id: dict[str, dict[str, Any]] = {}
    for ev in events:
        if isinstance(ev, dict) and ev.get("type") == "tool_result" and ev.get("tool_call_id"):
            res_by_id[str(ev["tool_call_id"])] = ev

    cur_texts: list[str] = []
    cur_calls: list[tuple[str, str, bool, str]] = []
    cur_results: list[tuple[int | None, str, str | None]] = []

    def flush():
        nonlocal cur_texts, cur_calls, cur_results
        if cur_calls or cur_texts:
            decisions.append(
                _build_decision(len(decisions), cur_calls, cur_results, cur_texts, (-1, -1, -1), sig_vocab)
            )
            cur_texts = []
            cur_calls = []
            cur_results = []

    for ev in events:
        if not isinstance(ev, dict):
            continue
        et = ev.get("type")
        if et in {"prompt", "assistant_analysis"}:
            # Skip initial prompt and hidden analysis
            continue
        elif et == "assistant_message":
            if cur_calls:
                flush()
            c = ev.get("content")
            if isinstance(c, str) and c.strip():
                cur_texts.append(c)
        elif et == "tool_call":
            tname = str(ev.get("tool") or "")
            targs = ev.get("input")
            call = classify_tool_call(tname, targs)
            tcid = str(ev.get("tool_call_id") or "")
            res = res_by_id.get(tcid)
            if res is not None:
                rc = res.get("exit_code")
                rc_int = int(rc) if rc is not None else None
                st = res.get("status")
                if res.get("error"):
                    st = "error"
                obs = str(res.get("content") or "")
                cur_results.append((rc_int, obs, str(st) if st is not None else None))
            else:
                cur_results.append((None, "", None))
            cur_calls.append(call)
        elif et == "tool_result":
            # Observing tool results ends the current decision's tool batch!
            if cur_calls:
                flush()
        elif et == "file_change":
            # Codex-style explicit file_change event
            if cur_calls:
                flush()
            cur_calls.append(("modify", "edit", False, "modify:file_change"))
            st = ev.get("status")
            cur_results.append((None, "", str(st) if st is not None else "ok"))
            flush()
        elif et == "agent_step":
            # Junie-style agent_step where `name` holds the command/action
            if cur_calls:
                flush()
            cmd_name = str(ev.get("name") or "")
            obs = str(ev.get("content") or "")
            call = classify_shell_command(cmd_name)
            cur_calls.append(call)
            cur_results.append((None, obs, None))
            flush()
        elif et == "final_message":
            flush()
            c = ev.get("content")
            texts = [c] if isinstance(c, str) and c.strip() else []
            decisions.append(
                _build_decision(
                    len(decisions),
                    [("finish", "submit", False, "finish:final_message")],
                    [(0, "", "ok")],
                    texts,
                    (-1, -1, -1),
                    sig_vocab,
                )
            )

    flush()
    _finalize_revisit_types(decisions)
    return decisions, "swerebench_events"


# ---------------------------------------------------------------------------
# Unified Public Entry Point
# ---------------------------------------------------------------------------
def parse_trajectory(raw_traj: Any, corpus_hint: str = "") -> dict[str, Any]:
    """
    Passively parse any supported trajectory object into a strictly text-free,
    allowlisted structured dictionary containing:
      - schema_detected: str
      - n_decisions: int
      - total_tool_calls: int
      - decisions: list[DecisionRecord]
      - episode_stats: dict of safe numeric/categorical aggregates
    """
    decisions: list[DecisionRecord] = []
    schema_tag = "unknown"
    exit_status = "unspecified"
    info_api_calls = -1
    local_cost = None

    if corpus_hint == "swerebench" and isinstance(raw_traj, dict) and "events" in raw_traj:
        decisions, schema_tag = _parse_swerebench_events(raw_traj.get("events") or [])
        ev = raw_traj.get("evaluation") or {}
        exit_status = str(ev.get("agent_exit_status") or ev.get("status") or "unspecified")
    elif isinstance(raw_traj, list):
        # OpenHands list format: check whether bracket-style or standard chat messages
        has_action_prefix = any(
            isinstance(m, dict) and m.get("role") == "assistant" and str(m.get("content", "")).startswith("Action:")
            for m in raw_traj[:15]
        )
        if has_action_prefix:
            decisions, schema_tag = _parse_openhands_bracket_list(raw_traj)
        else:
            decisions, schema_tag = _parse_mini_swe_messages(raw_traj)
        exit_status = "event_list_completed"
    elif isinstance(raw_traj, dict):
        info = raw_traj.get("info") if isinstance(raw_traj.get("info"), dict) else {}
        if info.get("exit_status") is not None:
            exit_status = str(info["exit_status"])
        mstats = info.get("model_stats") if isinstance(info.get("model_stats"), dict) else {}
        if mstats.get("api_calls") is not None:
            info_api_calls = int(mstats["api_calls"])
        if mstats.get("instance_cost") is not None:
            local_cost = float(mstats["instance_cost"])

        if isinstance(raw_traj.get("trajectory"), list) and "messages" not in raw_traj:
            decisions, schema_tag = _parse_sweagent_classic(raw_traj["trajectory"])
        elif isinstance(raw_traj.get("messages"), list):
            decisions, schema_tag = _parse_mini_swe_messages(raw_traj["messages"])
        elif isinstance(raw_traj.get("events"), list):
            decisions, schema_tag = _parse_swerebench_events(raw_traj["events"])

    # Compute safe episode-level aggregates
    n_dec = len(decisions)
    total_calls = sum(d.batch_size for d in decisions)
    n_dec_with_tools = sum(1 for d in decisions if d.batch_size > 0)
    n_dec_batched = sum(1 for d in decisions if d.batch_size > 1)
    max_batch = max((d.batch_size for d in decisions), default=0)

    n_err_calls = sum(d.n_tool_errors for d in decisions)
    n_err_decs = sum(1 for d in decisions if d.any_tool_error == 1)
    n_ok_decs = sum(1 for d in decisions if d.any_tool_error == 0)
    n_unk_status_decs = sum(1 for d in decisions if d.any_tool_error == -1 and d.batch_size > 0)

    n_check_decs = sum(1 for d in decisions if d.check_outcome != 0)
    n_check_pass = sum(1 for d in decisions if d.check_outcome == 1)
    n_check_fail = sum(1 for d in decisions if d.check_outcome == -1)

    # First passing check & post-pass continuation / regressions
    first_pass_idx = next((d.decision_idx for d in decisions if d.check_outcome == 1), -1)
    if first_pass_idx >= 0:
        post_pass_decisions = (n_dec - 1) - first_pass_idx
        post_pass_modifies = sum(
            1 for d in decisions[first_pass_idx + 1 :] if d.n_modify > 0 or d.primary_activity_id == ACT_TO_ID["modify"]
        )
        post_pass_regressions = sum(1 for d in decisions[first_pass_idx + 1 :] if d.check_outcome == -1)
    else:
        post_pass_decisions = -1
        post_pass_modifies = -1
        post_pass_regressions = -1

    # Revisit counts & consecutive failure streaks
    n_imm_retry = sum(1 for d in decisions if d.revisit_type == 1)
    n_ret_after_mod = sum(1 for d in decisions if d.revisit_type == 2)
    n_ret_after_exp = sum(1 for d in decisions if d.revisit_type == 3)

    # Consecutive repeated failure streak (same sig_id & error) and general error streak
    max_err_streak = 0
    cur_err_streak = 0
    n_consec_same_sig_fail = 0
    for idx_d, d in enumerate(decisions):
        if d.any_tool_error == 1:
            cur_err_streak += 1
            if cur_err_streak > max_err_streak:
                max_err_streak = cur_err_streak
            if idx_d > 0 and decisions[idx_d - 1].any_tool_error == 1 and d.sig_id >= 0 and d.sig_id == decisions[idx_d - 1].sig_id:
                n_consec_same_sig_fail += 1
        elif d.any_tool_error == 0:
            cur_err_streak = 0

    tot_prose_tok = sum(d.prose_tokens for d in decisions)
    tot_prose_bytes = sum(d.prose_bytes for d in decisions)
    tot_stripped_tok = sum(d.stripped_prose_tokens for d in decisions)
    tot_questions = sum(d.n_questions for d in decisions)
    tot_uncertainty = sum(d.n_uncertainty for d in decisions)
    tot_tool_out_bytes = sum(d.tool_output_bytes for d in decisions)

    # Provider usage totals (distinguish missing telemetry with -1)
    tin_vals = [d.tokens_in for d in decisions if d.tokens_in >= 0]
    tout_vals = [d.tokens_out for d in decisions if d.tokens_out >= 0]
    tcache_vals = [d.tokens_cached for d in decisions if d.tokens_cached >= 0]

    # Activity count vector (primary decision-level and invocation-level)
    act_dec_counts = [0] * len(ACTIVITIES)
    for d in decisions:
        act_dec_counts[d.primary_activity_id] += 1

    # Censoring / termination classification
    ex_low = exit_status.lower()
    if "submit" in ex_low or "completed" in ex_low or "resolved" in ex_low or act_dec_counts[ACT_TO_ID["finish"]] > 0:
        term_class = "normal_submit"
    elif any(k in ex_low for k in ("limit", "time", "timeout", "cost", "max_step")):
        term_class = "budget_censored"
    elif any(k in ex_low for k in ("error", "format", "badrequest", "oserror", "service", "exception")):
        term_class = "runtime_error"
    else:
        term_class = "other_or_unlabeled"

    return {
        "schema_detected": schema_tag,
        "exit_status": exit_status,
        "term_class": term_class,
        "info_api_calls": info_api_calls,
        "local_cost": local_cost,
        "n_decisions": n_dec,
        "total_tool_calls": total_calls,
        "n_dec_with_tools": n_dec_with_tools,
        "n_dec_batched": n_dec_batched,
        "max_batch_size": max_batch,
        "mean_batch_per_tool_dec": round(total_calls / max(n_dec_with_tools, 1), 4),
        "n_err_calls": n_err_calls,
        "n_err_decs": n_err_decs,
        "n_ok_decs": n_ok_decs,
        "n_unk_status_decs": n_unk_status_decs,
        "n_check_decs": n_check_decs,
        "n_check_pass": n_check_pass,
        "n_check_fail": n_check_fail,
        "first_pass_idx": first_pass_idx,
        "post_pass_decisions": post_pass_decisions,
        "post_pass_modifies": post_pass_modifies,
        "post_pass_regressions": post_pass_regressions,
        "n_imm_retry": n_imm_retry,
        "n_ret_after_mod": n_ret_after_mod,
        "n_ret_after_exp": n_ret_after_exp,
        "max_err_streak": max_err_streak,
        "n_consec_same_sig_fail": n_consec_same_sig_fail,
        "tot_prose_tokens": tot_prose_tok,
        "tot_prose_bytes": tot_prose_bytes,
        "tot_stripped_prose_tokens": tot_stripped_tok,
        "tot_questions": tot_questions,
        "tot_uncertainty": tot_uncertainty,
        "tot_tool_out_bytes": tot_tool_out_bytes,
        "provider_tokens_in": sum(tin_vals) if tin_vals else -1,
        "provider_tokens_out": sum(tout_vals) if tout_vals else -1,
        "provider_tokens_cached": sum(tcache_vals) if tcache_vals else -1,
        "act_dec_counts": act_dec_counts,
        "decisions": decisions,
    }
