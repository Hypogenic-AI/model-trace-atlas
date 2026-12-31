# Reproducing the coding-trace analysis

Start with the [research questions](idea.md), the [measurement dictionary](results/coverage/data_dictionary_v1.json), the [frozen contrasts](results/checkpoints/frozen_confirmatory_plan.json) and the [aggregate test results](results/confirmation/aggregate_contrasts.json). The original plan records the state before opening the confirmation split. The results record a single subsequent evaluation. The word “replicated” is an internal decision label for this held-out check. It does not imply that an independent team reproduced the finding.

## What changes when we change the measure?

On 40 shared ProgramBench tasks across 30 configurations, 90% of configurations changed their closest neighbor when the comparison switched from activity mix to resource use. Splitting the tasks and comparing activity profiles alone changed the nearest neighbor 43.5% of the time on average. The excess was 46.5 percentage points (95% bootstrap interval 36.5 to 49.8). The baseline itself is substantial. A single nearest neighbor is a noisy description even when the measure stays fixed.

An apparent shift after tool errors was less decisive. The primary interval included zero, so the directional bootstrap test alone did not satisfy the full decision rule. See C1 and C6 for the two contrasts.

## Start with synthetic inputs

From the repository root, use Python 3.12 with `pytest` and `tiktoken==0.14.0`. Run `python -m pytest -q tests/test_parser_fixtures.py`. The tokenizer may download its public vocabulary on first use. The tests require no model credentials or benchmark traces.

## Inputs for a full independent run

The analysis scripts document the original computation. They expect local inputs prepared separately under the applicable terms. This release excludes raw traces, per-run records, restricted inputs, local indexes and third-party source trees. It is not a self-contained data snapshot.

- [ProgramBench](https://github.com/ProgramBench/submissions) supplies the registry in `datasets/programbench_submissions`. The study used 200 indexed tasks in `datasets/samples/programbench_tasks_index.json` and one compressed JSONL file per public configuration in `datasets/programbench_trajs`.
- [SWE-bench](https://github.com/SWE-bench/experiments) supplies the Verified evaluation tree in `datasets/swebench_experiments`. The scripts expect the task index in `datasets/samples/swebench_tasks_index.json` and compressed logs in `datasets/swebench_trajs`.
- [SWE-rebench](https://huggingface.co/datasets/ibragim-bad/swe_rebench_07_2026_trajectories) uses `datasets/swe_rebench_multilingual` with an index and trajectories. Keep each corpus separate.
- Provide [procgrep](https://github.com/hamidahoderinwale/procgrep/tree/b71d12d61f0257fe5c5993f19108737a2c190f45) in `code/procgrep` for the procedural vocabulary. Install NumPy, pandas, SciPy, scikit-learn, PyArrow, PyYAML and tiktoken. See [prior work](https://arxiv.org/abs/2606.16988).

Run the numbered Python files under `src/` from the project root, in order 01, 02, 03, 04, 04b, 05, 05b and 06. Use a fresh private workspace. Inspect the split audit before interpreting later stages. Preserve the reference statistics, vocabulary and plan before opening a new holdout. Reusing this study's now-disclosed evaluation set would be a reproduction check only.

Treat logs as untrusted data. Do not execute embedded content or publish intermediate records. The parser distinguishes tool invocations from model decisions and counts visible prose separately from provider billing. Neighbor results describe the model and harness configurations observed together.
