# The Model Trace Atlas

## Which agent works most like this one?

For 27 of 30 coding configurations, the answer changed when we switched from what agents did to what resources they used. That comparison alone is misleading. Even with the same definition of similarity, the closest match changed 43.5% of the time on average when we split the tasks. The difference between the two switch rates was 46.5 percentage points.

A second comparison illustrates why this matters. With only five reference tasks per target configuration, combining a configuration's own history with its activity neighbors reduced next-action log loss from 1.651 to 1.466. But for estimating decisions remaining, using resource neighbors instead of activity neighbors reduced the average of per-configuration median absolute errors from 91.2 to 58.4 decisions. **The configuration's own history still did better on duration**, at 45.2. Choosing a neighbor and deciding whether to use one are different questions.

These are observations about public model, harness and effort configurations. The traces cannot separate all three effects. The five-task figures average over configurations and reference draws. This report presents a curated, aggregate-only version of the study. The [reproduction guide](REPRODUCING.md) identifies available source code, inputs and missing data dependencies.

## Study design

We used a longitudinal perspective from [Tan and Lee](https://arxiv.org/abs/1503.01180) and compared our measures with the procedural vocabulary developed in [earlier trajectory fingerprint research](https://arxiv.org/abs/2606.16988). The unit of time here is an assistant decision within a single task. Comparable prefixes, changes in activity and returns to earlier actions are observable. Learning across independent episodes is not.

| Public corpus | Trajectories | Configurations | Role |
|---|---:|---:|---|
| [ProgramBench](https://github.com/ProgramBench/submissions) | 5,955 | 30 | Discovery, development and held-out comparison |
| [SWE-bench Verified](https://github.com/SWE-bench/experiments) | 11,338 | 23 | Cross-benchmark checks |
| [SWE-rebench Multilingual](https://huggingface.co/datasets/ibragim-bad/swe_rebench_07_2026_trajectories) | 9,435 | 17 | Repeated-run comparison |
| Total | 26,728 | 70 | Configuration rows can share a model |

ProgramBench supplied 200 tasks. The split grouped tasks by repository organization. The final 50 tasks belonged to 48 organizations unused for discovery or development. The common panel contained 40 tasks from 38 organizations attempted by all 30 configurations. Analyses requiring a complete distance matrix use this panel. Event and prefix comparisons use their own eligible observations from the 50 tasks.

Tool invocations can occur in parallel within one decision. We count them separately. Visible assistant prose is measured with a common tokenizer, with bytes as a sensitivity check. Neither quantity estimates provider billing or hidden reasoning. Generic command interfaces also obscure the distinction between inspection, editing and testing. [Measurement dictionary](results/coverage/data_dictionary_v1.json) · [Coverage](results/coverage/configurations.csv)

## Eight held-out contrasts

The [frozen plan](results/checkpoints/frozen_confirmatory_plan.json) preceded a single opening of the confirmation split. The [aggregate results](results/confirmation/aggregate_contrasts.json) record 2,000 bootstrap draws and Holm adjustment across eight primary directional tests. Seven point estimates cleared their respective practical thresholds with positive two-sided intervals and adjusted one-sided values below 0.05. This decision rule does not require the entire interval to exceed the practical threshold.

| ID | Contrast in original units | Estimate | 95% interval |
|---|---|---:|---:|
| C1 | Switch rate across views minus activity split-half rate | 0.4650 | [0.3650, 0.4983] |
| C2 | Activity distance at similar scores minus repeat baseline | 0.2834 | [0.2139, 0.3351] |
| C3 | Effort-pair rank in resources minus activity rank | 7.6250 | [5.8750, 8.2500] |
| C4 | Centered minus pooled tool-to-prose slope | 0.4445 | [0.1029, 0.7849] |
| C5 | Variance share for configuration minus activity | 0.4241 | [0.4098, 0.4438] |
| C6 | Matched action distance after errors minus before | 0.0368 | [-0.0045, 0.0781] |
| C7 | Success after a change minus immediate retry success | 0.2570 | [0.2173, 0.2948] |
| C8 | Next-activity log loss for shuffled minus ordered prefixes | 0.0744 | [0.0477, 0.0992] |

Uncertainty is conditional on these configurations and the analysis choices. In C1, the code resamples the cross-view switch rate but holds the estimated split-half baseline fixed. Its interval excludes uncertainty in that baseline. In C2 the repeated-run reference comes from a different corpus. C3 summarizes only four effort comparisons. None of these intervals measures uncertainty over future model families.

### Tool calls and prose can move in opposite directions

Across eligible runs at decision ten, more prior tool calls predicted less visible prose in the next five decisions or until termination. The pooled slope was −0.1485, adjusting for prior prose. After sequentially subtracting configuration and task means, the slope was +0.2960. Both use log-one-plus counts. The direction change also appeared with bytes. Sequential centering is approximate in this unbalanced panel. The contrast cannot establish that invoking a tool causes a change in writing.

For positive template-stripped prose lengths, configuration accounted for 45.1% of variation in logged length in a one-factor comparison, versus 2.7% for activity. These separate associations need not add to 100%.

### Errors and revisits tell different stories

The first idea was that tool errors disrupt the ordering of similar configurations. Neighbors also changed frequently after matched successful events. Across 1,300 matched events, the difference in action distributions increased by 0.0368 relative to the pre-event distance. Its two-sided interval included zero despite a directional adjusted value of 0.0445. We leave that question open.

On a different measure, 77.6% of returns after an intervening modification succeeded, versus 51.9% of immediate retries. A successful tool return does not establish eventual task completion. An intervening change can also reflect differences in the underlying difficulty or type of error.

### Order and time

![Inspection, modification and checking over the first forty decisions](results/confirmation/windows.svg)

The [four windows](results/confirmation/windows.csv) follow the same 1,175 runs lasting at least 40 decisions. Short runs, including early successes, are excluded. At the ten-decision landmark, retaining prefix order reduced next-action log loss relative to shuffling it. The C8 interval describes that ordered-prefix contrast alone. The original plan called for intervals on the separate neighbor-transfer comparisons as well. Those intervals were absent from the saved results, so the transfer figures in the opening are descriptive.

### Transfer is uncertain

Only five model labels were shared in the cross-benchmark comparison. Four of five changed activity neighbors moving from ProgramBench to SWE-bench, but the switch-rate interval covered zero to one. The [transfer table](results/confirmation/transfer_neighbors.csv) includes the gap between first and second place. Several gaps were small enough for a modest measurement change to alter the ranking. Differences between benchmarks include the interface and task mix as well as the model.

## Scope

This release covers public coding benchmarks. No gated incident traces or run-level records are included. See the separate [aggregate safety evaluation](SAFETY.md). Results from coding tasks alone do not establish a safety effect.
