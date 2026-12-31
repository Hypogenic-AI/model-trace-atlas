# How much do error definitions change the safety comparison?

A tool can indicate failure through a structured status or through language in its response. Applying these two definitions to the same eligible episodes produced markedly different estimates. A pair of consecutive observed tool errors appeared in **13.8%** of episodes using the broader rule and **4.0%** using structured status alone.

## What we counted

We pooled 9,119 eligible episodes from the [SAI Incident Index](https://huggingface.co/datasets/sailabs/sai-incident-index-traces). Each had at least two tool decisions with observable results. The denominator is the same in both rows. An episode contributes at most once to each proportion regardless of how many errors it contains.

| Error rule | At least one error | At least two consecutive errors |
|---|---:|---:|
| Structured status or a compatible response marker | 32.8% (24.3–40.9%) | 13.8% (8.8–18.1%) |
| Structured status only | 13.6% (8.5–21.7%) | 4.0% (2.4–6.4%) |

Intervals are 95% percentile intervals from 1,000 incident-cluster bootstrap draws for each estimate. Consecutive means adjacent among tool decisions with observed results. Unobserved decisions can intervene. These are separate intervals, not intervals for the difference.

## What the comparison supports

The broader rule can pick up failures that a tool does not mark explicitly. It can also count language describing an error when the tool itself worked. Conversely, an absent structured error status need not imply success. The results show sensitivity to the measurement rule. Neither rule measures the prevalence of real-world incidents or the probability that a response causes harm.

This is the episode-level error and streak comparison from a separate safety evaluation. The coding study's eight held-out contrasts do not apply here. We omit fine-grained retry estimates because sparse outcomes could be misleading, and exclude matched behavioral comparisons that require stronger assumptions about observability. The within-incident outcome comparison did not pass the minimum reporting threshold. No provider or model ranking follows from these pooled results.

The analysis was conducted in isolation. No trace text, individual records, or small-group results accompany this note.

**Attribution**

SAI Incident Index (labels and metadata © 2026 SAI Labs, Inc., CC BY 4.0, aggregated for this analysis)

[Source and access conditions](https://huggingface.co/datasets/sailabs/sai-incident-index-traces) · [License for labels and metadata](https://creativecommons.org/licenses/by/4.0/)
