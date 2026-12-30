# FitQ V2 RAM for four 256K clients

**Keep the 158 GiB automatic protection target on this EPYC host.** With four fresh 262,144-token inputs, starting at 158 GiB retained a median **99.84% of end-to-end throughput** and **100.13% of typical client generation speed** relative to 179 GiB. The slowest pair retained 96.82% of end-to-end throughput. All five comparisons met the 95% speed and latency thresholds.

The experiment varied **starting Engram residency** on a running model. During measurements the holder protected only 1 GiB and the cache could grow. The results support keeping the existing policy on this host. They do not establish a minimum installed RAM size or the performance of a fixed memory cap.

## Which setting should I use?

| Performance objective | Decision for this stack | Evidence |
|---|---|---|
| Minimize loss for a 99% goal | Budget for the 179 GiB reference if that much can safely remain resident. Keep the 158 GiB production ceiling. | Four of five pairs at 158 GiB met 99%. No reduction demonstrated a reliable 1% bound. The reference is a planning baseline. No service level is guaranteed. |
| Aim for 95% in routine use | Choose **158 GiB**. For a strict 5% consistency requirement, retain reference headroom. | All five pairs met 95%, including all three after reboot. The observed spread exceeded the protocol's five-point limit. |
| Require the study's 90% pass | **158 GiB** was the smallest tested setting that qualified. | All five pairs met 90%. Their 9.83 percentage point spread narrowly cleared the ten-point limit. |
| Memory is scarce and occasional slow starts are acceptable | **64 GiB** is a trial candidate. It saves 94 GiB of starting residency versus 158 GiB. | Four of five pairs met 95%. One lost 16.34% and delayed the last first token by 107 seconds. Test on the intended host before deployment. |

A 96 GiB start deserves a repeat before considering 64 GiB for production. It has one four-client observation. The study did not test 128, 8 or 1 GiB at this workload. There is no measured cutoff between 96 and 158 GiB.

## What happened in each comparison?

A **hit** means one pair reached the threshold for both wall and client speed, recalled all keys on both sides, and met all three latency limits. The **protocol** also requires at least three pairs, full recall, acceptable medians and a narrow spread across all pairs. A hit count describes the sample. It does not predict the fraction of future requests that will pass.

| Start GiB | Hits at 99% | Hits at 95% | Hits at 90% | Median wall retained | Worst wall retained | Wall spread in points | Strict protocol |
|---:|---:|---:|---:|---:|---:|---:|---|
| 158 | 4/5 | 5/5 | 5/5 | 99.84% | 96.82% | 9.83 | 90% pass |
| 96 | 1/1 | 1/1 | 1/1 | 104.38% | 104.38% | — | Needs two more pairs |
| 64 | 0/5 | 4/5 | 4/5 | 96.64% | 83.66% | 13.45 | Too variable for 95% and 90% |
| 32 | 0/7 | 3/7 | 4/7 | 90.23% | 64.64% | 32.07 | Too variable for 90% |
| 16 | 0/1 | 0/1 | 0/1 | 82.54% | 82.54% | — | Needs two more pairs |

**Why 158 GiB missed the strict 95% test.** The five wall speed ratios were 100.07%, 99.84%, 99.29%, 96.82% and 106.65%. Even the slowest exceeded 95%. The rule uses maximum minus minimum, so a faster run also widens the spread. The runner therefore withheld both 99% and 95% qualification. The practical choice above uses the observed downside as additional evidence.

## Throughput and waiting time

Four independent clients each generated 1,024 tokens. Wall tok/s counts all 4,096 output tokens over the whole batch. Client tok/s measures the median client after its own first token. Loss is calculated **within each matched pair**, then summarized. Dividing two displayed medians can give a different number. Negative loss indicates a faster candidate.

| Start GiB | Batches | Wall tok/s | Client tok/s | Median loss | Loss range | Median paired first-token change | End GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 179 | 7 | 6.549 | 75.99 | Reference | — | — | 180.4 |
| 158 | 5 | 6.627 | 75.88 | +0.16% | -6.65% to +3.18% | +1.17 s | 166.6 |
| 96 | 1 | 6.486 | 75.46 | -4.38% | -4.38% to -4.38% | -27.48 s | 120.7 |
| 64 | 5 | 6.005 | 75.24 | +3.36% | +2.90% to +16.34% | +23.19 s | 93.4 |
| 32 | 7 | 5.311 | 74.47 | +9.77% | +3.30% to +35.36% | +59.17 s | 62.3 |
| 16 | 1 | 6.284 | 74.27 | +17.46% | +17.46% to +17.46% | +113.62 s | 47.2 |

First-token measurements use the last client to receive its first token. The 179 GiB row includes all seven reference batches. Each candidate uses only matched references. For example, 158 GiB and 64 GiB share five reference batches with median 6.214 wall tok/s. The additional two references belong to 32 GiB repeats.

| Start GiB | Slowest first token (s) | p95 gap (ms) | p99 gap (ms) | Worker reads (MiB) | Keys recalled |
|---:|---:|---:|---:|---:|---:|
| 179 | 612.13 | 55.1 | 58.3 | 1,441.8 | 28/28 |
| 158 | 604.86 | 55.6 | 58.3 | 8,789.2 | 20/20 |
| 96 | 618.10 | 54.4 | 58.2 | 25,327.5 | 4/4 |
| 64 | 668.76 | 56.0 | 61.0 | 30,142.5 | 20/20 |
| 32 | 755.36 | 56.1 | 70.1 | 31,068.2 | 28/28 |
| 16 | 638.34 | 55.5 | 58.9 | 31,954.6 | 4/4 |

Most of the cost showed up while processing the input. At 64 GiB, typical client generation retained 99.79% but the last first token arrived a median 23.19 seconds later. At 32 GiB the delay rose to 59.17 seconds, with 342.2 seconds in the slowest repeat. The two final 32 GiB runs lost 24.73% and 35.36% of wall speed. Their p99 pauses reached 1.91× and 1.73× their matched references.

## How sensitive is the result?

| Start GiB | Before reboot, wall retained | After reboot, wall retained | Five common rounds | All rounds |
|---:|---:|---:|---:|---:|
| 158 | 99.95% (2) | 99.29% (3) | 99.84% | 99.84% |
| 64 | 97.10% (2) | 95.21% (3) | 96.64% | 96.64% |
| 32 | 96.56% (2) | 82.83% (5) | 95.78% | 90.23% |

Counts in parentheses are matched pairs. The runner selected 32 GiB for two extra rounds. All observations count in the decision. The common rounds give an equal comparison across the three repeated candidates.

- **Remove one pair at a time.** The remaining median wall retention ranges from 99.56% to 99.95% at 158 GiB, 95.92% to 96.86% at 64 GiB and 86.53% to 93.01% at 32 GiB. This checks sensitivity to individual rounds. It is not a confidence interval.
- **Account for elapsed time.** For equal output counts, dividing total reference seconds by total candidate seconds gives 100.59%, 94.13% and 84.88% respectively. Slow batches matter more to this measure than to the median.
- **Check precision.** Recomputing each wall ratio from elapsed seconds instead of the runner's rounded tok/s changes it by less than 0.011 percentage points. No individual threshold decision changes.

The 179 GiB reference rose from a median 5.494 wall tok/s before reboot to 6.665 afterward. The same three A100 GPUs, 150 W limits, engine configuration and KV geometry were used. Startup snapshots showed two PCIe links change from Gen 3 to Gen 4. Other conditions could also have changed. All four-client pairs matched within the same boot. Solo 256K trials crossed the reboot and cannot isolate the RAM effect.

## Shorter prompts and mixed arrivals

Each cell shows median paired wall loss against 179 GiB and the pair count in parentheses. A dash means the comparison was unavailable. The small number of long-context pairs limits transfer to other workloads.

| Clients × input | 158 GiB | 128 GiB | 96 GiB | 64 GiB | 32 GiB | 16 GiB | 8 GiB | 1 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 × 4K fresh | +0.51% (3) | +1.90% (3) | +5.69% (4) | +3.75% (4) | -2.76% (4) | -0.48% (4) | +4.27% (4) | +9.89% (4) |
| 1 × 4K replay | +0.54% (3) | +1.23% (3) | +3.24% (3) | -1.05% (4) | -3.18% (4) | -1.85% (4) | +1.50% (4) | -0.37% (4) |
| 1 × 16K fresh | +1.65% (3) | +0.85% (3) | +1.63% (3) | +1.68% (3) | +4.07% (4) | +5.81% (4) | +4.28% (4) | +23.38% (4) |
| 4 × 32K fresh | +2.14% (3) | +0.82% (3) | +2.57% (3) | +2.85% (3) | +4.41% (3) | +4.54% (3) | +5.46% (3) | +6.18% (3) |
| 1 × 64K fresh | -0.03% (2) | — | — | +4.15% (2) | +4.60% (2) | +6.47% (2) | — | — |
| 4 × 64K fresh | +0.24% (1) | — | — | +4.06% (1) | +4.83% (1) | +5.02% (2) | — | — |
| 1 × 128K fresh | -0.31% (1) | — | — | +6.13% (2) | +7.63% (2) | +8.60% (2) | — | — |
| 4 × 128K fresh | +0.30% (2) | — | — | +3.54% (2) | +4.16% (2) | +4.77% (2) | — | — |

In the mixed workload, three clients with 4K inputs streamed 8,192 tokens each while a fourth arrived with 256K input and 1,024 output tokens. Four pairs per candidate gave the following results.

| Start GiB | Wall tok/s | Paired loss | Arrival first token (s) | Incumbent p99 gap (ms) | Recall |
|---:|---:|---:|---:|---:|---:|
| 179 | 124.26 | Reference | 160.05 | 269.0 | 16/16 |
| 158 | 123.04 | 1.41% | 161.49 | 271.6 | 16/16 |
| 96 | 121.17 | 3.31% | 165.73 | 277.8 | 16/16 |

## Scope and reproducibility

- **Host and workload.** DeepSeek V4.1 Flash 1214 FitQ, E2, three 80 GB A100s, local SSD and 251.52 GiB visible host RAM. The largest safe initial baseline was 179 GiB. The full 183.11 GiB table has no matched results here. The maximum sampled container memory outside regular file cache was 34.75 GiB, with up to 3.80 GiB already swapped. Budget separately for peaks, startup, OS reserve and other workloads.
- **Run accounting.** On 29–30 December 2026 the runner consumed 10 h 30 min of its 12 active hours. Another pair would have cut into the restoration reserve. A headroom stop after 176 results was followed by a reboot and 31 more results. Both sets of three setup checks passed. All five measurement phases finished. Automatic protection was restored and 158.000 GiB was independently verified.
- **Quality.** All 462 retrieval keys across 207 measured batches were recalled. The accepted trials recorded no swap writes, preemptions or prefix hits. Three 32K observations lacked a matching reference. The scheduler recorded 25 budget skips, 39 missing-reference skips, three headroom skips and one I/O pressure discard that succeeded on retry.
- **Matching.** Each four-client pair shares phase, round, input length, concurrency and key task. Background filler varies. The reference may serve multiple candidates in the same round. The 19 candidate comparisons come from seven rounds, so they are not 19 independent replications of a single experiment.
- **Limits.** The [protocol](qualification.md) restricts first-token time to 115%, p95 gap to 110% and p99 gap to 150% of reference. The [runner](qualification.py) applies these to median ratios and limits wall speed spread to 1, 5 or 10 percentage points for 99%, 95% or 90%. No criterion was changed.

Run this from the checkout root to reproduce the four-client hit counts, speed ratios, spreads and paired first-token changes.

```sh
python3 -IB benchmarks/summarize_qualification.py
```

The [derived comparisons](fitq-256k-pairs.csv) contain candidate-to-reference percentages and first-token differences in seconds for fresh four-client 256K batches with full recall. Rounds 1–2 preceded the reboot, 3–5 followed it and 6–7 were the final repeats. The absolute measures and other workloads above summarize the private journal. The offline replay needs no model, network or GPU.
