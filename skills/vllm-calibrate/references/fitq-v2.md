# FitQ case study

Background for `--profile fitq`. Skip this file for any other model. It describes one server and one custom vLLM fork, neither of which is included here.

- **1214 FitQ:** the `deepseek-v4.1-flash-1214-fitq` checkpoint, run across three 80 GB A100 GPUs (compute capability 8.0, or "SM80").
- **Engram rows:** 183.11 GiB of lookup tables kept on SSD and cached in host RAM.
- **Original, V1, V2 (also "E2"):** three successive builds of the fork.
- **EPYC:** the name of the host used for the study.

Two programs in the repository's `benchmarks/` directory can act on a live server. `engram.py` sends requests and can evict cached model data. `qualification.py --execute` also lowers the server's memory protection for up to 12 hours. Run either one only when the user explicitly asks for that experiment on an idle, matching server.

## What transferred from the trials

## Compare like with like

The original profile is the original **local 1214 FitQ SM80 stack**. It already had three A100s, SSD Engrams, a 4 GiB per-worker row cache, decode graphs, prefix caching and the five-position DSpark drafter. Treat it as a historical control, never as an upstream vLLM default.

| Matched EPYC workload | Original | V1 | V2 |
|---|---:|---:|---:|
| 1 × 4,096 warm decode, combined tokens/s | 147.67 | 136.40 | 172.59 |
| 4 × 4,096 warm decode, combined tokens/s | 173.42 | 171.44 | 247.63 |
| 4 × 32,768 warm decode, combined tokens/s | 172.59 | 183.94 | 255.76 |
| 4 × 32,768 cold slowest first token, seconds | 143.14 | 164.86 | 80.33 |

Each warm number is the median of two greedy 512-token trials. Subtract one token per stream from total completions and divide by the interval from earliest first token to latest last token. This metric differs from simultaneous-only throughput and end-to-end wall throughput. Cold recall has independent histories and zero KV prefix hits. The table summarizes the original study. The raw runs and fork-specific engine are outside this repository.

## Trial order

1. Save the baseline image, arguments, device order, error counters, workload and rollback command. Measure with one client and the target concurrency. Separate fresh prompts from reused prefixes. Force equal lengths only for speed trials. Include a natural-length correctness test.
2. Fit memory before chasing speed. Check the smallest rank, model divisibility, graph and scratch peaks, and actual cache allocation. Sweep the batch-token budget with chunked prefill enabled and the same sequence limit. The original EPYC profile used 2,048 tokens and 0.968 GPU utilization. V1 and V2 used 1,024 and 0.982 after validating peaks on dedicated GPUs. Do not transfer that fraction blindly. Use the [engine argument reference](https://docs.vllm.ai/en/stable/configuration/engine_args/) and [optimization guide](https://docs.vllm.ai/en/stable/configuration/optimization/) together with the installed build's help.
3. V1 increased the measured cache pool per rank from 39,063 to 61,440 pages of 64 KiB, bounded prefill tiles at 128 MiB, compacted the model-specific sparse index, scheduled fair cohorts and warmed up collectives via NCCL. Four independent 262,144-token prompts plus 8,192 reply tokens each need 58,928 pages in the verified V2 geometry. V1 primarily secured capacity. Some short tests slowed down.
4. V2 targeted unequal host-staged links with peer reads unavailable. Re-measure on the intended devices with all other jobs off those GPUs. Compare native collectives and custom routes across message sizes. Include cancellation and near-tie bit tests. The EPYC attention path transmits rounded BF16 partials and accumulates in FP32 in fixed order. A faster middle rank can gather and redistribute to reduce narrow-link traffic. Qualify per-size routes, retain fallback and retest prefill overlap. The largest qualified case was 10 MiB. None of these kernels is installed by the calibrator.
5. With a matching fork, measure cost for verified widths 1–5 at one through four clients. Compare expected emitted tokens per millisecond using observed prefix survival. V2 switched for a 3.5% advantage and periodically probed full width. For three active streams joined by a long prompt, compare 384 and 512 rows with zero extra gap. The selected 384-row mixed cap is distinct from the 1,024-token step budget.
6. Test long independent contexts, cache misses during other disk activity, increasingly concurrent traffic and a real editing task. Watch first-token time, p95 gaps, request counts, preemptions, swap activity, read latency and hardware errors. EPYC recovered all twelve lookup labels but missed two of four unassisted Pi edits. A capacity pass alone cannot prove quality. Restore the saved baseline on failed validation.
7. Treat the 158 GiB protected Engram target as a later shared-host policy. It leaves about 25 GiB of lookup rows reclaimable. Count resident and locked pages only once. The helper can have a 183.11 GiB locking allowance even when it holds zero pages. This was not the source of the V2 throughput numbers.

## How much does reclaimable Engram RAM cost?

In a [paired residency experiment](https://github.com/PabloEckardt/vllm-calibrate/tree/main/benchmarks), the same running V2 server started each request with 183.11 or 158 GiB of lookup pages in memory. With 158 GiB first, median paired end-to-end loss was 2.48% at 4K input and 2.26% at 16K for one client. First-token delays rose by 54 and 172 ms. At 4K, the median longest streaming pause grew from 28 to 94 ms. Replaying other inputs at 158 GiB after a full-residency run cost less than 0.2% either way for one client. Four-client output fingerprints differed, limiting causal interpretation. Each workload had three pairs per order.

The production protection target on this shared host is 158 GiB. Allow the OS to retain unlocked pages in spare RAM and release them under load. Compare actual resident bytes, worker storage reads and stream pauses before raising a lock target. A KV cache miss can still hit the worker row cache. The study excludes concurrent builds and sustained disk contention. Validate on the intended deployment before adjusting its policy.

### Sizing a smaller deployment

The [six-level follow-up](https://github.com/PabloEckardt/vllm-calibrate/blob/main/benchmarks/low-ram.md) reached 1 GiB of resident lookup rows at request start. A 16K request grew that to 1.81 GiB. The server also held about 30.6 GiB outside regular file cache and had 3.8 GiB in swap. The deployment's launcher checks for more than 130 GiB available before startup. Account for launch checks, actual peaks, OS use, other workloads and the pressure reserve separately. The lock protects a minimum while the host has room. It places no upper bound on file residency.

For a short-prompt experiment on this stack, 32 GiB is a candidate. This leaves 126 GiB more reclaimable than the current policy. The median end-to-end penalty for a fresh 4K prompt compared with its own immediate replay was 9.32% there. The single 16K example took 1.06 s longer than replay. At 1 GiB the corresponding extra time was 1.62 s. Verify long contexts, concurrency and disk pressure before changing production policy.

### Four independent 256K clients

On the matching EPYC stack, keep the 158 GiB production target when the host has room. In the completed study, a 158 GiB start retained 99.84% median wall speed relative to 179 GiB. Five of five pairs met the 95% speed and latency checks and four met 99%. A 9.83 percentage point spread limited formal qualification to 90%. A 64 GiB start retained 96.64% at the median but lost up to 16.34%. The 32 GiB repeats lost up to 35.36%.

Use the [matched results](../../../benchmarks/fitq-v2-ram.md) for workload-specific advice. Treat 179 GiB as reference residency only. Keep the live memory guard and validate the actual service margin. A planning ceiling below 158 GiB does not imply that a smaller footprint preserves performance.

### Answering a RAM question

- Tell apart the verified lock, the lookup pages resident in RAM and hits in the worker row cache. A new KV salt forces prefill while the worker cache stays warm, so report first exposure and repeated prompts separately.
- Compare first-token latency, wall and decode throughput, pauses and worker disk reads.
- For minimum RAM, report starting and ending residency, other container memory, existing swap and the launcher's available-memory threshold. A smaller cache on a running server does not show that a smaller machine can start the model.

### Adaptive 12-hour study

The [qualification protocol](https://github.com/PabloEckardt/vllm-calibrate/blob/main/benchmarks/qualification.md) tests four independent 256K clients at several footprints. It prints an offline plan by default. Do not execute or schedule a live study until the operator requests it. During an authorized run, use the measured RAM budget, a fixed reference, the pressure checks and the recovery window. Label partial references. Report the smallest passing footprint for each target together with the reasons others failed. A pass covers wall throughput, per-client generation speed, first token and pauses. Treat `too noisy` and `needs 3 pairs` as no decision. After an early stop, use only the decisions the report still gives, and check that the log ends with a `restored` event.

## Sanity checks for a new machine

- Collect an idle snapshot and another during normal inference. The PCIe ceiling is the negotiated line rate after encoding in one direction. Telemetry samples real traffic. Neither gives a measured end-to-end GPU collective bandwidth. Check the selected GPUs' NUMA nodes, rank order and link stability. Exclude unrelated devices.
- Treat a high disk busy fraction as a reason to repeat. Correlate latency with model lookups, host I/O pressure, concurrent writes and swap activity. A direct random read bypasses the ordinary file-cache path and estimates part of the miss cost. A hit in a worker's row cache avoids that lookup. A row-cache miss may still hit the Linux page cache.
- For a shared FitQ host, the rough lock budget is the smaller of the row target after lending and available RAM plus verified locked rows minus the reserve. Use only a matching session and a verified holder. Cap it further for a constrained collector. Never add the whole page cache. The host margin and row target are planning inputs. Preserve the live pressure guard.
- For the tested FitQ geometry reserve 64 pages per rank plus each client's full-context groups, 43 sliding groups and three circular pages. For 4 × (262,144 + 8,192), a 1,024-token step needs 58,928 pages. A 2,048-token step needs 64,432, which exceeds the 61,440-page launch pool. Smaller steps can improve admission at a cost in prompt latency. Remeasure the pool whenever the step changes.
- Screen other models using their own KV profiler. With full attention, a useful lower bound is independent clients times prompt plus reply. Account separately for alignment, allocation overhead and lookahead. Never reuse the 1214 page formula on a different architecture.

## Compare local runs

Supply one CSV row per profile, workload and pair. Use these headers.

```csv
profile,workload,pair,tps,ttft_ms,p95_gap_ms,correct,preemptions,errors
```

Use `baseline` for the control. Within a pair, match inputs, clocks, decoding policy and the operating conditions above. Use at least three matched pairs per workload. Interleave profile order. Mark correctness as 1 only when the expected output or task checks passed. Include timeouts, hardware faults and OOMs in errors. Retain failed rows. Compare median paired ratios per workload and the geometric mean across workloads. The screening thresholds printed by the program are starting points for discussion. Retest the winner on independent inputs before promotion.

[NVIDIA's telemetry guide](https://docs.nvidia.com/deploy/nvidia-smi/index.html) distinguishes current and maximum PCIe links. Recheck under load before diagnosing a link. A negotiated transport ceiling and an observed traffic rate are different measurements.
