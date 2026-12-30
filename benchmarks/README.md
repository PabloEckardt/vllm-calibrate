# Engram residency benchmark

How does serving speed change when 25.11 GiB of lookup data falls out of RAM? This experiment measures the custom DeepSeek 1214 FitQ V2 stack on one shared EPYC host. The [runner](engram.py) is a separate, opt-in experiment. The ordinary calibrator does not send inference requests or evict cached pages.

**Keep the 158 GiB protection target on this shared host.** Let Linux use spare RAM for the other 25.11 GiB and reclaim it for builds. When we actually evicted those pages, new requests in this small sample lost about 2–2.5% of end-to-end throughput by workload. Leaving pages unlocked costs no extra storage reads while they remain resident. Competing disk traffic, swap or larger contexts could change the result.

See the [lower-RAM sweep](low-ram.md) for the cost of going below 158 GiB, including the server memory required outside the Engram tables.

For four simultaneous 256K prompts, use the [later qualification results](fitq-v2-ram.md). That study compared against a 179 GiB start. Keep its results separate from the full-residency control below.

## First exposure at 158 GiB

With the **158 GiB condition first**, three pairs per workload gave the following results. The workers issued storage reads on every first exposure at 158 GiB. The full-residency run repeated that input with fresh KV state. This order includes the effect of warming the worker caches. The reverse order tests the effect of seeing the same prompt again when memory is reduced.

| Clients × input + output each | Wall tokens/s, full → 158 | Paired loss | Decode tokens/s, full → 158 | First token delay | Reads at 158 |
|---|---:|---:|---:|---:|---:|
| 1 × 4,096 + 1,024 | 142.13 → 138.61 | 2.48% | 194.65 → 190.45 | +54 ms | 82 MiB |
| 1 × 16,384 + 512 | 48.32 → 46.46 | 2.26% | 177.69 → 169.07 | +172 ms | 277 MiB |
| 4 × 4,096 + 512 | 126.83 → 125.71 | 2.09% | 290.78 → 283.87 | +237 ms | 276 MiB |

The median extra time to finish a response was **183 ms at 4K** and **258 ms at 16K** for one client, and **340 ms** for the four-client batch. Individual single-client wall losses ranged from 1.04% to 5.02%. As a check against prompt reuse, compare only the first encounters in each order. At 158 GiB the median first token arrived 49 ms later at 4K and 144 ms later at 16K. These are unpaired comparisons across different seeds.

For one 4K client, the median p95 stream gap moved from 26.00 to 26.34 ms, while the median longest gap rose from 27.68 to 94.42 ms. For one 16K client the median longest gap rose from 26.64 to 84.27 ms. Occasional longer pauses matter even when the overall throughput change is small.

## Repeat exposure at 158 GiB

With **full residency first**, the same request later ran at 158 GiB with fresh KV state. The worker caches could still supply previously fetched rows.

| Clients × input + output each | Wall tokens/s, full → 158 | Paired loss | Decode tokens/s, full → 158 | First token delay | Reads at 158 |
|---|---:|---:|---:|---:|---:|
| 1 × 4,096 + 1,024 | 141.84 → 141.89 | 0.03% | 193.96 → 193.99 | −3 ms | 0 MiB |
| 1 × 16,384 + 512 | 48.31 → 48.41 | −0.19% | 179.29 → 179.28 | −22 ms | 4 KiB |
| 4 × 4,096 + 512 | 126.98 → 126.73 | 1.46% | 287.19 → 284.91 | +15 ms | 3.39 MiB |

Percentages use the median of the three paired ratios in each row. They can differ from the ratio of the displayed medians. For example, the three 4K single-client repeats were 0.028% slower, 0.145% faster and 0.031% slower. The practical difference here is negligible.

## Limits of the comparison

All 12 single-client pairs produced identical text within each pair. None of the six four-client pairs produced an identical set of outputs. Even with a fixed length and greedy decoding, different text can change speculative acceptance and the number of generation steps. Treat the four-client throughput deltas as observed workload variation. We cannot attribute them entirely to storage.

We also repeated four trials with full residency both times. Wall throughput changed by −0.12% (seed 1001), +0.01% (2001), −0.01% (4001) and +0.19% (4004). All six streams in the first three controls matched their original text. **All four streams in the last control changed even with full RAM both times.** This rules out reduced residency as a necessary cause of output differences. These checks are too few to establish a statistical noise bound or assess model quality.

## What changes

The measured quantity is the number of lookup pages Linux reports resident through `mincore`. The full condition covers 183.11092 GiB. The reduced condition keeps the first 79 GiB of each of the two lookup tensors resident. The runner asks Linux to evict clean pages in the remaining tail immediately before each reduced trial. Both files are opened read-only. The runner never clears the system-wide cache, changes memory locks, restarts the server or reconfigures GPUs.

A lock protects pages from eviction. A page outside that lock can still be in RAM. GPU memory, KV capacity and the 4 GiB row cache per worker stay fixed. The production guard can change the protected amount independently. The test measures a specific eviction pattern. A live system may keep frequently used pages and discard less useful ones.

### Staging and pressure

At the start the live holder protected 124 GiB and the kernel held about 168.75 GiB of lookup data. An attempted warm-up coincided with about 192 MiB of writes to compressed swap. The pressure guard reduced its lock in stages to 104 GiB between the first reduced block and the full block. No timing from an interrupted fill went into the comparison. Before the successful fill, the operator released about 10.86 GiB of clean RAM cache for idle build artifacts without deleting them. The published runner never touches build artifacts. It checks for enough unused pages to cover missing rows plus 4 GiB in addition to a 16 GiB available-memory margin. This extra preflight came from the staging experience. Both cache states were verified with the live pressure guard enabled.

After the comparisons, a Rust build started while the experiment was rewarming the final 25 GiB. The tables reached full residency, then some rows were evicted, swap writes resumed and the guard trimmed its lock to 92 GiB. After the builds, two targeted releases of idle artifact cache made another 3.60 GiB of RAM available. The runner now also checks for Cargo and rustc during staging and at trial boundaries. Leave room for unexpected work. A preflight cannot ensure future capacity.

The study includes 36 primary trials and four full-residency repeat controls. An earlier 256-token pilot and interrupted staging attempts were excluded. A separate CPU workload appeared around the transition to the repeat controls. The free-memory check deferred the first attempt. A later full-residency control (4005) overlapped another build and was rejected. The runner stopped before 4006 could repeat. These exclusions apply only to the extra controls. All 18 primary pairs are present. No accepted trial recorded swap writes, preemptions or KV prefix hits.

## Workloads

The test machine used a 48-core AMD EPYC, about 251 GiB of host RAM, one local NVMe drive, and three 80 GB A100 GPUs in tensor parallel mode. The serving profile used buffered lookup reads, a 1,024-token batch budget and speculative decoding. Each synthetic manifest contains randomly generated module labels and build numbers. The server tokenizes a chat request. The benchmark retains the task at the end and selects an exact token budget. It asks for a Python parser and tests, forcing a fixed-length greedy response to make rates comparable.

| Clients | Input per client | Output per client | Seeds |
|---:|---:|---:|---|
| 1 | 4,096 | 1,024 | 1001–1006 |
| 4 | 4,096 | 512 | 4001–4006 |
| 1 | 16,384 | 512 | 2001–2006 |

The last digit identifies the round. Run rounds 1–3 with 158 GiB resident, then 1–6 with full residency, then 4–6 at 158 GiB. Repeat round 1 at full residency just before the final reduced block as a separate same-condition check. Within each round follow the table from top to bottom. Finish by rewarming the full table and repeating seed 4004 there as an additional control. A new prefix-cache salt prevents reuse of the KV prefix. The worker row caches persist, so the second exposure to a prompt can generate fewer storage reads. Report both orders separately. First exposure means a new prompt in this experiment. The worker caches were already in use.

## Reproduce the statistics offline

From the repository root, run the following with Python 3.10+.

```sh
python3 -IB "$PWD/benchmarks/summarize_engram.py"
```

The [CSV](engram-epyc.csv) contains numeric observations and SHA-256 fingerprints of the synthetic output text in client order. The [repeat control](engram-repeat.csv) is kept separate. Rows are in execution order within each file. Each pair has the same seed, concurrency, prompt length and reply length. Fingerprints check byte equality of visible output. They do not check that the generated parser works.

- **Wall throughput** divides total completion tokens by the time from the earliest request start to the last response ending. It includes prompt processing.
- **Decode throughput** subtracts one token per stream and divides by the interval from the earliest first nonempty text chunk to the latest last text chunk. With four clients this includes any overlap with staggered prompt processing.
- **First token** is the slowest client's delay to the first nonempty text chunk. Gap statistics use adjacent nonempty chunks within each stream, pooled across clients. A chunk can contain multiple speculative tokens.
- **Read volume** sums changes in kernel read-byte counters for three tensor-parallel worker processes, excluding staging. Those counters can include non-Engram reads. They measure storage traffic attributed to the workers, not the total bytes accessed through RAM.
- The reported loss is the median of `100 × (1 − reduced / full)` over paired throughput measurements. A negative result means the reduced condition was faster. Absolute timings use medians. Percentages computed from two separate medians may differ.

## Run on a compatible test machine

Only run on a quiescent, matching FitQ deployment. This runner sends synthetic requests to the local vLLM instance on port 8121. It assumes the study's two specific shards, TP workers, 4 KiB Linux pages, vLLM metrics and local holder format. It will affect file-cache contents and use GPU time. Ensure exclusive access during the experiment. Sampling traffic counters cannot reserve the server against new requests.

Set `TABLES` to the absolute path of the directory containing the two shards. Set `HOLDER` to the absolute path of the active V2 holder's status record. With no holder, omit the holder flag and allow room for the full requested footprint plus the reserve. Begin with observation only.

```sh
export BENCH="$PWD/benchmarks/engram.py"
python3 -IB "$BENCH" --tables "$TABLES"
```

For a reduced trial, then a full trial using the same prompt, use new log names. Repeated `--run` arguments specify seed, clients, prompt tokens and output tokens, in that order. A full stage without any runs just warms the tables. Restore full residency after a reduced run, including interrupted experiments, once the host is ready.

```sh
mkdir -p "$PWD/reports"
python3 -IBu "$BENCH" --tables "$TABLES" --holder "$HOLDER" \
  --stage 158 --allow-cache-change --run 1001,1,4096,1024 > "$PWD/reports/reduced.jsonl"
python3 -IBu "$BENCH" --tables "$TABLES" --holder "$HOLDER" \
  --stage full --allow-cache-change --run 1001,1,4096,1024 > "$PWD/reports/full.jsonl"
python3 -IB "$PWD/benchmarks/summarize_engram.py" \
  --logs "$PWD/reports/reduced.jsonl" "$PWD/reports/full.jsonl" \
  --csv "$PWD/reports/comparison.csv"
```

Review every exit status. Stop on any error. The runner checks pressure, swap, request counters, starting residency and available memory. It also checks for common Rust build processes. Other workloads require separate oversight. During staging, the loader itself causes I/O waits. The runner waits for I/O pressure to settle before timing. The summarizer refuses incomplete pairs, duplicates, preemptions, swap writes and KV prefix hits. Preserve failed runs separately when investigating contamination.
