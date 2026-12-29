# How little Engram RAM can FitQ use?

The [first experiment](README.md) compared full residency with 158 GiB. This follow-up measures how much of the remaining RAM can be lent to other processes. It uses the same live E2 model, NVMe, three 80 GB A100s, 4 GiB row cache per worker and 251.5 GiB Linux host. PCIe links for GPU indices 0, 1 and 4 negotiated Gen3 ×4, Gen4 ×4 and Gen3 ×2 respectively.

**The smallest tested starting footprint was 1 GiB.** Even there, all four accepted first/replay pairs matched byte for byte. The 16K prompt read 831 MiB, growing residency to 1.81 GiB, and took 12.26 s versus 10.65 s on replay. At 4K the median first-request rate was 131.66 output tokens/s, and the slowest first request ran at about 111 tokens/s. This experiment measures starting residency on a warm, single-client server. It establishes neither a hard cache limit nor a minimum amount of installed RAM.

For a shared machine where memory is the priority, **32 GiB is a reasonable next protection target to test**. It leaves another 126 GiB reclaimable compared with the production 158 GiB policy. In the single 16K example, the extra time compared with replay was about 1.06 s at 32 GiB and 1.62 s at 1 GiB. For a machine serving mostly short requests, a minimal lock deserves a longer trial. With spare memory Linux can still cache all the unlocked rows. At 128 GiB, the median 4K penalty and the single 16K penalty were both under 4%.

## First request compared with immediate replay

Each row shows the additional time taken by a new input compared with its own replay. Throughput loss uses matched ratios at that level. The columns do not estimate a percentage slowdown against a different row.

| Starting GiB | 4K extra time | 4K loss | 4K reads | 16K extra time | 16K loss | 16K reads |
|---:|---:|---:|---:|---:|---:|---:|
| 158 | 189 ms | 2.52% | 57 MiB | 95 ms | 0.90% | 219 MiB |
| 128 | 284 ms | 3.76% | 119 MiB | 357 ms | 3.26% | 465 MiB |
| 96 | 562 ms | 7.06% | 168 MiB | 602 ms | 5.45% | 632 MiB |
| 64 | 437 ms | 5.29% | 199 MiB | 973 ms | 8.07% | 785 MiB |
| 32 | 723 ms | 9.32% | 215 MiB | 1,062 ms | 9.23% | 798 MiB |
| 1 | 628 ms | 8.09% | 206 MiB | 1,615 ms | 13.17% | 831 MiB |

All 24 accepted pairs had identical output text within the pair. None recorded swap writes, preemptions or KV prefix hits. The three workers recorded zero storage reads on all 24 replays. This helps explain why repeated inputs alone can hide the cost of a small cache. Text agreement does not demonstrate task correctness.

At 64 GiB, 4K requests reached a median 130.76 output tokens/s end to end, versus 141.48 on immediate replay. The median first-token delay increased by 183 ms. At 32 GiB, the corresponding rates were 132.06 and 143.47, with a 235 ms increase. Different inputs and speculative acceptance can move raw rates enough to obscure the effect. Even between 96 and 64 GiB, the short-request penalty reversed direction. Use these numbers to pick a follow-up test on the target workload.

## Three different memory budgets

- **Engram rows.** These are clean file-backed pages. Each level is the verified residency immediately before each request. Linux may fetch more during inference. The pressure guard can protect a subset. Count locked pages only once.
- **Other server memory.** The CSV records the container's cgroup v2 anonymous, shared and kernel memory after each request. Regular file cache is excluded to avoid double-counting Engrams. The separate swap column is the logical amount already swapped, including cold pages. The 12 GiB worker row caches are part of the existing server footprint. Do not add them again.
- **Whole machine.** Include the OS, other workloads, startup peaks, file-backed working sets, page tables and a safety margin. The current launcher checks for **more than 130 GiB available** before starting and uses a 128 GiB container limit. Those checks have different meanings. A separate live profile change checks for more than 140 GiB available before replacing the old session. The production holder targets 158 GiB and its automatic growth also expects a reserve. A smaller machine needs a suitable target.

Across all 48 accepted observations, the server used 30.59–30.69 GiB outside the regular file cache and had 3.80 GiB in swap. A simple planning calculation allows about 35 GiB for those combined, then adds the intended resident rows, a 16 GiB reserve and the OS and other jobs. At 32 GiB of rows, that starts at 83 GiB **before** the OS, other workloads and any additional peaks. This arithmetic is a serving estimate. The launcher imposes a higher floor. For example, a 160 GiB configuration would leave just under 30 GiB for everything unavailable before startup, including any difference between installed and OS-visible memory. Check measured availability and validate on real hardware before buying a smaller system.

The current E2 startup log sampled available memory 112 times in 244 seconds. It started at 239.78 GiB, bottomed at 203.43 GiB and ended at 206.23 GiB. The 36.35 GiB maximum observed drop is a host-wide measurement from a single launch. Other activity and reclaimable file pages affect it. A 128 GiB system would fail the existing launch check. The sweep leaves those checks intact and does not simulate a cold boot, a hard memory cap or sustained contention on a smaller machine.

## How to read the comparison

For each footprint, we generated synthetic manifests and asked for Python code using the [same prompt generator](engram.py) as the original study. Each new input was immediately replayed with the same token IDs and greedy output budget. Each request received a unique KV salt. Before both requests, the runner asked Linux to drop only clean pages above half the requested budget in each of the two lookup files. It verified residency with `mincore` and checked serving counters. The worker row caches persist, so a replay can avoid most storage reads even with the same starting file residency.

The paired loss is the median of `100 × (1 − first rate / replay rate)` at **one** footprint. It includes effects of worker-cache warming. Different levels use distinct prompts to avoid measuring previously cached lookups. Their raw generation speeds may differ with speculative acceptance. Compare first-token delay and storage reads alongside throughput. The peak streaming gap is the longest interval between nonempty text chunks in a request. A chunk can contain several tokens.

### Trial order and controls

The sweep proceeds from 158 to 128, 96, 64, 32 and 1 GiB. For each level, use three new 4,096-token inputs with 1,024-token replies, then one 16,384-token input with a 512-token reply. Run each twice in succession. The 16K numbers are individual examples. To generate the synthetic seed, add 60,000, 100 times the starting GiB, and the pair index from 1 through 4. Add another 10 at 158 GiB because a Rust build overlapped the first attempted run. That attempt was discarded and the whole block restarted with fresh seeds. At 1 GiB a preflight stopped when another build appeared. In the next run, a separate CPU workload overlapped the 60101 pair. We excluded that pair and appended a clean replacement using seed 60111. Including 60101 instead of its replacement would give a 7.27% median 4K loss at 1 GiB. The highest 10-second CPU pressure reading at the end of an accepted request was 0.6%.

The tests used an existing scheduling lock to take turns with the build loop. The original automatic protection target was 158 GiB. The guard had already trimmed it to 154 GiB before the first block. For the smaller levels we selected a temporary 1 GiB manual hold with automatic growth paused. Pressure shedding stayed on. Actual file residency was checked independently before each request. The guard and model service stayed running. The runner rejects unexpected completions, preemptions, swap writes, KV hits and pressure at its checkpoints.

The order matters. Common rows may become more likely to hit the worker caches later in the sweep. All runs share an already loaded engine. We do not infer how many concurrent clients, long conversations or repeated cold starts a smaller host could sustain.

## Offline reproduction

Run from the checkout root with Python 3.10 or newer.

```sh
python3 -IB "$PWD/benchmarks/summarize_sweep.py"
```

The [observations](engram-sweep.csv) list consecutive first/replay pairs. Only synthetic response hashes and numeric observations are retained. To analyze your own runs, pass `--logs` followed by the ordered JSONL files and optionally `--csv` with a new output path.

## Live reproduction

The sweep summarizer requires all three workers in the same non-root cgroup v2 group with memory and swap accounting visible to the runner. Use the [live benchmark precautions](README.md#run-on-a-compatible-test-machine) and an idle, explicitly authorized deployment. The runner never adjusts locks. Choose a verified holder no larger than the intended test level, or work on an isolated unreserved deployment with sufficient headroom. Adjust the supported session settings separately. Retain the pressure guard, restore the original target afterwards, re-enable any paused automatic growth and verify the actual lock. A busy deployment can take time to recover. Never flush the system-wide cache.

For example, at 64 GiB, with the absolute paths and environment variables from the live benchmark instructions, use the same seed twice.

```sh
python3 -IBu "$BENCH" --tables "$TABLES" --holder "$HOLDER" \
  --stage 64 --allow-cache-change \
  --run 66401,1,4096,1024 --run 66401,1,4096,1024
```
