# Adaptive 12-hour FitQ RAM study

This is a protocol and an opt-in runner. The [earlier six-level measurements](low-ram.md) cover an already loaded model and much shorter prompts. They do not establish the performance of four 256K agents.

## Preview on any computer

From the checkout root, use Python 3.10 or later. No arguments prints an offline plan. Neither of these previews contacts a host or reads a model.

```sh
export STUDY="$PWD/benchmarks/qualification.py"
python3 -IB "$STUDY"
python3 -IB "$STUDY" --ram-gib 128 --overhead-gib 45 --reserve-gib 16
```

The default illustration assumes 251.5 GiB visible RAM, 45 GiB for everything outside the lookup rows and 16 GiB of reserve. The examples below are **planning arithmetic**. They are independent of the server's startup checks.

| Host budget (GiB) | Largest starting footprint (GiB) | Levels to screen (GiB) |
|---:|---:|---|
| 64 | 3 | 3, 2, 1 |
| 96 | 35 | 35, 32, 26, 16, 8, 1 |
| 128 | 67 | 67, 64, 50, 32, 16, 8, 1 |
| 160 | 99 | 99, 96, 64, 32, 16, 8, 1 |
| 192 | 131 | 131, 128, 96, 64, 32, 16, 8, 1 |
| 256 | 183.11 | 183.11, 158, 128, 96, 64, 32, 16, 8, 1 |

The existing E2 launcher requires more than 130 GiB available at startup. Projecting a smaller RAM budget only restricts which file-cache levels are tested on the running host. Linux may cache additional pages during a request. Validate cold startup, memory pressure and sustained load separately before recommending installed RAM.

## Live sizing

With no RAM override the runner measures the host. It takes the smallest of these quantities in GiB.

- The full 183.11 GiB lookup set.
- Available host memory plus verified locked lookup pages, less swap in use and the reserve. This counts reclaimable file cache only once. A live `--ram-gib` below visible RAM subtracts the difference. Larger overrides cannot expand the budget.
- Currently resident lookup pages plus genuinely free pages less a 4 GiB margin for staging.
- Currently resident pages plus the smallest remaining allowance under the runner's visible cgroup v2 memory limits and high thresholds, less the reserve. This bounds additional reads by the staging process. The serving container has its own accounting.

The runner rounds a partial reference down to whole GiB and drops larger levels. Below 96 GiB it adds quarter, half and three-quarter points when distinct from nearby settings. It requires at least two levels. It checks room again around staging, skips unsafe candidates and stops if the reference becomes unavailable. A partial reference is labeled explicitly. Results from different references must stay separate.

## Time allocation

The clock starts at execution on the serving host. Unused minutes carry forward. The scheduler checks estimated cost before admitting a trial and applies a deadline to each benchmark client process. On timeout the parent terminates only its own client, records the interruption and moves to recovery. The server may take time to drain a disconnected request.

| Phase | Minutes | Work |
|---|---:|---|
| Setup | 30 | Check the session, owner, model, memory and traffic. Save recovery mode and select levels. |
| Screen | 90 | At each level run 1 × 4K and its immediate replay, 1 × 16K and 4 × 32K. |
| Long | 120 | Alternate 1 × 64K and 4 × 128K with 4 × 64K and 1 × 128K. Favor levels near 90% of reference throughput. |
| Maximum context | 300 | Prioritize 4 × 262,144 independent input tokens at the reference and 158, 64 and 32 GiB where feasible. Also sample solo 256K and consider another finalist after three rounds. |
| Mixed arrival | 60 | Start three 4K streams with 8,192 output tokens each. Once all emit text, submit one 256K request. Verify overlap and record incumbent pauses. |
| Repeat | 60 | Repeat a reference and candidate near a performance threshold, favoring candidates one pair short of three. |
| Restore and report | 60 | End trial time at hour 11. Restore the reservation policy, verify health and summarize. |
| **Total** | **720** | **12 hours including recovery** |

The estimates use previous four-agent first-token times of roughly 12–13 minutes at 256K. A slow server can finish fewer rounds. The final hour is reserved even if earlier stages take longer than expected. Recovery remains subject to the live pressure guard. A hardware failure, forced termination or unresponsive OS can still require operator intervention.

## Workload and interpretation

All ordinary jobs force 1,024 output tokens per client. Prompts have an exact token budget, independent synthetic manifest histories and a per-client retrieval key. Paired workloads share task, key, length, phase, concurrency and round. Background records vary by RAM level to limit worker-cache reuse. An immediate replay uses the same input. A unique KV salt forces prompt processing each time. Worker caches persist and may still warm across the campaign. The study alternates level order across rounds. Set a new `--seed` for independent background records on a subsequent run.

The report groups by shape and exposure type. It includes median output tokens/s end to end, aggregate decode tokens/s, median paired wall loss against the reference, observed loss range, slowest first token, stream gaps, read volume and retrieval score. The mixed case also reports the fourth client's first token and the incumbent p99 gap. See the [metric definitions](README.md#reproduce-the-statistics-offline). Per-client rates, starting and ending residency, worker read counters, speculative counts, output hashes and available memory are in the event log.

Each 99%, 95% and 90% screening result requires at least three matched fresh four-agent 256K batches, successful retrieval in every stream of those pairs, and median paired throughput meeting the threshold. The retrieval check looks for the key in the first 256 output characters. It only screens for recall. Ranges are observed variation, not confidence intervals. Incomplete campaigns withhold recommendations. Review latency, rejected trials and workload correctness before making a production change.

## Live procedure for a future authorized window

Use a dedicated idle Linux FitQ E2 deployment. This adapter expects the original trusted session helper, an existing verified table holder, the local model on port 8121, three TP workers, cgroup v2 and the original read-only shard layout. Coordinate a quiet window with builds and direct API users. The launcher lock excludes cooperating clients only. Keep a supervising operator and ordinary health monitoring available. Never use an untrusted engine directory.

Set `ENGINE` to the absolute path of the trusted E2 checkout, `TABLES` to the absolute shard directory and `OUT` to a new absolute directory for private results. Set `STUDY` as in the preview on the serving machine. The three explicit switches below are all required. Run only when the operator requests live testing.

```sh
python3 -IBu "$STUDY" --execute --allow-cache-change --allow-session-adjustment \
  --engine-dir "$ENGINE" --tables "$TABLES" --out "$OUT"
```

The runner uses the existing session's helper to lower protection temporarily to 1 GiB. This pauses automatic growth while retaining pressure shedding. Only clean pages in the two table files are targeted. The runner makes no system-wide cache flushes, model restarts, privilege changes or persistent settings changes. It checks for CPU and memory pressure, swap writes, Rust build activity, changed workers, counter mismatches, prefix hits and preemptions.

On normal completion, errors or a handled interruption, it attempts to restore a previous whole-GiB manual hold or the original automatic 158 GiB policy. It verifies the same owner, actual protection, recovery state and service health. Pressure may leave a smaller actual hold. If the owner changed or recovery failed, inspect the live session before using the supported recovery helper. Never apply a previous session's settings blindly.

The output directory holds a flushed JSONL event log and Markdown report. Inspect the final recovery event and the process exit status. Rebuild the table offline with the following command.

```sh
python3 -IB "$STUDY" --report "$OUT/observations.jsonl"
```

Keep local captures private. Publish only reviewed aggregate results. A subsequent campaign should use a new output directory.
