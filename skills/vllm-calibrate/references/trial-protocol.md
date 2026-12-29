# Trial protocol

How to test a vLLM change so the result can be trusted. Use a test deployment and keep production available.

## Compare like with like

Within a pair, match the model revision, quantization, sampling, context length, concurrency, prompts, prefix-cache state, GPU order and power limits. Change one thing at a time. Interleave the profiles (A, B, B, A) so that drift does not favour one of them.

Measure three things separately, because a change often improves one at the cost of another:

- **Warm decode:** combined tokens per second once every stream is generating.
- **Cold first token:** the slowest time to first token with fresh prompts and no prefix-cache hits.
- **Stream gaps:** the p95 pause on existing streams, including when a new long prompt arrives.

## Trial order

1. **Save the baseline.** Record the image or version, launch arguments, device order, error counters, workload and the command that restores it. Measure one client and the target concurrency.
2. **Fit memory before chasing speed.** Check the smallest GPU, that the model divides across the chosen GPU count, and the KV cache size printed at startup. For full-attention models, a useful lower bound is clients × (prompt + reply) tokens. Allow extra for block rounding and lookahead. Models with sliding-window or hybrid caches need vLLM's own figures.
3. **Sweep `--max-num-batched-tokens`** with chunked prefill on and `--max-num-seqs` fixed. Smaller steps usually smooth existing streams and slow new prompts. Read the KV cache size again at each step.
4. **Raise `--gpu-memory-utilization` slowly,** and only after measuring peak memory during the longest prefill. A value that works on one machine may run out of memory on another.
5. **Test GPU count and placement.** If the model fits on one GPU, measure that first. With narrow links or no peer access, compare tensor parallelism with pipeline parallelism or fewer GPUs.
6. **Test speculative decoding last.** Measure acceptance and verification cost at each concurrency. A setting that helps one client can hurt four.
7. **Finish with realistic work.** Run long independent prompts, mixed traffic and a real task with a checkable answer. Watch preemptions, swap, disk latency and PCIe errors. Passing a capacity test does not prove output quality.

Restore the baseline if validation fails. See the vLLM [engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/) and [optimization guide](https://docs.vllm.ai/en/stable/configuration/optimization/), and check the installed version's `--help`, because defaults change between releases.

## Read the survey correctly

- The PCIe figure is the one-way line rate for the link's current speed. The traffic figure is a short sample. Neither is a measured collective bandwidth. [NVIDIA's guide](https://docs.nvidia.com/deploy/nvidia-smi/index.html) explains current and maximum links.
- A busy disk is a reason to repeat the survey. Check for other jobs, swap and concurrent writes before blaming storage.
- Direct reads bypass the page cache. They estimate the cost of a miss, not typical load time.

## Record results

Write one row per profile, workload and pair, then run `--trials RESULTS.csv`.

```csv
profile,workload,pair,tps,ttft_ms,p95_gap_ms,correct,preemptions,errors
baseline,short,1,100,200,30,1,0,0
candidate,short,1,112,206,31,1,0,0
```

- Name the control `baseline`. Provide at least three matched pairs per workload.
- `correct` is 1 only when the expected output or task check passed, otherwise 0.
- Count timeouts, hardware faults and out-of-memory failures in `errors`. Keep failed rows.

The program compares median paired ratios for each workload, then the geometric mean across workloads. Its thresholds are starting points. Retest the winner on new inputs before adopting it.
