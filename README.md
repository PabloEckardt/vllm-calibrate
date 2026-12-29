# vLLM Calibrator

A proof of concept for choosing the next vLLM experiment from measured hardware and a workload. The CLI and the Codex skill share one Python program. It produces an ordered recommendation, an optional offline HTML report with a FitQ cache calculator, and a replayable JSON survey. It never starts a model or changes a live configuration.

## Quick start

Use Python 3.10 or later on a Linux NVIDIA host, or run the survey from another machine over SSH. The [collector](skills/vllm-calibrate/scripts/vllm_calibrate.py) uses only the Python standard library. It reads available Linux counters and uses NVIDIA’s `nvidia-smi` for GPU measurements.

Start in the root of a checkout. These examples use `gpu-box` as a placeholder for an existing SSH alias with a verified host key and non-interactive access. Omit `--ssh gpu-box` when running on the Linux target itself. The SSH mode streams the collector over standard input and leaves the reports on the calling machine.

```sh
export CALIBRATOR="$PWD"
export PATH="$CALIBRATOR/bin:$PATH"
vllm-calibrate --help
vllm-calibrate --ssh gpu-box
```

To use the [Codex skill](skills/vllm-calibrate/SKILL.md), install the entire skill directory with its script and references. From a standalone checkout, a personal symlink is sufficient if the destination is unused.

```sh
mkdir -p "$HOME/.agents/skills"
ln -s "$CALIBRATOR/skills/vllm-calibrate" "$HOME/.agents/skills/vllm-calibrate"
```

In a new session, ask Codex to “Use $vllm-calibrate to survey gpu-box and check four independent 8K prompts with 1K replies.”

## Measure and replay

For an optional memory copy and short read test, choose a quiet window. Replace the example storage path with an existing large, regular model file on the target.

```sh
mkdir -p "$CALIBRATOR/reports"
vllm-calibrate --ssh gpu-box --profile stock --probe \
  --storage /srv/models/example/model-00001-of-00002.safetensors \
  --save "$CALIBRATOR/reports/idle.json" \
  --html "$CALIBRATOR/reports/idle.html"
```

Use new output names for every capture. The HTML opens locally without a server. Recalculate a larger reply budget from a saved snapshot without contacting the target.

```sh
vllm-calibrate --snapshot "$CALIBRATOR/reports/idle.json" \
  --clients 4 --prompt-tokens 8192 --reply-tokens 2048
```

Add `--compare` with one or more other snapshots, one flag per file, to compare pressure, memory protection, generated tokens, GPU traffic and disk use on the same host, model profile, GPU order and storage path. The primary capture drives the advice. Comparison samples can show contention but do not establish causation.

## Specify a workload

Example for a hypothetical Linux host named `inference`. Replace the device order, model size, storage path and measured capacity. The example file is on that target.

```sh
vllm-calibrate --ssh inference --profile stock \
  --gpus 0,1 --port 8000 --storage /srv/models/example/model-00001-of-00002.safetensors \
  --model-gib 48 --kv-capacity 65536 --clients 4 --prompt-tokens 8192 --reply-tokens 1024
```

- Select devices in tensor-rank order. `--model-gib` means the total device-resident weight size across the replica. Exclude CPU and SSD offload. The report illustrates even sharding and a 0.90 trial fraction. Confirm model divisibility, asymmetric ranks, graph capture, temporary buffers and KV headroom.
- Supply the replica's startup KV token count for ordinary full-attention models only. Do not multiply by GPU count. Otherwise the tool calls for measurement. Check independent histories with output and allocator margin at each new batch size.
- Auto mode identifies the specific EPYC model ID. The matching-fork path checks for three 80 GB class SM80 GPUs and matches live workers, session and launch record where available. Unverified pool sizes are labeled projections. `--reserve-gib 16` and `--lend-gib 25` control the FitQ planning ceiling. The program does not lock, unlock or allocate Engram tables.
- Use `--seconds` from 1 to 30 for the passive sampling window. `--port 0` disables HTTP. Metrics require unauthenticated loopback access. Missing counters, protected endpoints and unsupported drivers reduce confidence. `--json` includes telemetry such as individual GPU link maxima, NUMA IDs, power limits and temperature.

## What the survey measures

| Area | Observation | What to do with it |
|---|---|---|
| CPU and RAM | Affinity, cores, NUMA, load, memory available, locked memory, cgroup limits, pressure and swap deltas | Separate paging and build contention from a slow inference step. |
| SSD | Filesystem, backing devices through LVM and encryption, negotiated links, space, activity and request times | Compare a quiet interval with representative load. The whole device may include unrelated work. |
| PCIe and GPUs | Selected ranks, per-card free and total memory, negotiated generation and width, corrected-error changes, traffic sample, peer-read status | Use the narrowest link and peer matrix to choose a collective experiment. Verify during actual inference. |
| vLLM | Running and queued requests, changes in token and preemption counters, FitQ launch settings and verified holder when available | Check feasibility before scheduling a paired trial. A short sample is unsuitable as an end-to-end throughput benchmark. |

`--probe` adds five copies of 64 MiB between two memory buffers, then up to 32 sequential 1 MiB reads and 64 random aligned 4 KiB reads at queue depth one. It uses an existing regular, non-sparse local file, opened read-only with direct I/O. It skips unsupported paths. The read loop checks a six-second budget between operations. A blocking system call can exceed that budget. The copy includes cache effects. During direct reads the CLI also records process read accounting and block counters. Physical I/O sizes and timings may differ because of split requests, filesystem metadata and unrelated activity. Use these short samples to choose the next measurement. Peak DRAM and SSD performance require dedicated benchmarks. No GPU buffers, model requests, bulk reads, cache flushes, disk writes or privileged operations are required.

The probe defers on observed serving traffic, uncertain counters for a detected service, elevated GPU activity, swap movement, low memory or pressure. CPU pressure of 10% or more defers the probe. A device at least 25% busy skips direct reads. The guards are heuristics. Choose a quiet window and keep normal monitoring in place. The survey data can include local hostnames, storage paths and model identifiers. Review before sharing.

## What the V2 improvement means

The historical control was already a custom DeepSeek 1214 FitQ stack. On EPYC, the four-client warm 4K combined decode rate went from 173.42 to 171.44 to 247.63 tokens/s across original, V1 and V2. V1 made more cache space usable. V2 also changed reductions, overlap, speculative width and mixed scheduling. Ordinary vLLM arguments cover only a subset. The [study and comparison protocol](skills/vllm-calibrate/references/fitq-v2.md) distinguish portable trials from work requiring a matching engine fork. No percentage is predicted for another machine.

## Engram memory benchmark

On the shared EPYC server, evicting 25.11 GiB of Engram rows cost about **2–2.5% end-to-end throughput** by workload when the reduced run saw the input first. Repeated single-client prompts saw little change. Leaving those rows reclaimable lets the OS keep them hot when memory is available.

[Read the paired 158 vs 183.11 GiB study](benchmarks/README.md) or [inspect the individual measurements](benchmarks/engram-epyc.csv). The study measures prompt latency, streaming gaps, generation throughput and worker storage reads. It separates new inputs from repeated ones and includes a full-RAM repeat as a control. These data apply to one custom FitQ server.

The [lower-RAM sweep](benchmarks/low-ram.md) extends the test down to 1 GiB of resident Engram rows. It reports first-request and repeat performance at six footprints, the container's other RAM and the separate startup requirement. The 1 GiB figure describes cached rows at the start of a request on an already loaded server.

Recompute the results with no server or GPU from the checkout root.

```sh
python3 -IB "$PWD/benchmarks/summarize_engram.py"
python3 -IB "$PWD/benchmarks/summarize_sweep.py"
```

The separate live benchmark sends synthetic requests and can change the residency of two model files when explicitly enabled. The standard CLI and its optional read probe never perform those experiments.

## Plan an adaptive 12-hour RAM study

The [qualification protocol](benchmarks/qualification.md) sizes the Engram sweep to available RAM and cgroup headroom. It reserves five hours for maximum-context tests and one hour for restoring the session and reporting. The report compares tokens/s and latency against a fixed reference and evaluates 99%, 95% and 90% throughput targets.

Preview a smaller machine from the checkout root. This example uses assumed overhead and requires no server.

```sh
python3 -IB "$PWD/benchmarks/qualification.py" --ram-gib 128 --overhead-gib 45
```

Live operation requires a separate explicit request, an idle matching E2 deployment and the permissions described in the protocol. A projected cache budget cannot demonstrate that the machine can start the model.

## Screen measured experiments

The following example uses **synthetic data** to demonstrate why a candidate with better throughput but longer stream pauses can lose.

```sh
vllm-calibrate \
  --trials "$CALIBRATOR/examples/paired-trials.csv"
```

Replace the example with real paired trials. Keep one row for every workload, pair and profile, including failed runs. Use `baseline` for the control and at least three pairs per workload. Record comparable throughput in tokens/s, time to first token and the p95 inter-token gap in milliseconds. Correctness is 1 or 0. Include preemptions and errors as counts. The scorer compares median ratios with equal workload weights. Its conservative thresholds are demonstration choices. Replay on new inputs before adopting a winning configuration.

## Offline development checks

Run the unit tests with the checkout variable from the quick start. They use temporary fixtures, mock SSH and require no GPUs.

```sh
python3 -IB -m unittest discover -s "$CALIBRATOR/tests" -v
```
