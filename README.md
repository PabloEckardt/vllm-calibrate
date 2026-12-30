# vLLM Calibrator

A proof of concept for choosing the next vLLM experiment from measured hardware and a workload. It surveys a Linux NVIDIA host, prints an ordered recommendation, and can save an offline HTML report and a replayable JSON survey. It never starts a model or changes a live configuration.

Use it as a command-line tool or as a skill for Claude Code or Codex. All three run the same [Python program](skills/vllm-calibrate/scripts/vllm_calibrate.py), which uses only the standard library.

## Requirements

- **Target:** Linux with Python 3.10 or later and `nvidia-smi`.
- **Your machine:** the target itself, or any machine with Python 3.10 or later and SSH access to it. SSH needs a verified host key and key-based login. Nothing is installed on the target.

## Install

### Claude Code

```sh
claude plugin marketplace add PabloEckardt/vllm-calibrate
claude plugin install vllm-calibrate@vllm-calibrate
```

Or link the skill from a checkout, if that name is unused:

```sh
mkdir -p "$HOME/.claude/skills"
ln -s "$PWD/skills/vllm-calibrate" "$HOME/.claude/skills/vllm-calibrate"
```

Then ask in plain words: “Can gpu-box serve four users with 8K prompts and 1K replies?”

### Codex

```sh
mkdir -p "$HOME/.agents/skills"
ln -s "$PWD/skills/vllm-calibrate" "$HOME/.agents/skills/vllm-calibrate"
```

In a new session: “Use $vllm-calibrate to survey gpu-box and check four independent 8K prompts with 1K replies.”

### Command line

From the root of a checkout:

```sh
export PATH="$PWD/bin:$PATH"
vllm-calibrate --help
```

## Survey a host

`gpu-box` stands for your SSH alias. Omit `--ssh gpu-box` when running on the target.

```sh
vllm-calibrate --ssh gpu-box --clients 4 --prompt-tokens 8192 --reply-tokens 1024
```

Add what you know about the deployment for a firmer answer. Replace every value with your own.

```sh
vllm-calibrate --ssh gpu-box --gpus 0,1 --port 8000 \
  --storage /srv/models/example/model-00001-of-00002.safetensors \
  --model-gib 48 --kv-capacity 65536 \
  --clients 4 --prompt-tokens 8192 --reply-tokens 1024
```

- `--gpus` lists devices in tensor-rank order.
- `--model-gib` is the total weight size held on the GPUs. Exclude CPU and SSD offload. The report illustrates even sharding at 0.90 memory utilization.
- `--kv-capacity` is one replica's `GPU KV cache size` from the vLLM startup log, without commas. Do not multiply it by GPU count. It applies to full-attention models only.
- `--seconds` sets the sampling window, from 1 to 30. `--port 0` disables HTTP. Metrics must be readable on the target's loopback address without authentication.

## Save, replay and compare

Use a new output name for every capture. Existing files are never overwritten.

```sh
mkdir -p reports
vllm-calibrate --ssh gpu-box --save reports/idle.json --html reports/idle.html
vllm-calibrate --snapshot reports/idle.json --clients 4 --prompt-tokens 8192 --reply-tokens 2048
```

Add `--compare` once per extra snapshot from the same host, GPU order and storage path. The primary capture drives the advice. Comparisons can show contention but do not establish its cause.

Surveys can include hostnames, storage paths and model names. Review them before sharing.

## What the survey measures

| Area | Observation | Use |
|---|---|---|
| CPU and RAM | Cores, NUMA, load, available and locked memory, cgroup limits, pressure, swap | Separate paging and other jobs from a slow inference step. |
| Storage | Filesystem, backing devices through LVM and encryption, links, space, activity, request times | Compare a quiet interval with normal load. Counters cover the whole device. |
| PCIe and GPUs | Memory, link generation and width, corrected errors, sampled traffic, peer access | Find the narrowest link. Verify it during real inference. |
| vLLM | Running and queued requests, token and preemption counters, worker placement | Check feasibility before a trial. This is not a throughput benchmark. |

## The optional probe

`--probe` takes a short memory and disk sample. Choose a quiet window and point `--storage` at a large, regular model file on the target.

It makes five 64 MiB memory copies, then up to 32 sequential 1 MiB reads and 64 random 4 KiB reads with direct I/O. It never writes to disk, flushes caches, allocates GPU memory or sends requests.

The probe defers when it sees serving traffic, GPU activity, swapping, low memory or host pressure. It also defers when a GPU appears to be in use and vLLM's counters cannot confirm that it is idle. These checks are heuristics. The results help choose the next measurement and are not peak hardware figures.

## Profiles for specific models and weight formats

Reports use general vLLM advice unless you pass `--profile`. A profile is a JSON file that adds a model's hardware limits, KV cache formula and extra experiments.

```sh
vllm-calibrate --ssh gpu-box --profile ./my-fp8-model.json
```

[Adding a profile](skills/vllm-calibrate/references/adding-profiles.md) has a template and the hardware limits of common formats such as FP8, INT4, AWQ, GPTQ and NVFP4. You can also ask Claude or Codex to write one for your model.

One profile is bundled. `--profile fitq` covers a DeepSeek V4.1 Flash checkpoint on a custom vLLM fork. It is a worked example unless you run that exact setup.

- [FitQ case study](skills/vllm-calibrate/references/fitq-v2.md): what changed between builds and what may transfer.
- [Engram memory benchmark](benchmarks/README.md): on that server, evicting 25.11 GiB of lookup rows cost about 2–2.5% of end-to-end throughput when the reduced run saw the input first. Recompute it offline with `python3 -IB benchmarks/summarize_engram.py`. The separate live benchmark sends requests and can change what is cached, so run it only on an idle, matching server.
- [Lower-RAM sweep](benchmarks/low-ram.md): the same server with 158 GiB down to 1 GiB of resident lookup rows, plus the memory it needs besides those rows. Recompute it with `python3 -IB benchmarks/summarize_sweep.py`.
- [FitQ V2 RAM results for four 256K clients](benchmarks/fitq-v2-ram.md) show 99.84% median wall throughput retained at 158 GiB versus 179 GiB. All five matched pairs met the 95% speed and latency thresholds. Only 90% passed the additional consistency check. Replay the comparisons offline with `python3 -IB benchmarks/summarize_qualification.py`.
- [Adaptive 12-hour protocol](benchmarks/qualification.md) sizes the study to available RAM. Preview the plan for a smaller machine offline with `python3 -IB benchmarks/qualification.py --ram-gib 128 --overhead-gib 45`. Running it live changes a server's memory protection and needs its operator's explicit approval.

## Rank measured trials

The bundled example uses **synthetic data** to show how a candidate with better throughput but longer pauses can lose.

```sh
vllm-calibrate --trials examples/paired-trials.csv
```

Replace it with your own paired runs. The [trial protocol](skills/vllm-calibrate/references/trial-protocol.md) covers the test order and CSV format. The thresholds are demonstration choices, so retest a winner on new inputs before adopting it.

## Development

The tests use temporary fixtures and mock SSH. They need no GPU.

```sh
python3 -IB -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
