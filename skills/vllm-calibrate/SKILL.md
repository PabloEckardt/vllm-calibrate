---
name: vllm-calibrate
description: Survey a Linux NVIDIA host that runs (or will run) vLLM, find the likely bottleneck, and plan or rank tuning trials. Use when vLLM is slow, runs out of memory, preempts requests or stalls streams, when asked how many users or how much context a GPU box can serve, when choosing --tensor-parallel-size, --max-num-seqs, --max-num-batched-tokens or --gpu-memory-utilization, when checking PCIe links, GPU peer access or model storage on an inference server, or when comparing vLLM benchmark runs. Works locally or over SSH and never changes the server.
---

# Calibrate vLLM

One bundled Python program surveys the host and prints advice. It does not launch models, send prompts, install anything or change settings. Keep it that way: propose changes to a live server, and let the user make them.

## Run it

```sh
python3 -IB "${CLAUDE_SKILL_DIR}/scripts/vllm_calibrate.py" --ssh HOST --clients 4 --prompt-tokens 8192 --reply-tokens 1024
```

If `${CLAUDE_SKILL_DIR}` was not already replaced with a real path, use the directory that holds this file. `vllm-calibrate` is the same program when the launcher is on `PATH`. Run `--help` for every option.

- **Where:** `--ssh HOST` takes an SSH alias or `user@host` with key-based login. It streams the program over standard input, so the target only needs Python 3.10+ and `nvidia-smi`. Drop `--ssh` when already on the Linux target. macOS and Windows can only run the SSH and offline modes.
- **If SSH fails:** report the error. Do not change the user's SSH configuration or accept a new host key for them.

## Get the inputs

Ask only for what you cannot find. Unknown values are fine to leave out, and the report says what is missing.

| Option | Where it comes from |
|---|---|
| `--clients`, `--prompt-tokens`, `--reply-tokens` | The user's goal. Count independent conversations and the full reply length. |
| `--kv-capacity` | `GPU KV cache size: N tokens` in the vLLM startup log, typed without commas. Use one replica's figure and do not multiply by GPU count. Full-attention models only. Read it again after changing GPUs or batch size. |
| `--model-gib` | Total weight size held on the GPUs, excluding CPU or disk offload. |
| `--gpus` | Tensor-rank order, such as `0,1`. Pass it when the report picks the wrong cards or says the inventory is mixed. |
| `--port` | The server's port on the target's loopback address. Defaults to 8000. |
| `--storage` | Absolute path of the model or offload file on the target. |
| `--profile` | Off by default. See [Profiles](#profiles). |

## Work through a tuning request

1. **Survey while the server is idle, then again under normal traffic.** Save each with `--save NEW.json`. Idle GPUs lower their PCIe link speed, so only trust link readings taken under load.
2. **Add `--probe` only in a quiet window.** It copies a little RAM and reads about 32 MiB from `--storage`. If it defers, leave the workload running and tell the user why. Do not work around the check.
3. **Replay without touching the host.** `--snapshot SAVED.json` accepts new workload numbers. `--compare OTHER.json` adds another capture from the same host, GPU order and storage path.
4. **Run trials on a test deployment** following the [trial protocol](references/trial-protocol.md). Read it before planning or judging any trial.
5. **Rank the results** with `--trials RESULTS.csv`. The CSV format is in the protocol.

Use `--json` when you need to read values programmatically. `--save` and `--html` refuse to overwrite files.

## Profiles

A profile is a small JSON file with facts about one model or weight format: hardware limits, a KV cache formula, batch sizes to try and extra experiments. Without one, the report uses general vLLM advice, which is right for most models.

- `--profile fitq` is bundled. Use it only when the server runs `deepseek-v4.1-flash-1214-fitq` or the user asks for it, and read the [FitQ case study](references/fitq-v2.md) first.
- `--profile PATH.json` loads the user's own. It also works with `--snapshot`, so a new profile can be tried without touching the server.

Suggest adding a profile when the model is quantized (FP8, INT8, INT4, AWQ, GPTQ, NVFP4, MXFP4, bitsandbytes or GGUF), when it has a sliding-window or hybrid KV cache, or when the user keeps repeating the same options. Follow [Adding a profile](references/adding-profiles.md), which lists each format's hardware limits and has a template. Offer first, then write the file in the user's project, not in this skill's directory.

## Report back

- Lead with the answer to the user's question, then any blocker, then the first experiment.
- `BLOCK` must be resolved first. `WAIT` means conditions are unsuitable right now. `CHECK` is an assumption to verify. `TEST` is a candidate experiment.
- A `?` is an unknown, never a zero. Without `--kv-capacity` the report cannot say whether a workload fits.
- "Fits estimate" covers memory only. It says nothing about speed.
- Separate what was measured from ceilings and estimates. Do not promise a speedup before a trial has shown it.
- Surveys contain hostnames, file paths and model names. Tell the user before they share one.
