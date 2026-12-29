---
name: vllm-calibrate
description: Inspect a Linux NVIDIA inference machine, identify likely vLLM bottlenecks, and plan or compare calibration trials. Use for GPU placement, PCIe or peer access, SSD-backed tables, host RAM, KV capacity, prefill stalls, speculative decoding and the EPYC FitQ V1/V2 tuning path.
---

# Calibrate vLLM

Start with the user's workload and the target server. Keep production available. The bundled [calibrator](scripts/vllm_calibrate.py) needs Python 3.10+ and uses available Linux and NVIDIA utilities. Its report is advice. It does not launch models, send prompts, change locks, or set link speeds.

## Measure

- Run `vllm-calibrate --ssh HOST` using the operator’s SSH alias, or invoke the bundled Python script with the same arguments if the launcher is unavailable. The SSH mode sends the same Python source over standard input. Nothing is installed on the server. For a local Linux machine, run the bundled script there without SSH.
- Select the GPUs used by the inference engine. Prefer observed worker placement. On mixed rigs use `--gpus 0,1,4` only when those are the intended devices. Do not count display cards or infer tensor parallel compatibility solely from aggregate VRAM.
- Point `--storage` at the actual model or offload file on the target. For a bounded RAM copy and direct SSD reads, add `--probe` during an idle interval. If the check defers, leave the workload running. Repeat the passive survey during representative traffic to see negotiated links and utilization. An idle link can downshift.
- Use `--clients`, `--prompt-tokens`, and `--reply-tokens` for the deployment goal. Count independent histories and reserve the full output. Select `--profile fitq` only for the 1214 SM80 study. The general path is `--profile stock`. Supply `--model-gib` for total device-resident weights. For ordinary full-attention models use `--kv-capacity` with the measured token capacity of one replica, across all its ranks. Recheck after changing topology or batch size.
- Use `--json` for machine-readable output. `--save` and `--html` each take a new local destination. Replay the JSON using `--snapshot` and a different client count or context without touching the target. Add `--compare` once per other saved window on the same host, profile, GPU order and storage path. The primary window controls recommendations. Compare readings from quiet and busy intervals, then use paired trials to attribute changes. A missing measurement is unknown. Distinguish observed traffic from bandwidth ceilings and short synthetic read tests.

## Engram residency

For a RAM tradeoff, distinguish the verified lock from resident lookup pages and worker cache hits. Compare first-token latency, wall and decode throughput, pauses and worker disk reads. Separate first exposure and repeated prompts. A new KV salt can force prefill while the worker row cache stays warm. The [reference notes](references/fitq-v2.md) include measurements from 1 through 158 GiB. For minimum-RAM questions, report starting and ending residency, other container memory, existing swap and the launcher's available-memory threshold. Distinguish a smaller cache on a running server from a cold start on a smaller machine. The repository's separate live benchmark changes cache state and sends requests. Use it only for an explicitly authorized experiment on an idle matching deployment.

## Adaptive 12-hour study

Use the repository's [qualification protocol](https://github.com/PabloEckardt/vllm-calibrate/blob/main/benchmarks/qualification.md) for the four-agent 256K study. The standalone skill contains only the survey tool. The study defaults to an offline plan. Do not execute or schedule a live study until the operator requests it. During an authorized run use the measured RAM budget, a fixed reference, pressure checks and the recovery window. Label partial references. Report paired throughput and the smallest tested footprint meeting each threshold. Withhold decisions for incomplete runs or insufficient matched trials.

## Interpret and validate

Read the [EPYC case study and trial protocol](references/fitq-v2.md) for replicated experiments or custom transport and scheduler work. Lead with blockers and the first experiment. Report the measured device order, active PCIe speeds, peer matrix, available host memory, disk load, proposed batch sizes and excluded trials. When the rig already serves E2, keep that profile as the control. Separate supported engine arguments, matching-fork experiments and host policy. Keep other processes' GPU reservations, memory margins, link stability mitigations and existing workload limits in place.

Measure on a test deployment before adopting anything. Match model revision, quantization, sampling, context, concurrency, prompts, prefix-cache state, power and devices. Compare warm generation, cold time to first token, and pauses on existing streams when a new prompt arrives. Report validation failures alongside gains. Reject configurations that fail correctness, run out of memory, preempt requests or produce hardware errors.

Use `--trials` with a paired CSV to rank measured candidates offline. Present the ranking as a screening decision. Explain remaining uncertainty and how to restore the baseline. Never promise the EPYC deltas on new hardware.
