# Adding a profile

A profile teaches the report about one model or weight format. It is data only, so no Python is needed. Start small: `name` is the only required field, and every fact you add should come from the model's files, its documentation or a measurement.

## Steps

1. **Identify the format.** Read `quantization_config` in the model's `config.json`. `quant_method` names the loader, such as `compressed-tensors`, `awq` or `gptq`. ModelOpt checkpoints use `hf_quant_config.json`. No entry usually means unquantized BF16 or FP16.
2. **Measure the weights.** Add up the `.safetensors` file sizes and pass the total in GiB as `--model-gib`. This is more reliable than estimating from bits per weight, because some layers often stay unquantized.
3. **Fill in the template** using the format table below.
4. **Read the KV cache size** from the startup log and pass it as `--kv-capacity`, without commas. Quantizing weights does not shrink the KV cache per token. It leaves more GPU memory for it.
5. **Try it offline:** `--snapshot SAVED.json --profile my-model.json`. Mistyped fields are rejected with a message.

## Template

An FP8 model that should run with FP8 activations:

```json
{
  "name": "my-model-fp8",
  "summary": "My model, FP8 W8A8 checkpoint",
  "model_id": "my-org/My-Model-FP8",
  "prompt_tokens": 8192,
  "reply_tokens": 1024,
  "batch_tokens": [1024, 2048, 4096],
  "requires": { "min_sm": 8.9 },
  "notes": [
    {
      "title": "Confirm the FP8 kernel",
      "text": "Check the startup log for the selected backend. A weight-only fallback keeps activations in 16-bit."
    }
  ]
}
```

## Common weight formats

GPU support by compute capability (`SM` in the report): 7.5 Turing, 8.0 and 8.6 Ampere, 8.9 Ada, 9.0 Hopper, 10.0 and up Blackwell.

| Format | Nominal weight size | `requires` | Worth a note |
|---|---|---|---|
| BF16, FP16 | 2 bytes per weight | none | The control for every comparison. |
| FP8 W8A8 | 1 byte | `"min_sm": 8.9` | Runs from 7.5, but older cards use 16-bit activations. Drop the limit if that is acceptable. |
| INT8 W8A8 | 1 byte | `"min_sm": 7.5, "max_sm": 9.0` | Documented as unsupported on 10.0 and newer. Use FP8 there. |
| INT4 W4A16 (compressed-tensors) | 0.5 byte plus scales | `"min_sm": 8.0` | Mainly saves memory. Compare speed at the target concurrency. |
| AWQ | 0.5 byte plus scales | `"min_sm": 7.5` | The AutoAWQ library is deprecated. New checkpoints use LLM Compressor. |
| GPTQ | 0.5 or 1 byte plus scales | `"min_sm": 7.0` | Check the bit width in `config.json`. |
| NVFP4, MXFP4 | about 4.5 and 4.25 bits | depends on the kernel | Check in the log whether activations also run in 4-bit. If not, vLLM uses a slower or weight-only path. |
| bitsandbytes | 4-bit or 8-bit | none | Needs the separate `vllm-bnb-plugin`. |
| GGUF | varies by variant | none | Needs `vllm-gguf-plugin`. vLLM calls it highly experimental. |

vLLM normally detects a quantized checkpoint, so `--quantization` is rarely needed. When it cannot run the requested activation format, it may fall back to 16-bit activations with only a warning. Set `VLLM_STRICT_QUANT_SCHEME=1` on a test deployment to make most of these fallbacks fail instead.

Support changes between releases. Confirm against the installed version and vLLM's pages on [quantization support](https://docs.vllm.ai/en/latest/features/quantization/) and [formats](https://docs.vllm.ai/en/latest/features/quantization/formats/).

Always compare output quality against the unquantized model before adopting a format. A speed test cannot show an accuracy loss.

## Fields

| Field | Meaning |
|---|---|
| `name` | Lowercase letters, digits, `.`, `_` or `-`. Required. |
| `summary` | One line for people reading the file. |
| `model_id` | Exact ID from `/v1/models`. A different live model blocks the plan. |
| `port` | Default for `--port`. |
| `prompt_tokens`, `reply_tokens` | Default workload per client. |
| `batch_tokens` | `--max-num-batched-tokens` values to try. |
| `requires` | Any of `gpus`, `min_sm`, `max_sm`, `min_vram_gib` (per GPU). A mismatch blocks the plan. |
| `notes` | Extra experiments, each with `title` and `text`. |
| `results` | Reference numbers: `note`, `columns` and `rows`, all text. State where they were measured. |
| `kv` | Formula for sliding-window or hybrid caches. See below. |
| `host_tables` | Lookup tables cached in host RAM: `label`, `gib`, `lend_gib` to leave reclaimable and `reserve_gib` of free memory to keep. |
| `live` | Reserved for the built-in `fitq` collector. Leave it out. |

## Hybrid KV caches

Leave `kv` out for ordinary full-attention models. The report then budgets clients × (prompt + reply) tokens.

Add it only when you know the engine's block layout. All fields are required. For `clients` sequences of `length` tokens:

```text
end     = min(max_sequence, length + lookahead)
growing = sum of count × ceil(end / tokens_per_block) over each [tokens_per_block, count] in "growing"
sliding = sliding_groups × (sliding_extra + ceil(2 × batch_tokens / sliding_block))
needed  = reserved + clients × (per_client + growing + sliding)
```

`pool` is the number of blocks available, in the units named by `unit`. `--kv-capacity` overrides it. `max_clients` and `max_sequence` bound what the formula has been checked for. See [fitq.json](../profiles/fitq.json) for a complete example, and check the result against the engine's own startup figures before relying on it.
