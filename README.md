# ANE-LM

LLM inference on Apple Neural Engine (ANE) using private `AppleNeuralEngine.framework` APIs. 
## Supported Models

- Qwen3 (dense)
- Qwen3.5 (dense, text-only)

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## Usage

![image](assets/image.png)

Download a supported model (e.g. `Qwen3-0.6B` or `Qwen3.5-0.8B` in safetensors format), then:

```bash
# Single-shot generation
./build/ane-lm generate --model /path/to/Qwen3.5-0.8B --prompt "Hello"

# Interactive chat
./build/ane-lm chat --model /path/to/Qwen3.5-0.8B

# Pre-convert weights (BF16 -> FP16, speeds up subsequent loads)
./build/ane-lm convert --model /path/to/Qwen3.5-0.8B

# Benchmark prefill/decode with deterministic synthetic tokens (CSV on stdout)
./build/ane-lm bench --model /path/to/Qwen3-0.6B \
  --prompt-tokens 128,512,1024,1920 --gen-tokens 128 --repeats 3 --warmup 1
```

### Options

```
--model <path>       Path to model directory (required)
--prompt <text>      Input prompt (generate mode, default: "Hello")
--max-tokens N       Max tokens to generate (default: unlimited)
--temp T             Temperature (default: 0.6)
--repeat-penalty P   Repetition penalty (default: 1.2, 1.0=off)
--enable-thinking    Enable thinking/reasoning mode
--no-ane-cache       Disable persistent ANE compile cache
-v, --verbose        Show detailed initialization info
```

### Benchmark options

```
--prompt-tokens N[,N...] Prompt lengths (default: 128,512,1024,1920)
--gen-tokens N           Decode steps per run (default: 128)
--repeats N              Measured repeats per prompt length (default: 3)
--warmup N               Warmup runs per prompt length (default: 1)
--allow-context-overflow Allow prompt+gen beyond KV cache capacity
```

The benchmark uses deterministic synthetic token IDs and greedy argmax. It
excludes tokenization, sampling, and detokenization, so it measures the model
forward path rather than end-to-end chat latency. CSV rows include prefill and
decode throughput plus ANE eval count/time and IOSurface pack/unpack time.
Model load time is printed to stderr. Run once with `--no-ane-cache` and once
with the cache enabled to separate cold-compile from warm-cache behavior.
Energy is not measured by `bench`; use `powermetrics` externally when needed.

## Performance

Measured on MacBook Pro (Apple M1 Pro, 32 GB, macOS 27.3), `bench` mode,
128 generated tokens, median of 3 repeats after 1 warmup:

| Model | Prompt tokens | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| Qwen3-0.6B | 128 | 217.0 | 12.21 |
| Qwen3-0.6B | 512 | 186.0 | 12.37 |
| Qwen3-0.6B | 1024 | 168.8 | 12.62 |
| Qwen3-0.6B | 1920 | 126.0 | 11.86 |
| Qwen3.5-0.8B | 128 | 162.1 | 12.20 |
| Qwen3.5-0.8B | 512 | 181.1 | 14.13 |
| Qwen3.5-0.8B | 1024 | 163.1 | 13.51 |
| Qwen3.5-0.8B | 1920 | 132.4 | 12.48 |

Prefill is chunked: projections, output projection and FFN run 32 tokens
per ANE evaluation (the MIL spatial dimension), while attention, KV cache
and Qwen3.5 DeltaNet recurrence stay on CPU in token order. CPU attention
heads run on a persistent thread pool for contexts of 256+ tokens.

## Implementation notes

- Fused projections (QKV, gate+up, DeltaNet qkv+z) concatenate weight rows
  CPU-side into a single matmul kernel instead of multi-weight MIL graphs.
  On macOS 27.3 the private ANE compiler rejects three-weight-blob graphs
  with realistic (incompressible) weights
  (`verifyBundleAtPath: invalid model`); single-blob graphs compile fine.
  The FFN therefore runs as gate+up matmul, CPU SiLU*mul, down matmul.
- Keeping the resident ANE model count low matters: around ~150 resident
  models, evaluations start aborting on macOS 27.3. Row-concatenated
  projections and 32768-row LM-head chunks keep the count down, and a
  failed evaluation is retried with a short pause as a safety net.
- Prefill skips the final norm and LM head for all but the last prompt
  token.

## Requirements

- macOS 13.0+
- Apple Silicon (M1/M2/M3/M4/M5)

## Acknowledgments

- [maderix/ANE](https://github.com/maderix/ANE) - Training neural networks on Apple Neural Engine via reverse-engineered private APIs
- [llama.cpp](https://github.com/ggml-org/llama.cpp) - LLM inference in C/C++
