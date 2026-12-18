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

## Requirements

- macOS 13.0+
- Apple Silicon (M1/M2/M3/M4/M5)

## Acknowledgments

- [maderix/ANE](https://github.com/maderix/ANE) - Training neural networks on Apple Neural Engine via reverse-engineered private APIs
- [llama.cpp](https://github.com/ggml-org/llama.cpp) - LLM inference in C/C++
