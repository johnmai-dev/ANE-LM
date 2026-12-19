#pragma once

#include "models/llm/qwen3_5.h"
#include <vector>

namespace ane_lm {

struct BenchmarkOptions {
    std::vector<int> prompt_tokens = {128, 512, 1024, 1920};
    int gen_tokens = 128;
    int repeats = 3;
    int warmup = 1;
    bool allow_context_overflow = false;
};

// Runs deterministic synthetic-token prefill/decode benchmarks and writes
// one CSV row per measured repeat to stdout. Tokenizer, sampling and
// detokenization are intentionally excluded; greedy argmax is included in
// decode time and also reported separately.
int run_benchmark(LLMModel& model, const BenchmarkOptions& options);

} // namespace ane_lm
