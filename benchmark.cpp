#include "benchmark.h"

#include <ane_lm/common.h>
#include "core/ane_runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace ane_lm {
namespace {

struct RunResult {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double argmax_ms = 0.0;
    ANEStats prefill_stats;
    ANEStats decode_stats;
};

std::vector<int> synthetic_tokens(int count, int vocab_size) {
    std::vector<int> tokens;
    tokens.reserve(count);
    uint32_t state = 0x9e3779b9u;
    for (int i = 0; i < count; i++) {
        state = state * 1664525u + 1013904223u;
        tokens.push_back((int)(state % (uint32_t)vocab_size));
    }
    return tokens;
}

int argmax(const float* logits, int vocab_size) {
    int best = 0;
    float best_value = logits[0];
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > best_value) {
            best_value = logits[i];
            best = i;
        }
    }
    return best;
}

bool run_once(LLMModel& model, const std::vector<int>& prompt,
              int gen_tokens, RunResult* result) {
    model.reset();

    ane_reset_stats();
    Timer prefill_timer;
    float* logits = nullptr;
    for (int i = 0; i < (int)prompt.size(); i++) {
        const bool need_logits = (i + 1 == (int)prompt.size());
        logits = model.forward(prompt[i], i, need_logits);
        if (!logits) {
            fprintf(stderr, "benchmark: prefill failed at token %d\n", i);
            return false;
        }
    }
    result->prefill_ms = prefill_timer.elapsed_ms();
    result->prefill_stats = ane_stats();

    ane_reset_stats();
    Timer decode_timer;
    double argmax_ms = 0.0;
    int next_token = 0;
    {
        Timer argmax_timer;
        next_token = argmax(logits, model.vocab_size());
        argmax_ms += argmax_timer.elapsed_ms();
    }
    for (int i = 0; i < gen_tokens; i++) {
        const int pos = (int)prompt.size() + i;
        logits = model.forward(next_token, pos, true);
        if (!logits) {
            fprintf(stderr, "benchmark: decode failed at step %d\n", i);
            return false;
        }
        Timer argmax_timer;
        next_token = argmax(logits, model.vocab_size());
        argmax_ms += argmax_timer.elapsed_ms();
    }
    result->decode_ms = decode_timer.elapsed_ms();
    result->argmax_ms = argmax_ms;
    result->decode_stats = ane_stats();
    return true;
}

} // namespace

int run_benchmark(LLMModel& model, const BenchmarkOptions& options) {
    if (options.prompt_tokens.empty() || options.gen_tokens <= 0 ||
        options.repeats <= 0 || options.warmup < 0) {
        fprintf(stderr, "benchmark: invalid options\n");
        return 1;
    }
    for (int prompt_tokens : options.prompt_tokens) {
        if (prompt_tokens <= 0) {
            fprintf(stderr, "benchmark: prompt token counts must be positive\n");
            return 1;
        }
        const int capacity = model.context_capacity();
        if (!options.allow_context_overflow && capacity > 0 &&
            prompt_tokens + options.gen_tokens > capacity) {
            fprintf(stderr,
                    "benchmark: prompt_tokens (%d) + gen_tokens (%d) exceeds "
                    "KV cache capacity (%d); pass --allow-context-overflow to "
                    "benchmark the current ring-cache behavior anyway\n",
                    prompt_tokens, options.gen_tokens, capacity);
            return 1;
        }
    }

    ane_set_stats_enabled(true);

    printf("prompt_tokens,gen_tokens,repeat,prefill_ms,prefill_tps,"
           "decode_ms,decode_tps,total_ms,argmax_ms,"
           "prefill_ane_evals,prefill_ane_eval_ms,prefill_pack_ms,"
           "prefill_unpack_ms,decode_ane_evals,decode_ane_eval_ms,"
           "decode_pack_ms,decode_unpack_ms\n");
    fflush(stdout);

    for (int prompt_tokens : options.prompt_tokens) {
        const std::vector<int> prompt =
            synthetic_tokens(prompt_tokens, model.vocab_size());

        for (int i = 0; i < options.warmup; i++) {
            RunResult ignored;
            if (!run_once(model, prompt, options.gen_tokens, &ignored)) {
                ane_set_stats_enabled(false);
                return 1;
            }
        }

        for (int repeat = 0; repeat < options.repeats; repeat++) {
            RunResult result;
            if (!run_once(model, prompt, options.gen_tokens, &result)) {
                ane_set_stats_enabled(false);
                return 1;
            }
            const double prefill_tps =
                prompt_tokens / (result.prefill_ms / 1000.0);
            const double decode_tps =
                options.gen_tokens / (result.decode_ms / 1000.0);
            printf("%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
                   "%llu,%.3f,%.3f,%.3f,%llu,%.3f,%.3f,%.3f\n",
                   prompt_tokens, options.gen_tokens, repeat,
                   result.prefill_ms, prefill_tps,
                   result.decode_ms, decode_tps,
                   result.prefill_ms + result.decode_ms, result.argmax_ms,
                   (unsigned long long)result.prefill_stats.eval_count,
                   result.prefill_stats.eval_ms,
                   result.prefill_stats.pack_ms,
                   result.prefill_stats.unpack_ms,
                   (unsigned long long)result.decode_stats.eval_count,
                   result.decode_stats.eval_ms,
                   result.decode_stats.pack_ms,
                   result.decode_stats.unpack_ms);
            fflush(stdout);
        }
    }

    ane_set_stats_enabled(false);
    return 0;
}

} // namespace ane_lm
