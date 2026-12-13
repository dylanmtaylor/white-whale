// The table of every native setting read through the strict readers of env_flag.cuh, and the
// boot cross-check that mirrors the Rust registry (docs/notes/code-review-ops-2026-12-13.md, H3).
//
// src/env_registry.rs calls ds_env_native_check before the model opens: every listed setting that
// is set is parsed with the same function its reader uses, and each invalid value comes back as
// one line in the shape of the Rust refusal. The registry tests keep this table equal to the
// native read sites (`ww_env_bool01` / `ww_env_int` / `ww_env_choice` calls), its switches in
// env_registry::BOOL01, its integers in env::INTS with the same range, and its parsers in
// agreement with the Rust ones (ds_env_native_check_in).
//
// Not listed: the four readers whose parse is shared with a runtime flag's `encode`
// (WW_EXPAND_PREPARE_V2, WW_FAST_ATTN_V2, WW_FAST_ATTN_V3, WW_FAST_ATTN_V3_MIN_ROWS). Their
// parsers match exactly ("1", or digits up to 4096), so no other value reads as on, and the Rust
// boot check validates them with the runtime flag validators.
#include "env_flag.cuh"
#include <cstring>
#include <algorithm>
#include <string>

namespace {

// kind: 'b' = a 0/1 switch, 'i' = an integer in [lo, hi], 'c' = one word of `choices`.
struct NativeEnv {
    const char *name;
    char kind;
    long lo, hi;
    const char *choices;
};

constexpr NativeEnv NATIVE_ENV[] = {
    {"WW_ASYNC_TRANSIENTS", 'b', 0, 0, nullptr},
    {"WW_BATCH_TOPK", 'b', 0, 0, nullptr},
    {"WW_COLLECT_SLICES", 'i', 1, 8, nullptr},
    {"WW_DECODE_GRAPH_STRICT", 'b', 0, 0, nullptr},
    {"WW_DOT_TILE", 'b', 0, 0, nullptr},
    {"WW_DRAFT_EXPERT_GROUP", 'b', 0, 0, nullptr},
    {"WW_EXPERT_EPILOGUE_FUSE", 'b', 0, 0, nullptr},
    {"WW_EXPERT_FLAT", 'b', 0, 0, nullptr},
    {"WW_FAST_BUILD", 'b', 0, 0, nullptr},
    {"WW_FREE_ALL_DEVICES", 'b', 0, 0, nullptr},
    {"WW_FREE_BATCH_SPIN_US", 'i', 0, 2147483647, nullptr},
    {"WW_FUSED_GEMV", 'b', 0, 0, nullptr},
    {"WW_HALF_COLLECT", 'b', 0, 0, nullptr},
    {"WW_HALVES_CONCURRENT", 'b', 0, 0, nullptr},
    {"WW_HOP_FUSION_TP_RETURN", 'c', 0, 0, "push,direct"},
    {"WW_MOE_CUDA_GRAPH_TRACE", 'b', 0, 0, nullptr},
    {"WW_MOE_INLINE_WIDE", 'b', 0, 0, nullptr},
    {"WW_PINNED_H2D", 'b', 0, 0, nullptr},
    {"WW_POOL_SLACK_FREE", 'c', 0, 0, "0,1"},
    {"WW_PREFILL_BLAS", 'b', 0, 0, nullptr},
    {"WW_PREFILL_LT", 'b', 0, 0, nullptr},
    {"WW_PREFILL_SAMPLED_TOPK", 'b', 0, 0, nullptr},
    {"WW_RECIPE_ASYNC_META", 'b', 0, 0, nullptr},
    {"WW_RELEASE_TRACE", 'b', 0, 0, nullptr},
    {"WW_ROUTE_TOPK_V2", 'b', 0, 0, nullptr},
    {"WW_SLOT_ASYNC_ALLOC", 'b', 0, 0, nullptr},
    {"WW_SLOT_FREE_ALL", 'b', 0, 0, nullptr},
    {"WW_SLOT_POOL_INTERNAL_DEPS", 'b', 0, 0, nullptr},
    {"WW_STABLE_DOT_WS", 'b', 0, 0, nullptr},
    {"WW_STAGE_STREAM", 'b', 0, 0, nullptr},
    {"WW_WOB_SLICES", 'i', 1, 8, nullptr},
    {"WW_XFER_COLLECT", 'b', 0, 0, nullptr},
};

// Appends the refusal line for an invalid value; returns whether `v` is valid.
bool check_one(const NativeEnv &e, const char *v, std::string &out) {
    int b = -1, i = 0;
    long n = 0;
    std::string accepts;
    bool ok = true;
    switch (e.kind) {
    case 'b':
        ok = ww_env_parse_bool01(v, &b);
        accepts = "0 or 1";
        break;
    case 'i':
        ok = ww_env_parse_int(v, e.lo, e.hi, &n);
        accepts = "an integer " + std::to_string(e.lo) + "..=" + std::to_string(e.hi);
        break;
    default:
        ok = ww_env_parse_choice(v, e.choices, &i);
        accepts = e.choices;
        break;
    }
    if (!ok) out += std::string(e.name) + "=\"" + v + "\" is invalid: accepted " + accepts + " or \"\" (unset)\n";
    return ok;
}

int finish(const std::string &text, int invalid, char *out, int cap) {
    if (out && cap > 0) {
        const size_t n = std::min(text.size(), size_t(cap - 1));
        std::memcpy(out, text.data(), n);
        out[n] = '\0';
    }
    return invalid;
}

}  // namespace

// The process environment: the number of invalid settings; `out` gets one line per refusal.
extern "C" int ds_env_native_check(char *out, int cap) {
    std::string text;
    int invalid = 0;
    for (const NativeEnv &e : NATIVE_ENV) invalid += !check_one(e, ds_getenv_flag(e.name), text);
    return finish(text, invalid, out, cap);
}

// The same check over `n` given name/value pairs instead of the environment (the parity tests).
extern "C" int ds_env_native_check_in(const char *const *names, const char *const *values, int n, char *out,
                                      int cap) {
    std::string text;
    int invalid = 0;
    for (const NativeEnv &e : NATIVE_ENV) {
        for (int k = 0; k < n; ++k)
            if (std::strcmp(names[k], e.name) == 0) invalid += !check_one(e, values[k], text);
    }
    return finish(text, invalid, out, cap);
}

// The table, one `NAME:b`, `NAME:i:LO:HI` or `NAME:c:WORD,WORD` line per entry (the registry tests).
extern "C" int ds_env_native_table(char *out, int cap) {
    std::string text;
    for (const NativeEnv &e : NATIVE_ENV) {
        text += std::string(e.name) + ":" + e.kind;
        if (e.kind == 'i') text += ":" + std::to_string(e.lo) + ":" + std::to_string(e.hi);
        if (e.kind == 'c') text += std::string(":") + e.choices;
        text += "\n";
    }
    return finish(text, int(sizeof NATIVE_ENV / sizeof NATIVE_ENV[0]), out, cap);
}
