// Engine environment flags: `WW_*` names, legacy `DS4_*` spelling as a deprecated alias.
// The one place in the native code that knows about the alias (src/env.rs is the Rust twin;
// docs/notes/rename-white-whale-2026-12-09.md, "Stage 1b"). release_trace.cuh includes this header, and
// build.rs pre-includes that one into every native TU, so every reader can call ds_getenv_flag.
//
// ds_getenv_flag("WW_X") returns getenv("WW_X"); when that is unset it returns the legacy
// getenv("DS4_X") and logs `env: DS4_X is deprecated, use WW_X` once per variable. When both are
// set and differ, WW_X wins and a warning is logged once. In the server the Rust boot step
// (env::normalize_process_env) has already exported every legacy value under its WW_ name and removed
// the legacy variable, so this fallback (and its log line) only fires in standalone native tests.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

inline const char *ds_getenv_flag(const char *ww_name) {
    const char *value = std::getenv(ww_name);
    if (std::strncmp(ww_name, "WW_", 3) != 0 || !ww_name[3]) return value;
    const std::string legacy = std::string("DS4_") + (ww_name + 3);
    const char *old = std::getenv(legacy.c_str());
    if (!old) return value;
    static std::mutex mutex;
    static std::set<std::string> *reported = new std::set<std::string>;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (reported->insert(ww_name).second) {
            if (value && std::strcmp(value, old) != 0)
                std::fprintf(stderr, "env: warning: %s and %s are both set and differ; using %s (%s is deprecated)\n",
                             ww_name, legacy.c_str(), ww_name, legacy.c_str());
            else
                std::fprintf(stderr, "env: %s is deprecated, use %s\n", legacy.c_str(), ww_name);
        }
    }
    return value ? value : old;
}

// ---- Strict readers (docs/notes/code-review-ops-2026-12-13.md, H3) ----
//
// Every native setting is read through one of these. Unset or "" = the default; `0`/`1` for a
// switch, ASCII digits inside [lo, hi] for an integer, one listed word for a choice. Any other
// value never reads as a state: the Rust boot check (env_registry::check_boot) refuses it before
// native code runs, cross-checked by ds_env_native_check (native/env_check.cu, the table of every
// native read), and a standalone native test that sets one stops here with the same message.
// Before 2026-12-13 three rules coexisted: `v[0] != '0'` read `false` as on, `v[0] == '1'` read
// `10` as on, and atoi read `4x` as 4.

// 1 = valid (`*out` = -1 unset, 0, 1), 0 = invalid.
inline int ww_env_parse_bool01(const char *v, int *out) {
    if (!v || !*v) return *out = -1, 1;
    if ((v[0] == '0' || v[0] == '1') && !v[1]) return *out = v[0] - '0', 1;
    return 0;
}

// 1 = valid (`*out` = the value, unchanged when unset), 0 = invalid. Digits only, [lo, hi].
inline int ww_env_parse_int(const char *v, long lo, long hi, long *out) {
    if (!v || !*v) return 1;
    long n = 0;
    for (const char *c = v; *c; ++c) {
        if (*c < '0' || *c > '9' || c - v >= 18) return 0;
        n = n * 10 + (*c - '0');
    }
    if (n < lo || n > hi) return 0;
    *out = n;
    return 1;
}

// 1 = valid (`*out` = index in the comma-separated `choices`, unchanged when unset), 0 = invalid.
inline int ww_env_parse_choice(const char *v, const char *choices, int *out) {
    if (!v || !*v) return 1;
    const size_t len = std::strlen(v);
    int i = 0;
    for (const char *c = choices; *c; ++i) {
        const char *end = std::strchr(c, ',');
        const size_t n = end ? size_t(end - c) : std::strlen(c);
        if (n == len && std::strncmp(c, v, n) == 0) return *out = i, 1;
        if (!end) break;
        c = end + 1;
    }
    return 0;
}

[[noreturn]] inline void ww_env_refuse(const char *name, const char *v, const char *accepts) {
    std::fprintf(stderr, "env: %s=\"%s\" is invalid: accepted %s or \"\" (unset)\n", name, v, accepts);
    std::abort();
}

// A 0/1 switch; `dflt` when unset or "".
inline bool ww_env_bool01(const char *name, bool dflt) {
    const char *v = ds_getenv_flag(name);
    int b = -1;
    if (!ww_env_parse_bool01(v, &b)) ww_env_refuse(name, v, "0 or 1");
    return b < 0 ? dflt : b == 1;
}

// An integer in [lo, hi]; `dflt` when unset or "".
inline int ww_env_int(const char *name, int dflt, int lo, int hi) {
    const char *v = ds_getenv_flag(name);
    long n = dflt;
    if (!ww_env_parse_int(v, lo, hi, &n)) {
        char accepts[64];
        std::snprintf(accepts, sizeof accepts, "an integer %d..=%d", lo, hi);
        ww_env_refuse(name, v, accepts);
    }
    return int(n);
}

// One word of the comma-separated `choices`: its index; `dflt` when unset or "".
inline int ww_env_choice(const char *name, const char *choices, int dflt) {
    const char *v = ds_getenv_flag(name);
    int i = dflt;
    if (!ww_env_parse_choice(v, choices, &i)) ww_env_refuse(name, v, choices);
    return i;
}
