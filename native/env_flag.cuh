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
