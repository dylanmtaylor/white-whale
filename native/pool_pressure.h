#pragma once

enum class PoolSlack { Default, Off, On };
// `WW_POOL_SLACK_FREE` as read by ww_env_choice(name, "0,1", -1) (native/env_flag.cuh): -1 = unset
// (the automatic rule), 0 = off, 1 = on. Any other value fails the boot (2026-12-13; it used to read
// `10` as on and `00` as the automatic rule).
constexpr PoolSlack pool_slack_choice(int choice) {
    return choice == 0 ? PoolSlack::Off : choice == 1 ? PoolSlack::On : PoolSlack::Default;
}

// Pooled scratch can use slack even if the expert cache budgets only physical bytes.
constexpr bool count_slot_slack(bool scratch_async, bool slots_async,
                                bool cache_budget, PoolSlack setting, bool transient = false) {
    if (scratch_async && transient) return true;
    if (!slots_async) return false;
    if (scratch_async) return cache_budget && setting != PoolSlack::Off;
    return setting == PoolSlack::On;
}

// The all-device fence precedes this sequence. Draining pending ordinary frees
// matters even when the final evictable slot is the only source of headroom.
template<typename Drain, typename Trim, typename Measure>
int release_pool_pressure(bool has_pool, Drain drain, Trim trim, Measure measure) {
    int status = drain();
    if (status == 0 && has_pool) status = trim();
    if (status == 0) status = measure();
    return status;
}
