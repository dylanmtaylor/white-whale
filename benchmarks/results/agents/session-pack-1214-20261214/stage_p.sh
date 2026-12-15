#!/bin/bash
# Plan boot: usage stage_p.sh NAME PLAN_FILE [BOOT_ENV...] (PLAN_FILE in plans/): stage_i.sh NAME with BOOT_ENV
# WW_COLD_PLAN=/plans/PLAN_FILE plus the extra settings (identity + greedy digests + T = 1 + coding guard, the same
# sequence as the control boots I1 / I2). P2 passes WW_SPEC_K_SOLO=9: production.env moved to 6 mid-session, and the
# plan arm must keep the controls' width.
N=$1; P=$2; shift 2
exec env -u SHELLOPTS bash "$(dirname "$0")/stage_i.sh" "$N" - - "WW_COLD_PLAN=/plans/$P" "$@"
