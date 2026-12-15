#!/bin/bash
# W: wide drafter boot arm (WW_SPEC_K / WW_SPEC_K_SOLO are boot-only): production settings + harness pins +
# BOOT_ENV (default WW_SPEC_K=6 WW_SPEC_K_SOLO=12), PRIME=cold, arm C (c6,c1,25k,plan1), then hold_i.sh without the
# greedy planning digests (greedy verification is exact: the prime / coding / plan1 hashes are the identity check).
# usage: stage_w.sh NAME [BOOT_ENV...]
NAME=${1:-W}; shift
BENV=${*:-WW_SPEC_K=6 WW_SPEC_K_SOLO=12}
export SKIP_GREEDY=1 PH=c6,c1,25k,plan1
exec env -u SHELLOPTS bash "$(dirname "$0")/stage_i.sh" "$NAME" - - $BENV
