#!/bin/bash
# arm.sh calls $O/watchdog.sh <out-dir> <label>; this run uses the fixed, symbolising watchdog.
exec env -u SHELLOPTS bash /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/harness/hang/hang_watchdog.sh "$@"
