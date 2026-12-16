#!/bin/bash
# Host settings snapshot (session decode-matrix): CPU socket power cap, the LACT GPU config (clock offsets / V-F curve /
# power cap), the inference GPUs' power limits and max clocks. Prints one KEY=VALUE per line; the session compares
# the lines at the start, before every run and at the end, and stops when they change.
echo "cpu_cap_w=$(awk '{printf "%g", $1/1e6}' /sys/class/hwmon/hwmon5/power1_cap) ($(cat /sys/class/hwmon/hwmon5/name))"
echo "lact_config_sha256=$(sha256sum /etc/lact/config.yaml | cut -c1-16)"
echo "lact_clock_or_vf_keys=$(grep -iE 'clock|offset|voltage|vf_|curve_points|pstate' /etc/lact/config.yaml | grep -cv disable_clocks_cleanup)"
echo "lact_power_caps=$(grep -E '^ *power_cap:' /etc/lact/config.yaml | awk '{print $2}' | tr '\n' ' ')"
nvidia-smi --query-gpu=index,name,power.limit,enforced.power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader -i 1,2 | sed 's/^/gpu=/'
