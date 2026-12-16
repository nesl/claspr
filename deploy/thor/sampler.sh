#!/usr/bin/env bash
# usage: sampler.sh out_prefix  -> out_prefix.tegra (tegrastats 200 ms) and out_prefix.gpufreq (GPU devfreq cur_freq, if a node exists); until killed.
# The Thor devfreq path is not known in advance: the first match of the globs below is used, else only tegrastats is logged.
TEGRA="${TEGRASTATS:-tegrastats}"
$TEGRA --interval 200 --logfile "$1.tegra" &
TP=$!
trap 'kill $TP 2>/dev/null; exit 0' TERM INT
F=$(ls /sys/class/devfreq/*gpu*/cur_freq /sys/devices/platform/*gpu*/devfreq/*/cur_freq /sys/devices/platform/bus@0/*gpu*/devfreq/*/cur_freq 2>/dev/null | head -1)
if [ -n "$F" ]; then while true; do cat "$F" >> "$1.gpufreq"; sleep 0.2; done; else wait $TP; fi
