#!/bin/bash
# usage: sampler.sh out_prefix  -> out_prefix.tegra (tegrastats 200 ms) and out_prefix.gpufreq (devfreq cur_freq, 200 ms); run until killed
tegrastats --interval 200 --logfile "$1.tegra" &
TP=$!
trap 'kill $TP; exit 0' TERM INT
while true; do cat /sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq >> "$1.gpufreq"; sleep 0.2; done
