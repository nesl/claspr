#!/bin/bash
# 10-min Orin idle power baseline under the Orin lock (run on flash). Stops our service for the duration, restarts it after.
. "$(dirname "$0")/../localenv.sh"; O=$ORIN_SSH; OUT=${1:-results/orin_idle}; mkdir -p $OUT
ssh $O 'bash ~/claspr/repo/runners/orin/svc.sh stop yolo11m_trt x' >/dev/null 2>&1; sleep 20
ssh $O 'ps -eo user,pid,pcpu,pmem,etime,comm --sort=-pcpu | head -15; nvpmodel -q 2>/dev/null | tail -2; cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null | head -8 | tr "\n" " "' > $OUT/ps_before.txt
ssh $O 'rm -f /tmp/idle.tegra; timeout 600 tegrastats --interval 1000 --logfile /tmp/idle.tegra >/dev/null 2>&1; true'
ssh $O 'ps -eo user,pid,pcpu,pmem,etime,comm --sort=-pcpu | head -15' > $OUT/ps_after.txt
scp -q $O:/tmp/idle.tegra $OUT/idle.tegra
ssh $O 'bash ~/claspr/repo/runners/orin/svc.sh start yolo11m_trt 10500 --trigger frames_3 --k 1000000' >/dev/null 2>&1
echo IDLE DONE
