#!/bin/bash
# Rerun the repA report sections (SD sweep, SC_stress, controller). Output: results/summaries/morning_report_A.md (+ figs in morning_report_figs/)
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-/home/pragya/miniconda3/envs/claspr-core/bin/python}
out=results/summaries/morning_report_A.md
: > "$out"
for m in sec_sd sec_stress sec_controller; do
  "$PY" -m analysis.morning_report.$m >> "$out" || echo "## $m: FAILED" >> "$out"
  echo >> "$out"
done
echo "wrote $out"
