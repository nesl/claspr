#!/bin/bash
# Rebuild repB report sections: classa, orin_power, qwen, trigger, fm. Output: results/summaries/morning_B/<name>.md (+ concatenated B_all.md)
# Usage: bash analysis/morning_report/build_all_B.sh   (CPU only, a few seconds). Override data dirs with MR_DIRS=dir1:dir2.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/miniconda3/envs/claspr-core/bin/python}
OUT=results/summaries/morning_B
mkdir -p "$OUT"; : > "$OUT/B_all.md"
for s in classa orin_power qwen trigger fm; do
  if "$PY" -m analysis.morning_report.sec_$s > "$OUT/$s.md.tmp" 2> "$OUT/$s.err"; then
    mv "$OUT/$s.md.tmp" "$OUT/$s.md"; rm -f "$OUT/$s.err"
  else
    printf '## %s\n\n_section build failed: see %s.err_\n' "$s" "$s" > "$OUT/$s.md"; rm -f "$OUT/$s.md.tmp"; echo "FAILED $s" >&2
  fi
  cat "$OUT/$s.md" >> "$OUT/B_all.md"; echo >> "$OUT/B_all.md"
done
echo "wrote $OUT/B_all.md"
