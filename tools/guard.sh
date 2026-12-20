#!/usr/bin/env bash
# Liveness guard, run from the user crontab every 5 minutes (docs/SOP.md, Liveness). No agent session needed.
# 1. qrun tick  2. restart registered file servers (QUEUE/servers.list: "port dir")
# 3. if a GPU lane has had no job and an empty queue for 10+ min, queue the next script of QUEUE/standing/<lane>/
# 4. write one status line to QUEUE/status.txt
Q=${CLASPR_QUEUE:-$HOME/claspr_queue}
QRUN=${CLASPR_QRUN:-$HOME/claspr-wt/wip/tools/qrun}
IDLE_S=${GUARD_IDLE_S:-600}
now=$(date +%s)
"$QRUN" tick >> "$Q/logs/tick.log" 2>&1
down=""
while read -r port dir; do
  [ -z "$port" ] && continue
  ss -ltn | grep -q ":$port " || { (cd "$dir" && setsid nohup python3 -m http.server "$port" >/dev/null 2>&1 &); down="$down $port"; }
done < "$Q/servers.list"
st=$("$QRUN" status)
line="$(date '+%F %T')"
for lane in gpu0 gpu1; do
  l=$(echo "$st" | grep "^$lane ")
  job=$(echo "$l" | sed -n 's/.* job=\([^ ]*\).*/\1/p'); util=$(echo "$l" | sed -n 's/.*util=\([0-9]*\)%.*/\1/p'); qn=$(echo "$l" | sed -n 's/.*queue=\([0-9]*\).*/\1/p')
  f="$Q/.idle_$lane"
  if [ "$job" = "-" ] && [ "${qn:-0}" = 0 ] && [ "${util:-0}" -lt 10 ]; then
    [ -f "$f" ] || echo "$now" > "$f"
    if [ $((now - $(cat "$f"))) -ge "$IDLE_S" ]; then
      next=$(ls "$Q/standing/$lane/"*.sh 2>/dev/null | head -1)
      if [ -n "$next" ]; then "$QRUN" add "$next" >> "$Q/logs/tick.log" 2>&1 && mv "$next" "$Q/standing_done/"; rm -f "$f"; fi
    fi
  else
    rm -f "$f"
  fi
  line="$line $lane:job=$job,util=${util:-?}%,queue=${qn:-?}"
done
line="$line servers_restarted:${down:-none}"
echo "$line" > "$Q/status.txt"
