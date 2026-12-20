#!/usr/bin/env bash
# Liveness guard, run from the user crontab every 5 minutes (docs/SOP.md, Liveness). No agent session needed.
# 1. qrun tick  2. qrun release: pending jobs whose --after job failed are marked failed (they can never run)
# 3. restart registered file servers (QUEUE/servers.list: "port dir [bind address]", the probe and the restart use the address, default 127.0.0.1)
# 4. if a GPU lane has had no job, an empty queue and a readable GPU under 10% for 10+ min, queue the next script of QUEUE/standing/<lane>/
# 5. append one "FAILED <job> <exit> <time> <log path>" line to QUEUE/guard.log for every job that newly entered failed/ (each is logged once: QUEUE/.guard_failed_seen)
# 6. append one status line to QUEUE/guard.log, with failed_unacked:N = failed jobs not yet listed in QUEUE/failed_acked (`guard.sh ack [job...]` lists them, all when none is named) (not status.txt: that is qrun's own per-lane status)
# Environment: CLASPR_QUEUE (default ~/claspr_queue), CLASPR_QRUN (default: the qrun next to this script), GUARD_IDLE_S (default 600).
set -u
Q=${CLASPR_QUEUE:-$HOME/claspr_queue}
if [ "${1:-}" = ack ]; then                  # acknowledge failed jobs: they stop counting in failed_unacked
  shift; mkdir -p "$Q"
  if [ $# -eq 0 ]; then for f in "$Q"/failed/*.sh; do [ -e "$f" ] && basename "$f" .sh; done >> "$Q/failed_acked"; else printf '%s\n' "$@" >> "$Q/failed_acked"; fi
  exit 0
fi
QRUN=${CLASPR_QRUN:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/qrun}
IDLE_S=${GUARD_IDLE_S:-600}
mkdir -p "$Q/logs" "$Q/standing_done"
exec 9>"$Q/.guard.lock"
flock -n 9 || exit 0                       # the previous guard is still running
now=$(date +%s)
"$QRUN" tick >> "$Q/logs/tick.log" 2>&1
"$QRUN" release >> "$Q/logs/tick.log" 2>&1
touch "$Q/.guard_failed_seen" "$Q/failed_acked"
unacked=0
for f in "$Q"/failed/*.sh; do
  [ -e "$f" ] || continue
  job=$(basename "$f" .sh)
  if ! grep -qxF "$job" "$Q/.guard_failed_seen"; then
    code=$(sed -n 's/.*"status": "exit=\([^ ]*\) .*/\1/p' "$Q/failed/$job.meta" 2>/dev/null | head -1)
    echo "FAILED $job ${code:-?} $(date -r "$f" '+%F %T') $Q/logs/$job.log" >> "$Q/guard.log"
    echo "$job" >> "$Q/.guard_failed_seen"
  fi
  grep -qxF "$job" "$Q/failed_acked" || unacked=$((unacked + 1))
done
down=""
if [ -f "$Q/servers.list" ]; then
  while read -r port dir bind || [ -n "${port:-}" ]; do
    case "${port:-}" in ""|\#*) continue;; esac
    bind=${bind:-127.0.0.1}
    (exec 3<>"/dev/tcp/$bind/$port") 2>/dev/null || { (cd "$dir" && setsid nohup python3 -m http.server "$port" --bind "$bind" >/dev/null 2>&1 &); down="$down $port"; }
  done < "$Q/servers.list"
fi
st=$("$QRUN" status 2>/dev/null)
line="$(date '+%F %T')"
for lane in gpu0 gpu1; do
  l=$(echo "$st" | grep "^$lane ")
  job=$(echo "$l" | sed -n 's/.* job=\([^ ]*\).*/\1/p'); util=$(echo "$l" | sed -n 's/.*util=\([0-9]*\)%.*/\1/p'); qn=$(echo "$l" | sed -n 's/.*queue=\([0-9]*\).*/\1/p')
  f="$Q/.idle_$lane"
  # idle = no job, nothing queued, and a GPU reading under 10% (no reading, or a Jetson/foreign load we cannot see, is not idle)
  if [ "$job" = "-" ] && [ "${qn:-1}" = 0 ] && [ -n "$util" ] && [ "$util" -lt 10 ]; then
    [ -f "$f" ] || echo "$now" > "$f"
    if [ $((now - $(cat "$f"))) -ge "$IDLE_S" ]; then
      next=$(ls "$Q/standing/$lane/"*.sh 2>/dev/null | head -1)
      if [ -n "$next" ]; then
        if "$QRUN" add --lane "$lane" "$next" >> "$Q/logs/tick.log" 2>&1; then mv "$next" "$Q/standing_done/"; line="$line standing:$(basename "$next")"; fi
        rm -f "$f"
      fi
    fi
  else
    rm -f "$f"
  fi
  line="$line $lane:job=${job:-?},util=${util:-?}%,queue=${qn:-?}"
done
line="$line failed_unacked:$unacked servers_restarted:${down:-none}"
echo "$line" >> "$Q/guard.log"
