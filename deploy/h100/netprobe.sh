#!/usr/bin/env bash
# Run FROM FLASH: measure the flash <-> H100 path and write a delay trace in the configs/network/traces format.
#   bash deploy/h100/netprobe.sh --host H100_ADDR [--port 12090] [--n 300] [--interval 0.5] [--out-dir DIR] [--ssh-port-fwd]
# Needs the echo server on the H100 (no GPU needed):   bash servers.sh start echo    (default port 12090)
# To probe the real protocol cost of a model server instead, pass --port of that server (detections run, so
# the RTT then includes inference; the net-only estimate subtracts the reported server time).
# Steps: ping (50x), iperf3 if installed on both ends (start `iperf3 -s` on the H100), then 20 KB and 1 MB
# frame uploads through runners/framing (length-prefixed zlib(pickle)), the same wire format as the client.
# Output: DIR/h100_rtt_20kb.txt (one RTT ms per line, cycled by runners/netdelay.py), h100_rtt_1mb.txt,
# summary.json, PROVENANCE.md. Repeat at other times of day and concatenate for a longer trace.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
HOST=""; PHOST=""; PORT=12090; N=300; INT=0.5; OUT=""
while [ $# -gt 0 ]; do case "$1" in
  --host) HOST="$2"; shift;; --port) PORT="$2"; shift;; --n) N="$2"; shift;; --interval) INT="$2"; shift;;
  --out-dir) OUT="$2"; shift;; --ping-host) PHOST="$2"; shift;; *) die "unknown $1";; esac; shift; done
[ -n "$HOST" ] || die "--host required (use 127.0.0.1 with an ssh -L tunnel)"
OUT="${OUT:-$CLASPR_ROOT/results/network_probe/h100_$(date +%Y%m%d_%H%M)}"
mkdir -p "$OUT"
PY="$(envpy claspr-core)"; [ -x "$PY" ] || PY=python3
say "output $OUT"
PING_SUM="n/a"
if command -v ping >/dev/null; then
  ping -c 50 -i 0.2 -q "${PHOST:-$HOST}" > "$OUT/ping.txt" 2>&1 || true
  PING_SUM=$(grep -E "rtt|round-trip" "$OUT/ping.txt" || echo "ping failed or blocked (ICMP)")
  say "ping: $PING_SUM"
fi
IPERF="not run (iperf3 missing locally)"
if command -v iperf3 >/dev/null; then
  if iperf3 -c "$HOST" -t 5 -J > "$OUT/iperf3.json" 2>"$OUT/iperf3.err"; then
    IPERF=$("$PY" -c "import json;d=json.load(open('$OUT/iperf3.json'));print('%.1f Mbit/s up (sender)' % (d['end']['sum_sent']['bits_per_second']/1e6))")
  else IPERF="failed: no iperf3 -s on the H100?"; fi
  say "iperf3: $IPERF"
fi
for spec in "20kb 20480" "1mb 1048576"; do
  set -- $spec
  say "probe $1 x$N every ${INT}s"
  PYTHONNOUSERSITE=1 "$PY" "$H100_DIR/h100_client.py" probe --host "$HOST" --port "$PORT" --bytes "$2" \
     --n "$N" --interval "$INT" --out "$OUT/h100_rtt_$1.txt" | tail -1 > "$OUT/summary_$1.json"
  cat "$OUT/summary_$1.json"
done
"$PY" - "$OUT" "$HOST" "$PORT" "$PING_SUM" "$IPERF" <<'PY'
import hashlib, json, os, platform, sys, time
out, host, port, ping, iperf = sys.argv[1:6]
rows = []
for k in ("20kb", "1mb"):
    s = json.load(open(os.path.join(out, "summary_%s.json" % k)))
    md5 = hashlib.md5(open(os.path.join(out, "h100_rtt_%s.txt" % k), "rb").read()).hexdigest()
    rows.append("| h100_rtt_%s.txt | %d | %s | %s | %s | %s | %s | %s |" % (
        k, s["n"], s["rtt_ms"]["10"], s["rtt_ms"]["50"], s["rtt_ms"]["90"], s["rtt_ms"]["99"], s["rtt_max_ms"], md5))
open(os.path.join(out, "summary.json"), "w").write(json.dumps(
    {k: json.load(open(os.path.join(out, "summary_%s.json" % k))) for k in ("20kb", "1mb")}, indent=1))
open(os.path.join(out, "PROVENANCE.md"), "w").write("""# Delay trace provenance (flash <-> H100)

Measured %s from host %s to %s:%s with deploy/h100/netprobe.sh (tools: deploy/h100/h100_client.py).
One RTT (ms) per line = a full request/response of one frame-sized message through runners/framing
(zlib(pickle) length-prefixed, TCP_NODELAY), sequential, one every probe interval; first frames dropped as warm-up.
The 20 KB file is the one to use as a NetWaggle/runners.netdelay trace (same format and payload size as
configs/network/traces/*.txt, which hold RTT; netdelay delays each direction by RTT/2). The 1 MB file shows
the large-payload behaviour. If the probed port is a model server, the RTT includes inference time.

| trace | n | p10 | p50 | p90 | p99 | max (ms) | md5 |
|---|---|---|---|---|---|---|---|
%s

ping: %s
iperf3: %s
""" % (time.strftime("%Y-%m-%d %H:%M %Z"), platform.node(), host, port, "\n".join(rows), ping, iperf))
PY
say "wrote $OUT/PROVENANCE.md ; copy h100_rtt_20kb.txt to configs/network/traces/h100.txt and add a profile in configs/network.yaml"
