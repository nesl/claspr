#!/usr/bin/env bash
# ONE resumable command for the H100 cloud tier. Run on FLASH (CARLA + client live here; the H100 is driven over ssh):
#   bash deploy/h100/run_all.sh --h100 USER@HOST [--addr ADDRESS] [--reps 3|5] [--with-alpasim]
# Stages, in order:  setup verify netprobe profile sb sc sd summary   (alpasim = optional, never installs anything)
#   setup    sync this checkout to the H100 (git archive of HEAD) and run deploy/h100/setup.sh there
#   verify   deploy/h100/verify.sh on the H100 (yolo11m server + 20 synthetic frames)
#   netprobe echo server on the H100, deploy/h100/netprobe.sh from flash -> results/network_probe/ (real flash<->H100 link)
#   profile  frames tarball -> H100, deploy/h100/profile.sh there, results/summaries/h100_profiling.md/.csv back here
#   sb|sc|sd cloud-tier cells with the H100 as the cloud (deploy/h100/cells.py; wifi/5g delay line on top of the real link)
#   summary  results/summaries/h100_cloud_cells.md/.csv vs the A6000 cloud_shared rows + h100_profiling
# Options: --dry-run (print every command, run nothing, no state), --check (read-only prerequisite check),
#   --from STAGE, --only STAGE, --force (ignore done markers), --reps N, --models LIST (setup), --gpu N (H100 GPU index),
#   --no-tunnel (default: ssh -L tunnels, ControlMaster, opened by this script and closed at the end, so nothing needs opening on the
#   H100 firewall; with --no-tunnel the client connects to --addr directly and TCP 12000-12099 plus 10711-10713 must be reachable),
#   --state DIR (default results/h100_run_all), --carla-port P (default 2700), --retry-failed, --with-alpasim.
# Resume: a stage writes DIR/stages/<stage>.done when finished; re-running skips finished stages, and inside sb/sc/sd every finished
# run (output present) is skipped, so an interrupted night continues where it stopped. No A6000 lock is taken: the A6000 is unused;
# CARLA runs in one container on the 3090 Ti and is removed at the end of each cells stage.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

H100=""; ADDR=""; REPS=3; DRY=0; CHECK=0; FROM=""; ONLY=""; FORCE=0; MODELS=""; GPU=0; STATE="$CLASPR_ROOT/results/h100_run_all"
CARLA_PORT=2700; RETRY=0; ALPASIM=0; RDIR="claspr"; TUNNEL=1; TPORTS="$(seq -s " " 12000 12009) 12050 12090 10711 10712 10713"
STAGES="setup verify netprobe profile sb sc sd summary"
while [ $# -gt 0 ]; do case "$1" in
  --h100) H100="$2"; shift;; --addr) ADDR="$2"; shift;; --reps) REPS="$2"; shift;; --dry-run) DRY=1;; --check) CHECK=1;;
  --from) FROM="$2"; shift;; --only) ONLY="$2"; shift;; --force) FORCE=1;; --models) MODELS="$2"; shift;; --gpu) GPU="$2"; shift;;
  --state) STATE="$2"; shift;; --carla-port) CARLA_PORT="$2"; shift;; --retry-failed) RETRY=1;; --with-alpasim) ALPASIM=1;;
  --remote-dir) RDIR="$2"; shift;; --no-tunnel) TUNNEL=0;; -h|--help) sed -n '2,19p' "$0"; exit 0;;
  *) die "unknown argument $1 (see --help)";; esac; shift; done
[ -n "$H100" ] || H100="${H100_SSH:-}"
[ -n "$H100" ] || die "--h100 USER@HOST required (or export H100_SSH)"
if [ "$TUNNEL" = 1 ] && [ -z "$ADDR" ]; then ADDR=127.0.0.1; fi
ADDR="${ADDR:-${H100#*@}}"
[ "$ALPASIM" = 1 ] && STAGES="$STAGES alpasim"
for s in "$FROM" "$ONLY"; do [ -z "$s" ] || case " $STAGES " in *" $s "*) ;; *) die "unknown stage $s (one of: $STAGES)";; esac; done

PY="$(envpy claspr-core)"; [ -x "$PY" ] || PY=python3
if [ "$DRY" = 0 ] && [ "$CHECK" = 0 ]; then
  mkdir -p "$STATE/stages"
  exec > >(tee -a "$STATE/run_all.log") 2>&1
  say "=== run_all start: $* (log $STATE/run_all.log)"
fi
SSHO=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30)
# H: run a command on the H100 ($H100=local runs it here, for tests)
H() { if [ "$H100" = local ]; then bash -c "$1"; else ssh "${SSHO[@]}" "$H100" "$1"; fi; }
run() { if [ "$DRY" = 1 ]; then say "  DRY: $*"; else say "  + $*"; "$@"; fi; }
hrun() { if [ "$DRY" = 1 ]; then say "  DRY on $H100: $1"; else say "  on $H100: $1"; H "$1"; fi; }
RD="\$HOME/$RDIR"
CELLS=("$PY" "$H100_DIR/cells.py")
CELLARGS=(--h100 "$H100" --addr "$ADDR" --h100-repo "$RDIR" --reps "$REPS" --carla-port "$CARLA_PORT" --gpu "$GPU" --out-root "$CLASPR_ROOT/results/h100_cells")
[ "$DRY" = 1 ] && CELLARGS+=(--dry-run)
[ "$RETRY" = 1 ] && CELLARGS+=(--retry-failed)

# ------------------------------------------------------------------ tunnels
CTL=""
local_busy() { ss -ltn 2>/dev/null | awk -v p=":$1" '$4 ~ p"$" {f=1} END{exit !f}'; }
open_tunnels() {
  [ "$TUNNEL" = 1 ] && [ -z "$CTL" ] || return 0
  [ "$DRY" = 1 ] && { say "  DRY: ssh -M -fN -L <port>:127.0.0.1:<port> ($TPORTS) $H100"; return 0; }
  [ "$H100" = local ] && return 0
  CTL="$(mktemp -d /tmp/h100ctl.XXXXXX)/s"
  local fw=() p busy=""
  for p in $TPORTS; do if local_busy "$p"; then busy="$busy $p"; else fw+=(-L "$p:127.0.0.1:$p"); fi; done
  [ -z "$busy" ] || warn "local ports already in use, NOT forwarded (another job's servers?):$busy"
  ssh "${SSHO[@]}" -M -S "$CTL" -fN -o ExitOnForwardFailure=yes "${fw[@]}" "$H100" || die "could not open the ssh tunnels"
  SSHO+=(-o "ControlPath=$CTL")
  say "  tunnels open via $CTL ($((${#fw[@]}/2)) ports)"
}
close_tunnels() { [ -n "$CTL" ] && ssh -S "$CTL" -O exit "$H100" >/dev/null 2>&1 || true; }
trap close_tunnels EXIT

# ------------------------------------------------------------------ --check
if [ "$CHECK" = 1 ]; then
  say "=== run_all --check (read-only) h100=$H100 addr=$ADDR reps=$REPS"
  bad=0
  if out=$(H "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; df -Pk \$HOME | awk 'NR==2{print int(\$4/1048576)\" GB free\"}'" 2>&1); then
    echo "$out" | sed 's/^/  H100: /'
    H "if test -f $RD/deploy/h100/setup.sh; then bash $RD/deploy/h100/setup.sh --check 2>&1 | tail -5; else echo '(repo not on the H100 yet: stage setup syncs it)'; fi" 2>&1 | sed 's/^/  /' || true
  else echo "$out" | sed 's/^/  /'; warn "cannot ssh to / query $H100 (BatchMode, key required)"; bad=1; fi
  [ -x "$(envpy claspr-core)" ] && say "  local claspr-core env ok" || { warn "claspr-core env missing locally"; bad=1; }
  command -v docker >/dev/null && say "  docker ok" || { warn "docker missing"; bad=1; }
  command -v rsync >/dev/null && say "  rsync ok" || { warn "rsync missing"; bad=1; }
  [ -f "$HOME/claspr_models/yolo11m.pt" ] || warn "no local yolo11m.pt (not needed for H100-served runs)"
  say "  flash disk free: $(df -Pk "$CLASPR_ROOT" | awk 'NR==2{print int($4/1048576)}') GB"
  if [ "$TUNNEL" = 1 ]; then busy=""; for p in $TPORTS; do local_busy "$p" && busy="$busy $p"; done
    say "  tunnels (default): would forward $TPORTS to $H100; local ports busy now:${busy:- none}${busy:+ (SD stage needs 10711-10713 free)}"
  else say "  --no-tunnel: needs TCP 12000-12099 and 10711-10713 reachable on $ADDR"; fi
  say "  stage state in $STATE/stages: $(ls "$STATE/stages" 2>/dev/null | tr '\n' ' ')"
  "${CELLS[@]}" plan --suite all --reps "$REPS" | tail -1
  for s in sb sc sd; do printf '  %s cells: ' "$s"; "${CELLS[@]}" plan --suite "$s" --reps "$REPS" | tail -1; done
  [ "$ALPASIM" = 1 ] && { H "bash $RD/deploy/h100/alpasim_preflight.sh" || true; }
  [ "$bad" = 0 ] && say "check: OK" || { warn "check: problems found"; exit 1; }
  exit 0
fi

# ------------------------------------------------------------------ stages
done_marker() { echo "$STATE/stages/$1.done"; }
stage_setup() {
  say "[setup] sync checkout (git archive HEAD) to $H100:$RDIR and run setup.sh"
  if [ "$DRY" = 1 ]; then say "  DRY: git archive --prefix=$RDIR/ HEAD | ssh $H100 'tar x -C \$HOME'"; else
    git -C "$CLASPR_ROOT" archive --prefix="$RDIR/" HEAD | { if [ "$H100" = local ]; then tar x -C "$HOME"; else ssh "${SSHO[@]}" "$H100" 'tar x -C $HOME'; fi; }; fi
  local m=""; [ -z "$MODELS" ] || m="--models $MODELS"
  hrun "bash $RD/deploy/h100/setup.sh $m --gpu $GPU"
}
stage_verify() { say "[verify]"; hrun "bash $RD/deploy/h100/verify.sh --gpu $GPU"; }
stage_netprobe() {
  say "[netprobe] real flash<->H100 link (echo server on the H100, ports 12090)"
  hrun "bash $RD/deploy/h100/servers.sh start echo"
  run bash "$H100_DIR/netprobe.sh" --host "$ADDR" --ping-host "${H100#*@}" --port 12090 --n 300 --interval 0.5 --out-dir "$CLASPR_ROOT/results/network_probe/h100_runall"
  hrun "bash $RD/deploy/h100/servers.sh stop echo"
}
stage_profile() {
  say "[profile] frames package, profile.sh on the H100, results back"
  run bash "$H100_DIR/pack_frames.sh" "$STATE/claspr_frames_rep1.tgz"
  if [ "$DRY" = 1 ]; then say "  DRY: rsync frames tgz -> $H100:claspr_frames_rep1.tgz"; else
    if [ "$H100" = local ]; then cp "$STATE/claspr_frames_rep1.tgz" "$HOME/claspr_frames_rep1.tgz"; else rsync -a "$STATE/claspr_frames_rep1.tgz" "$H100:claspr_frames_rep1.tgz"; fi; fi
  hrun "bash $RD/deploy/h100/servers.sh stop; bash $RD/deploy/h100/profile.sh --gpu $GPU"
  if [ "$DRY" = 1 ]; then say "  DRY: rsync results/summaries/h100_profiling.* back"; else
    mkdir -p "$CLASPR_ROOT/results/summaries"
    [ "$H100" = local ] || rsync -a "$H100:$RDIR/results/summaries/h100_profiling*" "$CLASPR_ROOT/results/summaries/"
  fi
}
cells_stage() { say "[$1] cloud-tier cells"; say "  + cells.py run --suite $1"; "${CELLS[@]}" run --suite "$1" "${CELLARGS[@]}"; }   # cells.py honours --dry-run itself
stage_sb() { cells_stage sb; }
stage_sc() { cells_stage sc; }
stage_sd() { cells_stage sd; }
stage_summary() { say "[summary]"; run "${CELLS[@]}" summary --out-root "$CLASPR_ROOT/results/h100_cells"; }
stage_alpasim() { say "[alpasim] preflight only (installs nothing)"; hrun "bash $RD/deploy/h100/alpasim_preflight.sh || true"; }

started=0; [ -z "$FROM" ] && started=1
for s in $STAGES; do
  [ -n "$FROM" ] && [ "$s" = "$FROM" ] && started=1
  [ "$started" = 1 ] || continue
  [ -z "$ONLY" ] || [ "$ONLY" = "$s" ] || continue
  if [ -e "$(done_marker "$s")" ] && [ "$FORCE" = 0 ] && [ "$DRY" = 0 ] && [ "$s" != alpasim ]; then say "[$s] done earlier ($(cat "$(done_marker "$s")")): skipped (--force to redo)"; continue; fi
  case "$s" in netprobe|sb|sc|sd) open_tunnels;; esac
  "stage_$s"
  if [ "$DRY" = 0 ]; then date -Is > "$(done_marker "$s")"; say "[$s] finished"; fi
done
say "=== run_all done (state $STATE/stages)"
