#!/usr/bin/env bash
# One-command setup of the CLASPR cloud tier on an H100 host.
#   git clone <repo url> claspr && bash claspr/deploy/h100/setup.sh
# Idempotent: every stage checks its result first and skips when it is already done.
#
#   --check             dry run: verify prerequisites, print what each stage would do, change nothing
#   --only STAGE        run one stage: preflight conda repo envs models engines
#   --skip-models       do not fetch models (stage 'models')
#   --models a,b,c      only these model names from models.yaml (default: groups core+vlm)
#   --with-simlingo     also build the optional claspr-simlingo env and fetch the SimLingo checkpoint
#   --no-engines        skip the TensorRT engine build (stage 'engines')
#   --gpu N             GPU index for engine build (default 0)
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CHECK=0; ONLY=""; SKIP_MODELS=0; MODELS=""; SIMLINGO=0; ENGINES=1; GPU=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1;;
    --only) ONLY="${2:?stage}"; shift;;
    --skip-models) SKIP_MODELS=1;;
    --models) MODELS="${2:?list}"; shift;;
    --with-simlingo) SIMLINGO=1;;
    --no-engines) ENGINES=0;;
    --gpu) GPU="${2:?index}"; shift;;
    -h|--help) sed -n '2,13p' "$0"; exit 0;;
    *) die "unknown argument $1 (see --help)";;
  esac
  shift
done

if [ "$CHECK" = 0 ]; then
  mkdir -p "$(dirname "$H100_LOG")"
  exec > >(tee -a "$H100_LOG") 2>&1
  say "=== setup.sh start (log $H100_LOG) args: $*"
else
  say "=== setup.sh --check (dry run, nothing is changed, no log file written)"
fi
LIB="python3 $H100_DIR/h100_lib.py"
command -v python3 >/dev/null || die "python3 missing (needed for the manifest reader)"

# run CMD...: execute, or only print in --check mode
run() { if [ "$CHECK" = 1 ]; then say "  would run: $*"; else say "  + $*"; "$@"; fi; }
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

selected_models() {
  if [ -n "$MODELS" ]; then $LIB models --names "$MODELS"
  else
    local g="core,vlm"; [ "$SIMLINGO" = 1 ] && g="core,vlm,optional"
    $LIB models --groups "$g"
  fi
}

# ---------------------------------------------------------------- preflight
stage_preflight() {
  say "[preflight]"
  local fails=0
  say "  OS: $( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || uname -sr ) / kernel $(uname -r) / $(nproc) CPUs / $(free -g | awk '/Mem:/{print $2}') GB RAM"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/  GPU /'
    local drv; drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    local cuda; cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
    say "  driver $drv, max CUDA runtime $cuda (cu121 wheels need driver >= 525; vllm/torch 2.6 (cu124) wheels are happiest at >= 550)"
    local major=${drv%%.*}
    if [ "$major" -lt 525 ]; then warn "driver $drv too old for cu121 wheels"; fails=$((fails+1));
    elif [ "$major" -lt 550 ]; then warn "driver $drv < 550: the claspr-vlm env (torch 2.6) may need a newer driver"; fi
    nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi h100 || warn "no H100 seen (fine for tests, but this is the H100 setup)"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | sed 's/^/  GPU busy: /' || true
  else
    warn "nvidia-smi not found: no NVIDIA driver on this host"; fails=$((fails+1))
  fi
  say "  python3: $(python3 -V 2>&1)"
  if command -v docker >/dev/null; then say "  docker: $(docker --version 2>&1) (not required: CLASPR runs the servers natively)"; else say "  docker: not installed (not required)"; fi
  command -v git >/dev/null || { warn "git missing"; fails=$((fails+1)); }
  command -v curl >/dev/null || { warn "curl missing"; fails=$((fails+1)); }
  command -v gcc >/dev/null || warn "gcc missing (only needed if a wheel must be built)"
  # disk: envs measured on flash (core 9.6, det 6.0, vlm 8.1, simlingo 6.5 GB) + models + 20 GB margin
  local mb; mb=$(selected_models | awk -F'\t' '{s+=$4} END{print s+0}')
  local envgb=24; [ "$SIMLINGO" = 1 ] && envgb=31
  local need=$(( envgb + mb/1024 + 20 ))
  local target="$HOME"; [ -d "$CLASPR_ROOT" ] && target="$CLASPR_ROOT"
  local free; free=$(df -Pk "$target" | awk 'NR==2{print int($4/1048576)}')
  say "  disk: need ~${need} GB (envs ${envgb} + models $((mb/1024)) + 20 margin), free ${free} GB at $target"
  [ "$free" -ge "$need" ] || { warn "not enough free disk (set --models/--skip-models, or CONDA_ROOT/HF_HOME on a bigger volume)"; fails=$((fails+1)); }
  selected_models | awk -F'\t' '{printf "    model %-22s %-4s %7d MB\n",$1,$2,$4}'
  for u in https://github.com https://huggingface.co https://repo.anaconda.com https://pypi.org https://download.pytorch.org; do
    if curl -sSI -m 10 -o /dev/null "$u" 2>/dev/null; then say "  net ok   $u"; else warn "no network to $u"; [ "$u" = https://github.com ] || [ "$u" = https://huggingface.co ] && fails=$((fails+1)) || true; fi
  done
  [ -n "${GITHUB_TOKEN:-}" ] && say "  GITHUB_TOKEN set (used for fetch)" || true
  [ -n "${SSH_AUTH_SOCK:-}" ] && say "  ssh agent forwarded" || true
  if [ "$fails" -gt 0 ]; then
    [ "$CHECK" = 1 ] && warn "$fails prerequisite problem(s)" || die "$fails prerequisite problem(s); fix and re-run"
  else say "  preflight OK"; fi
}

# ---------------------------------------------------------------- conda
stage_conda() {
  say "[conda] root $CONDA_ROOT"
  if [ -x "$CONDA_ROOT/bin/conda" ]; then say "  present: $("$CONDA_ROOT/bin/conda" --version)"; return; fi
  local sh="$HOME/.cache/Miniconda3-latest-Linux-x86_64.sh"
  run mkdir -p "$HOME/.cache"
  run curl -fSL -o "$sh" https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  run bash "$sh" -b -p "$CONDA_ROOT"
}

# ---------------------------------------------------------------- repo
gitx() {
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    local h; h=$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)
    git -c "http.extraheader=AUTHORIZATION: basic $h" "$@"
  else git "$@"; fi
}
stage_repo() {
  say "[repo] $CLASPR_ROOT (origin ${CLASPR_REPO_URL:-as cloned}, branch main)"
  if [ -e "$CLASPR_ROOT/.git" ]; then
    if [ -n "$(git -C "$CLASPR_ROOT" status --porcelain --untracked-files=no)" ]; then
      warn "working tree has local changes: not touching it"; return
    fi
    if [ "$CHECK" = 1 ]; then say "  would run: git fetch origin main && git merge --ff-only origin/main"; return; fi
    gitx -C "$CLASPR_ROOT" fetch origin main || warn "fetch failed (private repo? set GITHUB_TOKEN or use ssh -A)"
    git -C "$CLASPR_ROOT" merge --ff-only origin/main || warn "cannot fast-forward; leaving checkout as is"
    say "  at $(git -C "$CLASPR_ROOT" rev-parse --short HEAD)"
  else
    say "  no .git here: assuming a tarball made by deploy/h100/pack.sh (no repo update possible)"
  fi
}

# ---------------------------------------------------------------- envs
make_env() { # name pyver reqfile
  local name=$1 py=$2 req="$H100_DIR/$3" prefix="$CONDA_ROOT/envs/$1"
  local sum; sum=$(python3 "$H100_DIR/h100_lib.py" sha256 "$req")
  if [ -x "$prefix/bin/python" ] && [ "$(cat "$prefix/.claspr_req_sha" 2>/dev/null)" = "$sum" ]; then
    say "  env $name up to date"; return
  fi
  if [ ! -x "$prefix/bin/python" ]; then
    run "$CONDA_ROOT/bin/conda" create -y -n "$name" "python=$py"
  fi
  run env PYTHONNOUSERSITE=1 "$prefix/bin/python" -m pip install --upgrade pip
  run env PYTHONNOUSERSITE=1 "$prefix/bin/python" -m pip install -r "$req"
  if [ "$CHECK" = 0 ]; then
    echo "$sum" > "$prefix/.claspr_req_sha"
    PYTHONNOUSERSITE=1 "$prefix/bin/python" -m pip freeze > "$prefix/.claspr_freeze.txt" 2>/dev/null || true
    say "  env $name done"
  fi
}
stage_envs() {
  say "[envs] pinned from the flash envs: requirements-{core,det,vlm,simlingo}.txt"
  if [ "$CHECK" = 1 ] && [ ! -x "$CONDA_ROOT/bin/conda" ]; then say "  conda absent: stage 'conda' would install it first"; fi
  make_env claspr-core 3.8 requirements-core.txt
  make_env claspr-det 3.10 requirements-det.txt
  make_env claspr-vlm 3.11 requirements-vlm.txt
  if [ "$SIMLINGO" = 1 ]; then make_env claspr-simlingo 3.8.18 requirements-simlingo.txt; else say "  claspr-simlingo skipped (optional, use --with-simlingo)"; fi
  if [ "$CHECK" = 0 ]; then
    say "  torch sanity:"
    "$(envpy claspr-core)" -c "import torch;print('   core torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())" || warn "core torch check failed"
    "$(envpy claspr-det)" -c "import torch;print('   det  torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())" || warn "det torch check failed"
  fi
}

# ---------------------------------------------------------------- models
fetch_url() { # name url dest bytes sha
  local name=$1 url=$2 dest="$CLASPR_MODELS/$3" bytes=$4 sha=$5
  if [ -f "$dest" ] && { [ "$sha" = "-" ] || [ "$($LIB sha256 "$dest")" = "$sha" ]; }; then say "  $name ok ($dest)"; return; fi
  run mkdir -p "$CLASPR_MODELS"
  run curl -fSL -C - -o "$dest.part" "$url"
  if [ "$CHECK" = 0 ]; then
    [ "$bytes" = "-" ] || [ "$(stat -c %s "$dest.part")" = "$bytes" ] || die "$name: size mismatch (want $bytes)"
    [ "$sha" = "-" ] || [ "$($LIB sha256 "$dest.part")" = "$sha" ] || die "$name: sha256 mismatch"
    mv "$dest.part" "$dest"; say "  $name fetched, sha256 verified"
  fi
}
fetch_hf() { # name repo revision allow local_dir file file_sha
  local name=$1 repo=$2 rev=$3 allow=$4 ldir=$5 file=$6 fsha=$7
  local py; py=$(envpy claspr-det)
  local marker="$HF_HOME/.claspr_done_${name}_${rev:0:12}"
  if [ -f "$marker" ]; then say "  $name ok (revision ${rev:0:8})"; return; fi
  if [ "$CHECK" = 1 ]; then say "  would run: snapshot_download($repo @ ${rev:0:8}) into $HF_HOME"; return; fi
  [ -x "$py" ] || die "claspr-det env missing: run stage envs first"
  PYTHONNOUSERSITE=1 "$py" -m pip install -q hf_transfer || warn "hf_transfer not installed (slower downloads)"
  local ld=""; [ "$ldir" = "-" ] || ld="$CLASPR_MODELS/$ldir"
  HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONNOUSERSITE=1 "$py" - "$repo" "$rev" "$allow" "$ld" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, allow, ld = sys.argv[1:5]
kw = dict(repo_id=repo, revision=rev)
if allow != "-":
    kw["allow_patterns"] = allow.split(",")
if ld:
    kw["local_dir"] = ld
p = snapshot_download(**kw)
print("   ->", p)
PY
  if [ "$file" != "-" ] && [ "$fsha" != "-" ]; then
    [ "$($LIB sha256 "$CLASPR_MODELS/$ldir/$file")" = "$fsha" ] || die "$name: checkpoint sha256 mismatch"
    say "  $name checkpoint sha256 verified"
  fi
  mkdir -p "$HF_HOME" && touch "$marker"
}
stage_models() {
  say "[models] HF_HOME=$HF_HOME  weights=$CLASPR_MODELS  (HF_HUB_ENABLE_HF_TRANSFER=1)"
  if [ "$SKIP_MODELS" = 1 ]; then say "  --skip-models: skipped"; return; fi
  local n kind grp mb src dest bytes sha rev allow ldir file fsha
  while IFS=$'\t' read -r n kind grp mb src dest bytes sha rev allow ldir file fsha; do
    say "  model $n ($kind, ~${mb} MB)"
    case "$kind" in
      url) fetch_url "$n" "$src" "$dest" "$bytes" "$sha";;
      hf) fetch_hf "$n" "$src" "$rev" "$allow" "$ldir" "$file" "$fsha";;
      *) die "bad kind $kind";;
    esac
  done < <(selected_models)
}

# ---------------------------------------------------------------- engines
stage_engines() {
  say "[engines] TensorRT FP16 engines are built ON this host (never copied)"
  if [ "$ENGINES" = 0 ]; then say "  --no-engines: skipped"; return; fi
  if [ "$CHECK" = 1 ]; then say "  would run: bash $H100_DIR/build_engines.sh --gpu $GPU"; return; fi
  bash "$H100_DIR/build_engines.sh" --gpu "$GPU" || warn "engine build failed (servers still work with .pt weights)"
}

STAGES="preflight conda repo envs models engines"
if [ -n "$ONLY" ]; then case " $STAGES " in *" $ONLY "*) ;; *) die "unknown stage $ONLY (one of: $STAGES)";; esac; fi
for s in $STAGES; do want "$s" && "stage_$s"; done
say "=== setup.sh done. Next: bash $H100_DIR/verify.sh   then   bash $H100_DIR/servers.sh start"
