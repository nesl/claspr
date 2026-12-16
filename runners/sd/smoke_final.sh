#!/bin/bash
# ONE command: starts CARLA 2600 for this run only, runs the 1-rep smoke test (6 episodes) through the scheduler (A6000 prio 7) and the
# Orin lock, then removes the CARLA container. Run from the repo root (worktree sd2 or main after the merge):
#   bash runners/sd/smoke_final.sh
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/claspr-core/bin/python}
runners/launch_carla.sh 2600 0 && sleep 60
$PY -u -m runners.sd.smoke "$@"; rc=$?
docker rm -f claspr-carla-2600 >/dev/null 2>&1
exit $rc
