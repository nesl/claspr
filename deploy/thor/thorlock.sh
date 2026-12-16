#!/usr/bin/env bash
# Exclusive lock for every TIMED run that uses the Thor (one heavy Thor job at a time), same idea as runners/orinlock.sh.
#   bash deploy/thor/thorlock.sh <command ...>      held for the whole command
exec flock -x "${THOR_LOCK:-/tmp/claspr_thor.lock}" "$@"
