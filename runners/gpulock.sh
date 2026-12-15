#!/usr/bin/env bash
# Exclusive lock on the A6000 for anything that measures timing or uses it for compute.
# usage: runners/gpulock.sh <command...>     (holds /tmp/claspr_a6000.lock for the command's duration)
exec flock -x /tmp/claspr_a6000.lock "$@"
