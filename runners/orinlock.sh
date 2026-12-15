#!/usr/bin/env bash
# Exclusive lock for any TIMED run that uses the real Orin (one heavy Orin job at a time).
exec flock -x /tmp/claspr_orin.lock "$@"
