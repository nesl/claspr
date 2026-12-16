#!/usr/bin/env bash
# Exclusive A6000 lock for TIMED runs through the strict-priority scheduler.
# Priority: env CLASPR_PRIO (1 = highest ... 5 = default). See runners/a6000_sched.py.
exec python3 -m runners.a6000_sched --prio "${CLASPR_PRIO:-5}" -- "$@"
