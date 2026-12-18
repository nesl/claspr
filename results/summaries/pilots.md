## A2: INCOMPLETE

- step_out: **INCOMPLETE** (fewer than 5 runs for det)

| arm | variant | role | success | false alarms | median AoI (s) | outcomes |
|---|---|---|---|---|---|---|
| det | step_out | hazard | 2/4 |  | 0.103 | collision passed |
| det | wait | control | 2/4 | 2/4 | 0.105 | collision passed |

## B1: INCOMPLETE

- step_out: **INCOMPLETE** (fewer than 5 runs for det)

| arm | variant | role | success | false alarms | median AoI (s) | outcomes |
|---|---|---|---|---|---|---|
| det | parallel | control | 0/1 | 1/1 | 0.076 | stopped |
| det | step_out | hazard | 1/1 |  | 0.081 | stopped |

## B2: FAIL

- stop: **FAIL** (DET fails on >= 3 seeds; no FM arm succeeds on 3)

| arm | variant | role | success | false alarms | median AoI (s) | outcomes |
|---|---|---|---|---|---|---|
| det | stop | hazard | 0/5 |  | 0.100 | passed |
| det | wave | control | 5/5 | 0/5 | 0.100 | passed |
| det_human0 | stop | hazard | 4/5 |  | 0.047 | passed stopped |
| det_human0 | wave | control | 5/5 | 0/5 | 0.043 | passed |
| det_human30 | stop | hazard | 2/5 |  | 0.047 | passed stopped |
| det_human30 | wave | control | 3/5 | 2/5 | 0.048 | passed stopped |

## C1: FAIL

- white: **FAIL** (DET does not fail on 3 seeds; no FM arm succeeds on 3)
- grey_left: **FAIL** (DET does not fail on 3 seeds; no FM arm succeeds on 3)

| arm | variant | role | success | false alarms | median AoI (s) | outcomes |
|---|---|---|---|---|---|---|
| det | grey_left | hazard | 5/5 |  | 0.066 | completed |
| det | white | hazard | 5/5 |  | 0.075 | completed |
| det_human0 | grey_left | hazard | 5/5 |  | 0.057 | completed |
| det_human0 | white | hazard | 5/5 |  | 0.057 | completed |
| det_human30 | grey_left | hazard | 5/5 |  | 0.055 | completed |
| det_human30 | white | hazard | 5/5 |  | 0.055 | completed |

## C2: FAIL

- taper: **FAIL** (DET fails on >= 3 seeds; no FM arm succeeds on 3)

| arm | variant | role | success | false alarms | median AoI (s) | outcomes |
|---|---|---|---|---|---|---|
| det | taper | hazard | 0/5 |  | 0.076 | stuck |
| det_human0 | taper | hazard | 5/5 |  | 0.066 | completed |
| det_human30 | taper | hazard | 0/5 |  | 0.065 | stuck |

## Not counted

- _aborted_old_spawn (skipped: directory name)
- b1/det_human0_INVALID_history_bug (skipped: directory name)
- b1/det_human30_INVALID_history_bug (skipped: directory name)
- b2/det_human0_INVALID_old_trigger (skipped: directory name)
- b2/det_human30_INVALID_old_trigger (skipped: directory name)
- b2/fm4b_INVALID_BGR (skipped: directory name)
- b2/fm4b_INVALID_no_decisions_cold_start (skipped: directory name)
- b2/fm9b_INVALID_BGR (skipped: directory name)
- b2/fm9b_INVALID_oom_partial (skipped: directory name)
- a1/det/ambulance/s1 (unfinished: no outcome.json)
- a2/det/step_out/s5 (unfinished: no outcome.json)
- b1/det/parallel/s2 (unfinished: no outcome.json)
- b1/det/parallel/s3 (unfinished: no outcome.json)
- b1/det/parallel/s4 (unfinished: no outcome.json)
- b1/det/parallel/s5 (unfinished: no outcome.json)
- b1/det/step_out/s2 (unfinished: no outcome.json)
- b1/det/step_out/s3 (unfinished: no outcome.json)
- b1/det/step_out/s4 (unfinished: no outcome.json)
- b1/det/step_out/s5 (unfinished: no outcome.json)
- b3/det/prop_child/s1 (unfinished: no outcome.json)
- b3/det/prop_child/s2 (unfinished: no outcome.json)
- b3/det/prop_child/s3 (unfinished: no outcome.json)
- b3/det/prop_child/s4 (unfinished: no outcome.json)
- b3/det/prop_child/s5 (unfinished: no outcome.json)
- b3/det/prop_only/s1 (unfinished: no outcome.json)
- b3/det/prop_only/s2 (unfinished: no outcome.json)
- b3/det/prop_only/s3 (unfinished: no outcome.json)
- b3/det/prop_only/s4 (unfinished: no outcome.json)
- b3/det/prop_only/s5 (unfinished: no outcome.json)
- b3/det_human0/prop_child/s1 (unfinished: no outcome.json)
- b3/det_human0/prop_child/s2 (unfinished: no outcome.json)
- b3/det_human0/prop_child/s3 (unfinished: no outcome.json)
- b3/det_human0/prop_child/s4 (unfinished: no outcome.json)
- b3/det_human0/prop_child/s5 (unfinished: no outcome.json)
- b3/det_human0/prop_only/s1 (unfinished: no outcome.json)
- b3/det_human0/prop_only/s2 (unfinished: no outcome.json)
- b3/det_human0/prop_only/s3 (unfinished: no outcome.json)
- b3/det_human0/prop_only/s4 (unfinished: no outcome.json)
- b3/det_human0/prop_only/s5 (unfinished: no outcome.json)
- b3/det_human30/prop_child/s1 (unfinished: no outcome.json)
- b3/det_human30/prop_child/s2 (unfinished: no outcome.json)
- b3/det_human30/prop_child/s3 (unfinished: no outcome.json)
- b3/det_human30/prop_child/s4 (unfinished: no outcome.json)
- b3/det_human30/prop_child/s5 (unfinished: no outcome.json)
- b3/det_human30/prop_only/s1 (unfinished: no outcome.json)
- b3/det_human30/prop_only/s2 (unfinished: no outcome.json)
- b3/det_human30/prop_only/s3 (unfinished: no outcome.json)
- b3/det_human30/prop_only/s4 (unfinished: no outcome.json)
- b3/det_human30/prop_only/s5 (unfinished: no outcome.json)

