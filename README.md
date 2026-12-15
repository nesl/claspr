# CLASPR

Control-Loop-Aware Switching and Placement for Robots.

Experiment runners, scenario and tier configs, and analysis for evaluating
where perception and control run (device, edge, cloud) in closed-loop CARLA
scenarios, with trace-driven network delay.

## Layout

- `configs/tiers.yaml` compute tiers: host, port, GPU, measured-latency file
- `configs/network.yaml` network profiles and the delay-trace files they replay
- `configs/scenarios/` scenario definitions (SA surveillance, SB emergency braking, SC leader-follower, SD composite)
- `configs/carla/` headless CARLA launch settings
- `runners/` CARLA launcher, model server, scenario client, delay line, entry point
- `analysis/` trace preparation, per-run metrics, comparison to reference results
- `results/` per-run output (gitignored except `results/summaries/`)

## One run

    python -m runners.run_experiment --scenario SB --tier edge_a6000 \
        --network wifi --rep 1 --seed 1

Each run writes `results/<scenario>/<run_id>/` containing `ticks.csv`,
`events.json`, `delays.csv`, `run_meta.json` and `video.mp4`.
See `docs/log_schema.md`. To use a model server already running on another host
(H100 cloud tier, Orin) add `--remote-server --server-host HOST --server-port PORT [--remote-logs USER@HOST:DIR]`.
