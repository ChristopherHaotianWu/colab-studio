---
name: colab-studio
description: >-
  Orchestrate, keep alive, monitor, and diagnose Google Colab & GPU workloads
  using Colab Studio (inspired by cyscjl/agy-colab-panel). Use whenever checking
  Colab CU balance, queuing GPUs (Sniper / --drop-on-oom), starting training,
  inference, VLA, or RL jobs, or diagnosing GPU "Fake-Busy" vs. Compute/Memory
  bottlenecks.
---

# Colab Studio Agent Skill

Use **Colab Studio** (`colab-studio` CLI or the bundled `colab-studio_studio` MCP server tools) to eliminate black-box GPU runs.

## 1. Choose the Right Scenario Profiles via Catalog

Before starting or attaching to a GPU job, inspect the metric catalog (`get_metric_catalog` MCP tool or `colab-studio catalog --format json`):

- `colab`: Allocation state, Sniper queue rounds, 4-min Dual-State Keep-Alive countdown, CU balance & burn rate.
- `hardware`: **Always enable for GPU workloads** — overlays `gpu_util_pct` vs. `power_tdp_pct` (Compute-Bubble shading) and `mem_util_pct` vs. `vram_alloc_pct`.
- `training`: `loss`, `val_loss`, `grad_norm`, `lr`, `step_time_ms`, `tokens_per_sec`, `mfu_pct`.
- `inference`: `ttft_ms`, `tpot_ms`, `gpu_ms`, `e2e_ms`, `p99_ms`, `kv_cache_pct`, `qps`, `obs_age_ms`, `stalls`.
- `rl`: `episode_reward`, `approx_kl`, `clip_fraction`, `entropy`, `rollout_time_s`, `train_time_s`, `utd_ratio`.

## 2. Surface the Interactive Side-Pane UI

Call `open_colab_studio` (or `configure_watch_panel` with `log_path` and `profiles`) so the user sees live Compute-Bubble overlay charts, time-synced crosshairs, and Hover diagnostic tooltips directly in the Antigravity side pane!

If running outside Antigravity via CLI:
```bash
# Wrap any command with zero code edits + live Web Observatory at :8765
colab-studio run --profile auto --port 8765 -- python3 train.py

# Attach to an existing log file
colab-studio serve --log path/to/run.log --profile auto --probe-gpu --port 8765
```

## 3. Mandatory 4-Element Status Reporting

Whenever reporting GPU / Colab status (including scheduled `/schedule` checks), call `get_colab_status` (or `colab-studio once --log <log> --format markdown`) and always present:
1. **是否有卡**: `ALLOCATED_RUNNING` / `QUEUING (round X/Y)` / `NO_GPU` / `STOPPED` / `STALE_UNKNOWN` + 4-min Keep-Alive state.
2. **什么卡**: Requested vs. actual `nvidia-smi` card, VRAM Allocated % vs. Mem Access BW %, Power W (% TDP), subscription tier & CU balance.
3. **运行状态**: Current stage, task progress %, ETA, heartbeat freshness (`LIVE` / `LAGGING` / `STALE`).
4. **实时曲线 & 自动诊断**: Key ASCII sparklines + any active cross-metric alerts (`FAKE_BUSY_LOW_POWER`, `MEMORY_BOUND`, `VRAM_LEAK_SUSPECT`, `RL_KL_SPIKE`, `ECC_DBE_CRITICAL`).
