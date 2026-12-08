# ⚡ Colab Studio

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B%20%7C%20Zero%20Deps-blue.svg)](./pyproject.toml)
[![Antigravity Plugin & MCP App](https://img.shields.io/badge/Antigravity-Native%20Plugin%20%2B%20MCP%20App-purple.svg)](./plugin.json)
[![Inspired by cyscjl/agy-colab-panel](https://img.shields.io/badge/Inspired%20by%20%26%20Cites-cyscjl%2Fagy--colab--panel-orange.svg)](https://github.com/cyscjl/agy-colab-panel)

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

> **Universal Google Colab & GPU Compute Orchestrator, Dual-State Keep-Alive, Real-Time Telemetry & Bottleneck Diagnostics Studio.**  
> Runs natively inside **Google Antigravity** (Right-Side Aux Pane + Full-Screen Global View + MCP Server & Skill) **AND** as a **zero-dependency standalone CLI / Web Dashboard (`:8765`) / single-file drop-in script** for any Training, LLM/vLLM Inference, Embodied AI / VLA, or Reinforcement Learning (PPO / GRPO / Isaac Lab) project.

---

## 🙏 Upstream Acknowledgements & Feature Lineage

`colab-studio` explicitly cites, credits, and builds upon the pioneering community plugin **[`cyscjl/agy-colab-panel`](https://github.com/cyscjl/agy-colab-panel)** by **[@cyscjl](https://github.com/cyscjl)** (see [`NOTICE`](./NOTICE)).

While `cyscjl/agy-colab-panel` solved the **Account & Session Lifecycle Layer** inside Antigravity (CU balance visibility, Sniper auto-queuing, 4-minute idle/busy kernel keep-alive, proxy resilience, and `bridge.json` MCP synchronization), `colab-studio` expands this vision into a **clean-room, zero-dependency, end-to-end GPU Orchestration & Deep Workload Diagnostics Studio**:

| Capability Pillar | [`cyscjl/agy-colab-panel`](https://github.com/cyscjl/agy-colab-panel) Foundation (Cited & Interoperable) | `colab-studio` Clean-Room Universal Expansion |
| :--- | :--- | :--- |
| **Account, Quota & State Bridge** | OAuth 2.0 subscription (`FREE/PRO/PRO+`) & CU balance check + `bridge.json` state sync | Dual OAuth / `colab` CLI adapter + **bidirectional `bridge.json` compatibility** + live CU burn-rate & remaining-hours curve |
| **Session Keep-Alive** | 4-minute background loop (`_agy_keepalive = 1` on idle kernels; `kernel_info_request` on busy kernels) | Modular dual-state Keep-Alive engine with live **90-minute idle countdown ring** & zero-log-pollution guarantee |
| **GPU Acquisition & Job Execution** | Sniper auto-queue polling with HTTP 429 backoff & audio alert | **Sniper + Multi-Tier Fault-Tolerant DAG Orchestrator** (`H100 → G4 → A100 → L4 → T4`), per-tier CLI/env profiles, **`--drop-on-oom` automatic VRAM escalation**, CU floor safety cutoff, detached VM execution & guaranteed teardown |
| **Hardware & Workload Telemetry** | Live RAM / GPU VRAM & basic utilization | **9-Field Piggyback `nvidia-smi` Probe** (zero extra CU) + **5 Modular Profiles (`colab`, `hardware`, `training`, `inference`, `rl`)** covering **31+ standardized metrics** & zero-SDK log auto-discovery |
| **Bottleneck & Anomaly Diagnosis** | — | **Automated Cross-Metric Diagnosis Engine**: detects *"Fake-Busy"* (High GPU Util + Low Power % TDP), Memory-Bandwidth Bound, Monotonic VRAM Leaks, Thermal/Power Throttling, ECC DBE Bad GPUs, and RL Policy Collapse |
| **Frontend UX & Agent Integration** | Right-side overview companion panel + `agy-colab-panel-sniper` MCP | **Dual-Mode Zero-CDN Canvas UI** (Compact Aux Side-Pane + Full-Screen Observatory) with **Compute-Bubble Overlay Charts**, **Time-Synced Multi-Chart Crosshairs**, **Dual-Layer Educational Hover Cards**, & 1-click **"Ask Agent to Diagnose"** context injection |

---

## ✨ Core Features at a Glance

1. **4 Mandatory Live Answers — Zero Black-Box Runs**
   - **是否有卡 (Allocation State)**: `ALLOCATED_RUNNING` (🟢) / `ALLOCATED_IDLE` (🔵) / `QUEUING round X/Y` (🟡) / `NO_GPU` or `STOPPED` (⚪) / `STALE_UNKNOWN` (🔴).
   - **什么卡 (Hardware & Cost Truth)**: Requested tier vs. actual `nvidia-smi` card, VRAM Allocated % vs. Memory Access Bandwidth %, Power Draw (W & % TDP), Temp (°C), SM Clock (MHz), Throttle Reasons, ECC Uncorrected DBE, and CU balance/burn rate.
   - **运行状态 (Pipeline & Heartbeat Health)**: Active DAG stage, `step/epoch` progress bar & ETA, heartbeat freshness (`LIVE ≤90s` / `LAGGING ≤240s` / `STALE >240s`), and transient retry counters.
   - **实时曲线 (Interactive Overlay & Workload Curves)**: Compute-Bubble overlay (`GPU Util %` vs. `Power % TDP`), `VRAM Capacity %` vs. `Mem Bandwidth %`, plus auto-discovered Training / Inference / RL curves.

2. **Dual-Layer Hover Educational Cards + Time-Synced Crosshair**
   - Hovering **any KPI card, metric chip, `[?]` header, or curve data point** pops up a synchronized time crosshair across all charts alongside an engineering guide explaining **Why the Metric Matters**, **Healthy Curve Morphology**, and **Actionable Hyperparameter / System Fixes**.

3. **5 Built-In Scenario Profiles + Agent-Queryable Catalog (`31+` Metrics)**
   - AI Agents can run `colab-studio catalog --format json` (or call the `get_metric_catalog` MCP tool) to dynamically select monitoring panels tailored to the user's task (`colab`, `hardware`, `training`, `inference`, `rl`, or `auto`).

4. **Zero-Code Integration Anywhere + 1-Command Single-File Bundler**
   - Wrap *any* command without touching a single line of code:
     ```bash
     colab-studio run --profile auto --port 8765 -- python3 train.py --epochs 20
     ```
   - Need a single portable script for a remote server or Colab VM? Generate `dist/colab_studio_single.py` with zero third-party dependencies:
     ```bash
     colab-studio bundle --output dist/colab_studio_single.py
     ```

---

## 🚀 Quick Start

### 1. Try the Instant Interactive Demo (No GPU or Colab Account Required!)
Replay a realistic multi-stage workload stream (featuring GPU queuing, OOM auto-escalation from T4 to A100, Fake-Busy DataLoader stalls, Memory-Bound decoding, and RL Entropy collapse) right in your browser at `http://127.0.0.1:8765`:

```bash
python3 -m colab_studio.cli demo --port 8765
```

### 2. Install as a Global CLI
```bash
pip install -e .
colab-studio catalog
colab-studio run --profile hardware,training --port 8765 -- python3 your_script.py
```

### 3. Enable as a Native Google Antigravity Plugin (Side Pane + Global View + MCP)
Symlink or clone into your Antigravity plugins directory:
```bash
ln -s "$(pwd)" ~/.gemini/config/plugins/colab-studio
```
Once enabled in Antigravity Customizations:
- Open **Colab Studio** from the right-hand Side Pane `+` menu (compact mode) or the left Sidebar (full-screen Observatory mode).
- Ask Antigravity naturally: *"Check my Colab GPU status and CU balance"*, *"Queue an A100/L4 with OOM fallback for train.py"*, or click **[🤖 Ask Agent to Diagnose]** on any anomaly alert in the panel!

---

## 📊 Automated Cross-Metric Diagnostic Rules ("Fake-Busy vs. Real Work")

| Rule ID | Trigger Signature | Engineering Diagnosis & Recommended Action |
| :--- | :--- | :--- |
| `ECC_DBE_CRITICAL` | `ecc_dbe > 0` | Uncorrectable double-bit HBM error — high risk of silent `NaN` corruption; replace runtime immediately. |
| `FAKE_BUSY_LOW_POWER` | `GPU Util >= 85%` & `Power < 55% TDP` | **Classic "Fake-Busy"**: CUDA kernel is scheduled but Tensor Cores are starved (DataLoader I/O bottleneck, tiny un-fused kernels, or NCCL wait). |
| `MEMORY_BOUND` | `Mem Access BW >= 80%` & `Power < 65% TDP` | HBM bandwidth saturated while compute units idle — increase batch size, enable `torch.compile` / kernel fusion, or use weight quantization. |
| `VRAM_LEAK_SUSPECT` | Strict monotonic VRAM rise over 6+ windows | Suspected memory leak (e.g., retaining computation graph in history list without `.detach()`). |
| `THERMAL_OR_THROTTLE` | `Temp >= 82°C` or active HW throttle bit | Thermal/power wall causing SM clock drop (can skew latency benchmarks by +15–25%). |
| `GRAD_NORM_SPIKE` | `grad_norm > 10×` rolling median | Gradient explosion warning — inspect learning rate schedule, gradient clipping, or corrupted batch. |
| `RL_POLICY_COLLAPSE` | High GPU power + `approx_kl > 0.05` or `entropy` drop `>85%` | Wasted GPU compute on a collapsed RL policy — lower policy LR, tighten clip range, or adjust entropy bonus. |
| `KV_CACHE_SATURATED` | `kv_cache_pct >= 92%` | Serving KV pool near eviction/preemption cliff — lower `max_num_seqs` or enable KV quantization. |
| `HEARTBEAT_STALE` | `heartbeat_age_s > 240s` | Deadlock, hung process, or dropped remote session. |

---

## 📜 License & Citation

Released under the [MIT License](./LICENSE).  
Special thanks to **[@cyscjl](https://github.com/cyscjl)** for creating **[`agy-colab-panel`](https://github.com/cyscjl/agy-colab-panel)** — see [`NOTICE`](./NOTICE) for full attribution details.
