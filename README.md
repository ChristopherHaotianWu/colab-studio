# Colab Studio

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](./pyproject.toml)
[![Antigravity Plugin & MCP App](https://img.shields.io/badge/Antigravity-Plugin%20%2B%20MCP%20App-purple.svg)](./plugin.json)

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

Monitor Google Colab sessions, queue GPU jobs, and inspect training or inference workloads from a CLI, a local web dashboard, or a Google Antigravity plugin.

Colab Studio runs on Python 3.9+ with no third-party runtime dependencies. The web UI is self-contained and does not load external CDNs.

## Features

- **Session visibility:** Check subscription tier, Compute Unit (CU) balance, accelerator allocation, and session state. Idle and busy kernels use different keep-alive checks, and GPU queueing handles retries and backoff.
- **Job orchestration:** Configure ordered accelerator fallback, tier-specific CLI arguments and environment profiles, a minimum CU balance, and `--drop-on-oom` retries. Jobs can run in the background on the remote VM.
- **Hardware telemetry:** Inspect GPU utilization, memory bandwidth and capacity, power draw, temperature, SM clocks, throttle reasons, ECC errors, and CU burn rate using `nvidia-smi` telemetry collected alongside session checks.
- **Workload metrics:** Use the built-in `colab`, `hardware`, `training`, `inference`, and `rl` profiles, with 31+ metric definitions and automatic metric extraction from existing logs.
- **Rule-based diagnostics:** Flag patterns such as high GPU utilization with low power draw, memory-bandwidth saturation, sustained VRAM growth, throttling, ECC errors, and reinforcement-learning policy collapse.
- **Dashboard and agent integration:** Use compact and full-screen views, synchronized chart crosshairs, metric explanations, MCP tools, and an Antigravity Skill. Anomaly cards can pass their context to an agent for further investigation.

## Quick start

### Prerequisites

- Python 3.9 or later.
- A Colab account for real session and job operations. Some CLI workflows also require the `colab` CLI.
- An NVIDIA GPU and `nvidia-smi` for live GPU hardware telemetry.

The demo and local log analysis do not require a GPU or a Colab account.

### Clone the repository and run the demo

```bash
git clone https://github.com/ChristopherHaotianWu/colab-studio.git
cd colab-studio
python3 -m colab_studio.cli demo --port 8765
```

Open <http://127.0.0.1:8765>. The demo replays simulated GPU queueing, OOM fallback, low-power GPU activity, memory-bound decoding, and reinforcement-learning policy collapse.

### Install the CLI and monitor a training command

From the repository root:

```bash
python3 -m pip install -e .
colab-studio run --profile hardware,training --port 8765 -- python3 train.py --epochs 10
```

The command wraps your existing script, collects metrics from its output, and serves the dashboard at <http://127.0.0.1:8765>.

To see the available metric definitions:

```bash
colab-studio catalog
```

### Read an existing log

```bash
# Serve a dashboard from an existing log and optionally probe local GPU hardware.
colab-studio serve --log path/to/run.log --profile auto --probe-gpu --port 8765

# Follow metrics in the terminal.
colab-studio watch --log path/to/run.log --interval 8

# Print a single structured snapshot.
colab-studio once --log path/to/run.log --format markdown
```

### Submit a job with accelerator fallback

```bash
colab-studio submit \
  --accelerators H100,G4,A100,L4,T4 \
  --min-vram 24 \
  --drop-on-oom \
  --min-balance 80 \
  --tier-args A100:"--batch-size 32" \
  --tier-args L4:"--batch-size 16 --grad-accum 2" \
  -- python3 train.py
```

This example configures an ordered accelerator list, a VRAM requirement, OOM fallback, a CU balance floor, and tier-specific training arguments.

### Build a single-file script

```bash
colab-studio bundle --output dist/colab_studio_single.py
python3 dist/colab_studio_single.py catalog
```

The generated script can be copied to a server or Colab VM without installing the package.

## Antigravity integration

From the repository root, link the checkout into the Antigravity plugins directory:

```bash
ln -s "$(pwd)" ~/.gemini/config/plugins/colab-studio
```

Enable `colab-studio` under Antigravity **Customizations**. You can then:

- Open Colab Studio from the right-hand side pane or use the full-screen view.
- Ask the agent to check GPU status and CU balance, configure monitoring profiles, or investigate an anomaly.
- Use the bundled MCP tools and Skill from the same integration.

## Metrics and diagnostics

Agents and other tools can read the metric catalog as JSON:

```bash
colab-studio catalog --format json
```

The equivalent MCP tool is `get_metric_catalog`. The dashboard provides synchronized chart crosshairs and explains what each metric means, what a typical healthy pattern looks like, and which settings or system conditions to check.

Heartbeat freshness is reported as `LIVE` (up to 90 seconds), `LAGGING` (up to 240 seconds), or `STALE` (over 240 seconds).

| Rule | Trigger | Meaning and suggested checks |
| :--- | :--- | :--- |
| `ECC_DBE_CRITICAL` | `ecc_dbe > 0` | Uncorrectable HBM double-bit error. Replace the runtime and check the hardware. |
| `FAKE_BUSY_LOW_POWER` | `GPU Util >= 85%` and `Power < 55% TDP` | GPU activity with low power draw. Check DataLoader or I/O stalls, small kernels, and NCCL waits. |
| `MEMORY_BOUND` | `Mem Access BW >= 80%` and `Power < 65% TDP` | Memory bandwidth is near saturation. Check batch size, kernel fusion, and quantization options. |
| `VRAM_LEAK_SUSPECT` | VRAM increases in 6+ consecutive collection windows | Sustained memory growth. Check for retained computation graphs and other object references. |
| `THERMAL_OR_THROTTLE` | `Temp >= 82°C` or a hardware throttle bit is active | High temperature or active throttling. Check SM clocks, cooling, and power limits. |
| `GRAD_NORM_SPIKE` | `grad_norm > 10×` rolling median | Gradient norm spike. Inspect the learning-rate schedule, gradient clipping, and recent batches. |
| `RL_POLICY_COLLAPSE` | High GPU power with `approx_kl > 0.05` or an entropy drop `> 85%` | Possible policy collapse. Review policy learning rate, clip range, and entropy bonus. |
| `KV_CACHE_SATURATED` | `kv_cache_pct >= 92%` | The serving KV pool is near its limit. Check `max_num_seqs` and KV-cache quantization. |
| `HEARTBEAT_STALE` | `heartbeat_age_s > 240s` | Check for a deadlock, a hung process, or a disconnected remote session. |

## Scope and limitations

- Diagnostic rules are heuristics. Use them as starting points for investigation, not as definitive conclusions about a workload.
- Keep-alive checks do not provide additional compute quota or guarantee that Colab will keep a session available.
- Colab Studio is designed for a single account. It does not rotate accounts or credentials or attempt to bypass Colab quotas or platform controls.
- Demo metrics are simulated; they do not represent a live Colab session.

## Development

Run the full repository checks before submitting a change:

```bash
scripts/verify.sh
```

Unit tests mock `colab` CLI calls and use temporary paths for local state. Do not point the test suite at live Colab sessions or your real local data.

## Acknowledgements

Colab Studio was inspired by [`cyscjl/agy-colab-panel`](https://github.com/cyscjl/agy-colab-panel). The upstream project informed the Antigravity panel, session keep-alive, and Sniper queueing concepts. Colab Studio retains bidirectional `bridge.json` interoperability and adds multi-tier job orchestration, expanded telemetry and diagnostics, and standalone CLI and dashboard modes.

See [`NOTICE`](./NOTICE) for detailed attribution. Thanks to [@cyscjl](https://github.com/cyscjl) for the original project.

## License

Released under the [MIT License](./LICENSE).
