# Colab Studio

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](./pyproject.toml)
[![Antigravity Plugin & MCP App](https://img.shields.io/badge/Antigravity-Plugin%20%2B%20MCP%20App-purple.svg)](./plugin.json)

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

通过 CLI、本地 Web 看板或 Google Antigravity 插件查看 Google Colab 会话、投递 GPU 任务，并分析训练或推理工作负载。

Colab Studio 基于 Python 3.9+，无第三方运行时依赖。Web UI 自包含，不加载外部 CDN。

## 功能

- **会话状态**：查看套餐等级、计算单元（CU）余额、GPU 分配和会话状态。空闲与繁忙内核采用不同的保活检查，GPU 排队支持重试与退避。
- **任务编排**：配置按顺序回退的卡型列表、各卡型对应的 CLI 参数与环境配置、CU 余额下限，以及 `--drop-on-oom` 重试。任务可在远端 VM 后台运行。
- **硬件遥测**：结合会话检查采集 `nvidia-smi` 数据，查看 GPU 利用率、显存带宽与容量、功耗、温度、SM 时钟、降频原因、ECC 错误和 CU 消耗速率。
- **工作负载指标**：内置 `colab`、`hardware`、`training`、`inference` 和 `rl` 五种配置，提供 31+ 项指标定义，并可从已有日志中自动提取指标。
- **规则诊断**：识别高 GPU 利用率与低功耗并存、显存带宽饱和、显存持续增长、硬件降频、ECC 错误和强化学习策略坍缩等模式。
- **看板与 Agent 集成**：提供紧凑与全屏视图、多图同步十字准星和指标说明，并集成 MCP 工具与 Antigravity Skill。异常卡片可将上下文交给 Agent 进一步分析。

## 快速开始

### 环境要求

- Python 3.9 或更高版本。
- 操作真实会话或任务需要 Colab 账号，部分 CLI 工作流还需要 `colab` CLI。
- 实时 GPU 硬件遥测需要 NVIDIA GPU 和 `nvidia-smi`。

内置演示和本地日志分析不需要 GPU 或 Colab 账号。

### 克隆仓库并运行演示

```bash
git clone https://github.com/ChristopherHaotianWu/colab-studio.git
cd colab-studio
python3 -m colab_studio.cli demo --port 8765
```

打开 <http://127.0.0.1:8765>。演示会回放模拟的 GPU 排队、OOM 后回退、低功耗 GPU 活动、访存受限解码和强化学习策略坍缩等场景。

### 安装 CLI 并监控训练命令

在仓库根目录执行：

```bash
python3 -m pip install -e .
colab-studio run --profile hardware,training --port 8765 -- python3 train.py --epochs 10
```

该命令会包装现有脚本，从输出中收集指标，并在 <http://127.0.0.1:8765> 启动看板。

查看可用的指标定义：

```bash
colab-studio catalog
```

### 读取已有日志

```bash
# 从已有日志启动看板，并按需探测本地 GPU 硬件。
colab-studio serve --log path/to/run.log --profile auto --probe-gpu --port 8765

# 在终端持续查看指标。
colab-studio watch --log path/to/run.log --interval 8

# 输出一次结构化快照。
colab-studio once --log path/to/run.log --format markdown
```

### 投递支持卡型回退的任务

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

此示例配置了卡型优先级、显存要求、OOM 回退、CU 余额下限，以及不同卡型对应的训练参数。

### 生成单文件脚本

```bash
colab-studio bundle --output dist/colab_studio_single.py
python3 dist/colab_studio_single.py catalog
```

生成的脚本可复制到服务器或 Colab VM，无需安装整个软件包。

## Antigravity 集成

在仓库根目录执行以下命令，将当前目录链接到 Antigravity 插件目录：

```bash
ln -s "$(pwd)" ~/.gemini/config/plugins/colab-studio
```

在 Antigravity 的 **Customizations** 中启用 `colab-studio`，然后可以：

- 从右侧边栏打开 Colab Studio，或使用全屏视图。
- 让 Agent 查看 GPU 状态和 CU 余额、配置监控指标，或分析异常。
- 通过同一集成使用随项目提供的 MCP 工具和 Skill。

## 指标与诊断

Agent 和其他工具可以读取 JSON 格式的指标目录：

```bash
colab-studio catalog --format json
```

对应的 MCP 工具为 `get_metric_catalog`。看板提供多图同步十字准星，并说明指标含义、常见的健康形态，以及需要检查的配置或系统状态。

心跳状态分为 `LIVE`（90 秒以内）、`LAGGING`（240 秒以内）和 `STALE`（超过 240 秒）。

| 规则 | 触发条件 | 含义与排查建议 |
| :--- | :--- | :--- |
| `ECC_DBE_CRITICAL` | `ecc_dbe > 0` | 无法纠正的 HBM 双比特错误。更换运行时并检查硬件。 |
| `FAKE_BUSY_LOW_POWER` | `GPU Util >= 85%` 且 `Power < 55% TDP` | GPU 活跃但功耗偏低。检查 DataLoader 或 I/O 等待、过小的 kernel 和 NCCL 等待。 |
| `MEMORY_BOUND` | `Mem Access BW >= 80%` 且 `Power < 65% TDP` | 显存带宽接近饱和。检查 batch size、kernel 融合和量化方案。 |
| `VRAM_LEAK_SUSPECT` | 显存在连续 6 个以上采集窗口中增长 | 显存持续增长。检查是否保留了计算图或其他对象引用。 |
| `THERMAL_OR_THROTTLE` | `Temp >= 82°C` 或硬件降频位已触发 | 温度过高或正在降频。检查 SM 时钟、散热和功耗限制。 |
| `GRAD_NORM_SPIKE` | `grad_norm > 10×` 滚动中位数 | 梯度范数突增。检查学习率调度、梯度裁剪和近期批次。 |
| `RL_POLICY_COLLAPSE` | 高 GPU 功耗，同时 `approx_kl > 0.05` 或熵下降 `> 85%` | 可能发生策略坍缩。检查策略学习率、裁剪范围和熵奖励。 |
| `KV_CACHE_SATURATED` | `kv_cache_pct >= 92%` | 推理服务的 KV 池接近上限。检查 `max_num_seqs` 和 KV Cache 量化。 |
| `HEARTBEAT_STALE` | `heartbeat_age_s > 240s` | 检查是否出现死锁、进程挂起或远程会话断开。 |

## 适用范围与限制

- 诊断规则属于启发式判断，应作为排查起点，而不是对工作负载的最终结论。
- 保活检查不会增加算力配额，也无法保证 Colab 始终保留会话。
- Colab Studio 按单账号使用设计，不轮换账号或凭据，也不尝试绕过 Colab 配额或平台控制。
- 演示指标为模拟数据，不代表真实 Colab 会话。

## 开发

提交改动前，运行完整的仓库检查：

```bash
scripts/verify.sh
```

单元测试会模拟 `colab` CLI 调用，并使用临时路径保存本地状态。不要让测试连接真实 Colab 会话或读写你的真实本地数据。

## 致谢

Colab Studio 受到 [`cyscjl/agy-colab-panel`](https://github.com/cyscjl/agy-colab-panel) 的启发。上游项目为 Antigravity 面板、会话保活和 Sniper 排队等设计提供了思路。Colab Studio 保留了双向 `bridge.json` 互操作能力，并增加了多卡型任务编排、更多遥测与诊断能力，以及独立的 CLI 和看板模式。

详细归属说明见 [`NOTICE`](./NOTICE)。感谢 [@cyscjl](https://github.com/cyscjl) 创建原项目。

## 开源协议

基于 [MIT License](./LICENSE) 发布。
