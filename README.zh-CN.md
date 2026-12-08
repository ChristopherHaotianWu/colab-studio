# ⚡ Colab Studio（通用 Colab 算力调度、无感保活与深度遥测诊断台）

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B%20%7C%20零第三方依赖-blue.svg)](./pyproject.toml)
[![Antigravity Plugin & MCP App](https://img.shields.io/badge/Antigravity-原生插件%20%2B%20MCP%20App-purple.svg)](./plugin.json)
[![Inspired by cyscjl/agy-colab-panel](https://img.shields.io/badge/致谢与引用-cyscjl%2Fagy--colab--panel-orange.svg)](https://github.com/cyscjl/agy-colab-panel)

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

> **消除远程 GPU 与 Colab 实验“黑盒运行”的一体化开源工作台。**  
> 既能作为 **Google Antigravity 原生插件**（右侧紧凑边栏 `Aux Pane` + 左侧全屏工作台 `Global View` + MCP Server & Skill），又能作为**零第三方依赖的通用 CLI / 本地 Web 看板 (`:8765`) / 单文件便携脚本**，在任意深度学习训练、LLM/vLLM 推理、VLA 具身控制或强化学习（PPO / GRPO / Isaac Lab）项目中零代码即插即用。

---

## 🙏 开源致谢与演进关系（Citing `cyscjl/agy-colab-panel`）

本项目在架构立意与生态桥接协议上明确致谢并引用社区优秀开源插件 **[`cyscjl/agy-colab-panel`](https://github.com/cyscjl/agy-colab-panel)**（作者：**[@cyscjl](https://github.com/cyscjl)**，详见 [`NOTICE`](./NOTICE)）。

- **致敬与协议兼容底座（源自 `agy-colab-panel` 理念）**：
  1. 在 Antigravity 侧边栏直观呈现 Google Colab 套餐等级（`FREE/PRO/PRO+`）、剩余计算单元（CU）与会话生命周期；
  2. **4 分钟双态无感保活（Dual-State Keep-Alive）**：区分空闲内核（静默刷新活跃时间、不写执行历史）与繁忙内核（安全 `kernel_info_request` 探针、绝不打断训练），防止 90 分钟空闲断连；
  3. **Sniper 自动排队抢卡与环境自适应代理回退**，并在本地数据层**双向兼容 `bridge.json`**，方便 `agy-colab-panel` 用户平滑迁移或并存联动。
- **`colab-studio` 全新构建的通用能力层**：
  1. **跨档位显存容错编排器（Multi-Tier Resilient Orchestrator）**：支持 `H100 -> G4 -> A100 -> L4 -> T4` 优先级降级、按卡型自动注入专属 Batch/Compile 参数 Profile、**`--drop-on-oom` 遇显存墙自动剔除小卡升档重试**、CU 余额保护红线、远端防断连后台执行与 `finally` 零泄漏销毁；
  2. **9 维硬件顺风车探针 + 5 大场景 31+ 指标知识库**：零额外 CU 开销采集 `GPU Util`、`显存带宽 MemBW %`、`显存容量 VRAM %`、`Power W & TDP %`、`Temp`、`SM Clock`、`降频原因`、`ECC DBE`，内置 `colab / hardware / training / inference / rl` 模块目录供人类与 AI Agent 按需自由勾选；
  3. **“真忙 vs 假忙”跨指标自动诊断引擎**：自动识破「高利用率+低功耗假忙」「访存带宽瓶颈」「显存慢性泄漏」「温控降频」「ECC 坏卡」与「RL 高负载策略坍缩空转」；
  4. **零外部 CDN 双形态前端 + 双层 Hover 指标教学卡**：提供**算力空洞双线叠加图（`GPU Util %` vs `Power % TDP`）**、**多图时间轴同步十字准星**，鼠标悬停任意卡片/标题/曲线点即可查看该指标的**工程价值、健康形态与调参排障指南**。

---

## 🚀 30 秒快速上手

### 1. 无卡一键体验实时仿真诊断流（推荐先看效果！）
无需连接 Colab 账号或本地 GPU，1 行命令启动内置的多阶段仿真流（包含排队抢卡、T4 OOM 自动升档 A100、高利用低功耗“假忙”告警、访存受限与 RL 策略熵坍缩实时曲线）：

```bash
python3 -m colab_studio.cli demo --port 8765
```
浏览器打开 `http://127.0.0.1:8765` 即可体验侧边栏紧凑态/全屏工作台切换、多图联动十字准星与全部 Hover 指标教学浮窗。

### 2. 在任意项目中零代码包装命令运行
```bash
pip install -e .

# 包装任意训练脚本，自动捕获日志指标并开启 :8765 实时看板
colab-studio run --profile hardware,training --port 8765 -- python3 train.py --epochs 10

# 零侵入挂载正在后台运行的日志 + 活跃 Colab 会话
colab-studio serve --log path/to/run.log --profile auto --probe-gpu --port 8765

# 终端实时 ASCII 火花线盯盘 / Agent 单次结构化快照
colab-studio watch --log path/to/run.log --interval 8
colab-studio once  --log path/to/run.log --format markdown
```

### 3. 跨卡容错投递任务（支持 `--drop-on-oom` 自动升档）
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

### 4. 一键打包为单文件零依赖脚本（随手拷到任意服务器 / Colab VM）
```bash
colab-studio bundle --output dist/colab_studio_single.py
python3 dist/colab_studio_single.py catalog
```

### 5. 挂载为 Google Antigravity 原生插件
```bash
ln -s /Users/haotianwu/Downloads/colab-studio ~/.gemini/config/plugins/colab-studio
```
在 Antigravity `Customizations` 页面开启 `colab-studio` 后：
- 可在右侧边栏 `+` 菜单直接打开 **Colab Studio** 紧凑监控栏，或在左侧主导航打开全屏诊断工作台；
- Agent 自动获得 `colab-studio` MCP 工具集与 Skill，支持自然语言查余额、启停 Sniper 抢卡與 4m 保活、自动按训练/推理/RL 任务配置监控项，并支持面板一键 **`[🤖 让 Agent 分析此异常]`**。

---

## 📜 开源协议

本项目基于 [MIT License](./LICENSE) 开源，并在 [`NOTICE`](./NOTICE) 与前端界面中显式致谢引用 [`cyscjl/agy-colab-panel`](https://github.com/cyscjl/agy-colab-panel)。
