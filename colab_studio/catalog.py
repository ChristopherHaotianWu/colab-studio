"""
Modular Metric Knowledge Catalog, Scenario Profiles & Piggyback GPU Probe.

Covers 5 built-in profiles (`colab`, `hardware`, `training`, `inference`, `rl`)
and 33+ standardized metrics with rich Hover metadata (`value`, `healthy`,
`anomaly`) so both human users and AI Agents know *why* each curve matters
and *how* to debug anomalies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "colab_studio_v1"
GPU_TELEMETRY_MARKER = "__GPU_TELEMETRY__"
METRIC_LINE_MARKER = "__METRIC__"
SPARK_CHARS = "▁▂▃▄▅▆▇█"

# Nominal hardware specs for Colab & common datacenter/workstation GPUs/TPUs
ACCELERATOR_SPECS: Dict[str, Dict[str, Any]] = {
    "T4": {"kind": "GPU", "label": "NVIDIA Tesla T4", "vram_gb": 16.0, "tdp_w": 70.0, "tier_rank": 1},
    "L4": {"kind": "GPU", "label": "NVIDIA L4", "vram_gb": 24.0, "tdp_w": 72.0, "tier_rank": 2},
    "A100": {"kind": "GPU", "label": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "tdp_w": 400.0, "tier_rank": 3},
    "H100": {"kind": "GPU", "label": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0, "tdp_w": 700.0, "tier_rank": 4},
    "G4": {"kind": "GPU", "label": "NVIDIA RTX PRO 6000 Blackwell (G4)", "vram_gb": 96.0, "tdp_w": 600.0, "tier_rank": 5},
    "V5E1": {"kind": "TPU", "label": "Google TPU v5e-1", "vram_gb": 16.0, "tdp_w": 120.0, "tier_rank": 1},
    "V6E1": {"kind": "TPU", "label": "Google TPU v6e-1", "vram_gb": 32.0, "tdp_w": 180.0, "tier_rank": 2},
    "CPU": {"kind": "CPU", "label": "CPU Runtime (No Accelerator)", "vram_gb": 0.0, "tdp_w": 0.0, "tier_rank": 0},
}

PROFILES: Dict[str, Dict[str, Any]] = {
    "colab": {
        "label": "Colab 调度与保活",
        "label_en": "Colab Lifecycle & Cost",
        "description": "监控是否有卡、Sniper 排队轮次、4 分钟双态保活倒计时、活跃会话与 CU 余额消耗曲线（兼容 agy-colab-panel bridge.json）",
        "metrics": ["cu_balance", "cu_burn_rate"],
    },
    "hardware": {
        "label": "显卡底层核心状态",
        "label_en": "GPU Silicon Core",
        "description": "区分“看起来忙”与“真在算数”的核心基线：GPU 利用率 vs 功耗 TDP% 算力空洞叠加、显存访问带宽 vs 显存分配容量、温度/频率/降频码与 ECC DBE",
        "metrics": [
            "gpu_util_pct",
            "power_tdp_pct",
            "power_w",
            "mem_util_pct",
            "vram_alloc_pct",
            "vram_used_gb",
            "temp_c",
            "sm_clock_mhz",
            "ecc_dbe",
        ],
    },
    "training": {
        "label": "模型训练 (Training)",
        "label_en": "Model Training",
        "description": "面向预训练 / SFT / 微调：追踪 Loss 收敛、Grad Norm 梯度稳定性、学习率、单步耗时、Token 吞吐与 MFU 有效算力压榨率",
        "metrics": [
            "loss",
            "val_loss",
            "grad_norm",
            "lr",
            "step_time_ms",
            "tokens_per_sec",
            "samples_per_sec",
            "mfu_pct",
            "acc",
        ],
    },
    "inference": {
        "label": "推理服务 / VLA 控制 (Inference)",
        "label_en": "Serving & VLA Control",
        "description": "面向 LLM / vLLM / 多模态与具身控制：追踪首字延迟 TTFT、解码步延迟 TPOT、P99 尾延迟、KV Cache 水位、QPS 与控制观测滞后",
        "metrics": [
            "ttft_ms",
            "tpot_ms",
            "gpu_ms",
            "e2e_ms",
            "p99_ms",
            "kv_cache_pct",
            "queue_size",
            "qps",
            "obs_age_ms",
            "stalls",
        ],
    },
    "rl": {
        "label": "强化学习 / RLHF / 具身仿真 (RL)",
        "label_en": "Reinforcement Learning",
        "description": "防止 GPU 100% 满载却在坍缩策略上无效空转：联看 Episode Reward、Approx KL、Clip Fraction、策略熵 Entropy 与采样/训练气泡占比",
        "metrics": [
            "episode_reward",
            "approx_kl",
            "clip_fraction",
            "entropy",
            "policy_loss",
            "value_loss",
            "rollout_time_s",
            "train_time_s",
            "buffer_fill_pct",
            "utd_ratio",
            "num_envs",
        ],
    },
}

METRIC_CATALOG: Dict[str, Dict[str, Any]] = {
    # --- Colab & Cost ---
    "cu_balance": {
        "title": "Colab 计算单元余额 (CU Balance)",
        "profile": "colab",
        "unit": "CU",
        "source": "colab",
        "value": "实时追踪 Google Colab 剩余计算单元（Compute Units），配合耗速斜率估算剩余可跑时长，防止无人值守长实验耗尽配额。",
        "healthy": "按当前卡型费率线性平缓下降；无活跃任务时应完全水平（0.00 CU/hr）。",
        "anomaly": "任务已结束但余额仍在下降 = 存在未释放的僵尸 Session（立即点击安全释放或检查 `finally: colab stop`）。",
    },
    "cu_burn_rate": {
        "title": "算力消耗速率 (Burn Rate)",
        "profile": "colab",
        "unit": "CU/hr",
        "source": "colab",
        "value": "每小时消耗的 Colab 计算单元数，直接反映当前持有实例的计费速率与多会话并发开销。",
        "healthy": "单实例稳定值（T4 ~1.9 / L4 ~4.8 / A100 ~11–15 / H100 更高，视区域动态浮动）；空闲无卡时为 0。",
        "anomaly": "明显高于单卡预期费率 = 同时开启了多个 Colab 会话重复计费。",
    },
    # --- Hardware Core ---
    "gpu_util_pct": {
        "title": "GPU 核心利用率 (GPU Util %)",
        "profile": "hardware",
        "unit": "%",
        "source": "hw",
        "value": "采样周期内至少有 1 个 CUDA Kernel 在执行的时间占比。注意：单独看极易误判！哪怕只有 1 个线程块在空等显存，该值也能显示 95%+，必须与 Power / TDP % 叠加交叉验证。",
        "healthy": "训练稳态长期平直保持 90%+，且同步伴随高功耗（>70% TDP）。",
        "anomaly": "高利用率(>85%) + 低功耗(<55% TDP) = 典型“假忙”算力空洞（DataLoader 卡顿、未融合碎算子或 NCCL 阻塞）；周期跌零锯齿 = Epoch 验证/保存 Checkpoint 阻塞。",
    },
    "power_tdp_pct": {
        "title": "功耗 TDP 压榨率 (Power / TDP %)",
        "profile": "hardware",
        "unit": "%",
        "source": "hw",
        "value": "检验显卡“真在算数”的黄金标尺！将不同卡型（L4 72W / A100 400W / H100 700W）归一化到 TDP 百分比，与 GPU Util % 之间的夹角阴影就是被浪费的“算力空洞（Compute Bubble）”。",
        "healthy": "矩阵密集型训练稳定在 70%–95% TDP，紧贴 GPU Util % 曲线。",
        "anomaly": "长期低于 55% TDP 而 GPU Util 很高 = Tensor Core 处于饥饿态，优先增大 Batch Size、开启算子融合（torch.compile / FlashAttn）或排查通信等待。",
    },
    "power_w": {
        "title": "板级实时功耗 (Board Power)",
        "profile": "hardware",
        "unit": "W",
        "source": "hw",
        "value": "显卡瞬时物理功耗（瓦特），反映SM与Tensor Core真实翻转率，也可用于积分计算单次推理焦耳能耗（J/query）。",
        "healthy": "训练平稳高台；强化学习（RL）呈现规律双阶梯（Rollout 采样中等功耗 → Policy Update 高功耗）。",
        "anomaly": "周期性跌回待机功耗（如 A100 ~55W / L4 ~25W）说明流水线存在严重 CPU 或 I/O 气泡。",
    },
    "mem_util_pct": {
        "title": "显存访问带宽利用率 (Mem Access BW %)",
        "profile": "hardware",
        "unit": "%",
        "source": "hw",
        "value": "显存控制器读写 HBM/GDDR 的时间繁忙度（完全区别于显存容量占用 VRAM %！），是直接区分 Compute-Bound 与 Memory-Bound 的硬件探针。",
        "healthy": "随高算力负载适度忙碌，未长期单独压顶锁死计算单元。",
        "anomaly": "长期 ≥80% 且 Power/TDP 偏低 = 典型 Memory-Bound（如 batch=1 LLM 自回归解码或大量逐元素碎算子；应增大 Batch、启用 torch.compile 或权重量化）。",
    },
    "vram_alloc_pct": {
        "title": "显存容量分配率 (VRAM Allocated %)",
        "profile": "hardware",
        "unit": "%",
        "source": "hw",
        "value": "已分配显存占物理总显存百分比，决定 micro-batch 上限、KV Cache 容量与 OOM 风险边界。",
        "healthy": "模型加载及首个前向/反向传播后阶梯升至 75%–88%，随后保持严格水平直线。",
        "anomaly": "随 Step 缓慢单调爬升 = 显存泄漏（常见：把未 `.detach()` 的 loss/tensor 存入 Python list）；<45% 且算力未满 = 显存大量闲置，建议翻倍 Batch Size；>96% = 濒临 OOM（可启用 --drop-on-oom 自动升档大卡）。",
    },
    "vram_used_gb": {
        "title": "已用显存容量 (VRAM Used)",
        "profile": "hardware",
        "unit": "GB",
        "source": "hw",
        "value": "当前已占用的绝对显存吉字节数（GB），用于核对权重 + 优化器状态 + 激活值是否匹配理论账本。",
        "healthy": "预热后保持水平稳态。",
        "anomaly": "持续增长提示缓存未清理或张量图泄漏；触顶报错触发 OOM_VRAM_WALL。",
    },
    "temp_c": {
        "title": "GPU 核心温度 (Core Temp)",
        "profile": "hardware",
        "unit": "°C",
        "source": "hw",
        "value": "监控芯片热稳态。一旦触及温控墙（通常 82°C–85°C）会触发硬件强制降频，使延迟基准测试失真或训练吞吐骤降 15%–25%。",
        "healthy": "长时间满载稳定在 45°C–78°C。",
        "anomaly": "≥82°C 并伴随 SM 频率断崖下跌，需标记热降频区间或更换散热良好的实例节点。",
    },
    "sm_clock_mhz": {
        "title": "SM 核心频率 (SM Clock)",
        "profile": "hardware",
        "unit": "MHz",
        "source": "hw",
        "value": "流多处理器实时运行频率，直接反映 Boost 状态及是否遭遇温控/功耗封顶降频（Throttling）。",
        "healthy": "负载期间锁定在标称 Boost 频率（如 A100 ~1410 MHz）。",
        "anomaly": "高负载下频率突然掉档 = 触发 SW Power Cap 或 HW Thermal Slowdown。",
    },
    "ecc_dbe": {
        "title": "不可纠正显存错误 (ECC Uncorrected DBE)",
        "profile": "hardware",
        "unit": "cnt",
        "source": "hw",
        "value": "HBM 显存双比特硬件翻转计数。云端显卡偶发硬件老化损坏，DBE > 0 会导致张量静默损坏或莫名其妙的 Loss NaN / CUDA Illegal Memory Access。",
        "healthy": "严格等于 0。",
        "anomaly": "一旦 > 0 属于致命坏卡告警！不要浪费时间调学习率，立即销毁当前 Session 重新换卡。",
    },
    # --- Training ---
    "loss": {
        "title": "训练损失 (Training Loss)",
        "profile": "training",
        "unit": "",
        "source": "app",
        "value": "优化目标函数主曲线，衡量模型在训练集上的拟合收敛轨迹。",
        "healthy": "前期快速下降，中后期带合理小幅批次抖动平滑收敛。",
        "anomaly": "突变为 NaN/Inf 或尖刺暴涨 = 学习率过高、混合精度 FP16 溢出（建议切 BF16）、脏数据样本或 ECC 坏卡；长期水平不降 = 学习率过小/冻结层错误/梯度断流。",
    },
    "val_loss": {
        "title": "验证集损失 (Validation Loss)",
        "profile": "training",
        "unit": "",
        "source": "app",
        "value": "衡量泛化能力与过拟合拐点的核心标尺，指导 Early Stopping 与 Checkpoint 选优。",
        "healthy": "随 Training Loss 同步下降后趋于平缓。",
        "anomaly": "Train Loss 持续下降而 Val Loss 掉头向上 = 典型过拟合（增加数据多样性、Weight Decay 或提前停训）。",
    },
    "grad_norm": {
        "title": "全局梯度范数 (Grad Norm)",
        "profile": "training",
        "unit": "",
        "source": "app",
        "value": "反向传播参数梯度的 L2 范数，比 Loss 更早暴露数值不稳定、梯度爆炸或梯度消失。",
        "healthy": "稳定在有限窄带区间（如 0.3–3.0），偶发小尖刺被 grad_clip 稳住。",
        "anomaly": "连续尖刺超中位数 10 倍以上 = 即将引发权重崩溃，需调小 LR、收紧 max_grad_norm 或排查异常长序列/脏样本。",
    },
    "lr": {
        "title": "学习率调度 (Learning Rate)",
        "profile": "training",
        "unit": "",
        "source": "app",
        "value": "校验 Warmup 与 Cosine / WSD 衰减调度器是否与总步数（total_steps）严格对齐。",
        "healthy": "符合预设的线性 Warmup -> 平滑衰减曲线。",
        "anomaly": "过早衰减至 0（total_steps 配小了）或未经过 Warmup 直接全速冲高引发初期梯度爆炸。",
    },
    "step_time_ms": {
        "title": "单步迭代耗时 (Step Time)",
        "profile": "training",
        "unit": "ms",
        "source": "app",
        "value": "完成一次 Forward + Backward + Optimizer Step 的端到端墙钟耗时，直接决定总训练时长。",
        "healthy": "编译预热后呈极窄水平直线（低变异系数 CV < 3%）。",
        "anomaly": "周期性巨型长尾尖刺 = DataLoader worker 饥饿、同步保存 Checkpoint、GC 停顿或云盘 I/O 抖动。",
    },
    "tokens_per_sec": {
        "title": "训练吞吐量 (Tokens / sec)",
        "profile": "training",
        "unit": "tok/s",
        "source": "app",
        "value": "每秒有效处理的 Token 数，衡量系统级吞吐效率与多卡扩展性。",
        "healthy": "贴近该卡型与模型规模的理论吞吐水位并保持平稳。",
        "anomaly": "阶梯式下滑通常伴随动态序列变长、KV/显存碎片重分配或 GPU 热降频。",
    },
    "samples_per_sec": {
        "title": "样本吞吐量 (Samples / sec)",
        "profile": "training",
        "unit": "it/s",
        "source": "app",
        "value": "视觉/多模态/常规监督学习每秒处理的样本数，用于快速定位数据预处理瓶颈。",
        "healthy": "平稳高水平直线。",
        "anomaly": "波动剧烈且 GPU 功耗偏低 = CPU 图像解码/数据增强成为瓶颈（调大 num_workers / pin_memory / DALI）。",
    },
    "mfu_pct": {
        "title": "模型算力利用率 (MFU %)",
        "profile": "training",
        "unit": "%",
        "source": "app",
        "value": "模型实际有效 FLOPs 占显卡峰值 Tensor Core BF16/FP16 算力的比例，是衡量底层工程压榨水平的终极指标。",
        "healthy": "LLM / Transformer 训练在 35%–55%+ 属优秀水平。",
        "anomaly": "<20% 说明存在严重访存开销、小矩阵碎算子或流水线/通信气泡。",
    },
    "acc": {
        "title": "准确率 / 评估得分 (Accuracy)",
        "profile": "training",
        "unit": "%",
        "source": "app",
        "value": "下游任务直观业务精度或成功率。",
        "healthy": "随训练稳步爬升至收敛平台。",
        "anomaly": "Loss 下降但 Accuracy 不升反降 = 标签对齐错误、评估解码参数不一致或类别极度失衡。",
    },
    # --- Inference & VLA Control ---
    "ttft_ms": {
        "title": "首 Token 延迟 (TTFT)",
        "profile": "inference",
        "unit": "ms",
        "source": "app",
        "value": "请求到达至吐出首个 Token 的耗时，主要由视觉编码 + Prompt Prefill（Compute-Bound）与排队等待决定。",
        "healthy": "在线交互常要求 <200–500 ms，随输入长度近似线性变化。",
        "anomaly": "TTFT 飙升且 Queue Size 增长 = Prefill 算力饱和或 Chunked Prefill 块过大阻塞调度。",
    },
    "tpot_ms": {
        "title": "单步解码延迟 (TPOT / ITL)",
        "profile": "inference",
        "unit": "ms",
        "source": "app",
        "value": "自回归阶段每生成一个输出 Token 的平均耗时（典型 Memory-Bandwidth Bound），直接受显存带宽与权重量化体积支配。",
        "healthy": "平稳低于实时流式阈值（如 <30–50 ms/tok）。",
        "anomaly": "量化（如 bitsandbytes NF4/INT8）在大 Batch 或慢反量化核下反而比 BF16 更慢时，TPOT 会异常抬升。",
    },
    "gpu_ms": {
        "title": "纯设备推理耗时 (GPU Kernel Latency)",
        "profile": "inference",
        "unit": "ms",
        "source": "app",
        "value": "CUDA Event 精确计量的设备端纯推理延迟，剥离主机 Python 调度与网络开销。",
        "healthy": "低方差水平线。",
        "anomaly": "与 E2E 延迟差距过大 = CPU 前后处理、Host-Device 同步拷贝或 GIL 锁竞争严重。",
    },
    "e2e_ms": {
        "title": "端到端单次耗时 (E2E Latency)",
        "profile": "inference",
        "unit": "ms",
        "source": "app",
        "value": "从输入观测到拿到完整输出动作/响应的总墙钟时间，直接决定具身机器人最大闭环控制带宽 f_max。",
        "healthy": "满足目标控制周期预算且无长尾尖刺。",
        "anomaly": "偶发尖刺会引发机器人控制卡顿（Stalls）或在线 SLA 违约。",
    },
    "p99_ms": {
        "title": "P99 尾延迟 (P99 Tail Latency)",
        "profile": "inference",
        "unit": "ms",
        "source": "app",
        "value": "最慢 1% 请求的延迟边界。在实时物理控制与生产服务中，安全稳定边界由 P99 而非平均延迟决定！",
        "healthy": "紧贴 P50（P99 / P50 < 1.25），无热降频抬升。",
        "anomaly": "运行 10–20 分钟后 P99 逐渐上翘 = 显卡散热触墙发生热降频，或 Python GC / 显存碎片重分配。",
    },
    "kv_cache_pct": {
        "title": "KV Cache 显存池水位 (KV Cache %)",
        "profile": "inference",
        "unit": "%",
        "source": "app",
        "value": "推理引擎（vLLM / SGLang / TensorRT-LLM）分页 KV 缓存池占用比例，决定最大并发上下文容量。",
        "healthy": "流量高峰下保持 <85%–90%，无频繁 Eviction。",
        "anomaly": "逼近 95%–100% 会触发请求抢占重算（Preemption / Swap），导致 TTFT 与 P99 尾延迟断崖恶化。",
    },
    "queue_size": {
        "title": "等待队列深度 (Pending Queue)",
        "profile": "inference",
        "unit": "reqs",
        "source": "app",
        "value": "正在排队等待进入推理 Batch 的请求数，直观指示到达流量是否超过引擎最大服务稳态吞吐。",
        "healthy": "围绕 0 或小常数波动，能快速排空。",
        "anomaly": "单调线性积压 = 服务已过载（需扩容副本、开 FP8/INT4 量化或收紧 max_tokens）。",
    },
    "qps": {
        "title": "每秒完成请求数 (Throughput QPS)",
        "profile": "inference",
        "unit": "req/s",
        "source": "app",
        "value": "单位时间完成的推理请求或控制步频率（Hz）。",
        "healthy": "与流量匹配并在高并发下达到硬件吞吐平台。",
        "anomaly": "并发上升但 QPS 反而下跌 = KV Cache 抢占抖动或 Batch 过大突破延迟膝点。",
    },
    "obs_age_ms": {
        "title": "具身控制观测滞后 (Observation Age)",
        "profile": "inference",
        "unit": "ms",
        "source": "app",
        "value": "执行器真正下发动作时，所依据的相机/本体观测已经“过期”了多少毫秒，是物理闭环稳定性的直接杀手。",
        "healthy": "严格控制在动作块（Action Chunk）稳定容忍窗口以内。",
        "anomaly": "观测滞后突破闭环相位裕度会导致机械臂抓取偏离、震荡与任务成功率断崖下跌。",
    },
    "stalls": {
        "title": "实时控制断流/卡顿次数 (Control Stalls)",
        "profile": "inference",
        "unit": "cnt",
        "source": "app",
        "value": "动作缓冲区耗尽、被迫等待慢推理完成的控制周期卡顿计数。",
        "healthy": "0 或极低。",
        "anomaly": "快速增长说明推理尾延迟高于动作块消耗周期，需启用异步 RTC（Real-Time Chunking）或换更快卡型/量化配置。",
    },
    # --- Reinforcement Learning (PPO / GRPO / Isaac Lab) ---
    "episode_reward": {
        "title": "回合平均奖励 (Episode Reward Mean)",
        "profile": "rl",
        "unit": "",
        "source": "app",
        "value": "强化学习策略真实任务表现的主北极星指标（区别于在 RL 中不具单调性的 Policy Loss！）。",
        "healthy": "探索期震荡后稳步攀升并稳定在高位平台。",
        "anomaly": "突然断崖暴跌且无法恢复 = 策略更新步长过大引发灾难性遗忘/坍缩，立即联看 Approx KL 与 Entropy。",
    },
    "approx_kl": {
        "title": "近似 KL 散度 (Approx KL Divergence)",
        "profile": "rl",
        "unit": "",
        "source": "app",
        "value": "衡量新旧策略分布单轮更新的偏移幅度，是 PPO / GRPO / RLHF 防止策略一步迈崩的核心安全阀。",
        "healthy": "温和受控在 0.005–0.03 区间（常配 target_kl 提前停更保护）。",
        "anomaly": "飙升 >0.05–0.1 = 旧样本被过度复用或 LR 过大，策略即将崩溃；即使此时 GPU 功耗 100% 满载也是在毁模型！",
    },
    "clip_fraction": {
        "title": "PPO 裁剪触发比例 (Clip Fraction)",
        "profile": "rl",
        "unit": "",
        "source": "app",
        "value": "重要性采样比率超出 [1-ε, 1+ε] 被截断的样本比例，反映策略更新激进程度。",
        "healthy": "维持在 0.05–0.25 之间。",
        "anomaly": "长期 >0.35 说明更新步幅过猛（调小 LR 或减少 update epochs）；长期 ≈0 说明步幅过小学习停滞。",
    },
    "entropy": {
        "title": "策略熵 (Policy Entropy)",
        "profile": "rl",
        "unit": "",
        "source": "app",
        "value": "衡量动作分布的探索多样性。在监控 GPU 满载的同时必须盯紧策略熵，防止显卡在已坍缩的确定性次优策略上“空耗算力”。",
        "healthy": "随训练推进从高位缓慢平滑收敛，保留适度残余探索度。",
        "anomaly": "前期断崖式跌近 0（或负对数下界）而 Reward 未达标 = 过早收敛陷入局部死胡同，需增大 ent_coef 熵正则系数。",
    },
    "policy_loss": {
        "title": "策略损失 (Policy / Actor Loss)",
        "profile": "rl",
        "unit": "",
        "source": "app",
        "value": "每个信任域内的局部代理优化目标（注：RL 中因数据分布随策略动态变化，Policy Loss 上下震荡属正常现象）。",
        "healthy": "有界小幅波动，无数值发散。",
        "anomaly": "出现 NaN 或数量级爆炸需检查优势函数归一化与 log_prob 数值下溢。",
    },
    "value_loss": {
        "title": "价值函数损失 (Value / Critic Loss)",
        "profile": "rl",
        "unit": "",
        "source": "app",
        "value": "Critic 对状态回报估计的误差，决定优势函数（GAE）方差大小与 Actor 梯度质量。",
        "healthy": "初期随奖励尺度适应后逐步下降企稳（Explained Variance 趋近 0.7–0.95）。",
        "anomaly": "暴涨发散会向 Actor 注入纯噪声梯度，需开启 Value Clipping 或归一化 Reward/Return。",
    },
    "rollout_time_s": {
        "title": "环境交互采样耗时 (Rollout Time)",
        "profile": "rl",
        "unit": "s",
        "source": "app",
        "value": "每轮收集环境轨迹（或 LLM RLHF 生成回答）花费的时间，是 RL 最常见的算力低谷（算力气泡）来源。",
        "healthy": "与 Train Time 平衡合理，未占满整个迭代周期。",
        "anomaly": "占单轮总耗时 >70% 且采样期 GPU 功耗极低 = 吞吐被环境仿真/生成推理锁死（增加并行环境 num_envs，或引入 vLLM 异步推理加速采样）。",
    },
    "train_time_s": {
        "title": "梯度更新阶段耗时 (Gradient Update Time)",
        "profile": "rl",
        "unit": "s",
        "source": "app",
        "value": "对采样 Buffer 执行多轮 mini-batch 反向传播更新的纯 GPU 密集计算时间。",
        "healthy": "期间 GPU 功耗紧贴 TDP 高效压榨。",
        "anomaly": "过长且伴随 KL 暴涨说明 update_epochs 或 UTD 过高，可减少重复更新轮数。",
    },
    "buffer_fill_pct": {
        "title": "经验池水位 (Replay / Rollout Buffer %)",
        "profile": "rl",
        "unit": "%",
        "source": "app",
        "value": "显存/内存经验缓冲区填充进度。",
        "healthy": "按采样节奏规律填满或达预热阈值后稳定循环覆盖。",
        "anomaly": "注意为后续反向传播激活值预留至少 15%–20% 显存余量，避免采样结束进 Update 瞬间 OOM。",
    },
    "utd_ratio": {
        "title": "更新-采样比 (UTD Ratio)",
        "profile": "rl",
        "unit": "",
        "source": "app",
        "value": "每采集 1 步环境数据执行的梯度更新比例（Update-To-Data），权衡样本效率与过拟合风险。",
        "healthy": "与算法正则化能力（如 LayerNorm / Reset / Clip）匹配。",
        "anomaly": "盲目调高 UTD 虽能拉高表面 GPU 利用率，但极易引发 Q 值高估与策略突变。",
    },
    "num_envs": {
        "title": "并行仿真环境数 (Parallel Envs)",
        "profile": "rl",
        "unit": "envs",
        "source": "app",
        "value": "GPU 矢量化物理仿真（如 Isaac Lab / Brax）并发环境实例规模，决定采样期能否喂饱显卡。",
        "healthy": "在显存安全边界内最大化（如 2048–8192 envs）以消除采样低功耗气泡。",
        "anomaly": "过小会导致显卡在采样期长期处于低功耗假忙状态。",
    },
}

# Canonical key aliases so plain unstructured logs (`tok/s=1200`, `kl=0.02`, `train_loss=0.4`) map automatically
METRIC_ALIASES: Dict[str, str] = {
    "train_loss": "loss",
    "tr_loss": "loss",
    "eval_loss": "val_loss",
    "valid_loss": "val_loss",
    "gnorm": "grad_norm",
    "gradient_norm": "grad_norm",
    "learning_rate": "lr",
    "step_ms": "step_time_ms",
    "iter_ms": "step_time_ms",
    "tok_s": "tokens_per_sec",
    "tok/s": "tokens_per_sec",
    "tps": "tokens_per_sec",
    "it/s": "samples_per_sec",
    "mfu": "mfu_pct",
    "accuracy": "acc",
    "ttft": "ttft_ms",
    "tpot": "tpot_ms",
    "itl_ms": "tpot_ms",
    "gpu_lat_ms": "gpu_ms",
    "e2e_lat_ms": "e2e_ms",
    "p99": "p99_ms",
    "kv_cache": "kv_cache_pct",
    "obs_age": "obs_age_ms",
    "reward": "episode_reward",
    "ep_rew_mean": "episode_reward",
    "return": "episode_reward",
    "kl": "approx_kl",
    "ppo_kl": "approx_kl",
    "clip_frac": "clip_fraction",
    "clipfrac": "clip_fraction",
    "ent": "entropy",
    "rollout_s": "rollout_time_s",
    "update_s": "train_time_s",
    "balance": "cu_balance",
    "vram_gb": "vram_used_gb",
    "power": "power_w",
    "temp": "temp_c",
}

# Lightweight piggyback probe (~40ms, zero extra Colab session or CU cost)
REMOTE_GPU_PROBE_SNIPPET = r"""
def _colab_studio_emit_gpu_probe():
    import json as _json, subprocess as _sp
    try:
        q = ",".join([
            "name",
            "memory.used",
            "memory.total",
            "utilization.gpu",
            "utilization.memory",
            "power.draw",
            "power.limit",
            "temperature.gpu",
            "clocks.sm",
            "clocks_event_reasons.active",
            "ecc.errors.uncorrected.volatile.total",
        ])
        r = _sp.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            r2 = _sp.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,power.limit,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if r2.returncode != 0 or not r2.stdout.strip():
                print('__GPU_TELEMETRY__ {"has_gpu": false}', flush=True)
                return
            parts = [p.strip() for p in r2.stdout.strip().splitlines()[0].split(",")]
        else:
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]

        def _num(i):
            try:
                v = parts[i]
                return None if v in ("", "N/A", "[N/A]", "[Not Supported]") else float(v)
            except Exception:
                return None

        mu, mt = _num(1), _num(2)
        pw, pl = _num(5), _num(6)
        vram_pct = round(mu / mt * 100.0, 1) if (mu is not None and mt and mt > 0) else None
        tdp_pct = round(pw / pl * 100.0, 1) if (pw is not None and pl and pl > 0) else None
        thr = parts[9] if len(parts) > 9 and parts[9] not in ("", "N/A", "[N/A]", "[Not Supported]", "0x0000000000000000") else None
        ecc = _num(10)
        payload = {
            "has_gpu": True,
            "actual_model": parts[0] if parts else None,
            "vram_used_gb": round(mu / 1024.0, 2) if mu is not None else None,
            "vram_total_gb": round(mt / 1024.0, 2) if mt is not None else None,
            "vram_alloc_pct": vram_pct,
            "gpu_util_pct": _num(3),
            "mem_util_pct": _num(4),
            "power_w": pw,
            "power_limit_w": pl,
            "power_tdp_pct": tdp_pct,
            "temp_c": _num(7),
            "sm_clock_mhz": _num(8),
            "throttle_reasons": thr,
            "ecc_dbe": int(ecc) if ecc is not None else 0,
        }
        print("__GPU_TELEMETRY__ " + _json.dumps(payload), flush=True)
    except Exception:
        pass
_colab_studio_emit_gpu_probe()
""".strip()


def canonicalize_metric_key(raw_key: str) -> str:
    cleaned = raw_key.strip().lower().replace("-", "_").replace(".", "_")
    return METRIC_ALIASES.get(cleaned, METRIC_ALIASES.get(raw_key.strip().lower(), cleaned))


def get_metric_meta(key: str, custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    if custom_catalog and key in custom_catalog:
        return custom_catalog[key]
    if key in METRIC_CATALOG:
        return METRIC_CATALOG[key]
    return {
        "title": f"{key} (Custom Metric)",
        "profile": "custom",
        "unit": "",
        "source": "app",
        "value": f"自定义业务遥测指标 `{key}`（由日志或 __METRIC__ 自动发现）。",
        "healthy": "符合业务预期的平滑收敛或稳定区间。",
        "anomaly": "结合同一时间轴上的 GPU 功耗、显存带宽与梯度曲线定位突变根因。",
    }


def resolve_profiles(profile_arg: str) -> Tuple[List[str], bool]:
    """Return `(initial_profiles, auto_mode)`."""
    tokens = [t.strip().lower() for t in (profile_arg or "auto").split(",") if t.strip()]
    if not tokens or "auto" in tokens:
        base = ["colab", "hardware"]
        for t in tokens:
            if t in PROFILES and t not in base:
                base.append(t)
        return base, True
    if "all" in tokens:
        return list(PROFILES.keys()), False
    chosen = [t for t in tokens if t in PROFILES]
    return (chosen or ["colab", "hardware"]), False


def load_custom_catalog(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if not path or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "metrics" in data and isinstance(data["metrics"], dict):
        return data["metrics"]
    return data if isinstance(data, dict) else {}


def ascii_sparkline(values: Sequence[float], width: int = 24) -> str:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return "—"
    if len(clean) > width:
        step = (len(clean) - 1) / max(1, width - 1)
        sampled = [clean[int(round(i * step))] for i in range(width)]
    else:
        sampled = clean
    lo, hi = min(sampled), max(sampled)
    if hi - lo < 1e-9:
        return SPARK_CHARS[3] * len(sampled)
    chars: List[str] = []
    for val in sampled:
        idx = int(round((val - lo) / (hi - lo) * (len(SPARK_CHARS) - 1)))
        chars.append(SPARK_CHARS[max(0, min(len(SPARK_CHARS) - 1, idx))])
    return "".join(chars)


def render_catalog_output(fmt: str = "markdown", custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    merged_metrics = dict(METRIC_CATALOG)
    if custom_catalog:
        merged_metrics.update(custom_catalog)
    if fmt == "json":
        return json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "profiles": PROFILES,
                "accelerators": ACCELERATOR_SPECS,
                "metrics": merged_metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    lines = [
        "# ⚡ Colab Studio — Modular Metric Catalog (Human & AI Agent Reference)",
        "",
        "## 1. Scenario Profiles (`--profile <id1,id2>`)",
        "",
        "| Profile ID | Label | Core Metrics | When to Activate |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for pid, pinfo in PROFILES.items():
        m_list = ", ".join(f"`{m}`" for m in pinfo["metrics"])
        lines.append(f"| `{pid}` | **{pinfo['label']}** | {m_list} | {pinfo['description']} |")
    lines.extend([
        "",
        "## 2. Standardized Metrics & Hover Diagnostic Guides (`--metrics <k1,k2>`)",
        "",
        "| Metric Key | Profile | Unit | Why It Matters | Anomaly & Fix Hint |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for mk, minfo in merged_metrics.items():
        lines.append(
            f"| `{mk}` | `{minfo.get('profile', 'custom')}` | `{minfo.get('unit', '')}` "
            f"| {minfo.get('value', '')} | {minfo.get('anomaly', '')} |"
        )
    return "\n".join(lines)
