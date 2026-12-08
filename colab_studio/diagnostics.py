"""
Automated Cross-Metric Bottleneck & Anomaly Diagnostics Engine.

Cross-validates hardware counters (`gpu_util_pct`, `power_tdp_pct`,
`mem_util_pct`, `vram_alloc_pct`, `temp_c`, `ecc_dbe`) against workload curves
(`grad_norm`, `approx_kl`, `entropy`, `rollout_time_s`, `kv_cache_pct`) to
distinguish "Fake-Busy" from true Tensor Core saturation and catch silent
failures early.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List


def _recent_ys(series: List[Dict[str, Any]], n: int = 6) -> List[float]:
    vals = [float(pt["y"]) for pt in series[-n:] if pt.get("y") is not None]
    return vals


def evaluate_diagnostics(snapshot: Dict[str, Any], min_cu_alert: float = 50.0) -> List[Dict[str, Any]]:
    """Return prioritized diagnostic alerts: `critical` -> `warning` -> `info`."""
    alerts: List[Dict[str, Any]] = []
    gpu = snapshot.get("gpu") or {}
    acct = snapshot.get("account") or {}
    rt = snapshot.get("runtime") or {}
    hw_series: List[Dict[str, Any]] = snapshot.get("hw_series") or []
    metrics: Dict[str, List[Dict[str, Any]]] = snapshot.get("metrics") or {}

    # 1. Critical: Uncorrectable ECC Double-Bit Error
    ecc_dbe = gpu.get("ecc_dbe")
    if ecc_dbe is not None and int(ecc_dbe) > 0:
        alerts.append({
            "id": "ECC_DBE_CRITICAL",
            "severity": "critical",
            "title": f"检测到显存双比特硬件损坏 (ECC DBE = {ecc_dbe})",
            "detail": "当前 GPU 存在不可纠正 HBM 硬件位翻转，极易引发静默数值损坏、Loss 突变为 NaN 或 CUDA 非法访存。",
            "action": "立即停止当前 Colab Session 重新换卡，切勿在此坏卡上继续调参或采信测试数据。",
            "related_metrics": ["ecc_dbe", "loss"],
        })

    # 2. Critical / Warning: Stale Heartbeat on Active Job
    hb_age = rt.get("heartbeat_age_s")
    if rt.get("status") == "RUNNING" and hb_age is not None and float(hb_age) > 240.0:
        alerts.append({
            "id": "HEARTBEAT_STALE",
            "severity": "critical",
            "title": f"任务心跳超时 ({int(hb_age)}s 无任何输出)",
            "detail": "距上次日志或探针更新已超过 240 秒，可能发生分布式 NCCL 死锁、DataLoader 卡死或远端 Colab 会话断连。",
            "action": "检查远端进程堆栈与 Colab Session 存活状态；若已断连可借助 DONE.flag 断点续跑。",
            "related_metrics": ["gpu_util_pct", "cu_balance"],
        })

    # 3. Warning: Low Colab CU Balance Guardrail
    cu_bal = acct.get("cu_balance")
    burn = acct.get("cu_burn_rate_per_hr") or 0.0
    if cu_bal is not None and float(cu_bal) <= min_cu_alert:
        rem_h = f"（按当前耗速仅剩 ~{float(cu_bal)/burn:.1f}h）" if burn > 0.05 else ""
        alerts.append({
            "id": "CU_LOW_BALANCE",
            "severity": "warning",
            "title": f"Colab 计算单元逼近安全红线 ({float(cu_bal):.2f} CU){rem_h}",
            "detail": f"当前余额低于预警阈值 {min_cu_alert:.1f} CU，长任务面临中途欠费回收风险。",
            "action": "确认 Checkpoint 已落盘至 Google Drive / 本地，或充值 CU 后再提交下一阶段。",
            "related_metrics": ["cu_balance", "cu_burn_rate"],
        })

    # 4. Warning: Thermal Wall or Hardware Throttling
    temp_c = gpu.get("temp_c")
    throttle = gpu.get("throttle_reasons")
    if (temp_c is not None and float(temp_c) >= 82.0) or (
        throttle and str(throttle).lower() not in ("none", "无", "0x0", "idle")
    ):
        temp_disp = temp_c if temp_c is not None else "—"
        alerts.append({
            "id": "THERMAL_OR_THROTTLE",
            "severity": "warning",
            "title": f"触发硬件温控/功耗降频 (Temp={temp_disp}°C, Throttle={throttle or 'Thermal>=82C'})",
            "detail": "SM 核心频率受温控墙或板级功耗墙压制，会导致训练吞吐下滑或延迟压测产生 +15%–25% 拖尾失真。",
            "action": "联看 SM Clock 曲线确认降频幅度；若做严谨延迟基准对比，建议换新节点重测。",
            "related_metrics": ["temp_c", "sm_clock_mhz", "power_w"],
        })

    # 5. Cross-Metric Hardware Truth: Fake-Busy vs. Memory-Bound vs. Underutilized VRAM
    recent_hw = hw_series[-4:] if len(hw_series) >= 2 else ([] if not gpu.get("has_gpu") else [gpu])
    if recent_hw:
        u_vals = [float(x["gpu_util_pct"]) for x in recent_hw if x.get("gpu_util_pct") is not None]
        p_vals = [float(x["power_tdp_pct"]) for x in recent_hw if x.get("power_tdp_pct") is not None]
        m_vals = [float(x["mem_util_pct"]) for x in recent_hw if x.get("mem_util_pct") is not None]
        v_vals = [float(x["vram_alloc_pct"]) for x in recent_hw if x.get("vram_alloc_pct") is not None]

        avg_u = statistics.mean(u_vals) if u_vals else None
        avg_p = statistics.mean(p_vals) if p_vals else None
        avg_m = statistics.mean(m_vals) if m_vals else None
        avg_v = statistics.mean(v_vals) if v_vals else None

        if avg_u is not None and avg_p is not None and avg_u >= 85.0 and avg_p < 55.0:
            bubble = round(avg_u - avg_p, 1)
            if avg_m is not None and avg_m >= 80.0:
                alerts.append({
                    "id": "MEMORY_BOUND",
                    "severity": "warning",
                    "title": f"显存带宽瓶颈 (MemBW {avg_m:.0f}% · 功耗仅 {avg_p:.0f}% TDP · 算力空洞 {bubble}%)",
                    "detail": "GPU 利用率看似高达 85%+，但 Tensor Core 因等待 HBM 显存读写而大量饥饿闲置。",
                    "action": "启用 torch.compile / FlashAttention 融合碎算子；训练可增大 Batch Size，推理可使用权重量化或增大连续批处理并发。",
                    "related_metrics": ["mem_util_pct", "power_tdp_pct", "gpu_util_pct"],
                })
            else:
                alerts.append({
                    "id": "FAKE_BUSY_LOW_POWER",
                    "severity": "warning",
                    "title": f"疑似“假忙”算力空洞 (GPU Util {avg_u:.0f}% vs 功耗 {avg_p:.0f}% TDP · 空洞 {bubble}%)",
                    "detail": "CUDA 流上有 Kernel 驻留，但实际芯片功耗远低于 TDP，常见于小算子频繁启动、Host-Device 同步或 NCCL 通信等待。",
                    "action": "排查代码中循环内的 `.item()` / `torch.cuda.synchronize()`、调大 DataLoader `num_workers` 或增大单步矩阵规模。",
                    "related_metrics": ["gpu_util_pct", "power_tdp_pct", "power_w"],
                })
        elif avg_m is not None and avg_p is not None and avg_m >= 80.0 and avg_p < 65.0:
            alerts.append({
                "id": "MEMORY_BOUND",
                "severity": "warning",
                "title": f"显存带宽受限 (Mem Access {avg_m:.0f}% · 功耗 {avg_p:.0f}% TDP)",
                "detail": "显存控制器接近打满而算力功耗未饱和，算术强度（FLOPs/Byte）偏低。",
                "action": "翻倍 micro_batch_size 或启用算子融合以提升算术强度。",
                "related_metrics": ["mem_util_pct", "power_tdp_pct"],
            })

        if (
            avg_v is not None
            and avg_v < 45.0
            and ("loss" in metrics or "tokens_per_sec" in metrics)
            and (avg_p is None or avg_p < 72.0)
        ):
            alerts.append({
                "id": "VRAM_HEADROOM_UNDERUTILIZED",
                "severity": "info",
                "title": f"显存容量余量充足 (当前仅占 {avg_v:.1f}% VRAM)",
                "detail": "当前显存水位低于 45% 且功耗尚未打满 TDP，单卡算力仍有可观压榨空间。",
                "action": "可尝试倍增 micro_batch_size（将显存推至 80%–85% 安全水位）以进一步提升 MFU 与训练吞吐。",
                "related_metrics": ["vram_alloc_pct", "mfu_pct"],
            })

    # 6. Warning: Monotonic VRAM Leak Detection (6+ strictly rising samples)
    if len(hw_series) >= 6:
        v_seq = [float(x["vram_used_gb"]) for x in hw_series[-6:] if x.get("vram_used_gb") is not None]
        if len(v_seq) == 6 and all(v_seq[i] < v_seq[i + 1] for i in range(5)) and (v_seq[-1] - v_seq[0]) >= 0.4:
            alerts.append({
                "id": "VRAM_LEAK_SUSPECT",
                "severity": "warning",
                "title": f"疑似显存慢性泄漏 (连续 6 次采样从 {v_seq[0]:.2f}GB 单调涨至 {v_seq[-1]:.2f}GB)",
                "detail": "正常稳态训练显存应保持水平直线；持续单调上涨最终会在长跑中途触发 OOM 崩溃。",
                "action": "检查是否把未 `.detach()` 的张量存入日志列表、验证集未加 `torch.no_grad()` 或动态变长未封顶。",
                "related_metrics": ["vram_used_gb", "vram_alloc_pct"],
            })

    # 7. Warning: Gradient Explosion Spike
    gn_pts = metrics.get("grad_norm") or []
    if len(gn_pts) >= 5:
        hist = [float(p["y"]) for p in gn_pts[:-1]]
        last_gn = float(gn_pts[-1]["y"])
        med = max(1e-6, statistics.median(hist))
        if last_gn > max(10.0, 10.0 * med):
            alerts.append({
                "id": "GRAD_NORM_SPIKE",
                "severity": "warning",
                "title": f"梯度范数异常尖刺 (grad_norm={last_gn:.2f}，超历史中位数 {last_gn/med:.1f}×)",
                "detail": "反向传播出现剧烈梯度冲击，极易紧接着引发权重损坏与 Loss NaN。",
                "action": "调小学习率、开启/收紧梯度裁剪（max_grad_norm=1.0）、切换 BF16 并检查当前 Batch 是否含异常样本。",
                "related_metrics": ["grad_norm", "loss"],
            })

    # 8. RL Specific: Policy Collapse (KL spike / Entropy collapse) & Rollout Bubble
    kl_pts = _recent_ys(metrics.get("approx_kl") or [], n=3)
    if kl_pts and max(kl_pts) > 0.05:
        alerts.append({
            "id": "RL_KL_SPIKE",
            "severity": "critical",
            "title": f"RL 策略偏移超限 (Approx KL = {kl_pts[-1]:.4f} > 0.05)",
            "detail": "单轮策略分布更新幅度过大，极易造成策略崩溃；此时显卡高算力输出可能正在破坏已有策略。",
            "action": "配置 `target_kl=0.02` 提前截断 epoch 更新、降低 Actor 学习率或减少 `ppo_epochs`。",
            "related_metrics": ["approx_kl", "episode_reward", "clip_fraction"],
        })

    ent_all = metrics.get("entropy") or []
    if len(ent_all) >= 5:
        e0 = float(ent_all[0]["y"])
        elast = float(ent_all[-1]["y"])
        if e0 > 0.2 and elast < 0.15 * e0:
            alerts.append({
                "id": "RL_ENTROPY_COLLAPSE",
                "severity": "warning",
                "title": f"RL 策略熵断崖坍缩 (从 {e0:.3f} 跌至 {elast:.3f}，跌幅 >85%)",
                "detail": "策略过早退化为确定性输出，丧失探索能力；即使 GPU 100% 满载也可能在局部次优死胡同空转。",
                "action": "联看 Episode Reward 是否停滞；适当上调熵奖励系数 `ent_coef` 或检查动作空间边界缩放。",
                "related_metrics": ["entropy", "episode_reward", "power_tdp_pct"],
            })

    ro_pts = _recent_ys(metrics.get("rollout_time_s") or [], n=3)
    tr_pts = _recent_ys(metrics.get("train_time_s") or [], n=3)
    if ro_pts and tr_pts:
        ro_avg, tr_avg = statistics.mean(ro_pts), statistics.mean(tr_pts)
        tot = ro_avg + tr_avg
        if tot > 0 and (ro_avg / tot) >= 0.72:
            alerts.append({
                "id": "RL_ROLLOUT_BOTTLENECK",
                "severity": "info",
                "title": f"RL 采样期气泡偏大 (Rollout 占总迭代周期 {ro_avg/tot*100:.0f}%)",
                "detail": f"平均采样耗时 {ro_avg:.1f}s vs 梯度更新 {tr_avg:.1f}s，整体吞吐主要受环境交互/生成推理限制。",
                "action": "增大 GPU 仿真并行环境数 `num_envs`，或在 LLM RLHF/GRPO 中拆分独立 vLLM 推理卡池。",
                "related_metrics": ["rollout_time_s", "train_time_s", "num_envs"],
            })

    # 9. Serving Specific: KV Cache Saturation
    kv_pts = _recent_ys(metrics.get("kv_cache_pct") or [], n=2)
    if kv_pts and kv_pts[-1] >= 92.0:
        alerts.append({
            "id": "KV_CACHE_SATURATED",
            "severity": "warning",
            "title": f"推理 KV Cache 显存池逼近饱和 ({kv_pts[-1]:.1f}%)",
            "detail": "即将触发请求抢占（Preemption）或主机内存 Swap，会令 P99 尾延迟与 TTFT 剧烈恶化。",
            "action": "开启 FP8 KV Cache 量化、限制单批次最大并发序列数 `max_num_seqs` 或扩容张量并行度。",
            "related_metrics": ["kv_cache_pct", "p99_ms", "queue_size"],
        })

    severity_rank = {"critical": 0, "warning": 1, "info": 2}
    alerts.sort(key=lambda a: severity_rank.get(a["severity"], 9))
    return alerts
