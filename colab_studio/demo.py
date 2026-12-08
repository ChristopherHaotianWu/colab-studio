"""
Built-In Realistic Multi-Scenario Workload Stream Simulator (`colab-studio demo`).

Allows any user or reviewer (even on a laptop without a GPU or Colab login) to
experience the entire Colab Studio frontend live:
  - Phase A: Sniper queuing -> T4 OOM_VRAM_WALL -> Automatic `--drop-on-oom`
             escalation to NVIDIA A100-SXM4-40GB + 4-min Dual-State Keep-Alive
  - Phase B: Training with an intentional DataLoader "Fake-Busy" Compute Bubble
             (GPU Util 94% vs Power 36% TDP), transitioning into `torch.compile`
             high-MFU saturation
  - Phase C: RL / GRPO Policy Optimization exhibiting Reward growth followed by
             an Approx KL spike & Entropy collapse diagnostic alert
"""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Optional

from .collector import StudioTelemetryHub


class DemoWorkloadSimulator:
    """Feeds realistic live hardware + training + inference + RL curves into a StudioTelemetryHub."""

    def __init__(self, hub: StudioTelemetryHub, tick_interval_s: float = 1.5, seed: int = 20261208) -> None:
        self.hub = hub
        self.tick_interval_s = max(0.05, float(tick_interval_s))
        self.rng = random.Random(seed)
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._step: int = 0
        self._cu: float = 918.40

    def populate_initial_history(self, steps: int = 36) -> None:
        """Seed rich multi-phase history immediately so the UI opens full of curves & alerts."""
        self.hub._account.update({
            "tier": "PRO+",
            "cu_balance": self._cu,
            "cu_burn_rate_per_hr": 11.8,
            "estimated_remaining_hours": round(self._cu / 11.8, 1),
            "active_sessions": 1,
            "eligible_gpus": ["H100", "G4", "A100", "L4", "T4"],
            "eligible_tpus": ["V6E1", "V5E1"],
            "proxy_mode": "env_http",
        })
        self.hub.keepalive.start("studio-a100-94487", execute_cli=False)
        self.hub.feed_line("[sniper] Round 1/40: Trying T4 (16GB) -> Allocated T4 session 'studio-t4-10214'")
        self.hub.feed_line("RuntimeError: CUDA out of memory (OOM_VRAM_WALL on T4 16GB; --drop-on-oom escalating -> A100 40GB)")
        self.hub.feed_line("Stopping T4 session 'studio-t4-10214'")
        self.hub.feed_line("==== Stage 1: SFT Pre-Warm & Compile (A100 40GB) ====")
        self.hub.feed_line("Allocated A100 session 'studio-a100-94487' successfully")

        for _ in range(steps):
            self.step_once()

    def step_once(self) -> None:
        self._step += 1
        s = self._step
        self._cu = max(120.0, self._cu - 0.03)
        self.hub.ingest_metric_point("cu_balance", round(self._cu, 2), step=s)
        self.hub.ingest_metric_point("cu_burn_rate", 11.8, step=s)

        # Cycle through realistic operational regimes every ~60 steps
        phase = s % 60
        if s == 20:
            self.hub.feed_line("==== Stage 2: GRPO / RL Policy Alignment + vLLM Rollout ====")

        if phase < 18:
            # Regime 1: Healthy high-MFU compiled training
            gpu_u = round(93.0 + self.rng.uniform(-2.5, 3.0), 1)
            mem_bw = round(68.0 + self.rng.uniform(-4.0, 5.0), 1)
            power_w = round(332.0 + self.rng.uniform(-14.0, 16.0), 1)  # ~83% of 400W TDP
            vram_gb = 32.4
            temp_c = round(67.0 + self.rng.uniform(-1.5, 2.0), 1)
            clock = 1410
        elif phase < 34:
            # Regime 2: Intentional "Fake-Busy / Memory-Bound" Compute Bubble!
            # GPU Util stays ~94%, MemBW spikes to ~87%, while Power drops to ~146W (36.5% TDP)!
            gpu_u = round(94.0 + self.rng.uniform(-1.5, 2.0), 1)
            mem_bw = round(87.0 + self.rng.uniform(-2.5, 3.5), 1)
            power_w = round(146.0 + self.rng.uniform(-8.0, 10.0), 1)
            vram_gb = 32.6
            temp_c = round(54.0 + self.rng.uniform(-1.0, 1.5), 1)
            clock = 1410
        else:
            # Regime 3: RL Rollout <-> Update oscillation
            is_update = (phase % 4) >= 2
            gpu_u = round((95.0 if is_update else 88.0) + self.rng.uniform(-2.0, 2.0), 1)
            mem_bw = round((74.0 if is_update else 83.0) + self.rng.uniform(-3.0, 3.0), 1)
            power_w = round((345.0 if is_update else 168.0) + self.rng.uniform(-10.0, 10.0), 1)
            vram_gb = 33.8
            temp_c = round((71.0 if is_update else 58.0) + self.rng.uniform(-1.5, 1.5), 1)
            clock = 1410

        self.hub.ingest_hardware_sample({
            "has_gpu": True,
            "actual_model": "NVIDIA A100-SXM4-40GB",
            "vram_used_gb": vram_gb,
            "vram_total_gb": 40.0,
            "vram_alloc_pct": round(vram_gb / 40.0 * 100.0, 1),
            "gpu_util_pct": gpu_u,
            "mem_util_pct": mem_bw,
            "power_w": power_w,
            "power_limit_w": 400.0,
            "power_tdp_pct": round(power_w / 400.0 * 100.0, 1),
            "temp_c": temp_c,
            "sm_clock_mhz": clock,
            "throttle_reasons": None,
            "ecc_dbe": 0,
        })

        # Training metrics
        loss = round(0.45 + 1.85 * math.exp(-s / 22.0) + self.rng.uniform(-0.025, 0.025), 4)
        val_loss = round(loss + 0.06 + self.rng.uniform(-0.01, 0.015), 4)
        gnorm = round(1.15 + self.rng.uniform(-0.22, 0.28) + (14.5 if s == 28 else 0.0), 3)
        mfu = round((46.5 if power_w > 280 else 19.2) + self.rng.uniform(-1.8, 1.8), 1)
        tps = round((16800 if power_w > 280 else 7100) + self.rng.uniform(-400, 400), 0)
        lr = round(3e-4 * (0.5 * (1.0 + math.cos(math.pi * min(s, 200) / 200.0))), 7)
        step_ms = round((238.0 if power_w > 280 else 562.0) + self.rng.uniform(-12.0, 15.0), 1)

        # Inference / Rollout serving metrics
        ttft = round(68.0 + self.rng.uniform(-6.0, 9.0), 1)
        tpot = round((14.2 if mem_bw < 80 else 28.6) + self.rng.uniform(-1.5, 2.0), 2)
        p99 = round(step_ms * 1.14, 1)
        kv_pct = round(min(94.5, 52.0 + (phase * 0.7)), 1)

        # RL metrics (including entropy drop & occasional KL spike around phase >= 34)
        rew = round(12.0 + 68.0 * (1.0 - math.exp(-s / 26.0)) + self.rng.uniform(-2.0, 2.0), 2)
        ent = round(max(0.08, 1.45 * math.exp(-s / 19.0)), 3)
        kl = round(0.064 if (32 <= phase <= 36) else (0.014 + self.rng.uniform(-0.004, 0.006)), 4)
        clip_f = round(0.29 if kl > 0.05 else (0.12 + self.rng.uniform(-0.03, 0.03)), 3)
        ro_s = round(4.8 + self.rng.uniform(-0.3, 0.4), 2)
        tr_s = round(2.1 + self.rng.uniform(-0.2, 0.2), 2)

        total_steps = 200
        cur_step = ((s - 1) % total_steps) + 1
        self.hub.feed_line(
            f"[demo] step={cur_step}/{total_steps} loss={loss} val_loss={val_loss} "
            f"grad_norm={gnorm} mfu_pct={mfu} tokens_per_sec={int(tps)} lr={lr:.2e} step_time_ms={step_ms}"
        )
        for mk, mv in (
            ("ttft_ms", ttft),
            ("tpot_ms", tpot),
            ("p99_ms", p99),
            ("kv_cache_pct", kv_pct),
            ("episode_reward", rew),
            ("entropy", ent),
            ("approx_kl", kl),
            ("clip_fraction", clip_f),
            ("rollout_time_s", ro_s),
            ("train_time_s", tr_s),
        ):
            self.hub.ingest_metric_point(mk, mv, step=s)

    def start_background(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, name="colab-studio-demo", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            self.step_once()
            self._stop_ev.wait(self.tick_interval_s)
