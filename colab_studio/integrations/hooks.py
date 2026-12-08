"""
Drop-in Zero-Dependency Callbacks for HuggingFace Trainer, PyTorch & RL Loops.

No third-party imports required — works via duck-typing so `colab_studio` keeps
zero install dependencies while plugging directly into `transformers.Trainer`,
PyTorch Lightning, CleanRL, TRL (PPO/GRPO), or Isaac Lab.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from ..collector import emit_gpu_telemetry, emit_metric


def log_step(step: int, hw_every: int = 10, **metrics: float) -> None:
    """Universal 1-liner for custom PyTorch / JAX / RL loops."""
    clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    emit_metric(clean, step=step)
    if hw_every > 0 and step % hw_every == 0:
        emit_gpu_telemetry()


class StudioHFTrainerCallback:
    """
    Duck-typed HuggingFace `TrainerCallback` (pass directly to `Trainer(callbacks=[StudioHFTrainerCallback()])`).
    Implements all expected callback hooks without importing `transformers` at module load time.
    """

    def __init__(self, hw_probe_every_logs: int = 2) -> None:
        self.hw_probe_every_logs = max(1, hw_probe_every_logs)
        self._log_count = 0
        self._last_step_ts = time.perf_counter()

    def on_init_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return control

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._last_step_ts = time.perf_counter()
        emit_gpu_telemetry()
        return control

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._last_step_ts = time.perf_counter()
        return control

    def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        if not logs:
            return control
        self._log_count += 1
        step = int(getattr(state, "global_step", self._log_count))
        elapsed_ms = (time.perf_counter() - self._last_step_ts) * 1000.0
        payload: Dict[str, Any] = {"step": step, "step_time_ms": round(elapsed_ms, 2)}
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                payload[k] = v
        emit_metric(payload, step=step)
        if self._log_count % self.hw_probe_every_logs == 0:
            emit_gpu_telemetry()
        return control

    def __getattr__(self, name: str) -> Any:
        if name.startswith("on_"):
            return lambda args, state, control, **kw: control
        raise AttributeError(name)


class StudioRLStepTracker:
    """Context helper measuring `rollout_time_s` vs `train_time_s` bubbles in PPO / GRPO / Isaac Lab."""

    def __init__(self, num_envs: Optional[int] = None) -> None:
        self.num_envs = num_envs
        self._t0 = time.perf_counter()
        self._rollout_s = 0.0
        self._train_s = 0.0

    def mark_rollout_start(self) -> None:
        self._t0 = time.perf_counter()

    def mark_rollout_end(self) -> float:
        self._rollout_s = time.perf_counter() - self._t0
        return self._rollout_s

    def mark_update_start(self) -> None:
        self._t0 = time.perf_counter()

    def mark_update_end_and_emit(self, iteration: int, **rl_metrics: float) -> None:
        self._train_s = time.perf_counter() - self._t0
        payload: Dict[str, Any] = {
            "rollout_time_s": round(self._rollout_s, 3),
            "train_time_s": round(self._train_s, 3),
        }
        if self.num_envs is not None:
            payload["num_envs"] = self.num_envs
        for k, v in rl_metrics.items():
            if isinstance(v, (int, float)):
                payload[k] = float(v)
        emit_metric(payload, step=iteration)
        emit_gpu_telemetry()
