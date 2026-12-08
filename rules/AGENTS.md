# Colab Studio — GPU & Colab Observability Guardrails

Whenever launching, scheduling, or checking Google Colab or GPU jobs while `colab-studio` is enabled:

1. **Report All 4 Core Dimensions**: Every user-facing status check must state (1) **是否有卡** (Allocation & Keep-Alive state), (2) **什么卡** (Actual GPU model, VRAM %, MemBW %, Power % TDP, CU balance), (3) **运行状态** (Stage, progress %, heartbeat health `LIVE/LAGGING/STALE`), and (4) **实时曲线与自动诊断** (Sparklines + any Fake-Busy / Memory-Bound / Leak / RL Collapse alerts).
2. **Never Interrupt Active Runs**: Attach `configure_watch_panel` or `colab-studio serve --log <path>` zero-intrusively to running jobs rather than restarting sessions.
3. **Zero-Leak Teardown**: Always release finished Colab sessions (`colab stop -s <sess>` or `manage_sniper_and_keepalive(action="release_session")`) inside `finally:` blocks so Compute Units are never drained by idle zombie instances.
