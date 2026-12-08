# Colab Studio — Engineering Guardrails (`AGENTS.md`)

> 本文件固化 `colab-studio` 仓库工程红线，适用于源码、测试、前端、MCP Server 与单文件产物开发；插件运行期用户汇报规范另见 `rules/AGENTS.md`。

## 1. 架构与合规底线

- **零第三方运行时依赖**：`pyproject.toml` 保持 `requires-python = ">=3.9"` 与 `dependencies = []`，后端仅用 Python 3.9+ 标准库（时区用 `zoneinfo`，并发文件锁用 `fcntl.flock`）。
- **前端零外部 CDN**：`colab_studio/ui/` 严禁引入外链 CSS/JS/字体 CDN，保持离线与 MCP App iframe（`ui://colab-studio/panel.html`）自包含渲染。
- **严格单账号合规边界**：严禁实现或合入多账号池、账号/Cookie/Token 轮换、浏览器指纹伪装或任何绕过 Google Colab 配额/风控的机制。

## 2. 数据与测试隔离红线

- **环境变量强制隔离**：所有单测与调试验证必须显式将以下路径 patch 到临时目录（如 `tempfile.TemporaryDirectory()` + `unittest.mock.patch.dict(os.environ, ...)`）：
  - `COLAB_STUDIO_LEDGER`：覆盖默认真实账本 `~/.gemini/antigravity/plugin_data/colab-studio/allocation_history.jsonl`（CLI 亦支持 `--ledger`）。
  - `COLAB_STUDIO_REGISTRY`：覆盖默认真实注册表 `~/.cache/colab-studio/jobs.json`。
- **裸跑零污染**：不传外部环境变量直接裸跑 `unittest` 时，绝不得读写用户真实账本、注册表或插件数据目录。
- **CLI 全 Mock 与宿主隔离**：单元测试及 `--dry-run` 必须完全 mock `colab` CLI（零真实 `colab new/run/exec/stop/sessions/usage` 子进程调用），严禁干扰宿主机运行中的外部任务与监控端口（如 `127.0.0.1:8765`）。

## 3. 并发、核验与解析防回归红线

- **锁内零阻塞与可中断等待**：
  - 不可重入 `threading.Lock` 临界区内严禁调用 `status()`、执行阻塞子进程或触发保活回调，避免自锁/死锁。
  - 所有轮询等待、429 退避、长休眠必须使用 `threading.Event.wait(timeout)`，严禁使用 `time.sleep()`。
- **停启生命周期隔离**：每次 `start_sniper()` 必须新建独立 `run_ev` 并递增 `run_gen`（严禁对共享 `Event` 调用 `.clear()`），杜绝旧后台线程重启后复活造成双开计费卡。
- **`hedged_burst` 硬上限与熔断**：
  - 底层硬锁 `concurrency <= 2`（`MAX_HEDGED_CONCURRENCY = 2`），不可经 CLI/HTTP/MCP 突破。
  - 双赢、晚到或停止后的非赢家会话必在清理路径调用 `colab stop` 释放，杜绝僵尸计费。
  - 全路径（含并行探针与串行尾部）一旦命中 HTTP 429 / 限流，必须自动熔断降级回 `conservative`。
- **硬件核验与会话接管**：
  - `strict_target` 硬件核验采用 fail-closed：远端探针失败绝不盲信申请卡型；匹配 GPU 型号前先剥离会话名防止误匹配（如会话名含 `a100`/`h100`）。
  - `conservative` 接管既有会话时，不得把未标注/无卡型的 CPU 会话误判为可用 GPU。
- **Stage 日志状态机**：
  - 必须显式识别 `FAILED`、`SKIPPED` 与终态 `COMPLETE!`，严禁把失败阶段误标为 `DONE`。
  - 切换新 Stage 时清空上一阶段残留的排队状态（`allocation_state`、`alloc_round` 等），避免任务完结后仍残留 `QUEUING`。
- **账本时区、幂等与接口校验**：
  - 账本统一存储 aware UTC 时间戳（`ts_utc` 以 `Z` 结尾）；默认本地时区优先探测真实 IANA 时区（`TZ` / `/etc/localtime` -> `ZoneInfo` / `/etc/timezone`）而非固定偏移，保证跨冬/夏令时准确与 `import-log` 幂等去重。
  - HTTP（`POST /api/action` 上限 `1 MiB`）与 MCP（stdio `Content-Length` 上限 `10 MiB`）严格校验体长上限、枚举与数值类型（拒绝 `bool` 冒充数值、拒绝 `NaN`/`Inf`），并明确区分 `[]`（显式清空）与 `None`（未传/保留）语义。

## 4. 验收门禁与单文件一致性

- **单文件产物同步校验**：改动 `colab_studio/` 或 `mcp_server/` 必须重建 `dist/colab_studio_single.py` 并输出到 `/tmp` 做 `diff -u` 逐字节核对（核对后删除临时文件）：
  ```bash
  python3 -m colab_studio.cli bundle
  python3 -m colab_studio.cli bundle --output /tmp/colab_studio_single.py
  diff -u dist/colab_studio_single.py /tmp/colab_studio_single.py
  rm -f /tmp/colab_studio_single.py
  ```
- **前端 JS 语法门禁**：改动 `colab_studio/ui/*.js` 必须全部通过：
  ```bash
  for f in colab_studio/ui/*.js; do node --check "$f"; done
  ```
- **防 Flaky 多版本回归**：合入 `main` 前裸跑连续 3 轮 Python 3.9 + 1 轮 Python 3.12 全量单测（退出码严格为 `0` 且零警告），严禁放宽或删除已有测试断言：
  ```bash
  for i in 1 2 3; do python3 -W error -m unittest discover -s tests -p "test_*.py" -v || break; done
  python3.12 -W error -m unittest discover -s tests -p "test_*.py" -v
  ```

## 5. Git 分级开发与拆分提交

- **分级开发流程**：
  - `<= 30` 行的局部解析/文案小修：核对 `git diff` 并通过对应门禁后可直接提交。
  - 跨模块功能、并发/状态机改造或全项目 debug：必须新建独立 `git worktree` 开发，并由无上下文独立 Agent 执行只读交叉 Review 后再合入 `main`。
- **强制拆分提交**：源码与测试改动（Commit 1）必须与重建的 `dist/colab_studio_single.py`（Commit 2）拆分为独立 commit。
- **推送安全**：严禁对 `main` 执行 `git push --force`。

## 6. Agent 低 Token 查询约定

- **默认先走极简摘要与自动发现（禁止直接翻读原始大日志）**：
  ```bash
  # 1) 自动发现活跃任务并输出低 token 摘要（默认 --auto + brief）
  python3 -m colab_studio.cli status [--find <query> | --log <path>] [--format json]
  # 2) 对指定日志输出单次极简快照 / 纽约时段抢卡规律
  python3 -m colab_studio.cli once --log <path> --brief
  python3 -m colab_studio.cli stats --timezone America/New_York [--tier G4] [--format json]
  # 3) 仅在摘要报异常或追问细节时按需钻取
  python3 -m colab_studio.cli status --log <path> --section diagnostics --tail 30
  ```
- **MCP 对应入口**：优先调用 `get_colab_status(auto=True, brief=True)`（或传 `find` / `log_path`）与 `get_allocation_analytics(timezone="America/New_York")`；仅在异常或追问时再传 `section="logs"|"metrics"|"diagnostics"` 与 `tail`。

## 7. 核心模块与权威接口速查

| 模块 / 入口 | 职责与权威契约 |
| :--- | :--- |
| `colab_studio/cli.py` | CLI (`colab-studio`) 子命令：`catalog`、`demo`、`serve`、`watch`、`once`、`status`、`run`、`sniper`、`submit`、`stats`、`import-log`、`record`、`bundle` |
| `colab_studio/orchestrator.py` | Sniper 4 策略（`conservative` / `time_aware` / `strict_target` / `hedged_burst`）、硬件核验与并发控制 |
| `colab_studio/ledger.py` | JSONL 账本（`COLAB_STUDIO_LEDGER`）、`import-log` 幂等去重与 IANA 时区规律聚合 |
| `colab_studio/collector.py` | 增量日志/Stage 状态机解析、4 维诊断规则与低 token 摘要构建 |
| `colab_studio/discovery.py` | 本地注册表（`COLAB_STUDIO_REGISTRY`）与 `--auto` / `--find` 进程发现 |
| `colab_studio/server.py` | 本地 `:8765` HTTP 面板（`/api/status`、`/api/action`）与共享参数校验 |
| `mcp_server/server.py` | Stdio MCP & MCP App：`open_colab_studio`、`get_colab_status`、`get_metric_catalog`、`configure_watch_panel`、`manage_sniper_and_keepalive`、`get_allocation_analytics` |
