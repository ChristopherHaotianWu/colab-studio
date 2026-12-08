# Colab Studio 架构

> 读者是要改这个仓库的人和 agent。本文件回答四个问题：代码怎么分层、每个模块管什么、哪些地方不该动、加一个新能力该改哪几处。
> 规则与流程见 `AGENTS.md`。分层表的机器可读版在 `scripts/check_layers.py`，由 `scripts/verify.sh` 执行；改分层时两处一起改。

## 1. 它是什么

Colab Studio 做两件事：**监控** Colab / GPU 任务（读日志、出快照、做诊断），以及**自动排队抢卡并保活**。它有三种入口：命令行、本地 HTTP 面板（`:8765`）、MCP server（作为 Antigravity 插件运行）。

## 2. 技术方案

- **后端**：Python 3.9+，只用标准库，没有第三方运行时依赖。
- **前端**：原生 HTML / CSS / JS，没有框架，没有外部 CDN。`ui/renderer.py` 把模板、样式和脚本拼成一个自包含的 HTML。
- **与 Colab 的交互**：全部通过外部 `colab` 命令行的子进程完成，没有直接调用 Colab 的网络接口。
- **并发模型**：标准库线程。后台线程只出现在 `orchestrator.py`（抢卡循环、并行探针、空闲关机监视）、`keepalive.py`（保活循环）、`demo.py`（演示数据）和 `cli.py`（启动 HTTP 服务）。HTTP 用 `ThreadingHTTPServer`。
- **分发**：`bundler.py` 把 `colab_studio/` 下所有 `.py`、`.html`、`.css`、`.js` 打进 `dist/colab_studio_single.py`，一个文件即可运行。
- **全项目只有十来个类，其余都是函数。** 带长期状态的是三个：`StudioTelemetryHub`、`SniperAndOrchestrator`、`DualStateKeepAliveScheduler`。

## 3. 分层

依赖只允许从上往下：上层可以 import 下层，下层不得 import 上层，同层之间也不互相依赖。

```
入口层   cli.py                    mcp_server/server.py
            │                           │
服务层   server.py    demo.py    bundler.py    integrations/hooks.py
            │
汇聚层   collector.py   (StudioTelemetryHub：持有下面三个有状态对象)
            │
编排层   orchestrator.py   (SniperAndOrchestrator)
            │
能力层   ledger.py    discovery.py    keepalive.py    ui/renderer.py + ui/ 静态资源
            │
底层     catalog.py    diagnostics.py    account.py
```

新功能优先以**新模块**叠加在合适的层上，不改下层。账本（`ledger.py`）和任务发现（`discovery.py`）就是这样加进来的。

## 4. 模块一览

稳定度的含义：**冻结** = 既有接口与行为不改，确需改动先停下说明理由；**稳定** = 可以改，但应当很少需要；**热点** = 每个新能力都会碰到，改动要格外小心。

| 模块 | 职责 | 对外接口 | 稳定度 |
| :--- | :--- | :--- | :--- |
| `catalog.py` | 指标目录、场景 profile、指标名归一化 | `canonicalize_metric_key`、`get_metric_meta`、`resolve_profiles`、`render_catalog_output` | 冻结（追加目录条目除外） |
| `diagnostics.py` | 跨指标诊断规则 | `evaluate_diagnostics(snapshot)` | 冻结 |
| `account.py` | 账户与配额查询、代理配置、bridge 文件、原子写 JSON | `ColabAccountAdapter.query_live`、`AccountSnapshot`、`atomic_write_json`、`build_subprocess_env` | 冻结 |
| `ledger.py` | 抢卡账本读写、历史日志导入、时段统计 | `record_allocation_event`、`read_ledger`、`import_log_file`、`analyze_allocation_history`、`render_analytics_markdown` | 稳定 |
| `discovery.py` | 本地任务注册表与进程发现 | `register_job`、`unregister_job`、`discover_jobs`、`resolve_target_job` | 稳定 |
| `keepalive.py` | 会话保活（后台线程） | `DualStateKeepAliveScheduler`：`bind_session`、`start`、`stop`、`pulse_once`、`status` | 稳定 |
| `ui/renderer.py` | 把前端资源拼成单个 HTML | `render_studio_html` | 冻结 |
| `ui/` 静态资源 | `template.html`、`styles.css`、`app.js`、`charts.js`、`hover_cards.js`、`mcp_bridge.js` | 数据来自 `/api/status` | `charts.js`、`mcp_bridge.js` 冻结 |
| `orchestrator.py` | 4 套抢卡策略、硬件核验、启停与并发 | `SniperAndOrchestrator`：`start_sniper`、`stop_sniper`、`release_session`、`status`；`SniperConfig`；`SNIPER_STRATEGIES` | 热点，涉及计费 |
| `collector.py` | 增量日志与 Stage 解析、运行时状态、快照、Markdown 与 brief 渲染 | `StudioTelemetryHub`：`feed_line`、`snapshot`、`configure_view`、`get_analytics`；`render_markdown_report`、`build_brief_snapshot`、`render_brief_report` | 热点 |
| `server.py` | HTTP 面板、共享的动作分发与参数校验 | `create_http_server`、`dispatch_studio_action`；路由 `/`、`/api/status`、`/api/catalog`、`/api/analytics`、`POST /api/action` | 热点 |
| `demo.py` | 演示用的模拟数据流 | `DemoWorkloadSimulator` | 稳定 |
| `bundler.py` | 单文件打包 | `build_single_file_bundle` | 冻结 |
| `integrations/hooks.py` | 给训练脚本用的回调，往日志里写指标 | `StudioHFTrainerCallback`、`StudioRLStepTracker`、`log_step` | 稳定 |
| `cli.py` | 命令行入口与全部子命令 | `main` | 热点 |
| `mcp_server/server.py` | MCP stdio server 与 MCP App 宿主 | `ColabStudioMcpServer`：`tools_manifest`、`call_tool`、`handle_rpc` | 热点 |

子命令和 MCP 工具的完整清单以 `colab-studio --help` 和 MCP `tools/list` 为准，这里不重复。

## 5. 数据怎么流动

**监控链路**

```
日志行 → StudioTelemetryHub.feed_line()      解析指标、Stage、抢卡事件
       → Hub 内部状态
       → Hub.snapshot()                       合并账户、保活、抢卡、诊断、账本统计
       → 四个消费者：CLI 渲染 / HTTP /api/status / MCP get_colab_status / 前端面板
```

**抢卡链路**

```
start_sniper() → 后台线程循环 → colab 命令行 → 每次尝试写一条账本
               → 抢到后通知 Hub → Hub 启动保活
```

`StudioTelemetryHub` 持有 `ColabAccountAdapter`、`DualStateKeepAliveScheduler`、`SniperAndOrchestrator` 三个对象的实例，所以它是所有入口共同经过的地方。

**动作链路**：前端按钮和 MCP 的 `app_dispatch_action` 都走 `server.py` 的 `dispatch_studio_action(hub, action, payload)`，参数校验只在这一处做。

## 6. 数据契约

改这些结构等于改接口，会同时影响多个入口。

- **快照**：`StudioTelemetryHub.snapshot()` 返回的字典，由 CLI、HTTP、MCP、前端共用。顶层字段：`schema_version`、`studio_version`、`updated_at`、`job_name`、`log_path`、`command`、`runtime`、`gpu`、`account`、`keepalive`、`sniper`、`stages`、`metrics`、`pinned_metrics`、`active_profiles`、`auto_profile_mode`、`hw_series`、`cu_series`、`events`、`log_tail`、`diagnostics`、`analytics`、`attribution`。**加字段可以；改名或删字段是破坏性变更，先停下说明。**
- **账本**：JSONL，每行一条事件，13 个字段：`schema_version`、`event_id`、`ts_utc`、`source`、`strategy`、`requested_tier`、`allocated_tier`、`allocated_vram_gb`、`outcome`、`duration_sec`、`round`、`session_id`、`note`。默认路径 `~/.gemini/antigravity/plugin_data/colab-studio/allocation_history.jsonl`，可用 `COLAB_STUDIO_LEDGER` 或 `--ledger` 覆盖。
- **任务注册表**：`~/.cache/colab-studio/jobs.json`，可用 `COLAB_STUDIO_REGISTRY` 覆盖。
- **插件清单**：`plugin.json` 与 `mcp_config.json`。后者用 `python3 mcp_server/server.py --data-dir ${PLUGIN_DATA}` 启动 MCP server。

## 7. 各模块必须保持的不变量

这些都来自真实出过的 bug。`AGENTS.md` 里只保留通用原则，具体细节放在这里，跟着模块走。

**`orchestrator.py`、`keepalive.py`**

- 不可重入 `threading.Lock` 的临界区内不调用 `status()`、不执行阻塞子进程、不触发保活回调。
- 后台线程里的轮询、429 退避、长休眠一律用可被停止信号唤醒的 `threading.Event.wait(timeout)`，不用 `time.sleep()`。`cli.py` 里按 Ctrl+C 结束的前台循环不在此列。
- 每次 `start_sniper()` 新建独立的 `run_ev` 并递增 `run_gen`。不对共享的 `Event` 调用 `.clear()`，否则旧线程会在重启后复活，造成双开计费卡。
- `hedged_burst` 的并发上限由 `MAX_HEDGED_CONCURRENCY = 2` 在代码里锁死，CLI、HTTP、MCP 都不能突破。
- 双赢、晚到或停止之后才返回的非赢家会话，一律在清理路径里 `colab stop` 释放。
- 任何路径（包括并行探针和串行尾部）命中 429 或限流，自动熔断降级回 `conservative`。
- `strict_target` 的硬件核验是失败即拒绝：远端探针失败时不采信申请的卡型；匹配 GPU 型号之前先剥离会话名，防止会话名里的 `a100`、`h100` 造成误判。
- `conservative` 接管已有会话时，不把没有卡型标识的 CPU 会话当成可用 GPU。

**`collector.py`**

- Stage 状态机显式识别 `FAILED`、`SKIPPED` 与终态 `COMPLETE!`，不因为"下一个 Stage 出现了"就把上一个标成 `DONE`。
- 切换到新 Stage 时清掉上一阶段残留的排队状态（`allocation_state`、`alloc_round` 等），避免任务结束后还显示 `QUEUING`。

**`ledger.py`**

- 账本里的时间戳一律是带时区的 UTC（`ts_utc` 以 `Z` 结尾）。
- 本机默认时区优先探测真实的 IANA 时区（`TZ`、`/etc/localtime`、`/etc/timezone`），不用固定偏移，保证跨冬夏令时准确。
- `import-log` 幂等：同一份日志重复导入不产生重复记录。

**`server.py`、`mcp_server/server.py`**

- 请求体上限：HTTP `POST /api/action` 为 1 MiB，MCP stdio 消息为 10 MiB。
- 严格校验枚举与数值类型：拒绝用 `bool` 冒充数值，拒绝 `NaN` 与 `Inf`。
- 区分 `[]`（显式清空）与 `None`（没传，保留原值）。

## 8. 加一个新能力该改哪几处

- **CLI 子命令**：`cli.py` 的 `add_parser` 与对应分支。逻辑放在能力层模块里，不写在 `cli.py` 中。
- **面板或 HTTP 动作**：`server.py` 的 `dispatch_studio_action`。MCP 的 `app_dispatch_action` 复用它，不需要再接一遍。
- **MCP 工具**：`mcp_server/server.py` 的工具清单与 `call_tool` 里的处理分支，两处。
- **抢卡策略**：`orchestrator.py` 的 `SNIPER_STRATEGIES` 与 `ledger.py` 的 `VALID_STRATEGIES` 必须同步。
- **前端内容**：只改 `ui/`。需要新数据时在 `snapshot()` 里加字段。新增 JS 文件必须登记到 `ui/renderer.py`。
- **新 Python 模块**：放在 `colab_studio/` 下即被 `bundler.py` 自动打包。必须先在 `scripts/check_layers.py` 和本文件第 4 节登记它属于哪一层，否则 `verify.sh` 失败。
- **只改前端的任务**：用 `ALLOW_PATHS="colab_studio/ui" scripts/verify.sh` 声明并检查改动范围。

## 9. 已知债务

按建议的偿还顺序排列。每次只还一件，要求行为不变，改动前后各跑一次完整的 `scripts/verify.sh`。

1. **测试集中在一个文件。** `tests/test_colab_studio.py` 有 5 个类、30 个用例、两千多行，几乎每次提交都要改它。按模块拆开后，并行开发才不会互相冲突。
2. **策略逻辑织在一个类里。** `SniperAndOrchestrator` 的 `_attempt_single_tier`、`_run_hedged_burst_round`、`_sniper_loop` 三个方法合计约 700 行，四套策略靠分支区分，共用同一套启停机制。应当把"申请、核验、释放"抽成稳定的原语，每套策略成为独立单元。
3. **`collector.py` 一个文件三种职责。** 解析、状态、渲染在一起，所以每个需求都要改它。渲染（`render_*`、`build_brief_snapshot`）最容易先拆出去。
4. **每个能力要在三个入口各登记一遍。** CLI、HTTP、MCP 是手工分别接线的。可以收敛成一张共用的动作注册表。
5. **策略清单有两份。** `SNIPER_STRATEGIES` 与 `VALID_STRATEGIES` 靠人工保持同步。
6. **`colab` 子进程调用分散。** 至少 `account.py`、`keepalive.py`、`orchestrator.py` 各自直接起子进程，没有统一的适配层，所以测试要在多处分别 mock。
7. **验证盲区。** 前端只有语法检查，没有行为测试；真实 `colab` 链路只在 mock 里跑过。

## 10. 维护本文件

出现下面任一情况时更新：新增或删除模块、改变模块所在的层、改动第 6 节的任一数据契约、发现新的模块级不变量、还掉或新增一项债务。行号和函数行数会过期，尽量不写。
