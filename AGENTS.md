# Colab Studio — Engineering Guardrails (`AGENTS.md`)

> 改这个仓库时必须遵守的规则，适用于源码、测试、前端、MCP Server 与单文件产物。架构、模块职责与模块级细则见 `ARCHITECTURE.md`；插件运行期的用户汇报规范见 `rules/AGENTS.md`。

## 1. 不变量

**合规与依赖**

- **零第三方运行时依赖**：`pyproject.toml` 保持 `requires-python = ">=3.9"` 与 `dependencies = []`，后端仅用 Python 3.9+ 标准库（时区用 `zoneinfo`，并发文件锁用 `fcntl.flock`）。
- **前端零外部 CDN**：`colab_studio/ui/` 严禁引入外链 CSS/JS/字体 CDN，保持离线与 MCP App iframe（`ui://colab-studio/panel.html`）自包含渲染。
- **严格单账号合规边界**：严禁实现或合入多账号池、账号/Cookie/Token 轮换、浏览器指纹伪装或任何绕过 Google Colab 配额/风控的机制。

**数据与测试隔离**

- **环境变量强制隔离**：所有单测与调试验证必须显式将以下路径 patch 到临时目录（如 `tempfile.TemporaryDirectory()` + `unittest.mock.patch.dict(os.environ, ...)`）：
  - `COLAB_STUDIO_LEDGER`：覆盖默认真实账本 `~/.gemini/antigravity/plugin_data/colab-studio/allocation_history.jsonl`（CLI 亦支持 `--ledger`）。
  - `COLAB_STUDIO_REGISTRY`：覆盖默认真实注册表 `~/.cache/colab-studio/jobs.json`。
- **裸跑零污染**：不传外部环境变量直接裸跑 `unittest` 时，绝不得读写用户真实账本、注册表或插件数据目录。
- **CLI 全 Mock 与宿主隔离**：单元测试及 `--dry-run` 必须完全 mock `colab` CLI（零真实 `colab new/run/exec/stop/sessions/usage` 子进程调用），严禁干扰宿主机运行中的外部任务与监控端口（如 `127.0.0.1:8765`）。

**并发、计费资源与输入**（通用原则；落到具体模块的细则见 `ARCHITECTURE.md` 第 7 节，改对应模块前必读）

- 锁内不做阻塞操作，不调用会再次取锁的方法，不触发回调。
- 后台线程里的等待必须能被停止信号立即唤醒。
- 停止后再启动，使用全新的停止信号与代次，旧线程不得复活。
- 会计费的资源，每一条成功路径（包括晚到的和被取消的）都要有对应的释放。
- 探测或核验失败时默认拒绝，不默认放行。
- 状态只由显式证据推进，不因为“后续事件出现了”就推断前序成功。
- 外部输入在入口处校验类型、枚举与大小，并区分“显式清空”与“没传”。
- 时间一律以带时区的 UTC 存储。

## 2. 架构地图

依赖只允许从上往下（上层 import 下层），同层互不依赖。新功能优先以新模块叠加，不改下层。完整说明、数据契约与扩展配方见 `ARCHITECTURE.md`。

| 层 | 模块 | 稳定度 |
| :--- | :--- | :--- |
| 入口 | `cli.py`、`mcp_server/server.py` | 热点 |
| 服务 | `server.py`、`demo.py`、`bundler.py`、`integrations/hooks.py` | `server.py` 热点，其余稳定或冻结 |
| 汇聚 | `collector.py` | 热点 |
| 编排 | `orchestrator.py` | 热点，涉及计费，改动必须交叉 Review |
| 能力 | `ledger.py`、`discovery.py`、`keepalive.py`、`ui/` | 稳定；`ui/renderer.py`、`charts.js`、`mcp_bridge.js` 冻结 |
| 底层 | `catalog.py`、`diagnostics.py`、`account.py` | 冻结 |

- **冻结**的模块：既有接口与行为不改，确需改动先停下说明理由（向 `catalog.py` 追加目录条目除外）。
- **新增模块**必须先在 `scripts/check_layers.py` 与 `ARCHITECTURE.md` 登记所在的层。
- **`StudioTelemetryHub.snapshot()` 的返回结构**由 CLI、HTTP、MCP、前端共用：加字段可以，改名或删字段先停下说明。
- **改动范围要声明**：只改前端的任务，diff 中不得出现 `colab_studio/ui/` 之外的源码，用 `ALLOW_PATHS` 检查（见第 3 节）。

## 3. 怎么验证

一条命令，覆盖分层依赖、JS 语法、单文件产物一致性、多轮双版本单测、零真实 `colab` 调用、不写用户目录、不弄脏工作区、没有删测试：

```bash
scripts/verify.sh                                        # 合入 main 前必须是这个：主解释器 3 轮 + Python 3.12 一轮
scripts/verify.sh --quick                                # 只适合 <= 30 行的小修：主解释器 1 轮
ALLOW_PATHS="colab_studio/ui tests" scripts/verify.sh    # 同时检查改动范围
```

- **退出码**：`0` 通过；`1` 有门禁失败；`2` 环境缺失（解释器或 node）；`3` 沙盒禁止本地回环。`3` 的意思是“没验证”，不是代码问题，换到沙盒外重跑，不要改代码去迁就。
- **报告里引用最后一行 `VERIFY RESULT: ...` 的全文**。它带着模式、范围、提交号和工作区是否干净；`mode=quick` 的通过不能当作合入依据。
- **单文件产物**：改动 `colab_studio/` 后用 `python3 -m colab_studio.cli bundle` 重建 `dist/colab_studio_single.py`，再跑 `verify.sh` 确认一致。
- **严禁**为了通过门禁而放宽、跳过或删除已有测试断言，或者给 `verify.sh` 加例外。
- **已知盲区（门禁全过不等于验证充分）**：前端只有语法检查，没有行为测试；真实 `colab` 链路只在 mock 中验证过。改动这两处时，报告必须写明做了哪些人工或真实验证，没做就写没做。

## 4. 流程

- **分档**：
  - `<= 30` 行的局部解析或文案小修：核对 `git diff`，`scripts/verify.sh --quick` 通过后可直接提交。
  - 跨模块功能、并发或状态机改造、全项目 debug：新建独立 `git worktree` 开发，由无上下文的独立 Agent 做只读交叉 Review 后再合入 `main`。
- **编码前先交设计说明**（跨模块或超过 30 行的改动）：新增哪些文件、修改哪些已有文件及理由、明确不碰哪些、新增的公共接口。得到确认后再写代码。
- **必须停下来询问的情况**：需要修改冻结模块或数据契约；同一问题连续 3 次未解决；任何会真实创建、占用或释放 Colab 会话（消耗 CU）的操作；合并冲突；`verify.sh` 返回 `2` 或 `3`。
- **提交拆分**：源码与测试改动（Commit 1）必须与重建的 `dist/colab_studio_single.py`（Commit 2）拆分为独立 commit。
- **推送安全**：严禁对 `main` 执行 `git push --force`。
- **完成报告必须包含**：`VERIFY RESULT` 行、`git diff --stat main`、实际改动范围与设计说明是否一致、没有在真实环境验证过的部分。
- **新 bug 的沉淀方式**：先补回归测试；模块级细则写进 `ARCHITECTURE.md` 第 7 节；只有能概括成通用原则的才写进本文件第 1 节。

## 5. Agent 低 Token 查询约定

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
