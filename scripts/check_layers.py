#!/usr/bin/env python3
"""依赖方向检查：上层可以 import 下层，反过来不行，同层之间也不互相依赖。

下面的 LAYERS 是 ARCHITECTURE.md 里分层表的机器可读版，两处要一起改。
新增模块必须先在这里登记属于哪一层，否则本检查失败。这一步是故意的：
它逼着每个新模块在写出来之前先回答"它放在哪一层"。

用法:  python3 scripts/check_layers.py        (由 scripts/verify.sh 自动调用)
退出码: 0 通过 | 1 有违规或未登记模块
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOTS = ("colab_studio", "mcp_server")

# 从下到上。数字越大越靠上；每个模块只能 import 编号更小的层。
LAYERS = [
    ("底层", [
        "colab_studio",                 # 包本身 (__version__)
        "colab_studio.catalog",
        "colab_studio.diagnostics",
        "colab_studio.account",
    ]),
    ("能力层", [
        "colab_studio.ledger",
        "colab_studio.discovery",
        "colab_studio.keepalive",
        "colab_studio.ui",
        "colab_studio.ui.renderer",
    ]),
    ("编排层", [
        "colab_studio.orchestrator",
    ]),
    ("汇聚层", [
        "colab_studio.collector",
    ]),
    ("服务层", [
        "colab_studio.server",
        "colab_studio.demo",
        "colab_studio.bundler",
        "colab_studio.integrations",
        "colab_studio.integrations.hooks",
    ]),
    ("入口层", [
        "colab_studio.cli",
        "mcp_server",
        "mcp_server.server",
    ]),
]

# 已知且接受的例外，格式 ("导入方", "被导入方")。加例外要在 ARCHITECTURE.md 的"已知债务"里写明原因。
ALLOWED_EXCEPTIONS: set = set()


def module_name(path: Path) -> str:
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    files = {}
    for root in ROOTS:
        base = repo / root
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            files[module_name(p.relative_to(repo))] = p

    layer_of, layer_name = {}, {}
    for idx, (name, mods) in enumerate(LAYERS):
        for m in mods:
            layer_of[m] = idx
            layer_name[m] = name

    problems = []
    for mod in files:
        if mod not in layer_of:
            problems.append(
                f"未登记: {mod} 不在分层表里。先决定它属于哪一层，"
                f"再登记到 scripts/check_layers.py 和 ARCHITECTURE.md。"
            )

    edges = 0
    for mod, path in files.items():
        if mod not in layer_of:
            continue
        is_pkg = path.name == "__init__.py"
        pkg_parts = mod.split(".") if is_pkg else mod.split(".")[:-1]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        targets = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    targets.add(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    keep = len(pkg_parts) - (node.level - 1)
                    base = ".".join(pkg_parts[:keep]) if keep > 0 else ""
                    target = ".".join(x for x in (base, node.module or "") if x)
                else:
                    target = node.module or ""
                # `from pkg import submodule` 实际依赖的是那个子模块
                hit = False
                for a in node.names:
                    cand = f"{target}.{a.name}" if target else a.name
                    if cand in files:
                        targets.add(cand)
                        hit = True
                if not hit or node.module:
                    targets.add(target)
        for t in sorted(targets):
            if not t or t.split(".")[0] not in ROOTS or t == mod:
                continue
            while t and t not in files:      # 归到最近的已知模块
                t = t.rpartition(".")[0]
            if not t or t == mod or t not in layer_of:
                continue
            if mod.startswith(t + ".") or t.startswith(mod + "."):
                continue                     # 包和它自己的子模块之间不算跨层
            edges += 1
            if (mod, t) in ALLOWED_EXCEPTIONS:
                continue
            if layer_of[t] >= layer_of[mod]:
                kind = "同层互相依赖" if layer_of[t] == layer_of[mod] else "下层 import 了上层"
                problems.append(
                    f"{kind}: {mod} ({layer_name[mod]}) -> {t} ({layer_name[t]})"
                )

    if problems:
        for line in problems:
            print(line)
        print(f"分层检查失败: {len(problems)} 处问题")
        return 1
    print(f"{len(files)} 个模块、{edges} 条内部依赖，方向全部自上而下")
    return 0


if __name__ == "__main__":
    sys.exit(main())
