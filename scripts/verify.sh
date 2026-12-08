#!/usr/bin/env bash
# verify.sh — colab-studio 的一条命令验收门禁
#
# 用法:  scripts/verify.sh [--quick] [--rounds N] [--keep-logs]
#   默认 (full) : 分层依赖 + JS 语法 + bundle 一致性 + 主解释器 N 轮 (默认 3) + 副解释器 1 轮 + 隔离检查
#   --quick     : 主解释器 1 轮，跳过副解释器。只适合小修；结果行会标 mode=quick
#   --rounds N  : 主解释器轮数
#   --keep-logs : 通过时也保留日志目录 (失败时总是保留)
#
# 退出码:  0 全部通过 | 1 有门禁失败 | 2 环境缺失 (解释器 / node) | 3 沙盒限制 (换到沙盒外重跑)
#
# 测试在一个隔离壳里运行，下面三件事靠机制保证，不靠 Prompt 里的叮嘱:
#   1. HOME 指向临时目录。测试只要写了 ~/.cache、~/.gemini 等默认路径就会被抓到。
#      (副作用: 用户级 site-packages 不可见，顺带验证了"零第三方依赖"。)
#   2. PATH 最前面放了假的外部 CLI。任何没被 mock 的真实调用都会被记录并判失败。
#   3. 清掉会改写默认路径的环境变量，保证是"裸跑"。
#
# 声明改动范围 (可选):  ALLOW_PATHS="colab_studio/ui tests" scripts/verify.sh
#   声明后，相对基准分支改过的文件必须都落在这些路径下 (单文件产物除外)，否则判失败。
#   "只改前端" 这类约束就靠它检查。
#
# 可用环境变量覆盖的配置见下方 "配置" 一节。

set -uo pipefail
export GIT_OPTIONAL_LOCKS=0   # 只读 git 命令不去抢 index 锁，避免和并行的 agent 互相干扰

# ----------------------------- 配置 -----------------------------
PY_MAIN="${PY_MAIN:-python3}"                 # 主解释器 (你的机器上是 3.9)
PY_ALT="${PY_ALT:-}"                          # 副解释器，留空则自动找 python3.12
ROUNDS="${ROUNDS:-3}"                         # 主解释器轮数，用来抓偶发失败
TEST_TIMEOUT="${TEST_TIMEOUT:-300}"           # 单轮超时秒数，超时按疑似死锁处理
TEST_DIR="${TEST_DIR:-tests}"
JS_DIR="${JS_DIR:-colab_studio/ui}"
BUNDLE_FILE="${BUNDLE_FILE:-dist/colab_studio_single.py}"
BASE_REF="${BASE_REF:-main}"                  # 用来检查"有没有删测试"的基准
EXTERNAL_CLIS="${EXTERNAL_CLIS:-colab}"       # 测试里绝不允许真实调用的命令，空格分隔
UNSET_VARS="${UNSET_VARS:-COLAB_STUDIO_LEDGER COLAB_STUDIO_REGISTRY}"
LAYER_CHECK="${LAYER_CHECK:-scripts/check_layers.py}"   # 分层依赖检查脚本
ALLOW_PATHS="${ALLOW_PATHS:-}"                # 本次声明的改动范围，空格分隔的路径前缀；留空不检查
# -----------------------------------------------------------------

MODE=full
KEEP_LOGS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) MODE=quick; ROUNDS=1 ;;
    --rounds) shift; ROUNDS="${1:?--rounds 需要一个数字}" ;;
    --keep-logs) KEEP_LOGS=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
  shift
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || dirname "$SCRIPT_DIR")"
cd "$ROOT" || { echo "进不了仓库根目录: $ROOT" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/verify.XXXXXX")" || { echo "建不了临时目录" >&2; exit 3; }
FAKE_HOME="$WORK/home"
SHIM_DIR="$WORK/shim"
CLI_LOG="$WORK/external_cli_calls.log"
mkdir -p "$FAKE_HOME" "$SHIM_DIR"
: > "$CLI_LOG"

RESULTS=()
FAILED=0
pass() { RESULTS+=("[PASS] $1 — $2"); }
fail() { RESULTS+=("[FAIL] $1 — $2"); FAILED=1; }
skip() { RESULTS+=("[ -- ] $1 — $2"); }
say()  { printf '\n==> %s\n' "$*"; }

finish() {
  local code="$1"
  if [ "$code" -eq 0 ] && [ "$KEEP_LOGS" -eq 0 ]; then
    rm -rf "$WORK"
  else
    echo "日志目录: $WORK"
  fi
  exit "$code"
}

# ----------------------------- 环境预检 -----------------------------
say "环境预检"

resolve_py() {  # 在真实环境里解析出解释器的真实路径，之后换 HOME 也不会失效
  "$1" -c 'import sys; print(sys.executable)' 2>/dev/null
}

PY_MAIN_REAL="$(resolve_py "$PY_MAIN")"
if [ -z "$PY_MAIN_REAL" ]; then
  echo "找不到主解释器: $PY_MAIN" >&2; finish 2
fi
echo "主解释器: $PY_MAIN_REAL ($("$PY_MAIN_REAL" -V 2>&1))"

PY_ALT_REAL=""
if [ "$MODE" = full ]; then
  if [ -z "$PY_ALT" ]; then
    for cand in /opt/homebrew/bin/python3.12 python3.12; do
      if command -v "$cand" >/dev/null 2>&1; then PY_ALT="$cand"; break; fi
    done
  fi
  [ -n "$PY_ALT" ] && PY_ALT_REAL="$(resolve_py "$PY_ALT")"
  if [ -z "$PY_ALT_REAL" ]; then
    echo "找不到副解释器 (python3.12)。用 PY_ALT=... 指定，或用 --quick 明确跳过。" >&2
    finish 2
  fi
  echo "副解释器: $PY_ALT_REAL ($("$PY_ALT_REAL" -V 2>&1))"
fi

# 本地回环不可用时，HTTP 类用例会以 PermissionError 失败，看起来像代码问题。
# 提前识别并用专门的退出码报出来，免得再出现"先 exit 1、重跑就过"的悬案。
if ! "$PY_MAIN_REAL" - >"$WORK/loopback.log" 2>&1 <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
s.listen(1)
c = socket.create_connection(s.getsockname(), timeout=2)
c.close()
s.close()
PY
then
  echo "当前环境禁止本地回环 socket (多半是 agent 沙盒):" >&2
  tail -n 3 "$WORK/loopback.log" >&2
  echo "这不是代码问题。请在沙盒外重跑本脚本。" >&2
  finish 3
fi
echo "本地回环: 可用"

GIT_OK=0
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  GIT_OK=1
  git status --porcelain > "$WORK/git_before.txt"
fi

# 隔离壳: 假 HOME + 假外部 CLI + 清掉覆盖默认路径的变量
for cli in $EXTERNAL_CLIS; do
  cat > "$SHIM_DIR/$cli" <<EOF
#!/bin/sh
printf '%s %s\n' "$cli" "\$*" >> "$CLI_LOG"
echo "verify.sh: 测试里出现了未 mock 的真实调用: $cli \$*" >&2
exit 97
EOF
  chmod +x "$SHIM_DIR/$cli"
done

SANDBOX=(env)
for v in $UNSET_VARS; do SANDBOX+=(-u "$v"); done
SANDBOX+=("HOME=$FAKE_HOME" "PATH=$SHIM_DIR:$PATH" "PYTHONDONTWRITEBYTECODE=1")

run_with_timeout() {  # 秒数 日志文件 命令...   macOS 没有 timeout 命令，自己实现
  local secs="$1" log="$2"; shift 2
  "$@" >"$log" 2>&1 &
  local pid=$!
  # 用 && 串起来: 看门狗的 sleep 被提前杀掉时，后面的标记和 kill 都不会执行
  ( sleep "$secs" && : > "$log.timeout" && kill -TERM "$pid" 2>/dev/null \
      && sleep 5 && kill -KILL "$pid" 2>/dev/null ) >/dev/null 2>&1 &
  local dog=$!
  local rc=0
  wait "$pid" || rc=$?
  pkill -P "$dog" 2>/dev/null
  kill "$dog" 2>/dev/null
  wait "$dog" 2>/dev/null
  return "$rc"
}

# ----------------------------- 0. 分层依赖与改动范围 -----------------------------
say "0. 分层依赖与改动范围"
if [ -f "$LAYER_CHECK" ]; then
  if "$PY_MAIN_REAL" "$LAYER_CHECK" >"$WORK/layers.log" 2>&1; then
    pass "分层依赖" "$(tail -n 1 "$WORK/layers.log")"
  else
    cat "$WORK/layers.log"
    fail "分层依赖" "有下层 import 上层、同层互相依赖，或新模块未登记分层"
  fi
else
  skip "分层依赖" "没有 $LAYER_CHECK"
fi

SCOPE=none
if [ -n "$ALLOW_PATHS" ] && [ "$GIT_OK" -eq 1 ]; then
  SCOPE=checked
  {
    git rev-parse --verify -q "$BASE_REF" >/dev/null 2>&1 && git diff --name-only "$BASE_REF"...HEAD
    git diff --name-only HEAD
    git ls-files --others --exclude-standard
  } 2>/dev/null | sort -u > "$WORK/changed.txt"
  outside=""
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    [ "$f" = "$BUNDLE_FILE" ] && continue
    ok=0
    for pre in $ALLOW_PATHS; do
      case "$f" in "$pre"|"${pre%/}"/*) ok=1 ;; esac
    done
    [ "$ok" -eq 0 ] && outside="$outside $f"
  done < "$WORK/changed.txt"
  if [ -n "$outside" ]; then
    for f in $outside; do echo "  范围外: $f"; done
    fail "改动范围" "有文件不在声明的范围 [$ALLOW_PATHS] 内"
  else
    pass "改动范围" "$(grep -c . "$WORK/changed.txt") 个改动文件都在 [$ALLOW_PATHS] 内 (产物文件除外)"
  fi
else
  skip "改动范围" "未声明 ALLOW_PATHS，本次不检查"
fi

# ----------------------------- 1. JS 语法 -----------------------------
say "1. 前端 JS 语法"
js_count=0; js_bad=""
for f in "$JS_DIR"/*.js; do
  [ -e "$f" ] || continue
  js_count=$((js_count + 1))
  if ! command -v node >/dev/null 2>&1; then
    echo "有 JS 文件但找不到 node" >&2; finish 2
  fi
  if ! node --check "$f" 2>"$WORK/js_err.log"; then
    js_bad="$js_bad $(basename "$f")"
    cat "$WORK/js_err.log"
  fi
done
if [ "$js_count" -eq 0 ]; then
  skip "JS 语法" "$JS_DIR 下没有 .js 文件"
elif [ -n "$js_bad" ]; then
  fail "JS 语法" "语法错误:$js_bad"
else
  pass "JS 语法" "$js_count 个文件 (只查语法，不代表页面能用)"
fi

# ----------------------------- 2. bundle 一致性 -----------------------------
# 项目专属: 换项目时改这一节的构建命令。
say "2. 单文件产物与源码一致"
if [ ! -f "$BUNDLE_FILE" ]; then
  fail "bundle 一致性" "仓库里没有 $BUNDLE_FILE"
elif ! "${SANDBOX[@]}" "$PY_MAIN_REAL" -m colab_studio.cli bundle \
        --output "$WORK/bundle_check.py" >"$WORK/bundle.log" 2>&1; then
  tail -n 20 "$WORK/bundle.log"
  fail "bundle 一致性" "bundle 命令本身失败"
elif ! diff -u "$BUNDLE_FILE" "$WORK/bundle_check.py" >"$WORK/bundle.diff" 2>&1; then
  head -n 30 "$WORK/bundle.diff"
  fail "bundle 一致性" "$BUNDLE_FILE 落后于源码，重新 bundle 后单独提交"
else
  pass "bundle 一致性" "$BUNDLE_FILE 与重建结果逐字节相同"
fi

# ----------------------------- 3. 单元测试 -----------------------------
TEST_COUNTS=""
run_round() {  # 标签 解释器
  local label="$1" py="$2" log="$WORK/test_$1.log" rc=0
  run_with_timeout "$TEST_TIMEOUT" "$log" \
    "${SANDBOX[@]}" "$py" -W default -m unittest discover -s "$TEST_DIR" -v || rc=$?
  local ran warns
  ran="$(grep -Eo '^Ran [0-9]+ tests? in' "$log" | tail -n 1 | awk '{print $2}')"
  warns="$(grep -Ec '[A-Z][A-Za-z]*Warning: ' "$log")"
  if [ -e "$log.timeout" ]; then
    tail -n 15 "$log"
    fail "单测 $label" "超过 ${TEST_TIMEOUT}s 被终止，疑似死锁或卡在等待"
  elif [ "$rc" -ne 0 ]; then
    tail -n 40 "$log"
    fail "单测 $label" "退出码 $rc (已跑 ${ran:-?} 个)"
  elif [ -z "$ran" ] || [ "$ran" -eq 0 ]; then
    fail "单测 $label" "一个用例都没跑到，检查 $TEST_DIR 和发现规则"
  elif [ "$warns" -gt 0 ]; then
    grep -E '[A-Z][A-Za-z]*Warning: ' "$log" | sort | uniq -c | head -n 10
    fail "单测 $label" "$ran 个用例通过，但有 $warns 条告警"
  else
    pass "单测 $label" "$ran 个用例，退出码 0，零告警"
  fi
  TEST_COUNTS="$TEST_COUNTS ${ran:-0}"
}

say "3. 单元测试 (主解释器 $ROUNDS 轮$([ "$MODE" = full ] && echo ' + 副解释器 1 轮'))"
i=1
while [ "$i" -le "$ROUNDS" ]; do
  run_round "main-$i" "$PY_MAIN_REAL"
  i=$((i + 1))
done
[ "$MODE" = full ] && run_round "alt-1" "$PY_ALT_REAL"

uniq_counts="$(echo $TEST_COUNTS | tr ' ' '\n' | sort -u | tr '\n' ' ')"
if [ "$(echo $uniq_counts | wc -w)" -gt 1 ]; then
  fail "用例数一致" "各轮跑到的用例数不同: $TEST_COUNTS"
fi

# ----------------------------- 4. 隔离检查 -----------------------------
say "4. 隔离检查"
if [ -s "$CLI_LOG" ]; then
  sort "$CLI_LOG" | uniq -c
  fail "零真实外部调用" "测试真实调用了外部 CLI $(wc -l < "$CLI_LOG" | tr -d ' ') 次，补 mock"
else
  pass "零真实外部调用" "未出现对 [$EXTERNAL_CLIS] 的真实调用"
fi

leaked="$(cd "$FAKE_HOME" && find . -mindepth 1 2>/dev/null | sed 's|^\./|~/|' | head -n 20)"
if [ -n "$leaked" ]; then
  echo "$leaked"
  fail "不碰用户目录" "测试或 bundle 写了 HOME 下的默认路径，说明没有重定向到临时目录"
else
  pass "不碰用户目录" "HOME 下没有任何写入"
fi

if [ "$GIT_OK" -eq 1 ]; then
  git status --porcelain > "$WORK/git_after.txt"
  if ! diff "$WORK/git_before.txt" "$WORK/git_after.txt" >"$WORK/git_tree.diff"; then
    cat "$WORK/git_tree.diff"
    fail "不弄脏工作区" "验证过程在仓库里留下了文件"
  else
    pass "不弄脏工作区" "验证前后 git status 相同"
  fi

  # 只能发现"用例被删或改名"。断言被放宽发现不了，那要靠读 diff。
  if git rev-parse --verify -q "$BASE_REF" >/dev/null 2>&1 \
     && [ "$(git rev-parse HEAD)" != "$(git rev-parse "$BASE_REF")" ]; then
    removed="$(comm -23 \
      <(git grep -hoE 'def test_[A-Za-z0-9_]+' "$BASE_REF" -- "$TEST_DIR" 2>/dev/null | sort -u) \
      <(grep -rhoE 'def test_[A-Za-z0-9_]+' "$TEST_DIR" --include='*.py' 2>/dev/null | sort -u))"
    if [ -n "$removed" ]; then
      echo "$removed"
      fail "没有删测试" "相对 $BASE_REF 少了上面这些用例 (改名也算，需要人确认)"
    else
      pass "没有删测试" "$BASE_REF 上的用例名都还在"
    fi
  else
    skip "没有删测试" "当前提交就是 $BASE_REF 或基准不存在，无可比较"
  fi
fi

# ----------------------------- 汇总 -----------------------------
say "汇总"
for line in "${RESULTS[@]}"; do echo "$line"; done

head_sha="nogit"; dirty="n/a"
if [ "$GIT_OK" -eq 1 ]; then
  head_sha="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  if [ -s "$WORK/git_before.txt" ]; then dirty=yes; else dirty=no; fi
fi
tests_n="$(echo $uniq_counts | awk '{print $1}')"
verdict=PASS; [ "$FAILED" -ne 0 ] && verdict=FAIL

# 报告里引用这一行。它绑定了提交和模式，quick 不能冒充 full，脏工作区也会如实标出。
echo
echo "VERIFY RESULT: $verdict mode=$MODE rounds=$ROUNDS$([ "$MODE" = full ] && echo '+1') tests=${tests_n:-0} scope=$SCOPE head=$head_sha dirty=$dirty"

finish "$FAILED"
