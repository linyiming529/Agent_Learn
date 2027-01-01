"""常用 Agent 工具集：每个工具 = 一个普通 Python 函数 + 一条给模型看的 JSON Schema。

按官方文档（OpenAI function calling）的标准做法：
    1. 把工具函数写成普通 Python 函数
    2. 在一个 tools 列表里写它的名字、描述、参数结构（JSON Schema）
    3. 用 {名字: 函数} 的字典做分发，响应模型返回的 tool_calls
本文件就是 1、2、3 的合集；循环本身在 minimal_agent.py。

只用标准库。直接运行 `python tool/tools.py`：
    默认        对话模式：说人话，模型自己挑工具（不向用户展示工具清单）
    --manual    开发者模式：亮出工具清单，手动按 工具名 + 参数 调用
    --selftest  自检：逐个工具调一遍（默认含联网；--offline 跳过联网）

接进模型时这样用：
    from tools import TOOLS, call
    payload = {"model": ..., "messages": messages, "tools": TOOLS}
    result = call(name, json.loads(arguments))   # 永远返回字符串，失败也是字符串
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import html
import json
import math
import operator
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))  # .../tool
BASE_DIR = os.path.dirname(HERE)  # .../Agent_learning；文件类工具只允许在这个目录里读写


def load_env(path: str) -> None:
    """读 .env（KEY=VALUE），已存在的环境变量不覆盖。"""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env(os.path.join(HERE, ".env"))
load_env(os.path.join(BASE_DIR, ".env"))

UA = "Mozilla/5.0 (compatible; AgentLearning-tools/0.1)"  # 抓网页用的 UA，别让站点一眼认出 python-urllib


# ---------------- 1. 工具函数（普通 Python 函数） ----------------
def get_time() -> str:
    """返回本机当前时间（模型自己不知道“现在”）。"""
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S %A")


# 计算器用 ast 白名单求值，不用 eval()：下面三张表决定认识哪些运算符和函数
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "log": math.log}


def _eval_node(node: ast.AST) -> float:
    """递归求值语法树；遇到白名单之外的成分直接抛 ValueError。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:  # 防 9**9**9 打满 CPU
            raise ValueError("指数太大")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ValueError(f"不支持的表达式成分：{type(node).__name__}")


def calculator(expression: str) -> str:
    """安全算数：走 ast 只认数字和四则/幂/少量数学函数，绝不用 eval()。"""
    value = _eval_node(ast.parse(expression, mode="eval"))
    return f"{expression} = {value}"


def _safe_path(path: str) -> str:
    """把 path 限制在 BASE_DIR 之内，防 ../ 越界读系统文件。"""
    full = os.path.abspath(os.path.join(BASE_DIR, path))
    if os.path.commonpath([full, BASE_DIR]) != BASE_DIR:  # 公共前缀不是 BASE_DIR 说明跑出去了
        raise ValueError(f"路径越界：只能访问 {BASE_DIR} 目录内的文件")
    return full


def read_file(path: str, max_chars: int = 4000) -> str:
    with open(_safe_path(path), encoding="utf-8", errors="replace") as fh:
        text = fh.read(max_chars + 1)  # 多读 1 个字符，用来判断是否超长
    if len(text) > max_chars:
        return text[:max_chars] + f"\n…（已截断，只显示前 {max_chars} 个字符）"
    return text


def write_file(path: str, content: str) -> str:
    full = _safe_path(path)
    parent = os.path.dirname(full)
    if parent:  # 目录可能还没建，比如写 tool/notes/a.txt
        os.makedirs(parent, exist_ok=True)
    with open(full, "w", encoding="utf-8") as fh:  # "w" = 覆盖写，不存在则新建
        fh.write(content)
    return f"已写入 {os.path.relpath(full, BASE_DIR)}（{len(content)} 字符）"


def http_fetch(url: str, max_chars: int = 3000) -> str:
    """抓网页，把 HTML 剁成纯文本（去掉 script/style/标签，压缩空白）。"""
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise ValueError("只支持 http/https 链接")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read(500_000)  # 最多读 500KB，防超大页面拖垮内存
        charset = resp.headers.get_content_charset() or "utf-8"
    text = raw.decode(charset, "replace")
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text)  # 整段删掉脚本/样式
    text = re.sub(r"(?s)<[^>]+>", " ", text)  # 再删剩下的标签
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()  # 压缩空白并还原 &amp; 之类
    if len(text) > max_chars:
        text = text[:max_chars] + "\n…（已截断）"
    return text


def _fmt_results(rows: list[tuple[str, str, str]]) -> str:
    """把 (标题, 链接, 摘要) 列表排成编号文本，喂给模型看。"""
    lines = []
    for i, (title, url, snippet) in enumerate(rows, 1):
        lines.append(f"{i}. {title}\n   {url}\n   {snippet}")
    return "\n".join(lines) if lines else "（没有搜到结果）"


def web_search(query: str, top_k: int = 5) -> str:
    """联网搜索：DeepSeek 官方 Search API（POST /v1/tools/search），复用 LLM_API_KEY。"""
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("没读到 LLM_API_KEY：请确认 Agent_learning/.env 里已填写")
    base = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com").strip().rstrip("/")
    if base.endswith("/v1"):  # 允许 .env 里写 .../v1，避免拼出 /v1/v1/tools/search
        base = base[:-3]
    count = max(1, min(int(top_k), 50))  # 接口要求 count 在 1~50 之间
    body = json.dumps({"query": query, "count": count}).encode("utf-8")
    req = urllib.request.Request(
        base + "/v1/tools/search",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # 401 key 失效 / 402 余额不足 / 429 限流 等
        detail = exc.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"DeepSeek 搜索接口返回 HTTP {exc.code}：{detail}") from exc
    rows = []
    for r in data.get("results", [])[:count]:
        snippet = (r.get("summary") or r.get("snippet") or "").replace("\n", " ")  # summary 更详细
        rows.append((r.get("title", ""), r.get("url", ""), snippet[:200]))
    return _fmt_results(rows)


def run_python(code: str, timeout: int = 10) -> str:
    """独立子进程跑一段 Python 并回传 stdout/stderr。只适合本机可信场景。"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],  # -I 隔离模式：不读 PYTHON* 环境变量、不把当前目录加进 sys.path
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    out, err = (proc.stdout or "").strip(), (proc.stderr or "").strip()
    merged = out if not err else (out + "\n[stderr]\n" + err).strip()
    return f"exit={proc.returncode}\n{merged[:2000] or '（无输出）'}"


# ---------------- 2. 给模型看的工具声明（OpenAI / DeepSeek 兼容的 JSON Schema） ----------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "获取当前日期、时间和星期。用户问“今天几号”“现在几点”或需要计算日期差时使用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式，支持 + - * / // % **、括号、sqrt/sin/cos/log/abs/round。不要心算，算数一律调它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "如 '(25 * 4 + 7) / 3'，只写表达式，不要等号"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取工作目录内的文本文件，返回前 max_chars 个字符。用户提到某个文件或需要引用资料原文时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对于 Agent_learning 目录的路径，如 rag/sample.txt"},
                    "max_chars": {"type": "integer", "description": "最多返回多少字符，默认 4000"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "把文本写入工作目录内的文件（覆盖），用于保存笔记、报告、结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对于 Agent_learning 目录的路径"},
                    "content": {"type": "string", "description": "要写入的完整文本"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_fetch",
            "description": "抓取一个网页的正文纯文本（已去掉标签），用于查看某个网址里到底写了什么。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "http/https 开头的完整网址"},
                    "max_chars": {"type": "integer", "description": "最多返回多少字符，默认 3000"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索。用于查实时信息、新闻、价格、最新版本等知识截止之后的事；返回标题、链接、摘要。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词，尽量具体"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "在独立子进程里执行一段 Python 代码并返回输出。用于数据处理、精确计算、验证想法。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "完整可运行的 Python 代码"},
                    "timeout": {"type": "integer", "description": "超时秒数，默认 10"},
                },
                "required": ["code"],
            },
        },
    },
]


# ---------------- 3. 名字 → 函数 的分发表 + 统一执行入口 ----------------
HANDLERS = {
    "get_time": get_time,
    "calculator": calculator,
    "read_file": read_file,
    "write_file": write_file,
    "http_fetch": http_fetch,
    "web_search": web_search,
    "run_python": run_python,
}


def call(name: str, arguments: dict | None = None) -> str:
    """执行一个工具。任何异常都变成可读字符串返回，好让模型自己看到错误后重试。"""
    handler = HANDLERS.get(name)
    if handler is None:  # 模型编了个不存在的工具名：不崩，告诉它有哪些可用的
        return f"工具调用失败：未知工具 {name!r}，可用工具：{', '.join(HANDLERS)}"
    try:
        # **arguments 把字典展开成关键字参数：{"expression": "1+1"} -> calculator(expression="1+1")
        return str(handler(**(arguments or {})))
    except Exception as exc:  # noqa: BLE001 —— 故意兜底：参数不对/超时/越界都变成文字
        return f"工具 {name} 执行失败：{type(exc).__name__}: {exc}"


# ---------------- 命令行：对话 / 手动调 / 自检 ----------------
def _show_tools() -> None:
    """打印工具清单：名字 + 描述（就是模型看到的 description）。"""
    print("=== 工具清单 ===")
    for item in TOOLS:
        fn = item["function"]
        print(f"- {fn['name']}: {fn['description']}")


def _selftest(with_net: bool) -> None:
    """自检：先打印工具清单，再挨个调一遍看输出对不对。"""
    _show_tools()

    print("\n=== 离线自检 ===")
    print("[get_time]", call("get_time"))
    print("[calculator]", call("calculator", {"expression": "(1 + 2) * 3 ** 2 / 4"}))
    print("[calculator 坏输入]", call("calculator", {"expression": "__import__('os').system('dir')"}))
    print("[read_file]", call("read_file", {"path": "rag/sample.txt", "max_chars": 80}).replace("\n", " ⏎ "))
    print("[read_file 越界]", call("read_file", {"path": "../RAG-Anything/README.md"}))
    print("[write_file]", call("write_file", {"path": "tool/_selftest_tmp.txt", "content": "hello tool"}))
    print("[run_python]", call("run_python", {"code": "print(6 * 7)"}).replace("\n", " | "))
    print("[未知工具]", call("nope"))

    if with_net:  # 是否联网测试由 --selftest 是否带 --offline 决定
        print("\n=== 联网自检 ===")
        print("[web_search]")
        print(call("web_search", {"query": "东方欲晓，莫道君行早。这句诗词是是谁写的？是什么意思？", "top_k": 3}))
        # print("[http_fetch]")
        # print(call("http_fetch", {"url": "https://example.com", "max_chars": 120}).replace("\n", " "))

    tmp = os.path.join(HERE, "_selftest_tmp.txt")
    if os.path.exists(tmp):
        os.remove(tmp)


# 每个工具“第一个位置参数”叫什么：手动模式里允许直接写 `工具名 参数值`，不用手敲 JSON
_FIRST_ARG = {
    "calculator": "expression",
    "web_search": "query",
    "http_fetch": "url",
    "read_file": "path",
    "write_file": "path",
    "run_python": "code",
}


def _ask_agent(question: str) -> None:
    """把一句自然语言交给同目录的 minimal_agent.py：由模型决定用什么工具，用户只看到回答。"""
    try:
        import minimal_agent  # 延迟导入：只有对话模式才需要它（它又会 import 本文件）
    except Exception as exc:  # 缺文件/缺 key 都在这里提示
        print(f"  没法自动选工具（需要同目录的 minimal_agent.py）：{exc}")
        return
    minimal_agent.run_agent(question)  # 默认 verbose=False：只输出最终回答


def chat() -> None:
    """默认模式：用户只说人话，工具对用户不可见（模型自己判断怎么调）。"""
    print("\n你好，我是只能助手。（输入 q 或空行退出）")
    while True:
        try:
            line = input("\n你> ").strip()
        except EOFError:  # 标准输入被关闭（例如管道喂完）时退出
            break
        if not line or line.lower() in ("q", "quit", "exit"):
            break
        _ask_agent(line)


def interactive() -> None:
    """开发者模式（--manual）：显示工具清单，手动按 工具名 + 参数 调用，看每个工具单独返回什么。"""
    print("\n=== 开发者模式：手动调用工具 ===")
    print('用法：get_time ｜ calculator (1+2)*3 ｜ read_file {"path": "rag/sample.txt"}；q 或空行退出')
    while True:
        try:
            line = input("\n工具> ").strip()
        except EOFError:
            break
        if not line or line.lower() in ("q", "quit", "exit"):
            break
        name, _, rest = line.partition(" ")  # 第一段是工具名，后面全当参数
        rest = rest.strip()
        if name not in HANDLERS:  # 手动模式只认工具名；说人话请回默认对话模式
            print(f"  未知工具 {name!r}，可用工具：{', '.join(HANDLERS)}")
            continue
        if rest.startswith("{"):
            try:
                args = json.loads(rest)
                if not isinstance(args, dict):
                    raise ValueError("JSON 必须是对象")
            except Exception as exc:
                print(f"  参数 JSON 解析失败：{exc}")
                continue
        elif rest:
            key = _FIRST_ARG.get(name)
            if key is None:
                print(f'  工具 {name} 不需要参数，或请改用 JSON 形式：{name} {{"参数": "值"}}')
                continue
            args = {key: rest}
        else:
            args = {}
        if name == "write_file" and "content" not in args:  # 只给了路径时，再问一句内容
            try:
                args["content"] = input("  要写入的内容> ")
            except EOFError:
                break
        print(f"\n  → 调用 {name}({args})")
        print(f"  {call(name, args)}")


if __name__ == "__main__":  # 只有“直接运行本文件”时才执行，被 import 时不执行
    ap = argparse.ArgumentParser(description="常用 Agent 工具（默认自然语言对话）")
    ap.add_argument("--selftest", action="store_true", help="自检：自动把每个工具调一遍")
    ap.add_argument("--offline", action="store_true", help="配合 --selftest：跳过联网测试（web_search）")
    ap.add_argument("--manual", action="store_true", help="开发者模式：显示工具清单，手动按 工具名+参数 调用")
    args = ap.parse_args()
    if args.selftest:
        _selftest(not args.offline)
    elif args.manual:
        _show_tools()
        interactive()
    else:
        chat()
