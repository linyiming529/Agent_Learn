"""最小 MCP Server（stdio 传输，纯标准库）：把 3 个工具按 MCP 协议暴露给任何宿主。

MCP（Model Context Protocol）是什么：
    一套用 JSON-RPC 2.0 说话的工具协议。宿主（Claude Desktop、IDE、WorkBuddy…）起你的进程，
    通过 stdin/stdout 一问一答：
        initialize            → 协商协议版本、交换能力
        notifications/initialized（客户端通知，不需要回复）
        tools/list            → 列出工具：name / description / inputSchema
        tools/call            → 调用工具：{name, arguments} → {content: [{type:"text", text}], isError}
    stdio 传输的约定：一行一个 JSON-RPC 消息；所以 stdout 只能写协议消息，日志必须走 stderr。

运行：
    python mcp/server.py     # 不会自己结束，它在等 stdin 来的 JSON-RPC；一般由 client/宿主拉起
联调：
    python mcp/client.py     # 自带最小客户端，跑完整条握手 → 列工具 → 调工具

注：生产里直接用官方 SDK（pip install mcp 的 FastMCP）就行；这份手写版是为了看清协议本身。
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import math
import operator
import os
import sys
import urllib.error
import urllib.request

SERVER_NAME = "agent-learning-tools"
SERVER_VERSION = "0.1.0"
# 支持的 MCP 协议版本；客户端请求哪个就在列表里回哪个，不在就回我们最新的
SUPPORTED_PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"]

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)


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

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")


# ---------------- 工具实现 ----------------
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


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("指数太大")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError(f"不支持的表达式成分：{type(node).__name__}")


def calculator(expression: str) -> str:
    return f"{expression} = {_eval_node(ast.parse(expression, mode='eval'))}"


def get_time() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S %A")


def web_search(query: str, top_k: int = 3) -> str:
    """DeepSeek 官方 Search API，复用 LLM_API_KEY（约 5 元/千次）。"""
    base = LLM_BASE_URL.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    body = json.dumps({"query": query, "count": max(1, min(int(top_k), 50))}).encode("utf-8")
    req = urllib.request.Request(
        base + "/v1/tools/search",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {LLM_API_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows = []
    for i, r in enumerate(data.get("results", [])[:top_k], 1):
        snippet = (r.get("summary") or r.get("snippet") or "").replace("\n", " ")[:150]
        rows.append(f"{i}. {r.get('title', '')}（{r.get('url', '')}）：{snippet}")
    return "\n".join(rows) or "（没有搜到结果）"


# ---------------- MCP 工具注册表：函数 + 给宿主看的 description + inputSchema ----------------
def _schema(properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties or {}, "required": required or []}


TOOLS = {
    "calculator": {
        "fn": calculator,
        "description": "计算数学表达式，支持 + - * / // % **、括号、sqrt/sin/cos/log/abs/round。",
        "inputSchema": _schema(
            {"expression": {"type": "string", "description": "如 '(25 * 4 + 7) / 3'，只写表达式，不要等号"}},
            ["expression"],
        ),
    },
    "get_time": {
        "fn": get_time,
        "description": "获取当前日期、时间和星期。",
        "inputSchema": _schema(),
    },
    "web_search": {
        "fn": web_search,
        "description": "联网搜索。用于查实时信息、新闻、价格、最新版本等；返回标题、链接、摘要。",
        "inputSchema": _schema(
            {
                "query": {"type": "string", "description": "搜索关键词"},
                "top_k": {"type": "integer", "description": "返回条数，默认 3"},
            },
            ["query"],
        ),
    },
}


# ---------------- JSON-RPC 分发 ----------------
class RpcError(Exception):
    """带 JSON-RPC 错误码的异常：-32601 方法不存在、-32602 参数不对 等。"""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def dispatch(req: dict) -> dict | None:
    """处理一条 JSON-RPC 请求，返回 result；通知（没有 id）返回 None。"""
    method = req.get("method")
    params = req.get("params") or {}

    if method == "initialize":
        requested = params.get("protocolVersion", "")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {}},  # 我们只提供工具，不提供 resources/prompts
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        }
    if method == "notifications/initialized":  # 通知：只确认收到，不回包
        return None
    if method == "ping":
        return {}
    if method == "tools/list":
        return {
            "tools": [
                {"name": name, "description": t["description"], "inputSchema": t["inputSchema"]}
                for name, t in TOOLS.items()
            ]
        }
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        entry = TOOLS.get(name)
        if entry is None:
            raise RpcError(-32602, f"Unknown tool: {name}")
        try:
            text = str(entry["fn"](**args))
            return {"content": [{"type": "text", "text": text}], "isError": False}
        except Exception as exc:  # noqa: BLE001 —— 工具报错是正常结果，带上 isError 让模型/宿主看到
            return {"content": [{"type": "text", "text": f"工具 {name} 执行失败：{type(exc).__name__}: {exc}"}], "isError": True}
    raise RpcError(-32601, f"Method not found: {method}")


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    # Windows 默认编码可能不是 UTF-8；协议按 UTF-8 走，先强制一下（否则中文乱码/解码失败）
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:  # 一行一个 JSON-RPC 消息，读满一行处理一条
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        is_notification = "id" not in req  # 通知没有 id，不回包
        try:
            result = dispatch(req)
        except RpcError as exc:
            if not is_notification:
                send({"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": exc.code, "message": exc.message}})
            continue
        except Exception as exc:  # noqa: BLE001
            if not is_notification:
                send({"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32603, "message": f"Internal error: {exc}"}})
            continue
        if not is_notification and result is not None:
            send({"jsonrpc": "2.0", "id": req.get("id"), "result": result})


if __name__ == "__main__":
    main()
