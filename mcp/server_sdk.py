"""用官方 MCP Python SDK 写同一个 Server —— 对比手写版 server.py。

官方 SDK（pip install mcp）把协议层全包了：你只写普通 Python 函数 + 类型注解 + docstring，
SDK 自动生成 tools/list 的 name / description / inputSchema，自动处理 initialize、JSON-RPC、stdio/HTTP。
    mcp 2.x：from mcp.server.mcpserver import MCPServer   （1.x 叫 FastMCP，在 mcp.server.fastmcp）
业务函数直接复用 server.py 里那三个，这里只套一层「MCP 壳」，看协议层和业务层的分界。

运行：
    python mcp/server_sdk.py           # stdio 传输（给宿主/客户端用子进程拉起）
    python mcp/server_sdk.py --http    # Streamable HTTP，监听 http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

import argparse

from mcp.server.mcpserver import MCPServer

# 复用同目录 server.py 的三个实现（它导入时会顺带把 .env 读好）
from server import calculator as _calc
from server import get_time as _time
from server import web_search as _search

mcp = MCPServer("agent-learning-tools")


@mcp.tool()
def calculator(expression: str) -> str:
    """计算数学表达式，支持 + - * / // % **、括号、sqrt/sin/cos/log/abs/round。expression 只写表达式，不要等号。"""
    return _calc(expression)


@mcp.tool()
def get_time() -> str:
    """获取当前日期、时间和星期。"""
    return _time()


@mcp.tool()
def web_search(query: str, top_k: int = 3) -> str:
    """联网搜索，返回标题、链接、摘要。用于查实时信息、新闻、价格、最新版本；query 是搜索关键词。"""
    return _search(query, top_k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="官方 SDK 版 MCP Server")
    ap.add_argument("--http", action="store_true", help="用 Streamable HTTP 传输（默认 stdio）")
    args = ap.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)  # 端点 http://127.0.0.1:8000/mcp
    else:
        mcp.run()  # 默认就是 stdio
