"""把 MCP 挂进已有的 FastAPI 应用：一个端口同时提供普通 HTTP 接口（/health）和 MCP 端点（/mcp）。

先说清楚关系，别把 FastAPI 当 MCP 框架：
    - FastAPI 只负责 HTTP 层的路由 / 部署，它不懂 MCP 协议；
    - MCP 协议由官方 SDK 的 streamable_http_app() 提供（一个 Starlette 子应用）；
    - 挂到 FastAPI 上以后，同一端口既能给浏览器/前端提供普通 REST，又能给 MCP 客户端提供 /mcp。
如果只有 MCP 没有别的 HTTP 接口，直接用 server_sdk.py --http 就够了，不用引 FastAPI。

运行：python mcp/app_fastapi.py   → http://127.0.0.1:8000/health 和 http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

# 复用同目录 server_sdk.py 里那个已注册 3 个工具的 MCPServer 实例
from server_sdk import mcp

# MCP 子应用自己认领 /mcp 这个路径（比挂到 /mcp 前缀更干净：不会出现 /mcp → /mcp/ 的 307 跳转）
mcp_app = mcp.streamable_http_app(streamable_http_path="/mcp")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # MCP 的会话管理器要跟着宿主应用一起启停（官方要求：enter mcp.session_manager.run()）
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="agent-learning-tools", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """普通 HTTP 接口：给运维/探活看的。"""
    return {"status": "ok", "mcp_endpoint": "/mcp"}


# 挂到根路径：路由按顺序匹配，/health 在上面已经认领，剩下的 /mcp 交给 MCP 子应用
app.mount("/", mcp_app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
