# mcp/ —— 把工具按 MCP 协议暴露出去

MCP（Model Context Protocol）是一套**用 JSON-RPC 2.0 说话的工具协议**：宿主（Claude Desktop、IDE、WorkBuddy 等）把你的程序当子进程拉起来，通过 stdin/stdout 一问一答，就能发现和调用你的工具。和 tool/ 里的 function calling 对比：那里是“模型 ↔ 我们的代码”，这里是“宿主/客户端 ↔ 我们的服务”，**协议统一后工具可以跨应用复用**。

`server.py` / `client.py` 是纯标准库手写版，为了把协议本身看清楚；真要写 MCP Server 直接用官方 SDK（`server_sdk.py`），十几行就够；要把它接进已有的 Web 服务就用 `app_fastapi.py` 那样挂到 FastAPI 上。

| 文件 | 说明 |
|---|---|
| `server.py` / `client.py` | 手写版：看清协议本身（JSON-RPC 行协议、握手、错误码）；`python mcp/client.py` 演示全流程 |
| `server_sdk.py` | **官方 SDK 版（标准写法）**：`@mcp.tool()` + 类型注解 + docstring，协议全交给 `mcp` 包；默认 stdio，`--http` 起 Streamable HTTP → `http://127.0.0.1:8000/mcp` |
| `app_fastapi.py` | 把 MCP 挂进 FastAPI：同一端口 `/health`（普通 REST）+ `/mcp`（MCP 端点）；`python mcp/app_fastapi.py` |
| `面试八股.md` | MCP 面试题与速答（概念 / 协议 / 实践 / 安全 / 版本 / 快问快答） |

依赖（已装进 `.venv`）：`mcp`（官方 Python SDK 2.4.1；2.x 里类名是 `MCPServer`，1.x 叫 `FastMCP`）、`fastapi`、`uvicorn`。

## 运行

```bash
python mcp/client.py                # 手写版：客户端拉起 server.py，走完握手→列工具→调工具
python mcp/client.py server_sdk.py  # 同一个客户端拉起官方 SDK 版，验证协议兼容（客户端一行不用改）
python mcp/server.py                # 直接跑会“卡住”：它在等 stdin 的 JSON-RPC，一般由客户端/宿主拉起
python mcp/server_sdk.py            # 官方 SDK 版（stdio）
python mcp/server_sdk.py --http     # 官方 SDK 版（Streamable HTTP，端点 /mcp）
python mcp/app_fastapi.py           # FastAPI 挂载版：/health + /mcp
```

## 协议长什么样（stdio 传输：一行一个 JSON 消息）

1. **握手** 客户端发 `initialize`（带 `protocolVersion`、`clientInfo`），服务端回自己的版本、`capabilities: {"tools": {}}`、`serverInfo`
2. 客户端发通知 `notifications/initialized`（没有 `id`，服务端不回包）
3. **发现** `tools/list` → `{tools: [{name, description, inputSchema}]}`（`inputSchema` 就是 JSON Schema）
4. **调用** `tools/call {name, arguments}` → `{content: [{type: "text", text: "..."}], isError: false}`；工具报错不是崩，而是 `isError: true` 带错误文字
5. 不认识的方法 → JSON-RPC `error {code: -32601}`；不认识工具 → `{code: -32602}`

三条容易踩的规矩：

- **stdout 只能写协议消息**，日志必须走 stderr（否则宿主解析失败）；
- 通知（没有 `id`）不能回包；
- Windows 上要强制 stdin/stdout 用 UTF-8（`reconfigure(encoding="utf-8")`），否则中文乱码。

## 接到真实宿主里

任何支持 MCP 的宿主，配置里填“启动命令 + 参数”即可，例如：

```json
{
  "mcpServers": {
    "agent-learning-tools": {
      "command": "E:/AgentProject/Agent_learning/.venv/Scripts/python.exe",
      "args": ["E:/AgentProject/Agent_learning/mcp/server.py"]
    }
  }
}
```

宿主连上后会自己 `initialize → tools/list`，模型就能像调用内置工具一样调用 `calculator` / `get_time` / `web_search`——**同一份工具，换了个协议对外提供**。

## 标准参考

- 规范总览：https://modelcontextprotocol.io/specification/2025-06-18
- 生命周期（initialize / initialized / 关闭）：https://modelcontextprotocol.org/specification/2025-06-18/basic/lifecycle
- 官方 Python SDK（FastMCP，生产用它，几行一个 tool）：`pip install mcp`，`from mcp.server.fastmcp import FastMCP`
