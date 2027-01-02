"""最小 MCP Client（stdio）：拉起一个 MCP Server 子进程，按协议完成握手 → 列工具 → 调工具。

对应规范里的生命周期：
    initialize（协商版本/能力）→ notifications/initialized（通知）→ tools/list → tools/call
跑：
    python mcp/client.py                 # 默认拉起手写版 server.py
    python mcp/client.py server_sdk.py   # 也可以拉起官方 SDK 版的 server_sdk.py（同一个协议，客户端不用改）
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "server.py")


class McpClient:
    def __init__(self, server_path: str = SERVER) -> None:
        # 像宿主一样：把 server 脚本当子进程拉起，用它的 stdin/stdout 传 JSON-RPC
        self.proc = subprocess.Popen(
            [sys.executable, "-u", server_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,  # server 的日志/报错直接透到终端
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._id = 0

    def _send(self, message: dict) -> None:
        self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def _read(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("server 已退出（stdin 被关闭或进程崩溃）")
        return json.loads(line)

    def request(self, method: str, params: dict | None = None) -> dict:
        """发一个带 id 的请求，读到对应 id 的响应为止。"""
        self._id += 1
        rid = self._id
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        while True:
            resp = self._read()
            if resp.get("id") != rid:
                continue  # 不是发给我们的（比如服务端通知），忽略
            if "error" in resp:
                raise RuntimeError(f"MCP 错误 {resp['error']['code']}：{resp['error']['message']}")
            return resp["result"]

    def notify(self, method: str, params: dict | None = None) -> None:
        """发通知：没有 id，不需要也不会有响应。"""
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()  # 关闭 stdin 就是规范里的优雅关闭：server 读到 EOF 退出
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="最小 MCP 客户端（stdio）")
    ap.add_argument("server", nargs="?", default=SERVER, help="要拉起的 server 脚本路径，默认同目录 server.py")
    server_path = ap.parse_args().server
    if not os.path.isabs(server_path) and not os.path.exists(server_path):
        server_path = os.path.join(HERE, server_path)  # 允许直接写同目录文件名，如 server_sdk.py
    print(f"拉起 server：{server_path}")
    client = McpClient(server_path)
    try:
        # 1. 握手：告诉服务端我们支持的协议版本、客户端信息
        init = client.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "agent-learning-client", "version": "0.1.0"},
            },
        )
        print("[1] initialize →", json.dumps(init, ensure_ascii=False))
        client.notify("notifications/initialized")  # 2. 通知：我准备好了
        print("[2] notifications/initialized 已发送（通知，无响应）")

        # 3. 列工具：宿主/模型就是这样知道 server 有哪些工具的
        tools = client.request("tools/list")["tools"]
        print(f"[3] tools/list → {len(tools)} 个工具：")
        for t in tools:
            print(f"    - {t['name']}: {t['description']}")

        # 4. 调工具：参数放 arguments，结果在 content[0].text
        for name, arguments in [
            ("calculator", {"expression": "(1 + 2) * 3 ** 2 / 4"}),
            ("get_time", {}),
        ]:
            res = client.request("tools/call", {"name": name, "arguments": arguments})
            print(f"[4] tools/call {name} → isError={res['isError']}：{res['content'][0]['text']}")

        # 5. 错误路径：不存在的工具 → JSON-RPC error，而不是 result
        try:
            client.request("tools/call", {"name": "no_such_tool", "arguments": {}})
        except RuntimeError as exc:
            print(f"[5] 调不存在的工具 → {exc}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
