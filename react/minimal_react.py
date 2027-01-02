"""最小 ReAct：用纯文本约定让模型“边想边做”——Thought → Action → Observation → 再想……直到 Final Answer。

标准出处：
    论文 ReAct: Synergizing Reasoning and Acting in Language Models（Yao et al., 2022）
    提示词格式用 LangChain 最经典的 hwchase17/react 模板（Thought / Action / Action Input / Observation / Final Answer）。

和 tool/ 里 function calling 的区别（这一步就是来体会这个区别的）：
    tool/：请求里带 tools 参数，模型输出结构化 JSON（tool_calls），代码解析 JSON 执行；
    这里：请求里**没有任何 tools 参数**，全靠提示词约定文本格式，代码用正则抠出 Action 和 Action Input 去执行，
          再把结果以 "Observation: ..." 拼回文本继续问。格式错了模型会跑偏——这是 ReAct 的代价。

运行：
    python react/minimal_react.py                # 默认示例问题
    python react/minimal_react.py "现在几点？1234*5678 等于多少"   # 自定义问题
    python react/minimal_react.py --max-steps 5  # 最多跑几轮（防死循环）
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import math
import operator
import os
import re
import sys
import urllib.error
import urllib.request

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


load_env(os.path.join(HERE, ".env"))  # react/.env（如有）
load_env(os.path.join(BASE_DIR, ".env"))  # 共享的 Agent_learning/.env

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")

DEFAULT_QUESTION = "帮我算一下 1234 * 5678，再查一下 DeepSeek 最新的模型是什么。"


# ---------------- 模型调用 ----------------
def call_llm(prompt: str) -> str:
    """把拼好的 ReAct 提示词整个当一条 user 消息发出去，返回模型续写的那段文本。"""
    if not LLM_API_KEY:
        raise RuntimeError("没读到 LLM_API_KEY：请确认 Agent_learning/.env 已填写")
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,  # ReAct 要稳，别发挥
        "max_tokens": 800,
        # 关键：模型写完 “\nObservation:” 就该停，等我们填真实结果，别让它自己编 Observation
        "stop": ["\nObservation:", "\nObservation：", "Observation:"],
    }
    req = urllib.request.Request(
        LLM_BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {LLM_API_KEY}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"模型接口返回 HTTP {exc.code}：{detail}") from exc
    return data["choices"][0]["message"]["content"].strip()


# ---------------- 工具（和 tool/ 里的同一批思路，这里内联成最小版） ----------------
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
    """ast 白名单求值，不用 eval。"""
    return f"{expression} = {_eval_node(ast.parse(expression, mode='eval'))}"


def get_time(_arg: str = "") -> str:
    """_arg 只是占位：ReAct 里模型总会写 Action Input，收下但不用。"""
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S %A")


def web_search(query: str, top_k: int = 3) -> str:
    """DeepSeek 官方 Search API，复用 LLM_API_KEY。"""
    base = LLM_BASE_URL.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    body = json.dumps({"query": query, "count": max(1, min(top_k, 50))}).encode("utf-8")
    req = urllib.request.Request(
        base + "/v1/tools/search",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {LLM_API_KEY}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"搜索接口返回 HTTP {exc.code}") from exc
    lines = []
    for i, r in enumerate(data.get("results", [])[:top_k], 1):
        snippet = (r.get("summary") or r.get("snippet") or "").replace("\n", " ")[:150]
        lines.append(f"{i}. {r.get('title', '')}（{r.get('url', '')}）：{snippet}")
    return "\n".join(lines) or "（没有搜到结果）"


TOOLS = {
    "calculator": (calculator, "计算数学表达式，输入是表达式，如 1234 * 5678"),
    "get_time": (get_time, "获取当前日期、时间和星期，输入写 now 即可"),
    "web_search": (web_search, "联网搜索，输入是搜索关键词，返回标题、链接、摘要"),
}


def run_tool(name: str, arg: str) -> str:
    """把模型写的 Action / Action Input 变成真实调用；失败也返回文字让模型自己纠正。"""
    entry = TOOLS.get(name.strip())
    if entry is None:
        return f"未知工具 {name!r}，可用工具：{', '.join(TOOLS)}"
    fn = entry[0]
    try:
        result = fn(arg) if arg else fn()
        return str(result)[:800]  # 截断，别让 Observation 撑爆上下文
    except Exception as exc:  # noqa: BLE001
        return f"工具 {name} 执行失败：{type(exc).__name__}: {exc}"


# ---------------- ReAct 提示词（LangChain hwchase17/react 的标准格式） ----------------
REACT_PROMPT = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Please write the final answer in Chinese. Do not make up Observations.

Begin!

Question: {question}
Thought:{scratchpad}"""


def build_prompt(question: str, scratchpad: str) -> str:
    tools_text = "\n".join(f"{name}: {desc}" for name, (_, desc) in TOOLS.items())
    return REACT_PROMPT.format(
        tools=tools_text,
        tool_names=", ".join(TOOLS),
        question=question,
        scratchpad=scratchpad,  # 之前每一轮的 Thought/Action/Observation 都拼在这里
    )


# 模型偶尔用中文冒号，正则里兼容一下
_FINAL_RE = re.compile(r"Final Answer\s*[:：]\s*(.+)", re.S)
_ACTION_RE = re.compile(r"Action\s*[:：]\s*([^\n]+)")
_INPUT_RE = re.compile(r"Action Input\s*[:：]\s*(.*)")


def run_react(question: str, max_steps: int = 6) -> str:
    """ReAct 主循环：模型输出 Thought/Action → 我们执行 → Observation 拼回去 → 再问。"""
    scratchpad = ""  # 已发生的轨迹：Thought/Action 由模型写，Observation 由我们填
    print(f"问题：{question}\n")
    for step in range(1, max_steps + 1):
        raw = call_llm(build_prompt(question, scratchpad))
        print(f"--- 第 {step} 轮 模型输出 ---\n{raw}\n")

        final = _FINAL_RE.search(raw)  # 模型说“我知道最终答案了”
        if final:
            answer = final.group(1).strip()
            print(f"=== 最终回答 ===\n{answer}")
            return answer

        action = _ACTION_RE.search(raw)
        action_input = _INPUT_RE.search(raw)
        if not action:  # 没按格式写：把规则再提醒一次，让它自己改（ReAct 常见的脆弱点）
            scratchpad += raw + "\nObservation: 输出格式不对。请严格使用 Thought/Action/Action Input，或直接给 Final Answer。\n"
            continue

        name = action.group(1).strip()
        arg = action_input.group(1).strip() if action_input else ""
        observation = run_tool(name, arg)  # 真正执行
        print(f"--- 执行工具 {name}({arg!r}) ---\nObservation: {observation}\n")
        scratchpad += f"{raw}\nObservation: {observation}\n"  # 拼回轨迹，进入下一轮

    print(f"达到最大轮数 {max_steps}，模型仍未给出 Final Answer。")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="最小 ReAct：Thought / Action / Observation 文本循环")
    ap.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="要问的问题（不写就跑默认示例）")
    ap.add_argument("--max-steps", type=int, default=6, help="最多轮数，默认 6")
    args = ap.parse_args()
    try:
        run_react(args.question, args.max_steps)
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        sys.exit(f"运行失败：{exc}")


if __name__ == "__main__":
    main()
