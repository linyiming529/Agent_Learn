"""最小 Agent：让模型自己决定“要不要调工具、调哪个、传什么参数”。

和“机械调用”的区别：
    以前（minimal_rag / minimal_memory）：代码里写死流程 —— 先 embed、再检索、再拼 prompt、再调模型。
    现在（本文件）：代码只负责“把工具清单交给模型（tools=TOOLS）+ 把模型要的调用执行掉”的循环，
    调哪个工具、传什么参数、调几次、什么时候停，全由模型在对话里自己决定。

运行（在 Agent_learning 目录下）：
    python tool/minimal_agent.py                  # 不带参数 → 跑内置示例问题，只输出最终回答
    python tool/minimal_agent.py --verbose        # 额外打印调了哪些工具、参数和结果（调试用）
    python tool/minimal_agent.py "今天几号？1234*5678 等于多少"   # 自定义问题
    python tool/minimal_agent.py --max-steps 5    # 限制最多循环几轮（防死循环）

流程（一个 while 循环就是 Agent 的全部秘密）：
    messages + tools → 模型回复
        ├─ 带 tool_calls：逐个执行 → 把结果以 role=tool 塞回 messages → 再问模型
        └─ 不带 tool_calls：这就是最终回答，结束
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

# 同目录的 tools.py：import 时它会顺带把 .env 读进环境变量；TOOLS / call 都从它来
from tools import TOOLS, call as call_tool

# 和 minimal_rag 同名的环境变量：对话模型走 DeepSeek
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")

# 不改参数的默认示例：故意混了“取时间 + 算数 + 联网搜索”三件事，好看到模型自己挑工具
DEFAULT_QUESTION = "现在几点？帮我算一下 1234 * 5678 等于多少，再搜一下 DeepSeek 最新的模型是什么。"

# 系统提示词：告诉模型“你是谁、有哪些工具、什么时候该用、失败怎么办”。
# 注意工具本身的名字/参数/说明已经在 TOOLS 里传给模型了，这里只写策略，不重复描述工具。
SYSTEM_PROMPT = """你是一个会使用工具的中文助手。
规则：
1. 需要当前时间、精确计算、联网搜索、读写本地文件、抓网页或执行代码时，先调用对应工具，不要凭记忆猜。
2. 可以连续调用多个工具，也可以多次调用同一个工具；拿到结果后先判断信息够不够，不够就继续调，够了就直接回答。
3. 工具报错时先读错误信息（例如路径越界、表达式不支持），修正参数再试一次；仍失败就如实告诉用户。
4. 最终回答用中文、简洁；引用搜索结果时附上链接。不要编造工具没有返回的内容。"""


def call_llm(messages: list[dict]) -> dict:
    """调一次对话接口，带上工具清单（tools）让模型自己决定要不要调用。"""


    # 让模型选tools核心写法
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "tools": TOOLS,  # 关键：把 tools.py 里的工具声明交给模型，模型才知道有哪些工具可用
        "tool_choice": "auto",  # 让模型自己决定：可以不调、可以调一个、也可以一次调多个
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        LLM_BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {LLM_API_KEY}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # 401 key 错 / 402 余额不足 / 400 参数不合法
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"模型接口返回 HTTP {exc.code}：{detail}") from exc


def run_agent(question: str, max_steps: int = 8, verbose: bool = False) -> str:
    """核心循环：模型想调工具就执行并回灌结果，直到模型给出不带 tool_calls 的回答。

    verbose=False（默认）：用户只看到最终回答，看不到工具名、参数和调用过程（正常 Agent 的体验）；
    verbose=True：逐步打印调了哪个工具、参数、结果，用来调试“它到底选了谁”。
    """
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    if verbose:
        print(f"用户：{question}")

    for step in range(1, max_steps + 1):  # 护栏：最多循环 max_steps 轮，防止模型陷入无限调用
        resp = call_llm(messages)
        msg = resp["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []  # 模型这一轮决定要调用的工具（可能没有）
        content = (msg.get("content") or "").strip()

        if not tool_calls:  # 模型不再要工具 → 这句话就是最终回答
            if verbose:
                print(f"\n[第 {step} 步] 模型判断信息已够，直接回答")
                print(f"助手：{content or '（无输出）'}")
            else:
                print(f"\n{content or '（无输出）'}")
            return content

        # 把“助手要调工具”这条消息原样加回上下文：
        # 下一轮模型才能看到自己上一轮发起了哪些调用（tool_call_id 要一一对应）
        assistant_msg = {"role": "assistant", "content": content, "tool_calls": tool_calls}
        messages.append(assistant_msg)

        # 一次可能返回多个 tool_calls，要逐个执行、逐个回结果
        for tc in tool_calls:
            name = tc["function"]["name"]
            print(f"调用工具{name}")
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw_args)  # arguments 是模型给的 JSON 字符串，先解析成 dict
                if not isinstance(args, dict):
                    raise ValueError("参数必须是 JSON 对象")
            except Exception as exc:
                # 模型偶尔给出坏 JSON：不崩，把错误当作工具结果回灌，让它自己改
                args = None
                result = f"参数解析失败：{exc}；原始 arguments={raw_args!r}"
            else:
                result = call_tool(name, args)  # toolkit.call()：查表执行，异常也变成字符串

            if verbose:
                print(f"\n[第 {step} 步] 模型选择调用工具：{name}")
                print(f"  参数：{args if args is not None else raw_args}")
                print(f"  结果：{result[:300].replace(chr(10), ' | ')}")

            # role=tool 的消息必须带 tool_call_id，和模型发起的那个调用对上号
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    if verbose:
        print(f"\n达到最大步数 {max_steps}，模型仍在调工具，强行停止。")
    else:
        print("\n（这个问题没处理完，换个问法试试？）")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="最小 Agent：让模型自己决定调用哪个工具")
    ap.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="要问的问题（不写就跑内置示例）")
    ap.add_argument("--max-steps", type=int, default=8, help="最多循环几轮，默认 8")
    ap.add_argument("--verbose", action="store_true", help="打印每一步调了哪个工具、参数和结果")
    args = ap.parse_args()

    if not LLM_API_KEY:
        sys.exit("没读到 LLM_API_KEY：请确认 Agent_learning/.env 里已填写")
    try:
        run_agent(args.question, args.max_steps, args.verbose)
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        sys.exit(f"运行失败：{exc}")


if __name__ == "__main__":
    main()
