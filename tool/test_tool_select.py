"""工具自动选择测试：给一句话，看模型自己挑了哪些工具、参数填得对不对。

三种用法（在 Agent_learning 目录下运行）：
    python tool/test_tool_select.py                # 默认：跑内置用例集并给出通过统计
    python tool/test_tool_select.py "现在几点了"    # 只测这一句
    python tool/test_tool_select.py --interactive  # 交互模式：一行一行输入问题，空行结束

它不写死流程：和 minimal_agent 一样把 TOOLS 交给模型（tool_choice="auto"），
只观察模型返回的 tool_calls 里有没有我们期望的工具，然后执行并打印结果。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # 保证同目录的 minimal_agent / tools 能被直接 import

from minimal_agent import LLM_API_KEY, SYSTEM_PROMPT, call_llm  # noqa: E402
from tools import call as call_tool  # noqa: E402

# 内置用例：(问题, 可接受的工具集合, 说明)
#  - 集合非空：模型选中的工具里至少要包含其中之一（允许它顺带多调别的，比如查时间顺便算数）
#  - 集合为空：期望模型“不调任何工具”，直接回答（测它不会乱用工具）
# 想加用例就往这里追加一行。
CASES: list[tuple[str, set[str], str]] = [
    ("现在几点了？", {"get_time"}, "问时间 → 必须调 get_time"),
    ("帮我算一下 1234 * 5678", {"calculator", "run_python"}, "算数 → calculator 或 run_python 都算对"),
    ("DeepSeek 最新的模型是什么？", {"web_search"}, "实时信息 → web_search"),
    ("读一下 rag/sample.txt 开头写了什么", {"read_file"}, "读本地文件 → read_file"),
    ("把 hello 写进 tool/_tool_select_tmp.txt", {"write_file"}, "写文件 → write_file"),
    ("抓一下 https://example.com 的正文", {"http_fetch"}, "打开网址 → http_fetch"),
    ("你好，随便聊两句就行", set(), "纯闲聊 → 不该调任何工具"),
]


def inspect(question: str, max_steps: int = 4) -> tuple[list[tuple[int, str, dict, str]], str]:
    """跑一遍和 minimal_agent 相同的 tool-calling 循环，返回 (每一步的调用记录, 最终回答)。

    调用记录格式：[(第几步, 工具名, 参数 dict, 工具返回文本), ...]
    和 minimal_agent 区别只有：记录每次调用，方便测试断言；不打印过程。
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    calls: list[tuple[int, str, dict, str]] = []
    for step in range(1, max_steps + 1):
        resp = call_llm(messages)
        msg = resp["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()
        if not tool_calls:  # 模型不再要工具 → 最终回答
            return calls, content
        messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        for tc in tool_calls:
            name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("参数必须是 JSON 对象")
            except Exception:  # 参数坏了也当一次“选错/乱填”，记录但不执行
                args = {"__bad_arguments__": raw_args}
                result = f"参数解析失败：{raw_args!r}"
            else:
                result = call_tool(name, args)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            calls.append((step, name, args, result))
    return calls, "（达到最大步数仍未结束）"


def show(question: str, calls: list, answer: str) -> set[str]:
    """打印一次测试的过程，返回模型选中的工具名集合。"""
    chosen = {name for _, name, _, _ in calls}
    print(f"\n问题：{question}")
    if not calls:
        print("  模型没有调用任何工具，直接回答")
    for step, name, args, result in calls:
        preview = result.replace("\n", " | ")[:120]
        print(f"  [第 {step} 步] {name}({json.dumps(args, ensure_ascii=False)})")
        print(f"         → {preview}")
    print(f"  选中的工具：{', '.join(sorted(chosen)) if chosen else '（无）'}")
    print(f"  最终回答：{answer.replace(chr(10), ' ')[:200]}")
    return chosen


def test_cases() -> int:
    """跑内置用例，返回通过个数。"""
    passed = 0
    for question, accepted, note in CASES:
        calls, answer = inspect(question)
        chosen = show(question, calls, answer)
        if accepted:
            ok = bool(chosen & accepted)  # 命中了任一期望工具即通过
            expect_text = "至少包含 " + "/".join(sorted(accepted))
        else:
            ok = not chosen  # 期望一个工具都不调
            expect_text = "不调工具"
        passed += int(ok)
        print(f"  {'✓ 通过' if ok else '✗ 失败'}：{note}（期望：{expect_text}）")

    # 清理“写文件”用例留下的临时文件
    tmp = os.path.join(HERE, "_tool_select_tmp.txt")  # 本文件就在 tool/ 下，临时文件也落在这
    if os.path.exists(tmp):
        os.remove(tmp)

    total = len(CASES)
    print(f"\n=== 工具选择测试：{passed}/{total} 通过 ===")
    return passed


def main() -> None:
    ap = argparse.ArgumentParser(description="测试模型是否能根据用户输入自动选对工具")
    ap.add_argument("question", nargs="?", help="只测这一句；不填则跑内置用例集")
    ap.add_argument("--cases", action="store_true", help="跑内置用例集并统计通过数（默认行为，可不写）")
    ap.add_argument("--interactive", action="store_true", help="交互模式：逐句输入问题，空行结束")
    args = ap.parse_args()

    if not LLM_API_KEY:
        sys.exit("没读到 LLM_API_KEY：请确认 Agent_learning/.env 里已填写")

    try:
        if args.question:  # 模式 1：命令行给一句
            calls, answer = inspect(args.question)
            show(args.question, calls, answer)
        elif args.interactive:  # 模式 2：交互，一句一句测
            print("输入问题看模型会选什么工具，直接回车结束。")
            while True:
                try:
                    question = input("\n问题> ").strip()
                except EOFError:  # 非交互控制台（标准输入被关闭）时直接退出
                    break
                if not question:
                    break
                calls, answer = inspect(question)
                show(question, calls, answer)
        else:  # 模式 3（默认）：内置用例集
            test_cases()
    except (RuntimeError, OSError) as exc:
        sys.exit(f"运行失败：{exc}")


if __name__ == "__main__":
    main()
