"""最小 Agent 记忆系统：SQLite + DeepSeek 抽事实 + bge-m3 检索，只用 Python 标准库。

和 rag 的区别：RAG 是只读的资料库，记忆系统是“会被改写的笔记本”——难点在更新、冲突、遗忘。
用法（在 Agent_learning 目录下）：
    .venv\\Scripts\\python.exe memory/minimal_memory.py demo
    .venv\\Scripts\\python.exe memory/minimal_memory.py remember "我住在北京，做后端开发"
    .venv\\Scripts\\python.exe memory/minimal_memory.py ask "我住在哪？"
    .venv\\Scripts\\python.exe memory/minimal_memory.py list
    .venv\\Scripts\\python.exe memory/minimal_memory.py reset
配置：读取 Agent_learning/.env（共享的 DeepSeek + 硅基流动 bge-m3 配置）。
"""

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import datetime
from email.policy import default

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "memory.db")


def load_env(path: str) -> None:
    """极简 .env 读取：KEY=VALUE，一行一个；已存在的环境变量不会被覆盖。"""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env(os.path.join(HERE, ".env"))
load_env(os.path.join(HERE, "..", ".env"))  # 共享的 Agent_learning/.env

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL") or "https://api.siliconflow.cn/v1"
EMBED_API_KEY = os.environ.get("EMBED_API_KEY") or ""
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")

EXTRACT_PROMPT = """你是一个记忆管理模块。根据【已有记忆】和【用户新说的话】，决定要执行哪些操作，只输出一个 JSON 对象，不要输出任何别的文字：
{{"ops": [{{"action": "add", "content": "..."}}, {{"action": "update", "id": 3, "content": "..."}}, {{"action": "delete", "id": 5}}]}}

规则：
1. 每条记忆是自包含的第三人称事实句，例如「用户住在北京」「用户做后端开发」。寒暄、提问、一次性的情绪不用记。
2. 和已有记忆重复的不要 add；已有记忆被新信息推翻或补充时，用 update 指向它的 id 并写完整的新内容；用户明确要求忘记的用 delete。
3. 没有值得记住的信息时输出 {{"ops": []}}。
4. update 时保留旧记忆里没被影响的信息，只改变化的部分。

【已有记忆】
{memories}

【用户新说的话】
{statement}
"""


def call_api(path: str, payload: dict, base_url: str, api_key: str) -> dict:
    if not api_key:
        raise RuntimeError("没读到 API Key：请确认 Agent_learning/.env 存在且对应 KEY 已填写")
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {detail}") from exc


def ask_llm(prompt: str) -> str:
    data = call_api(
        "/chat/completions",
        {"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
        LLM_BASE_URL, LLM_API_KEY,
    )
    return data["choices"][0]["message"]["content"].strip()


def embed(text: str) -> list[float]:
    data = call_api("/embeddings", {"model": EMBED_MODEL, "input": [text]}, EMBED_BASE_URL, EMBED_API_KEY)
    vec = data["data"][0]["embedding"]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------- 存储层：一张 memories 表 ----------------
def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            embedding TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            replaced_by INTEGER
        )"""
    )
    conn.commit()
    return conn


def insert_memory(conn: sqlite3.Connection, content: str) -> int:
    cur = conn.execute(
        "INSERT INTO memories (content, embedding, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (content, json.dumps(embed(content)), now(), now()),
    )
    conn.commit()
    return int(cur.lastrowid)


def recall_rows(conn: sqlite3.Connection, question: str, top_k: int = 5) -> list[tuple[float, sqlite3.Row]]:
    """只检索 active=1 的记忆；被覆盖/遗忘的旧记忆不参与召回。"""
    rows = conn.execute("SELECT * FROM memories WHERE active = 1").fetchall ()
    qvec = embed(question)
    scored = sorted(((cosine(qvec, json.loads(r["embedding"])), r) for r in rows),
                    key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


# ---------------- 写入层：先让 LLM 决定 add / update / delete，再执行 ----------------
def remember(conn: sqlite3.Connection, statement: str) -> list[str]:
    # 写入前先按相似度找“可能相关的旧记忆”给模型对照（这里给了 20 条，演示规模全放也行）
    related = recall_rows(conn, statement, top_k=20)
    memories_text = "\n".join(f"[{r['id']}] {r['content']}" for _, r in related) or "（暂无）"
    raw = ask_llm(EXTRACT_PROMPT.format(memories=memories_text, statement=statement))
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        print(f"  ! 抽取结果不是 JSON，忽略本次写入：{raw[:80]}")
        return []
    try:
        ops = json.loads(match.group(0)).get("ops", [])
    except json.JSONDecodeError:
        print(f"  ! 抽取结果 JSON 解析失败，忽略本次写入：{raw[:80]}")
        return []

    done = []
    for op in ops:
        action, content = op.get("action"), str(op.get("content", "")).strip()
        if action == "add" and content:
            new_id = insert_memory(conn, content)
            done.append(f"+ 新增 [#{new_id}] {content}")
        elif action == "update" and content and op.get("id"):
            old = conn.execute("SELECT * FROM memories WHERE id = ? AND active = 1", (op["id"],)).fetchone()
            if old is None:
                done.append(f"! update 跳过：#{op['id']} 不存在或已失效")
                continue
            new_id = insert_memory(conn, content)
            conn.execute("UPDATE memories SET active = 0, replaced_by = ?, updated_at = ? WHERE id = ?",
                         (new_id, now(), old["id"]))
            conn.commit()
            done.append(f"~ 更新 [#{old['id']} → #{new_id}] {old['content']}  ⇒  {content}")
        elif action == "delete" and op.get("id"):
            old = conn.execute("SELECT * FROM memories WHERE id = ? AND active = 1", (op["id"],)).fetchone()
            if old is None:
                continue
            conn.execute("UPDATE memories SET active = 0, updated_at = ? WHERE id = ?", (now(), old["id"]))
            conn.commit()
            done.append(f"- 遗忘 [#{old['id']}] {old['content']}")
    return done


# ---------------- 读取层：先检索记忆，再让 LLM 只依据记忆回答 ----------------
def ask(conn: sqlite3.Connection, question: str) -> tuple[str, list[tuple[float, sqlite3.Row]]]:
    hits = [(s, r) for s, r in recall_rows(conn, question, top_k=5) if s > 0.25]
    if not hits:
        return "记忆里没有相关的信息。", []
    memories_text = "\n".join(f"[{i}] {r['content']}" for i, (_, r) in enumerate(hits, 1))
    answer = ask_llm(
        "只根据下面的记忆回答用户问题；记忆里没有提到就回答「记忆里没有提到」，不要编造。\n\n"
        f"【记忆】\n{memories_text}\n\n问题：{question}\n回答："
    )
    return answer, hits


def cmd_list(conn: sqlite3.Connection) -> None:
    rows = conn.execute("SELECT * FROM memories ORDER BY id").fetchall()
    if not rows:
        print("（没有任何记忆）")
        return
    print(f"{'id':>3}  {'状态':<4} {'内容':<34} {'创建时间':<19} 取代者")
    for r in rows:
        state = "生效" if r["active"] else "失效"
        print(f"{r['id']:>3}  {state:<4} {r['content']:<34} {r['created_at']:<19} "
              f"{'#' + str(r['replaced_by']) if r['replaced_by'] else '-'}")


def run_demo(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM memories")
    conn.commit()
    passed = 0
    checks = [
        ("你好，我萧炎，现在住在北京，在一家电商公司做后端开发。", None, None),
        (None, "我住在哪个城市？", "北京"),
        ("我上个月从北京搬到了上海。", None, None),
        (None, "我现在住在哪个城市？", "上海"),
        (None, "我做什么工作？", "后端"),
    ]
    for step, (statement, question, expect) in enumerate(checks, 1):
        if statement:
            print(f"\n[步骤 {step}] 用户说：{statement}")
            for line in remember(conn, statement) or ["（没有产生记忆操作）"]:
                print("   ", line)
        else:
            print(f"\n[步骤 {step}] 提问：{question}")
            answer, hits = ask(conn, question)
            print("  检索到的记忆：" + ("；".join(f"{r['content']}（{s:.2f}）" for s, r in hits) or "无"))
            print(f"  回答：{answer.replace(chr(10), ' ')}")
            ok = expect in answer
            passed += int(ok)
            print(f"  {'✓' if ok else '✗'} 期望包含「{expect}」")
    print("\n=== 当前记忆表 ===")
    cmd_list(conn)
    print(f"\n演示自检：{passed}/3 通过")


def main() -> None:
    ap = argparse.ArgumentParser(description="最小 Agent 记忆系统演示")
    ap.add_argument("--db", default=DB_PATH, help="SQLite 文件路径（默认 memory/memory.db）")
    sub = ap.add_subparsers(dest="cmd")  # 不写子命令时默认为 demo，直接运行本文件即可
    sub.add_parser("demo", help="跑一遍“记→问→改口→再问”的脚本化演示")
    p_remember = sub.add_parser("remember", help="对系统说一句话，让它决定怎么记")
    p_remember.add_argument("text")
    p_ask = sub.add_parser("ask", help="问一个问题，只依据记忆作答")
    p_ask.add_argument("question")
    sub.add_parser("list", help="打印全部记忆（含已失效的）")
    sub.add_parser("reset", help="清空所有记忆")
    args = ap.parse_args()

    try:
        conn = connect(args.db)
        if args.cmd in (None, "demo"):
            run_demo(conn)
        elif args.cmd == "remember":
            for line in remember(conn, args.text) or ["（没有产生记忆操作）"]:
                print(line)
        elif args.cmd == "ask":
            answer, hits = ask(conn, args.question)
            print("检索到的记忆：")
            for s, r in hits:
                print(f"  {s:.2f} [#{r['id']}] {r['content']}")
            print("\n=== 回答 ===\n" + answer)
        elif args.cmd == "list":
            cmd_list(conn)
        elif args.cmd == "reset":
            conn.execute("DELETE FROM memories")
            conn.commit()
            print("已清空所有记忆")
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        sys.exit(f"运行失败：{exc}\n请检查 Agent_learning/.env 里的 Key 是否有效")


if __name__ == "__main__":
    main()
