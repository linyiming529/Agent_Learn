"""最小 RAG 演示：不依赖任何 RAG 框架，只用 Python 标准库。

五步流水线：读文档 -> 切块 -> 向量化 -> 存向量库 -> 检索 top-k + 拼 prompt 调 LLM
用法：
    python minimal_rag.py "什么是 RAG？"
    python minimal_rag.py "为什么用余弦相似度" --top-k 3
配置：自动读取 .env（KEY=VALUE，一行一个）：先读本子目录的 .env（如有），再读上级共享的
    Agent_learning/.env；shell 里已设置的变量最优先。
    EMBED_BASE_URL / EMBED_API_KEY / EMBED_MODEL   向量模型，默认硅基流动 BAAI/bge-m3；EMBED_MODEL 置空则退回内置哈希向量
    LLM_BASE_URL / LLM_API_KEY / LLM_MODEL         对话模型，默认 DeepSeek 官网 deepseek-flash；留空 LLM_MODEL 则只打印拼好的 prompt
Key 只放在 .env 里，不进代码也不进 git。
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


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


# 环境变量优先级：shell 环境变量 > 本子项目 .env（如有） > 共享的 Agent_learning/.env
load_env(os.path.join(HERE, ".env"))
load_env(os.path.join(HERE, "..", ".env"))

# 默认值与本项目 .env 一致：对话用 DeepSeek 官网，向量用硅基流动 bge-m3。
# 注意：真正的 Key 只写在 .env 里（.gitignore 已忽略）；这里只放不含密钥的兜底地址与模型名。
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL") or "https://api.siliconflow.cn/v1"
EMBED_API_KEY = os.environ.get("EMBED_API_KEY") or ""
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")


def call_api(path: str, payload: dict, base_url: str, api_key: str) -> dict:
    """所有请求都走这里：OpenAI 兼容协议，POST /chat/completions 或 /embeddings。"""
    if not api_key:
        raise RuntimeError("没读到 API Key：请确认 Agent_learning/.env 存在且对应 KEY 已填写")
    if not api_key.isascii():
        raise RuntimeError("API Key 里还有非 ASCII 字符（多半是占位符没替换），请在 .env 填入真实 Key")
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


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """步骤 1+2：读文档并切块。固定长度 + 重叠窗口，最土但最能说明问题。"""
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def _hash_embed(text: str, dim: int = 256) -> list[float]:
    """没有 embedding 模型时的替身：把相邻两字哈希进 256 维并计数。"""
    vec = [0.0] * dim
    text = text.lower()
    for i in range(len(text) - 1):
        h = hashlib.md5(text[i:i + 2].encode("utf-8")).hexdigest()
        vec[int(h, 16) % dim] += 1.0
    return vec


def embed(texts: list[str]) -> list[list[float]]:
    """步骤 3：向量化。配了 EMBED_MODEL 就走 /embeddings，否则退回哈希向量。"""
    if EMBED_MODEL:
        data = call_api("/embeddings", {"model": EMBED_MODEL, "input": texts},
                        EMBED_BASE_URL, EMBED_API_KEY)
        return [item["embedding"] for item in data["data"]]
    return [_hash_embed(t) for t in texts]


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    """两个向量都已归一化，余弦相似度直接等于点积。"""
    return sum(x * y for x, y in zip(a, b))


def main() -> None:
    ap = argparse.ArgumentParser(description="最小 RAG 演示")
    ap.add_argument("question", nargs="?", default="什么是 RAG？", help="要问的问题（不填则默认：什么是 RAG？）")
    ap.add_argument("--file", default=os.path.join(HERE, "sample.txt"), help="资料文件")
    ap.add_argument("--top-k", type=int, default=3, help="取最相似的几块")
    ap.add_argument("--size", type=int, default=180, help="每块字数")
    ap.add_argument("--overlap", type=int, default=40, help="相邻块重叠字数")
    args = ap.parse_args()

    text = open(args.file, encoding="utf-8").read()
    chunks = chunk_text(text, args.size, args.overlap)
    print(f"[1/5 读文档+切块] {os.path.basename(args.file)} -> {len(chunks)} 块，每块 {args.size} 字\n")

    source = f"接口 {EMBED_MODEL} @ {EMBED_BASE_URL}" if EMBED_MODEL else "内置哈希向量（256 维）"
    print(f"[2/5 向量化] {source}")
    try:
        chunk_vecs = [normalize(v) for v in embed(chunks)]
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        sys.exit(f"向量化失败：{exc}\n请检查共享的 Agent_learning/.env 里的 EMBED_API_KEY / EMBED_MODEL / EMBED_BASE_URL")
    print(f"[3/5 存向量库] {len(chunk_vecs)} 条，每条 {len(chunk_vecs[0])} 维（就是一个列表）\n")

    qvec = normalize(embed([args.question])[0])
    scored = sorted(((cosine(qvec, v), i) for i, v in enumerate(chunk_vecs)), reverse=True)
    top = scored[:args.top_k]
    print(f"[4/5 检索 top-{args.top_k}] 问题：{args.question}")
    for rank, (score, idx) in enumerate(top, 1):
        preview = chunks[idx][:46].replace("\n", " ")
        print(f"  #{rank} score={score:.3f} 块[{idx}] {preview}...")

    context = "\n\n".join(f"[{rank}] {chunks[idx]}" for rank, (_, idx) in enumerate(top, 1))
    prompt = (
        "只根据下面资料回答问题；资料里没有就回答「资料中没有提到」。\n\n"
        f"资料：\n{context}\n\n问题：{args.question}\n回答："
    )
    if not LLM_MODEL:
        print("\n[5/5 拼 prompt] 未配置 LLM_MODEL，跳过模型调用，只打印拼好的 prompt：\n")
        print("-" * 60)
        print(prompt)
        print("-" * 60)
        return
    print(f"\n[5/5 拼 prompt 调 LLM] 模型：{LLM_MODEL} @ {LLM_BASE_URL}")
    try:
        data = call_api("/chat/completions", {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }, LLM_BASE_URL, LLM_API_KEY)
        print("\n=== 回答 ===\n" + data["choices"][0]["message"]["content"])
    except (RuntimeError, urllib.error.URLError, OSError, KeyError) as exc:
        print(f"调用 LLM 失败（{exc}）。\n本次拼好的 prompt 如下，配好 LLM_* 后重跑即可：\n")
        print("-" * 60)
        print(prompt)
        print("-" * 60)


if __name__ == "__main__":
    main()
