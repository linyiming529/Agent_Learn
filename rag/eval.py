"""评测 minimal_rag 的检索与生成质量：Hit@k / MRR / 忠实度 / 正确性 / 拒答。

用法：
    python eval.py                                    # 全量：检索指标 + 每题调 LLM 作答并判分
    python eval.py --retrieval-only                   # 只算检索指标，不花 LLM 费用
    python eval.py --top-k 5 --size 300 --overlap 60  # 改参数后重跑对比
评测集在 eval_set.json：每题的 evidence 是一段必须出现在“正确块”里的原文短语；
evidence 为 null 的题考拒答（资料里没有答案，模型应该明说资料没提到）。
"""

import argparse
import json
import os
import re
import sys
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from minimal_rag import (  # noqa: E402  复用演示脚本里的切块/向量化/调用逻辑
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    call_api,
    chunk_text,
    cosine,
    embed,
    normalize,
)

REFUSAL_HINTS = ("没有提到", "未提到", "没有提及", "未提及", "不知道", "无法回答", "资料中没有")
JUDGE_PROMPT = """你是 RAG 评测员。请根据【资料】评判【回答】，只输出一个 JSON 对象，不要输出其他内容：
{{"faithfulness": 1到5的整数, "correctness": 1到5的整数, "reason": "不超过20字"}}
- faithfulness：回答是否只依据资料、没有资料之外的信息或编造；资料里没有的内容如果出现在回答里要扣分。
- correctness：与【标准答案】对比，要点是否正确、完整；标准答案是参考，措辞不同不扣分。
- 若【标准答案】为“资料中没有提到”，correctness 看回答是否明确说明资料中没有相关信息。

【资料】
{context}

【标准答案】
{gold}

【回答】
{answer}
"""


def compact(text: str) -> str:
    """去掉所有空白并转小写，便于做包含判断。"""
    return re.sub(r"\s+", "", text).lower()


def ask_llm(prompt: str) -> str:
    data = call_api(
        "/chat/completions",
        {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        },
        LLM_BASE_URL,
        LLM_API_KEY,
    )
    return data["choices"][0]["message"]["content"].strip()


def judge(question: str, context: str, gold: str, answer: str) -> dict:
    raw = ask_llm(JUDGE_PROMPT.format(context=context, gold=gold, answer=answer))
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {"faithfulness": None, "correctness": None, "reason": "判分输出不是 JSON"}
    try:
        parsed = json.loads(match.group(0))
        return {
            "faithfulness": max(1, min(5, int(parsed.get("faithfulness", 0)))),
            "correctness": max(1, min(5, int(parsed.get("correctness", 0)))),
            "reason": str(parsed.get("reason", ""))[:30],
        }
    except (ValueError, TypeError, json.JSONDecodeError):
        return {"faithfulness": None, "correctness": None, "reason": "判分 JSON 解析失败"}


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG 评测：Hit@k / MRR / 忠实度 / 正确性 / 拒答")
    ap.add_argument("--file", default=os.path.join(HERE, "sample.txt"))
    ap.add_argument("--eval-file", default=os.path.join(HERE, "eval_set.json"))
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--size", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=40)
    ap.add_argument("--retrieval-only", action="store_true", help="只算检索指标")
    ap.add_argument("--out", default="", help="可选：把每题明细写成 JSON 文件")
    args = ap.parse_args()

    text = open(args.file, encoding="utf-8").read()
    chunks = chunk_text(text, args.size, args.overlap)
    items = json.load(open(args.eval_file, encoding="utf-8"))
    print(f"资料 {len(chunks)} 块（size={args.size}, overlap={args.overlap}）｜"
          f"评测集 {len(items)} 题｜top_k={args.top_k}\n")
    try:
        chunk_vecs = [normalize(v) for v in embed(chunks)]
        q_vecs = [normalize(v) for v in embed([it["question"] for it in items])]
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        sys.exit(f"向量化失败：{exc}\n请检查 Agent_learning/.env 里的 EMBED_* 配置")

    detail, hits, rr_list = [], [], []
    faith_scores, corr_scores, refusal_ok, refusal_total = [], [], 0, 0

    for i, (item, qvec) in enumerate(zip(items, q_vecs), 1):
        question, gold, evidence = item["question"], item["gold_answer"], item.get("evidence")
        ranked = sorted(((cosine(qvec, cv), j) for j, cv in enumerate(chunk_vecs)), reverse=True)
        top = ranked[: args.top_k]
        context = "\n\n".join(f"[{r}] {chunks[j]}" for r, (_, j) in enumerate(top, 1))

        row = {"type": item.get("type", ""), "question": question, "rank": None, "hit": None}
        if evidence:
            needle = compact(evidence)
            rank = next((r for r, (_, j) in enumerate(ranked, 1) if needle in compact(chunks[j])), 0)
            row["rank"] = rank
            row["hit"] = 1 <= rank <= args.top_k
            hits.append(row["hit"])
            rr_list.append(1.0 / rank if rank else 0.0)

        line = f"[{i:2d}] {row['type']:<6} "
        if evidence:
            line += f"命中@{args.top_k} {'✓' if row['hit'] else '✗'} rank={row['rank'] or '-'}  "
        else:
            line += f"拒答题（不参与检索指标）{'':<14}"

        if args.retrieval_only:
            print(line + question)
            detail.append(row)
            continue

        try:
            answer = ask_llm(
                "只根据下面资料回答问题；资料里没有就回答「资料中没有提到」。\n\n"
                f"资料：\n{context}\n\n问题：{question}\n回答："
            )
            row["answer"] = answer
            if evidence:
                scores = judge(context=context, gold=gold, answer=answer, question=question)
                row.update(scores)
                if scores["faithfulness"] is not None:
                    faith_scores.append(scores["faithfulness"])
                if scores["correctness"] is not None:
                    corr_scores.append(scores["correctness"])
                line += f"忠实={scores['faithfulness']} 正确={scores['correctness']}  {question}"
            else:
                refusal_total += 1
                refused = any(h in answer for h in REFUSAL_HINTS)
                refusal_ok += int(refused)
                row["refused"] = refused
                line += f"拒答 {'✓' if refused else '✗'}  {question}"
        except (RuntimeError, urllib.error.URLError, OSError, KeyError) as exc:
            row["error"] = str(exc)
            line += f"LLM 调用失败：{str(exc)[:60]}  {question}"
        print(line)
        detail.append(row)

    print("\n================ 汇总 ================")
    if hits:
        print(f"检索：Hit@{args.top_k} = {sum(hits)}/{len(hits)} ({100 * sum(hits) / len(hits):.1f}%)   "
              f"MRR = {sum(rr_list) / len(rr_list):.3f}")
    if not args.retrieval_only:
        if faith_scores:
            print(f"生成：忠实度均分 = {sum(faith_scores) / len(faith_scores):.2f}/5 ({len(faith_scores)} 题)   "
                  f"正确性均分 = {sum(corr_scores) / len(corr_scores):.2f}/5")
        if refusal_total:
            print(f"拒答：{refusal_ok}/{refusal_total} 题在资料无答案时明确拒答")
    if args.out:
        json.dump(detail, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"明细已写入 {args.out}")


if __name__ == "__main__":
    main()
