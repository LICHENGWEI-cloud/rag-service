"""RAG 编排：检索 → 组装上下文 → 生成 → 记录用量。

两处刻意设计：
1. prompt 里强制"资料不足就明说"，否则 negative 题的拒答准确率永远是 0。
2. LLM 不可用时退化为抽取式回答，保证 /query 不会 500 —— 评测脚本能跑完。
"""

from __future__ import annotations

import time

from .config import settings
from .embedding import get_embedder
from .llm import client
from .schemas import QueryResponse, Source, Usage
from .store import store

SYSTEM_PROMPT = """你是一个严谨的文档问答助手。规则：
1. 只依据【资料】回答，不使用资料以外的知识。
2. 每条结论后用 [来源: chunk_id] 标注出处。
3. 如果资料里没有能回答问题的内容，直接回答"文档中没有相关信息"，不要猜测或编造。
4. 回答简洁，中文，不超过 150 字。"""


def _estimate_tokens(text: str) -> int:
    """粗估：中文约 1 字 1 token，英文约 4 字符 1 token，取折中。"""
    return max(1, int(len(text) / 1.6))


def _build_messages(question: str, hits) -> list[dict]:
    context = "\n\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)
    user = f"【资料】\n{context}\n\n【问题】{question}\n\n请依据资料回答，并标注来源。"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _fallback_answer(hits) -> str:
    if not hits:
        return "文档中没有相关信息"
    top = hits[0]
    return f"{top.text[:120]}… [来源: {top.chunk_id}]"


def answer(question: str, top_k: int | None = None, return_context: bool = False) -> QueryResponse:
    t0 = time.perf_counter()
    k = top_k or settings.top_k

    query_vec = get_embedder().embed(question)
    hits = store.search(query_vec, k=k)

    sources = [
        Source(
            chunk_id=h.chunk_id,
            doc=h.doc,
            score=h.score,
            preview=h.text[:80].replace("\n", " "),
            text=h.text if return_context else None,
        )
        for h in hits
    ]

    top_score = hits[0].score if hits else None
    threshold = settings.refuse_threshold
    if threshold > 0 and (not hits or hits[0].score < threshold):
        # 检索不到像样的东西就明说，别把决定权交给模型——它一定会编
        text = "文档中没有相关信息"
        mode = "refused"
        return QueryResponse(
            question=question,
            answer=text,
            sources=sources,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            usage=Usage(prompt_tokens=0, completion_tokens=0, cost_cny=0.0),
            model=client.model,
            mode=mode,
            refused=True,
            top_score=top_score,
        )

    mode = "llm"
    try:
        text = client.chat(_build_messages(question, hits))
        if not text:
            raise RuntimeError("empty response")
    except Exception:  # noqa: BLE001 —— 模型挂了也要给个答案，别把异常抛给调用方
        mode = "extractive"
        text = _fallback_answer(hits)

    prompt_tokens = _estimate_tokens(SYSTEM_PROMPT + question + "".join(h.text for h in hits))
    completion_tokens = _estimate_tokens(text)
    cost = (prompt_tokens + completion_tokens) / 1000 * settings.price_per_1k_tokens

    return QueryResponse(
        question=question,
        answer=text,
        sources=sources,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cost_cny=round(cost, 6)),
        model=client.model,
        mode=mode,
        refused=False,
        top_score=top_score,
    )