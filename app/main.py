"""API 入口。启动：uvicorn app.main:app --reload --port 8000"""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .config import settings
from .embedding import get_embedder
from .ingest import chunk_file, chunk_markdown
from .llm import client
from .pipeline import _build_messages, answer
from .schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from .store import store

app = FastAPI(title="RAG Service", version="0.1.0", description="W1 工程化骨架：可评测、可替换")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        chunks=store.size,
        chat_model=client.model,
        embed_provider=settings.embed_provider,
    )


@app.get("/stats")
def stats() -> dict:
    return store.stats()


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    if not req.paths and not req.texts:
        raise HTTPException(status_code=400, detail="paths 和 texts 至少给一个")

    if req.rebuild:
        store.clear()

    chunks = []
    for path in req.paths:
        try:
            chunks.extend(chunk_file(path))
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    for text in req.texts:
        chunks.extend(chunk_markdown(text, req.doc_name))

    if not chunks:
        raise HTTPException(status_code=400, detail="没有解析出任何内容，检查文件是否为空")

    embedder = get_embedder()
    vectors = [embedder.embed(c.text) for c in chunks]  # TODO W2：改批量接口
    added = store.add(chunks, vectors)
    store.persist()

    return IngestResponse(
        ingested_chunks=added,
        total_chunks=store.size,
        docs=sorted({c.doc for c in chunks}),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if store.size == 0:
        raise HTTPException(status_code=409, detail="索引为空，先调用 /ingest")
    return answer(req.question, top_k=req.top_k, return_context=req.return_context)


@app.post("/query/stream")
def query_stream(req: QueryRequest) -> StreamingResponse:
    """SSE 流式输出。首 token 延迟直接决定体感，W5 要单独测这个数。"""
    if store.size == 0:
        raise HTTPException(status_code=409, detail="索引为空，先调用 /ingest")

    query_vec = get_embedder().embed(req.question)
    hits = store.search(query_vec, k=req.top_k or settings.top_k)
    sources = [{"chunk_id": h.chunk_id, "score": h.score} for h in hits]

    def event_stream():
        yield f"event: sources\ndata: {json.dumps(sources, ensure_ascii=False)}\n\n"
        try:
            for piece in client.stream(_build_messages(req.question, hits)):
                yield f"event: delta\ndata: {json.dumps({'text': piece}, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"event: error\ndata: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")