"""接口契约。改字段时同步改这里，别在路由里临时拼 dict。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=list, description="本地文件路径，支持 .md/.txt")
    texts: list[str] = Field(default_factory=list, description="直接传文本，便于快速测试")
    doc_name: str = Field("inline", description="texts 入库时使用的文档名")
    rebuild: bool = Field(False, description="true 则清空索引后重建")


class IngestResponse(BaseModel):
    ingested_chunks: int
    total_chunks: int
    docs: list[str]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    return_context: bool = Field(False, description="是否返回完整 chunk 正文")


class Source(BaseModel):
    chunk_id: str
    doc: str
    score: float
    preview: str
    text: str | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cost_cny: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    latency_ms: int
    usage: Usage
    model: str
    mode: Literal["llm", "extractive", "refused"] = "llm"
    refused: bool = False
    top_score: float | None = None


class HealthResponse(BaseModel):
    status: str
    chunks: int
    chat_model: str
    embed_provider: str