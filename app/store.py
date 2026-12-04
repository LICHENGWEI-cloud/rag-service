"""向量库。先用纯 Python 的暴力检索，几百到几千 chunk 完全够，别过早引入 Milvus。

换库时只改这个文件：接口就 add / search / stats / persist 四个方法。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import settings
from .embedding import EMBED_VERSION
from .ingest import Chunk


@dataclass
class Hit:
    chunk_id: str
    doc: str
    text: str
    score: float


class VectorStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or settings.index_path
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._texts: list[str] = []
        self._vecs: list[list[float]] = []

    # ---------- 写 ----------
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        assert len(chunks) == len(vectors)
        existing = set(self._ids)
        added = 0
        for chunk, vec in zip(chunks, vectors):
            if chunk.chunk_id in existing:  # 幂等：重复 ingest 不产生重复条目
                continue
            self._ids.append(chunk.chunk_id)
            self._docs.append(chunk.doc)
            self._texts.append(chunk.text)
            self._vecs.append(vec)
            added += 1
        return added

    def clear(self) -> None:
        self._ids, self._docs, self._texts, self._vecs = [], [], [], []

    # ---------- 读 ----------
    def search(self, query_vec: list[float], k: int = 5) -> list[Hit]:
        scored: list[tuple[float, int]] = []
        for i, vec in enumerate(self._vecs):
            scored.append((_dot(query_vec, vec), i))
        scored.sort(reverse=True)
        out: list[Hit] = []
        for score, i in scored[:k]:
            out.append(Hit(chunk_id=self._ids[i], doc=self._docs[i], text=self._texts[i], score=round(score, 4)))
        return out

    def get(self, chunk_id: str) -> str | None:
        try:
            return self._texts[self._ids.index(chunk_id)]
        except ValueError:
            return None

    @property
    def size(self) -> int:
        return len(self._ids)

    def stats(self) -> dict:
        docs = sorted(set(self._docs))
        return {"chunks": self.size, "docs": docs}

    # ---------- 持久化 ----------
    def persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embed_version": EMBED_VERSION,
            "dim": len(self._vecs[0]) if self._vecs else 0,
            "ids": self._ids,
            "docs": self._docs,
            "texts": self._texts,
            "vectors": self._vecs,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self) -> bool:
        if not self.path.exists():
            return False
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        # 向量算法变了还硬用旧索引，检索结果就是噪声——宁可丢弃，逼一次重建
        if payload.get("embed_version") != EMBED_VERSION:
            print(f"[warn] 索引版本不匹配（{payload.get('embed_version')} != {EMBED_VERSION}），已忽略，请重新 /ingest")
            return False
        self._ids = payload["ids"]
        self._docs = payload["docs"]
        self._texts = payload["texts"]
        self._vecs = payload["vectors"]
        return True


def _dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        n = min(len(a), len(b))
        return sum(a[i] * b[i] for i in range(n))
    return sum(x * y for x, y in zip(a, b))


store = VectorStore()
store.load()