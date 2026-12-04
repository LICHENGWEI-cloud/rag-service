"""向量化。默认 hash 版，零依赖可跑；装了 Ollama 可切真 embedding。

为什么要留一个假实现：你换 embedding 模型、调切片、跑 CI 时不该被网络和模型拖住。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from typing import Protocol

from .config import settings

_TOKEN = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")

# 索引版本：向量算法或模型变了就要变，启动时校验，避免用旧索引做检索。
# 只写算法版本是不够的——换了 embedding 模型但版本号没变，索引照样错位。
def _version_tag() -> str:
    if settings.embed_provider == "ollama":
        return f"ollama-{settings.embed_model}-v2"
    return f"hash-{settings.embed_dim}-v2"


EMBED_VERSION = _version_tag()


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _bucket(token: str, dim: int) -> int:
    """稳定哈希。绝对不能用内置 hash()：它对 str 每个进程加盐不同，
    建索引和查询分属两个进程时，向量空间完全错位（这是真实踩过的坑）。"""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashEmbedder:
    """字符级 hashing + L2 归一化。语义能力弱，但检索退化的基线很好用。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = _tokens(text)
        for i, tok in enumerate(toks):
            h = _bucket(tok, self.dim)
            vec[h] += 1.0
            if i + 1 < len(toks):  # bigram，缓解单字噪声
                h2 = _bucket(tok + toks[i + 1], self.dim)
                vec[h2] += 0.5
        return _l2(vec)


class OllamaEmbedder:
    def __init__(self, base: str, model: str) -> None:
        self.base = base.rstrip("/")
        self.model = model
        self.dim = 1024  # bge-m3；其他模型按实际改，或首次调用后覆盖

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "prompt": text}).encode()
        req = urllib.request.Request(
            f"{self.base}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            vec = json.loads(resp.read().decode())["embedding"]
        self.dim = len(vec)
        return _l2(vec)


def _l2(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def get_embedder() -> Embedder:
    if settings.embed_provider == "ollama":
        return OllamaEmbedder(settings.ollama_base, settings.embed_model)
    return HashEmbedder(settings.embed_dim)