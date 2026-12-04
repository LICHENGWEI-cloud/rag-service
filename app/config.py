"""运行配置。全部走环境变量，方便后面接 Docker。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default).strip() or default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # LLM
    ollama_base: str
    chat_model: str
    chat_temperature: float
    # Embedding
    embed_provider: str  # hash | ollama
    embed_model: str
    embed_dim: int
    # 检索
    chunk_size: int
    chunk_overlap: int
    top_k: int
    # 拒答阈值：top1 相似度低于它就拒绝回答。0 表示关闭。
    # 注意：该值随 embedding 模型和数据分布变化，换模型必须重新标定
    refuse_threshold: float
    # 成本估算（元 / 1k tokens），本地模型填 0 也可
    price_per_1k_tokens: float
    # 存储
    index_path: Path


def load_settings() -> Settings:
    return Settings(
        ollama_base=_env_str("OLLAMA_BASE", "http://localhost:11434"),
        chat_model=_env_str("CHAT_MODEL", "llama3.2"),
        chat_temperature=_env_float("CHAT_TEMPERATURE", 0.2),
        embed_provider=_env_str("EMBED_PROVIDER", "hash"),
        embed_model=_env_str("EMBED_MODEL", "bge-m3"),
        embed_dim=_env_int("EMBED_DIM", 512),
        refuse_threshold=_env_float("REFUSE_THRESHOLD", 0.0),
        chunk_size=_env_int("CHUNK_SIZE", 600),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 100),
        top_k=_env_int("TOP_K", 5),
        price_per_1k_tokens=_env_float("PRICE_PER_1K_TOKENS", 0.002),
        index_path=Path(_env_str("INDEX_PATH", str(ROOT / "data" / "index.json"))),
    )


settings = load_settings()