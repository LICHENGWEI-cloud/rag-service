"""切片。chunk id 必须稳定，否则评测集里的 gold_chunk_ids 会全部失效。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import settings

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    text: str
    heading: str = ""

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk_id, "doc": self.doc, "text": self.text, "heading": self.heading}


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    """按句末标点尽量切在语义边界上，切不动再硬切。"""
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(c) for c in "。！？\n；")
            if cut > size * 0.5:
                end = start + cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_markdown(text: str, doc_name: str, size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    """按标题分段 → 段内按长度切 → 编号。

    id 规则：{doc}#s{标题序号}-c{段内序号}，只依赖文档结构，不依赖切片参数。
    这样你后面调 chunk_size 时，gold 里记 `doc#s3` 这种粗粒度引用仍然有效。
    """
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    stem = Path(doc_name).stem

    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        m = _HEADING.match(line.strip())
        if m:
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for s_idx, (heading, lines) in enumerate(sections):
        body = "\n".join(lines).strip()
        if not body:
            continue
        for c_idx, piece in enumerate(_split_long(body, size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{stem}#s{s_idx}-c{c_idx}",
                    doc=stem,
                    text=piece,
                    heading=heading,
                )
            )
    return chunks


def chunk_file(path: str) -> list[Chunk]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() not in {".md", ".txt", ".markdown"}:
        raise ValueError(f"暂不支持的文件类型：{p.suffix}（先自行解析 PDF/Word 再进来）")
    return chunk_markdown(p.read_text(encoding="utf-8", errors="ignore"), p.name)