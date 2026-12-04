#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把网页正文转成带标题层级的 Markdown。

用法：python scripts/html_to_md.py 输入.html 输出.md
适用：政府/法规/文档站这类结构规整的正文页。别指望它能处理花哨的前端渲染页。
"""
from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path


class TextBlockParser(HTMLParser):
    """只抓块级文本，忽略脚本样式。输出一个段落列表。"""

    SKIP = {"script", "style", "head", "nav", "footer"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[str] = []
        self._buf: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        if tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        if tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self._skip_depth:
            return
        self._buf.append(data)

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if text:
            self.blocks.append(text)

    def close(self):
        super().close()
        self._flush()


ARTICLE = re.compile(r"^第[一二三四五六七八九十百千零〇]+条")
PART = re.compile(r"^(第[一二三四五六七八九十]+编)\s*(.*)$")
CHAPTER = re.compile(r"^(第[一二三四五六七八九十百]+章)\s*(.*)$")
SECTION = re.compile(r"^(第[一二三四五六七八九十百]+节)\s*(.*)$")


def to_markdown(blocks: list[str]) -> str:
    out: list[str] = []
    for b in blocks:
        if m := PART.match(b):
            out.append(f"\n# {m.group(1)} {m.group(2)}".rstrip())
        elif m := CHAPTER.match(b):
            out.append(f"\n## {m.group(1)} {m.group(2)}".rstrip())
        elif m := SECTION.match(b):
            out.append(f"\n### {m.group(1)} {m.group(2)}".rstrip())
        elif ARTICLE.match(b):
            out.append("\n" + b)  # 每条独立成段，便于按条切分与引用
        else:
            out.append(b)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def strip_toc(md: str) -> str:
    """法规页通常先列目录再放正文，目录里的标题会被重复切一刀。
    这里检测「同一个编标题出现两次」，从第二次开始截取。"""
    lines = md.splitlines()
    first_part = next((i for i, ln in enumerate(lines) if ln.startswith("# 第") and "编" in ln), None)
    if first_part is None:
        return md
    marker = lines[first_part]
    dup = next((i for i, ln in enumerate(lines[first_part + 1:], start=first_part + 1) if ln == marker), None)
    if dup is None:
        return md
    return "\n".join(lines[dup:])


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    raw = src.read_bytes()
    for enc in ("utf-8", "gb18030"):
        try:
            html = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise SystemExit("编码识别失败")

    parser = TextBlockParser()
    parser.feed(html)
    parser.close()
    md = strip_toc(to_markdown(parser.blocks))
    dst.write_text(md, encoding="utf-8")
    print(f"写入 {dst}：{len(md)} 字，{md.count(chr(10) + '第')} 条形似法条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
