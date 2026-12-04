#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标定拒答阈值：把「库里有的题」和「库里没有的题」的 top1 分数分两列排开。

用法（必须和索引使用同一个 embedding 模型）：
  EMBED_PROVIDER=ollama EMBED_MODEL=bge-m3 python scripts/calibrate_threshold.py data/golden_civilcode.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.embedding import get_embedder  # noqa: E402
from app.store import store  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    rows = list(csv.DictReader(Path(sys.argv[1]).open(encoding="utf-8-sig")))
    if store.size == 0:
        print("索引为空，先 /ingest")
        return 1

    emb = get_embedder()
    inside, outside = [], []
    for r in rows:
        q = r["question"].strip()
        top = store.search(emb.embed(q), k=1)[0]
        item = (top.score, r["qid"], q)
        (outside if r["gold_chunk_ids"].strip() in ("", "none") else inside).append(item)

    print(f"\n屏蔽阈值标定｜embedding={settings.embed_provider}/{settings.embed_model}｜索引 {store.size} 张卡片\n")
    print("── 库里有的题（分数应偏高）" + "─" * 26)
    for s, qid, q in sorted(inside, reverse=True):
        print(f"  {s:.3f}  {qid}  {q[:34]}")
    print("\n── 库里没有的题（分数应偏低）" + "─" * 24)
    for s, qid, q in sorted(outside, reverse=True):
        print(f"  {s:.3f}  {qid}  {q[:34]}")

    lo_in = min(s for s, _, _ in inside) if inside else 0
    hi_out = max(s for s, _, _ in outside) if outside else 0
    print(f"\n最低的「有答案」分数：{lo_in:.3f}")
    print(f"最高的「没答案」分数：{hi_out:.3f}")
    if lo_in > hi_out:
        mid = (lo_in + hi_out) / 2
        print(f"两组可完全分开 → 建议阈值取中点 {mid:.3f}（区间 {hi_out:.3f} ~ {lo_in:.3f}）")
    else:
        print("两组有重叠 → 单一阈值无法两全，需要在「误拒」和「漏拒」之间取舍")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
