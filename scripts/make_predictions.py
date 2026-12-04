#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把评测集跑成 predictions.jsonl，直接喂给 eval-starter/run_eval.py。

用法：
  python scripts/make_predictions.py \
    --golden ../eval-starter/golden_set.csv \
    --out predictions.jsonl \
    --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.error
import urllib.request
from pathlib import Path


def call(url: str, question: str, k: int) -> dict:
    payload = json.dumps({"question": question, "top_k": k}, ensure_ascii=False).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/query",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out", default="predictions.jsonl")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    rows = list(csv.DictReader(Path(args.golden).open(encoding="utf-8-sig")))
    out_path = Path(args.out)
    ok = fail = 0

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            qid, question = row["qid"].strip(), row["question"].strip()
            try:
                res = call(args.url, question, args.k)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(f"[fail] {qid} {question[:20]}… {exc}")
                fail += 1
                continue

            rec = {
                "qid": qid,
                "question": question,
                "answer": res["answer"],
                "retrieved_ids": [s["chunk_id"] for s in res["sources"]],
                "latency_ms": res["latency_ms"],
                "cost_cny": res["usage"]["cost_cny"],
                "mode": res.get("mode"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += 1
            print(f"[ok] {qid} {res['latency_ms']:>5}ms  {res['answer'][:36]}…")

    print(f"\n完成：成功 {ok} 条，失败 {fail} 条 → {out_path}")
    print(f"下一步：python ../eval-starter/run_eval.py --golden {args.golden} --pred {out_path}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())