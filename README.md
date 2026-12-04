# RAG Service｜W1 工程化骨架

一个**能跑、能评测、能替换**的最小 RAG 服务。不是 demo，是后面 7 周往上加东西的地基。

已经跑通过的链路：`ingest → 检索 → LLM 生成 → 导出预测 → 算指标`，示例语料 8 条全流程有数字。

## 目录

```
rag-service/
├── app/
│   ├── config.py      # 环境变量配置
│   ├── schemas.py     # 接口契约（Pydantic）
│   ├── ingest.py      # 解析 + 切片，chunk id 稳定
│   ├── embedding.py   # hash 版（零依赖）/ Ollama 版
│   ├── store.py       # 向量库，接口只有 add/search/stats
│   ├── llm.py         # Ollama 客户端，流式 + 非流式
│   ├── pipeline.py    # 检索→拼上下文→生成→计费
│   └── main.py        # FastAPI 路由
├── scripts/
│   ├── make_predictions.py      # 批量跑评测集，产出 predictions.jsonl
│   ├── calibrate_threshold.py   # 标定拒答阈值（看两组分数能不能分开）
│   └── html_to_md.py            # 网页正文 → 带标题层级的 Markdown
├── data/
│   ├── sample.md             # 示例语料
│   ├── golden_sample.csv     # 配套的 8 条评测集
│   ├── index.json            # 索引持久化（自动生成）
│   ├── predictions.jsonl     # 跑出来的预测
│   └── eval_report.md        # 评测报告
└── requirements.txt
```

## 跑起来

```bash
cd rag-service
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
# 文档：http://127.0.0.1:8000/docs
```

三行 curl 走完主流程：

```bash
curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' \
  -d '{"paths":["data/sample.md"],"rebuild":true}'

curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"跨境买的机器国内能保修吗","top_k":3}'

curl -N -X POST localhost:8000/query/stream -H 'Content-Type: application/json' \
  -d '{"question":"报修要准备什么材料"}'
```

## 拒答机制（阈值）

设定 `REFUSE_THRESHOLD` 后，top1 相似度低于该值就直接回答"文档中没有相关信息"，不调模型。

```bash
# 1. 先标定（必须和索引用同一个 embedding 模型）
EMBED_PROVIDER=ollama EMBED_MODEL=bge-m3 \
  python scripts/calibrate_threshold.py data/golden_civilcode.csv

# 2. 用标定出的值启动
EMBED_PROVIDER=ollama EMBED_MODEL=bge-m3 REFUSE_THRESHOLD=0.53 \
  uvicorn app.main:app --port 8000
```

**这个值不可跨模型复用**：bge-m3 的 0.53 换成 hash 会导致全部误拒。详细标定过程见 `data/experiments.md` 实验 4。

## 和评测闭环

```bash
# 1. 让服务跑一遍评测集
python scripts/make_predictions.py --golden data/golden_sample.csv --out data/predictions.jsonl

# 2. 算指标（脚本在 eval-starter 里）
python ../eval-starter/run_eval.py --golden data/golden_sample.csv \
  --pred data/predictions.jsonl --k 5 --out data/eval_report.md
```

我实测的结果（语料是示例手册，8 条）：

| 指标 | 数值 |
|---|---|
| Recall@5 | 1.000 |
| 拒答准确率 | **0.000** |
| 平均延迟 | 1447 ms |

召回满分、拒答零分——这组合很有信息量：**检索没问题，问题在生成**。s08 问"有以旧换新服务吗"，模型回答"是，有以旧换新服务"，然后把换货条款硬套上去。这就是要抓的幻觉。

## 关键设计决定（面试会问这些）

- **chunk id 不依赖切片参数**：`doc#s{标题序号}-c{段内序号}`，你调 `CHUNK_SIZE` 时编号不变，评测集的 gold 不会集体失效。
- **默认 hash embedding**：听起来很土，但让项目零依赖可跑、CI 不依赖网络。等你换 bge-m3，用**同一套评测集**对比两版分数，这就是一张能放进简历的表。
- **暴力检索而非向量库**：几千 chunk 内纯 Python 够用，别在 Milvus 上浪费一周。等 recall 上不去再换，届时只改 `store.py`。
- **LLM 挂了退化到抽取式**：`mode` 字段会告诉你这次是 `llm` 还是 `extractive`。评测时如果一堆 extractive，说明你测的是检索不是生成。
- **ingest 幂等**：重复调用不会产生重复 chunk。

## 已知短板（W2–W5 要补）

| 短板 | 补的周次 |
|---|---|
| 拒答率 0：没有相关性阈值，也没有兜底话术 | W2 |
| 切片只有固定长度，没做语义切分 | W2 |
| 无混合检索、无 rerank | W2 |
| embedding 逐条调用，批量该合并 | W2 |
| llama3.2 中文能力弱，建议换 qwen2.5 | W2 |
| 无缓存、无 model routing、无 Langfuse trace | W5 |

## 换自己的语料

1. 把文档转成 `.md` 或 `.txt` 放进 `data/`（PDF/Word 先自己解析，别在 W1 折腾解析器）
2. `POST /ingest` 传路径
3. **从返回的 chunk 里挑 20 条问题标 gold id**，照 `golden_sample.csv` 的格式填
4. 跑一遍评测，把数字记下来——这就是你的 W1 baseline

改动建议只动 `config.py` 和 `data/`，`app/` 里的结构这一周别改，先让数字跑起来。
---

## 踩坑记录（面试素材，别删）

### 2026-12-02｜hash() 让索引和查询不在同一个空间

**现象**：问「人为损坏能免费保修吗」，正确答案 `s3-c0` 排第 4、相似度 0.0199；排第 1 的 `s2-c0`（整机保修条款，根本不提人为损坏）0.1188。答案碰巧对，排序全错。

**定位**：同一个问题，用磁盘上的旧向量算 → s3 排第 4；用当前进程重新编码正文再算 → s3 是 0.5534，第 1。差 27 倍。

**根因**：`embedding.py` 用了内置 `hash()`，它对字符串**每个进程加盐不同**（PYTHONHASHSEED 随机）。建索引的进程和提供查询的进程不是同一个，两边的 token→桶映射完全不一样，向量空间错位。

**修复**：改用 `hashlib.blake2b` 做稳定哈希；索引里写入 `embed_version`，启动时版本不符就丢弃并提示重建。

**这个坑的真实版本**：换了 embedding 模型但没重建索引，也是同样的错位。任何"向量生成方式变了"，索引必须重建。

### 更深一层的教训

这次为什么评测没发现？因为语料只有 6 个 chunk，而 `top_k=5`——**top5 几乎等于全库**，Recall@5 当然是 1.000。小语料上的满分是假象。
**结论：评测集和语料的规模必须大到"检索真的会漏"，指标才有意义。**
