# RAG Service｜可评测的中文问答系统

一个**能跑、能测、能改**的最小 RAG 服务。用《民法典》全文本做语料，配套 20 条人工标注的评测集，
每一步优化都有对照实验和数字支撑，不是"跑通就行"的 demo。

## 当前效果

语料：《民法典》全文 1260 条 → **259 张卡片**｜评测集：**20 条**（17 条可答、3 条库外）｜生成模型：llama3.2

| # | 配置 | Recall@5 | MRR | 拒答准确率 | 平均延迟 |
|---|---|---|---|---|---|
| 1 | hash（字符 n-gram 占位实现） | 0.559 | 0.397 | 0.667 | 7854 ms |
| 2 | nomic-embed-text（英文字模型） | 0.176 | 0.038 | 0.333 | 7615 ms |
| 3 | bge-m3（中文） | 0.794 | 0.676 | 0.000 | 7433 ms |
| 4 | **bge-m3 + 阈值拒答** | **0.794** | **0.676** | **1.000** | **2174 ms** |

四行只改一个变量，完整排查过程见 [`data/experiments.md`](data/experiments.md)。

两个反直觉的发现，值得单独说：

- **换"更先进"的模型不一定变好。** 英文字模型 nomic 换上去后召回腰斩（0.559 → 0.176）。原因不是配置错误，而是它处理中文时向量挤在狭窄锥体里，正确项与错误项只差 0.05，259 张卡片里直接被噪声淹没。
- **检索变好，拒答反而崩。** 换 bge-m3 后召回涨到 0.794，拒答准确率却从 0.667 掉到 0.000——原来拒答是靠"检索失败"意外实现的，检索一强，系统对任何问题都能捞出看似相关的条文，于是开始自信地编。因此拒答必须做成**独立机制**，不能寄生于检索质量。

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 基线（零依赖，不用下模型）
uvicorn app.main:app --reload --port 8000

# 生产配置（中文语义检索 + 拒答）
EMBED_PROVIDER=ollama EMBED_MODEL=bge-m3 REFUSE_THRESHOLD=0.53 \
  uvicorn app.main:app --port 8000
```

灌语料 → 提问 → 流式输出：

```bash
curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' \
  -d '{"paths":["data/corpus/民法典.md"],"rebuild":true}'

curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"在小区里被别人的狗咬了该找谁赔","top_k":3}'

curl -N -X POST localhost:8000/query/stream -H 'Content-Type: application/json' \
  -d '{"question":"租的房子漏水房东不管能自己修吗"}'
```

实际返回长这样（`bge-m3` + 阈值 0.53）。第一个问题命中第 1245 条并按原文作答，第二个问题库外，分数 0.476 低于阈值，直接拒答、不调模型：

![demo](docs/demo.png)

接口文档：`http://127.0.0.1:8000/docs`

## 目录

```
.
├── app/
│   ├── config.py      # 全部走环境变量，方便容器化
│   ├── schemas.py     # 接口契约（Pydantic）
│   ├── ingest.py      # 解析 + 切片，chunk id 稳定可引用
│   ├── embedding.py   # hash / Ollama 两种实现，可切换
│   ├── store.py       # 向量库，接口只有 add / search / stats
│   ├── llm.py         # Ollama 客户端，流式 + 非流式
│   ├── pipeline.py    # 检索 → 拼上下文 → 拒答判定 → 生成 → 计费
│   └── main.py        # FastAPI 路由
├── scripts/
│   ├── make_predictions.py      # 批量跑评测集 → predictions.jsonl
│   ├── calibrate_threshold.py   # 标定拒答阈值（看两组分数能否分开）
│   └── html_to_md.py            # 网页正文 → 带标题层级的 Markdown
├── data/
│   ├── corpus/民法典.md          # 语料：全国人大公布文本，无著作权限制
│   ├── golden_civilcode.csv     # 20 条评测集（含标准答案与 gold chunk id）
│   ├── experiments.md           # 四组对照实验与排查记录
│   └── eval_report*.md          # 各配置的评测报告
└── requirements.txt
```

## 评测方法

评测集每条包含：口语化问题、标准答案、必须命中的 `gold_chunk_ids`、难度、题型（fact / compare / multi_hop / negative）。

指标全部自己实现，只依赖标准库，不需要装 ragas：

```bash
# 让服务跑一遍评测集
python scripts/make_predictions.py --golden data/golden_civilcode.csv \
  --out data/predictions.jsonl

# 算指标
python ../eval-starter/run_eval.py --golden data/golden_civilcode.csv \
  --pred data/predictions.jsonl --k 5 --out data/eval_report.md
```

- **Recall@k**：该找到的卡片有多少落在前 k 张。检索不到，后面全废，所以它是第一指标
- **MRR**：正确卡片排第几的倒数均值，专门惩罚"找到了但排太后"
- **拒答准确率**：库里没有的题，能否老实说"没有相关信息"

## 拒答机制

`REFUSE_THRESHOLD` 设定后，top1 相似度低于该值就直接返回"文档中没有相关信息"，不调模型。

阈值不靠猜，用脚本按分数分布标定：

```bash
EMBED_PROVIDER=ollama EMBED_MODEL=bge-m3 \
  python scripts/calibrate_threshold.py data/golden_civilcode.csv
```

实测分布：库里有答案的 17 条落在 **0.538–0.716**，库里没有的 3 条落在 **0.480–0.523**，两组完全可分，取中点 0.53。

**这个值绑定模型和数据分布，不可跨模型复用。** 换成 hash（分数整体 0.3–0.5）会导致全部误拒。生产环境还应在阈值之外加一层相关性判定或引用校验——详见 `experiments.md` 实验 4 的"脆弱之处"一节。

## 关键设计决定

- **chunk id 不依赖切片参数**：`doc#s{标题序号}-c{段内序号}`。调 `CHUNK_SIZE` 时编号不变，评测集的 gold 不会集体失效。
- **索引带 embed_version**：版本不符时拒绝加载并提示重建，避免新旧向量混用——这类错误不会报错，只会让结果变成噪声。
- **默认 hash 实现**：零依赖即可跑通全链路、CI 不依赖网络。它同时也是"字面匹配"的对照组。
- **暴力检索而非向量库**：259 张卡片用纯 Python 足够，过早引入 Milvus 只会拖慢迭代。换库时只需改 `store.py`。
- **LLM 不可用时退化为抽取式**，响应里的 `mode` 字段会标记 `llm` / `extractive` / `refused`。

## 已知短板

| 短板 | 计划 |
|---|---|
| 切片按固定字数，一条法条和相邻条文常挤在同一张卡 | 按法条边界切分 |
| 无混合检索、无 rerank，导致"语义近但错"的 case（如把"养子女"当成"未成年子女"） | BM25 混检 + bge-reranker |
| 阈值由 20 条样本标定，边界样本只差 0.015 | 扩到 200 条以上重新标定 |
| llama3.2 中文生成能力弱，答案语句偶有生硬 | 换 qwen2.5 |
| embedding 逐条调用，未批量化 | 批量接口 |
| 无缓存、无 model routing、无可观测（Langfuse） | 后续迭代 |

## 踩坑记录

### hash() 让索引和查询不在同一个空间

**现象**：问「人为损坏能免费保修吗」，正确答案排第 4、相似度 0.0199；排第 1 的是根本不提人为损坏的"整机保修"条款，0.1188。答案碰巧对，排序全错。

**定位**：同一问题，用磁盘上的旧向量算 → 正确项排第 4；用当前进程重新编码正文再算 → 正确项 0.5534，第 1。**差 27 倍。**

**根因**：用了 Python 内置 `hash()`，它对字符串**每个进程加盐不同**（`PYTHONHASHSEED` 随机）。建索引的进程和提供查询的进程不是同一个，token→桶映射完全不一样，向量空间错位。

**修复**：改用 `hashlib.blake2b` 稳定哈希；索引写入 `embed_version`，启动时版本不符即丢弃并提示重建。

**同类事故**：换了 embedding 模型但没重建索引，症状一模一样。任何"向量生成方式变了"，索引必须重建。

### 更深的教训

这个问题评测没抓到，因为当时语料只有 6 张卡片、`top_k=5`——**top5 几乎等于全库**，Recall@5 必然是 1.000。

**小语料上的满分是假象。评测集的规模必须大到"检索真的会漏"，指标才有意义。**