# RAG Service｜可评测的中文问答系统

一个**能跑、能测、能改**的最小 RAG 服务。用《民法典》全文本做语料，配套 20 条人工标注的评测集，
每一步优化都有对照实验和数字支撑，不是"跑通就行"的 demo。

## 当前效果

语料：《民法典》全文 1260 条 → **259 张卡片**｜评测集：**50 条**（42 条可答、8 条库外）｜生成模型：llama3.2

| # | 配置 | 评测集 | Recall@5 | MRR | 拒答准确率 |
|---|---|---|---|---|---|
| 1 | hash（字符 n-gram 占位实现） | 20 条 | 0.559 | 0.397 | 0.667 |
| 2 | nomic-embed-text（英文字模型） | 20 条 | 0.176 | 0.038 | 0.333 |
| 3 | bge-m3（中文） | 20 条 | 0.794 | 0.676 | 0.000 |
| 4 | bge-m3 + 阈值拒答 0.53 | 20 条 | 0.794 | 0.676 | 1.000 |
| 5 | **bge-m3 + 阈值拒答 0.53** | **50 条** | **0.774** | **0.640** | **0.625** |

每组只改一个变量，完整排查过程见 [`data/experiments.md`](data/experiments.md)。

三个反直觉的发现，值得单独说：

- **换"更先进"的模型不一定变好。** 英文字模型 nomic 换上去后召回腰斩（0.559 → 0.176）。原因不是配置错误，而是它处理中文时向量挤在狭窄锥体里，正确项与错误项只差 0.05，259 张卡片里直接被噪声淹没。
- **检索变好，拒答反而崩。** 换 bge-m3 后召回涨到 0.794，拒答准确率却从 0.667 掉到 0.000——原来拒答是靠"检索失败"意外实现的，检索一强，系统对任何问题都能捞出看似相关的条文，于是开始自信地编。拒答必须做成**独立机制**。
- **评测集一扩大，阈值就撑不住。** 20 条时"有答案"最低 0.538、"没答案"最高 0.523，看着完全可分；扩到 50 条后两组出现 **0.532–0.599 的重叠区**，单一阈值必然同时犯错。这三次踩坑指向同一条：**小样本上的漂亮数字是假象，而且不会报错。**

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

## 测试

```bash
pip install -r requirements-dev.txt
pytest
```

15 个测试，全部本地跑、不依赖 Ollama 和网络（0.3 秒跑完）。每个测试函数的第一行都注明了它守的是哪个历史事故：

| 文件 | 守什么 |
|---|---|
| `tests/test_ingest.py` | chunk id 不随切片参数漂移；切片不跨小节；同输入结果稳定 |
| `tests/test_embedding.py` | 跨进程向量一致（防 `hash()` 加盐事故复发）；桶不越界；向量已归一化 |
| `tests/test_store.py` | 重复 ingest 幂等；版本不符拒绝加载旧索引；检索按分数降序 |
| `tests/test_pipeline.py` | 低于阈值拒答且**不调用模型**；LLM 挂了退化为抽取式；阈值 0 时关闭 |

这些测试做过**变异验证**——不是「写了就算」，而是把代码改坏看它会不会红：

- 把 `blake2b` 换回内置 `hash()` → `test_跨进程向量一致` 失败
- 删掉 `embed_version` 校验 → `test_版本不匹配时拒绝加载旧索引` 失败

两条都成功拦截，还原后全绿。

## 拒答机制

`REFUSE_THRESHOLD` 设定后，top1 相似度低于该值就直接返回"文档中没有相关信息"，不调模型。

阈值不靠猜，用脚本按分数分布标定：

```bash
EMBED_PROVIDER=ollama EMBED_MODEL=bge-m3 \
  python scripts/calibrate_threshold.py data/golden_civilcode.csv
```

实测分布（50 条）：有答案的 42 条落在 **0.532–0.716**，库里没有的 8 条落在 **0.470–0.599**，两组**在 0.532–0.599 区间重叠**。

重叠意味着单一阈值做不到两全，只能选边：

| 阈值 | 漏拒（负例被答） | 误拒（正例被拒） | 拒答准确率 |
|---|---|---|---|
| 0.53 | 3 | 0 | 0.625 |
| 0.55 | 1 | 5 | 0.875 |
| 0.60 | 0 | 14 | 1.000 |

本项目取 **0.53**：宁可漏拒 3 条，也不误拒 14 条。误拒是用户立刻能感知的伤害，漏拒至少还有检索到的条文托底。

分数最高的漏网负例是「小区物业费一平米收多少钱」（0.599）——民法典确实有大量物业服务条款，语义极近，只是没规定价格。**「相关」和「可答」是两件事，向量只衡量前者**，这层判定需要在阈值之外再加一个小模型（见 W2 计划）。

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
| 阈值在 50 条集上存在 0.532–0.599 重叠区，仍靠单一分数判定 | 加 LLM 相关性判定作为第二层 |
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