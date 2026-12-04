"""向量库测试：幂等写入、版本校验、检索排序。"""

import json

import pytest

from app.ingest import Chunk
from app.store import VectorStore


def _chunks():
    return [
        Chunk(chunk_id="doc#s0-c0", doc="doc", text="饲养的动物造成他人损害的，由饲养人承担责任"),
        Chunk(chunk_id="doc#s0-c1", doc="doc", text="租赁物需要维修的，承租人可以请求出租人维修"),
    ]


def _vecs():
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def test_重复写入不产生重复条目(tmp_path):
    """幂等：同一份文件灌两次，卡片数不能翻倍。

    为什么重要：/ingest 会被反复调用（改完语料重灌），
    如果每次都追加，检索结果里会出现大量重复卡片，Recall 会被稀释。
    """
    store = VectorStore(path=tmp_path / "index.json")
    assert store.add(_chunks(), _vecs()) == 2
    assert store.add(_chunks(), _vecs()) == 0  # 第二次一条都不新增
    assert store.size == 2


def test_检索按相似度降序(tmp_path):
    store = VectorStore(path=tmp_path / "index.json")
    store.add(_chunks(), _vecs())
    hits = store.search([0.9, 0.1, 0.0], k=2)
    assert hits[0].chunk_id == "doc#s0-c0"
    assert hits[0].score >= hits[1].score


def test_版本不匹配时拒绝加载旧索引(tmp_path):
    """索引里记录的 embed_version 与当前不一致，必须丢弃并返回 False。

    为什么重要：换了 embedding 模型但复用旧索引，检索结果会变成噪声，
    而且**不会抛任何异常**——只能靠这层校验挡住。
    """
    path = tmp_path / "index.json"
    store = VectorStore(path=path)
    store.add(_chunks(), _vecs())
    store.persist()

    # 篡改版本号，模拟"旧的 hash 索引"遇上"新的 bge-m3 进程"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["embed_version"] = "hash-512-v1-过期版本"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    fresh = VectorStore(path=path)
    assert fresh.load() is False
    assert fresh.size == 0, "版本不符却把旧向量load进来了——这就是事故现场"


def test_版本一致时正常加载(tmp_path):
    path = tmp_path / "index.json"
    store = VectorStore(path=path)
    store.add(_chunks(), _vecs())
    store.persist()

    fresh = VectorStore(path=path)
    assert fresh.load() is True
    assert fresh.size == 2
    assert fresh.get("doc#s0-c1").startswith("租赁物")


def test_不存在的chunk返回None(tmp_path):
    store = VectorStore(path=tmp_path / "index.json")
    assert store.get("doc#不存在") is None