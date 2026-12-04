"""Pipeline 测试：拒答短路、LLM 降级。

这两个分支都是「防御性逻辑」，平时看不见、坏了也不报警，
只能靠测试确认它还在。
"""

import dataclasses

import pytest

from app import pipeline
from app.config import settings
from app.store import Hit


class FakeEmbedder:
    dim = 3

    def embed(self, text):
        return [1.0, 0.0, 0.0]


class FakeStore:
    def __init__(self, score):
        self.score = score
        self.calls = 0

    def search(self, vec, k=5):
        self.calls += 1
        return [
            Hit(chunk_id="doc#s1-c0", doc="doc", text="第一百二十四条 饲养的动物造成他人损害的", score=self.score),
            Hit(chunk_id="doc#s1-c1", doc="doc", text="无关条文", score=self.score - 0.1),
        ]


class FakeClient:
    model = "fake-model"

    def __init__(self, reply="引用条文作答", raise_error=False):
        self.reply = reply
        self.raise_error = raise_error
        self.called = 0

    def chat(self, messages):
        self.called += 1
        if self.raise_error:
            raise RuntimeError("ollama 连接失败")
        return self.reply


@pytest.fixture
def patched(monkeypatch):
    """统一替换掉外部依赖：embedding / 向量库 / LLM 全部用假的，测试不碰网络。"""

    def apply(score, threshold, client):
        monkeypatch.setattr(pipeline, "get_embedder", lambda: FakeEmbedder())
        monkeypatch.setattr(pipeline, "store", FakeStore(score))
        monkeypatch.setattr(pipeline, "client", client)
        monkeypatch.setattr(pipeline, "settings", dataclasses.replace(settings, refuse_threshold=threshold))
        return pipeline.store

    return apply


def test_低于阈值直接拒答且不调用模型(patched):
    """top1 分数低于阈值时：判为 refused，且**一次都不能调用 LLM**。

    为什么重要：拒答的全部意义是「不让模型有机会编」。
    如果这里还是调了模型，只是把答案丢掉，那既浪费 4 秒又没防住风险。
    """
    client = FakeClient()
    patched(score=0.42, threshold=0.53, client=client)

    resp = pipeline.answer("小区物业费多少钱")

    assert resp.refused is True
    assert resp.mode == "refused"
    assert resp.answer == "文档中没有相关信息"
    assert client.called == 0, "低于阈值却调用了模型"
    assert resp.usage.prompt_tokens == 0 and resp.usage.cost_cny == 0.0


def test_高于阈值正常走模型(patched):
    client = FakeClient(reply="由饲养人承担责任")
    patched(score=0.68, threshold=0.53, client=client)

    resp = pipeline.answer("被狗咬了找谁赔")

    assert resp.refused is False
    assert resp.mode == "llm"
    assert client.called == 1
    assert resp.top_score == 0.68


def test_模型不可用时退化为抽取式(patched):
    """LLM 挂了不能 500：退化成「摘录原文 + 标来源」，评测脚本才跑得完。

    为什么重要：这类降级只在模型真的挂掉时才执行，
    平时测不到；等 W4 上 CI 或换模型时才发现坏了就晚了。
    """
    client = FakeClient(raise_error=True)
    patched(score=0.68, threshold=0.53, client=client)

    resp = pipeline.answer("被狗咬了找谁赔")

    assert resp.refused is False
    assert resp.mode == "extractive", "模型抛异常后没有降级"
    assert resp.answer.strip(), "降级路径返回了空答案"
    assert resp.sources, "降级时也必须带出来源"


def test_阈值设为0时永不拒答(patched):
    """REFUSE_THRESHOLD=0 表示关闭该功能（基线实验用的就是这种配置）。"""
    client = FakeClient()
    patched(score=0.01, threshold=0.0, client=client)

    resp = pipeline.answer("毫无关系的问题")

    assert resp.refused is False
    assert resp.mode == "llm"