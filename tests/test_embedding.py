"""Embedding 测试。

守的是 2026-12-02 那次真实事故：内置 hash() 对 str 每个进程加盐不同，
建索引的进程和查询的进程算出两套向量空间，同一个问题正确条文从第 1 掉到第 4。
单进程测试抓不到它，必须开子进程。
"""

import os
import subprocess
import sys
from pathlib import Path

from app.embedding import HashEmbedder, _bucket

ROOT = Path(__file__).resolve().parent.parent

# 子进程里显式固定 provider，避免被当前 shell 的环境变量带跑
CHILD = (
    "import sys; sys.path.insert(0, {root!r});"
    "from app.embedding import HashEmbedder;"
    "print(HashEmbedder(512).embed('抵押权 善意取得 诉讼时效'))"
)


def test_跨进程向量一致():
    """同一段文字，两个独立进程必须得到同一个向量。

    这是 hash() 加盐 bug 的回归测试：
    把 _bucket 改回内置 hash() 后，这条会红。
    """
    env = dict(os.environ, PYTHONHASHSEED="random", EMBED_PROVIDER="hash", EMBED_DIM="512")
    code = CHILD.format(root=str(ROOT))
    outs = set()
    for _ in range(2):  # 两个不同进程
        outs.add(
            subprocess.check_output(
                [sys.executable, "-c", code],
                env=env,
                stderr=subprocess.DEVNULL,
                cwd=str(ROOT),
            ).decode().strip()
        )
    assert len(outs) == 1, "两个进程算出了不同的向量——哈希不稳定，索引和查询会错位"


def test_哈希桶落在维度范围内():
    assert 0 <= _bucket("抵押权", 512) < 512
    assert 0 <= _bucket("", 128) < 128  # 空串也不能越界


def test_向量已归一化():
    vec = HashEmbedder(512).embed("饲养的动物造成他人损害的")
    norm = sum(x * x for x in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-6, "未归一化会让相似度变成点积尺度，阈值不可比"