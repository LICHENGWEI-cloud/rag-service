"""切片测试。

守的是：评测集里 50 条 gold 全挂在 chunk_id 上（如 `民法典#s71-c0`），
一旦切片逻辑变了却让编号含义漂移，评测集就集体失效、而且不会报错。
"""

from app.ingest import chunk_markdown

DOC = """# 第一编 总则

## 第一章 基本规定

第一条 为了保护民事主体的合法权益，制定本法。

第二条 民法调整平等主体的自然人、法人和非法人组织之间的人身关系和财产关系。

## 第二章 自然人

第十三条 自然人从出生时起到死亡时止，具有民事权利能力。
"""


def test_chunk_id_不随切片参数变化():
    """同一份文档，换 CHUNK_SIZE 后编号仍是 doc#s{标题}-c{序号}。

    为什么重要：W2 会把切片从「按字数」改成「按法条边界」，
    改完卡片数会从 259 涨到上千，但编号规则必须不动，否则 gold 全部作废。
    """
    small = chunk_markdown(DOC, "测试.md", size=40, overlap=5)
    large = chunk_markdown(DOC, "测试.md", size=600, overlap=100)

    def shape(chunks):
        return [(c.chunk_id.split("-c")[0], len(c.text) > 0) for c in chunks]

    # 标题层级结构一致：都覆盖到 s1/s2/s3 三个小节
    assert {s for s, _ in shape(small)} == {s for s, _ in shape(large)}
    # 编号格式始终是 文档名#s数字-c数字
    for c in small + large:
        head, _, tail = c.chunk_id.partition("#s")
        assert head == "测试"
        sec, _, idx = tail.partition("-c")
        assert sec.isdigit() and idx.isdigit()


def test_切片不跨标题():
    """一个 chunk 里不能混入别的小节的内容。

    为什么重要：混入会造成「法条串味」——问监护顺序却检索到继承条款。
    这正是目前 259 张卡片的主要短板（见 README 已知短板）。
    """
    chunks = chunk_markdown(DOC, "测试.md", size=600, overlap=100)
    by_id = {c.chunk_id: c.text for c in chunks}

    # 第十三条 属于「第二章 自然人」，不应出现在第一章的任何卡片里
    for cid, text in by_id.items():
        if "第十三条" in text:
            assert cid.startswith("测试#s3"), f"{cid} 混入了不属于自己小节的法条"


def test_同一输入切片结果稳定():
    """重复切同一段文本，结果必须一模一样（可复现性）。"""
    a = [(c.chunk_id, c.text) for c in chunk_markdown(DOC, "测试.md")]
    b = [(c.chunk_id, c.text) for c in chunk_markdown(DOC, "测试.md")]
    assert a == b