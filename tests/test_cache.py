"""答案缓存的单元测试 + 服务层行为测试。

覆盖三件事：
1. 键归一化（同一句话换标点、换大小写、多个空格，应当命中同一条）；
2. TTL 到期与 LRU 淘汰（内存不会无限涨）；
3. 服务层真的省掉了生成：第二次同样问题不调用 LLM，且 ``cached=True``。
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from rag_assistant.chat_service import ChatService
from rag_assistant.config import Settings
from rag_assistant.generation import cache as cache_module
from rag_assistant.generation.cache import AnswerCache
from rag_assistant.kb import KnowledgeBase


def test_key_normalizes_punctuation_case_and_spaces() -> None:
    a = AnswerCache.key("休学最长可以多久？", None)
    b = AnswerCache.key("  休学最长可以多久 ", None)
    c = AnswerCache.key("休学最长可以多久", 0.45)

    assert a == b
    assert a.endswith("|auto")
    assert c.endswith("|0.45")
    assert a != c  # 阈值参与键


def test_get_expires_after_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 100.0}
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: clock["now"])
    store = AnswerCache(ttl_seconds=10.0)
    store.set("k", "v")

    clock["now"] += 5
    assert store.get("k") == "v"

    clock["now"] += 6  # 累计 11 秒，超过 TTL
    assert store.get("k") is None
    assert store.stats().size == 0


def test_lru_evicts_oldest_entry() -> None:
    store = AnswerCache(max_entries=2)
    store.set("a", 1)
    store.set("b", 2)
    store.set("c", 3)  # 挤掉 a

    assert store.get("a") is None
    assert store.get("b") == 2
    assert store.get("c") == 3
    assert store.stats().size == 2


def test_get_returns_deep_copy() -> None:
    store = AnswerCache()
    payload = {"answer": "x", "citations": [{"i": 1}]}
    store.set("k", payload)
    got = store.get("k")
    got["citations"][0]["i"] = 99  # type: ignore[index]

    assert store.get("k")["citations"][0]["i"] == 1  # type: ignore[index]


def test_clear_reports_removed_count() -> None:
    store = AnswerCache()
    store.set("a", 1)
    store.set("b", 2)
    assert store.clear() == 2
    assert store.clear() == 0
    assert store.stats().size == 0


@pytest.fixture()
def service(mock_settings: Settings, sample_raw_dir: Path):
    kb = KnowledgeBase(mock_settings)
    kb.sync()
    chat = ChatService(mock_settings, kb=kb)
    yield chat
    chat.close()


def test_second_identical_question_is_served_from_cache(service: ChatService) -> None:
    first = service.chat("c1", "在读证明在哪里办、多久能拿到", threshold=0.0)
    assert first.cached is False
    assert first.answer

    # 第二次同问：把生成入口换成"一调就爆炸"，命中缓存就不该走到那里
    def boom(*_args, **_kwargs):
        raise AssertionError("命中缓存时不应再调用生成")

    service.answerer.answer = boom  # type: ignore[method-assign]
    second = service.chat("c2", "在读证明在哪里办，多久能拿到？", threshold=0.0)

    assert second.cached is True
    assert second.answer == first.answer
    assert [c.chunk_id for c in second.citations] == [c.chunk_id for c in first.citations]
    assert service.cache.stats().hits >= 1


def test_history_turns_disable_cache(service: ChatService) -> None:
    service.chat("c3", "休学最长可以多久", threshold=0.0)
    # 同会话第二轮：有历史，键被禁用，必须重新走生成
    calls = {"n": 0}
    original = service.answerer.answer

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    service.answerer.answer = counting  # type: ignore[method-assign]
    second = service.chat("c3", "休学最长可以多久", threshold=0.0)

    assert calls["n"] == 1
    assert second.cached is False


def test_stream_hit_emits_done_with_cached_flag(service: ChatService) -> None:
    service.chat("c4", "图书馆周五几点开门", threshold=0.0)

    events = list(service.chat_stream("c5", "图书馆周五几点开门", threshold=0.0))
    kinds = [event.get("type") for event in events]

    assert kinds[0] == "meta"
    assert "token" in kinds
    assert kinds[-1] == "done"
    assert events[-1].get("cached") is True
    assert events[-1].get("answer")


def test_sync_without_changes_keeps_cache(service: ChatService) -> None:
    """定时同步大多没变化，不能把缓存清掉（否则演示时缓存被周期性打掉）。"""
    service.chat("c6", "会议费的报销标准是多少", threshold=0.0)
    before = service.cache.stats().size
    assert before >= 1

    report = service.kb.sync()

    assert (report.added, report.modified, report.removed) == (0, 0, 0)
    assert service.cache.stats().size == before


def test_sync_with_changes_clears_cache(service: ChatService, sample_raw_dir: Path) -> None:
    service.chat("c7", "会议费的报销标准是多少", threshold=0.0)
    assert service.cache.stats().size >= 1

    (sample_raw_dir / "临时补充制度.md").write_text(
        "# 临时补充制度\n\n## 第一条 目的\n\n为验证缓存失效而临时新增的文档。\n",
        encoding="utf-8",
    )
    report = service.kb.sync()

    assert report.added >= 1
    assert service.cache.stats().size == 0
