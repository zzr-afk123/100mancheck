"""答案缓存：同一个问题、同一个索引状态，答案值得复用。

为什么需要它：
现场演示时几十个人会同时点同样几个推荐问题（"休学最长可以多久"这种），
一次生成要 2–3 秒，排到后面的人要等好几分钟。命中缓存可以毫秒级返回，
而且不改变"每条结论都有出处"的语义——缓存的还是那份带引用的答案。

什么时候失效：
- 索引同步完成（文档变了，答案可能变）——由 ``KnowledgeBase.on_sync_done`` 触发；
- TTL 到期（默认 15 分钟，防止长时间运行后答案陈旧）；
- 进程重启（内存缓存，不做持久化）。

不缓存什么：
- 有历史的多轮问题（答案依赖上下文，同一个问句在不同上下文里答案不同）；
- 生成服务异常（``llm_error``）——那是暂时性故障，缓存住会让错误一直复现。
"""

from __future__ import annotations

import copy
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

_SPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[，。！？、；：,.!?;:]+")


@dataclass(frozen=True)
class CacheStats:
    size: int
    hits: int
    misses: int


class AnswerCache:
    """极简 LRU + TTL 缓存，键是"规范化后的问题 + 阈值"。"""

    def __init__(self, *, max_entries: int = 256, ttl_seconds: float = 900.0) -> None:
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def key(question: str, threshold: float | None) -> str:
        """问题规范化：折叠空白、去掉句末标点、忽略大小写，拼上阈值。

        阈值进键里是因为同一个问题在不同阈值下判定不同（有依据 / 无依据）。
        """
        text = _SPACE.sub(" ", (question or "").strip())
        text = _PUNCT.sub("", text).lower()
        limit = "auto" if threshold is None else f"{float(threshold):.2f}"
        return f"{text}|{limit}"

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                self._misses += 1
                return None
            stored_at, value = item
            if now - stored_at > self.ttl_seconds:
                self._items.pop(key, None)
                self._misses += 1
                return None
            self._items.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(value)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._items[key] = (time.monotonic(), copy.deepcopy(value))
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> int:
        """清空并返回被清掉的条数（同步完成后调用）。"""
        with self._lock:
            dropped = len(self._items)
            self._items.clear()
            return dropped

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(size=len(self._items), hits=self._hits, misses=self._misses)
