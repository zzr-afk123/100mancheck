"""对话服务：把知识库、会话、改写、生成串成"一次问答"。

为什么单独一层而不是塞进 API：
- 阶段 D 的 FastAPI、CLI 演示脚本、阶段 F 的评测脚本都需要"给问题拿答案"，
  但都不该关心 HTTP 或 SSE；
- 会话写入、日志落盘、usage 汇总这些"每次问答都要做"的副作用集中在这里，
  避免在路由里散落。

日志口径：写进 ``logs/qa.jsonl`` 的字段是固定的（问题、改写、召回 ID、耗时、
是否拒答、token 用量）。**不记录完整答案正文**，避免把制度原文与用户问题
长期堆积在日志里。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from .config import Settings, get_settings
from .departments import DepartmentDirectory
from .generation.answerer import Answerer, AnswerResult
from .generation.cache import AnswerCache
from .generation.citation import Citation
from .generation.rewriter import QueryRewriter
from .insights.live import LiveTracker
from .kb import KnowledgeBase
from .llm import LLMClient, get_llm
from .logging_setup import get_logger, log_qa
from .session.store import HistoryTurn, SessionManager

logger = get_logger("chat")


@dataclass
class ChatReply:
    """对外的一轮问答结果。"""

    session_id: str
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    rewritten_query: str = ""
    extra_queries: list[str] = field(default_factory=list)
    closest_docs: list[dict[str, object]] = field(default_factory=list)
    #: 命中的相关部门（含联系方式），前端渲染成卡片；不进入 answer 正文
    contacts: list[dict[str, object]] = field(default_factory=list)
    latency_ms: float = 0.0
    usage_prompt: int = 0
    usage_completion: int = 0
    #: 是否命中答案缓存（同一个问题、同一个索引状态下的重复提问）
    cached: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "question": self.question,
            "answer": self.answer,
            "citations": [citation.to_dict() for citation in self.citations],
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "rewritten_query": self.rewritten_query,
            "extra_queries": self.extra_queries,
            "closest_docs": self.closest_docs,
            "contacts": self.contacts,
            "latency_ms": round(self.latency_ms, 1),
            "usage": {"prompt_tokens": self.usage_prompt, "completion_tokens": self.usage_completion},
            "cached": self.cached,
        }


@dataclass
class CachedAnswer:
    """进缓存的最小答案快照（同步与流式两条路径统一成这一种）。"""

    answer: str
    refused: bool = False
    refusal_reason: str | None = None
    citations: list[Citation] = field(default_factory=list)
    contacts: list[dict[str, object]] = field(default_factory=list)
    closest_docs: list[dict[str, object]] = field(default_factory=list)
    rewritten_query: str = ""
    extra_queries: list[str] = field(default_factory=list)
    usage_prompt: int = 0
    usage_completion: int = 0
    best_score: float = 0.0
    retrieved: list[dict[str, object]] = field(default_factory=list)


_CITATION_FIELDS = ("index", "doc_id", "doc_name", "section_path", "page", "chunk_id", "quote",
                    "file_version", "doc_type")


def _citation_fields(item: dict[str, object]) -> dict[str, object]:
    """从 to_dict 的输出里挑出 Citation 构造参数（多余字段忽略）。"""
    return {key: item[key] for key in _CITATION_FIELDS if key in item}


class ChatService:
    """问答门面。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        kb: KnowledgeBase | None = None,
        llm: LLMClient | None = None,
        sessions: SessionManager | None = None,
        live: LiveTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.kb = kb or KnowledgeBase(self.settings)
        self.llm = llm or get_llm(self.settings)
        self.sessions = sessions or SessionManager.from_settings(self.settings, self.llm)
        # 运维台的"此刻"数字：在线人数、正在生成的回答、最近的耗时
        self.live = live or LiveTracker()
        self.rewriter = QueryRewriter(self.settings, self.llm)
        self.departments = DepartmentDirectory.from_settings(self.settings)
        self.answerer = Answerer(self.settings, self.kb.retriever, self.llm, self.rewriter)
        # 答案缓存：现场演示时几十个人问同样几个问题，命中缓存可毫秒返回
        gen = self.settings.generation
        self.cache = (
            AnswerCache(max_entries=gen.cache_max_entries, ttl_seconds=gen.cache_ttl_seconds)
            if gen.cache_answers
            else None
        )
        if self.cache is not None:
            def _drop_cache(report: object) -> None:
                """只有真的增删改了文档才清缓存。

                定时同步默认 60 秒一次，绝大多数是"没变化"的空转；
                每次都清空的话，现场演示的缓存会被周期性打掉。
                """
                changed = sum(
                    int(getattr(report, name, 0) or 0)
                    for name in ("added", "modified", "removed")
                )
                if changed:
                    dropped = self.cache.clear()  # type: ignore[union-attr]
                    logger.info("知识库有 %d 处变化，答案缓存已清空（%d 条）", changed, dropped)

            self.kb.on_sync_done(_drop_cache)

    # ---- 同步问答 ----
    def chat(
        self,
        session_id: str,
        question: str,
        *,
        threshold: float | None = None,
        owner: str | None = None,
    ) -> ChatReply:
        """一问一答（阻塞）。``owner`` 非空时会话按用户隔离。"""
        started = time.perf_counter()
        key = self._session_key(session_id, owner)
        history = self.sessions.history_text(key)
        cache_key = self._cache_key(question, threshold) if (self.cache and not history) else None

        if cache_key:
            cached = self.cache.get(cache_key)
            if cached is not None:
                latency_ms = (time.perf_counter() - started) * 1000
                self.sessions.record(
                    key,
                    HistoryTurn(
                        question=question,
                        answer=cached.answer,
                        rewritten_query=cached.rewritten_query,
                        refused=cached.refused,
                    ),
                )
                self._log(key, cached, latency_ms, cached=True)
                logger.info("答案缓存命中：%r（%.1fms）", question[:40], latency_ms)
                return self._reply(session_id, question, cached, latency_ms, cached=True)

        self.live.begin(key)
        try:
            result = self.answerer.answer(question, history_text=history, threshold=threshold)
        except Exception as exc:  # noqa: BLE001 - 记一笔再抛给上层做异常映射
            self.live.record_error(type(exc).__name__, question[:200])
            raise
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            self.live.end(latency_ms=latency_ms)

        self.sessions.record(
            key,
            HistoryTurn(
                question=question,
                answer=result.answer,
                rewritten_query=result.rewritten_query,
                refused=result.refused,
            ),
        )
        self._log(key, result, latency_ms)
        if cache_key and result.refusal_reason != "llm_error":
            self.cache.set(cache_key, self._entry_from_result(result))

        return self._reply(session_id, question, self._entry_from_result(result), latency_ms)

    # ---- 流式问答 ----
    def chat_stream(
        self,
        session_id: str,
        question: str,
        *,
        threshold: float | None = None,
        owner: str | None = None,
    ) -> Iterator[dict[str, object]]:
        """流式问答：原样转发 ``Answerer.stream`` 的事件，并在结束时记录会话与日志。"""
        started = time.perf_counter()
        key = self._session_key(session_id, owner)
        history = self.sessions.history_text(key)
        answer_text = ""
        refused = False
        refusal_reason: str | None = None
        rewritten = ""
        chunk_ids: list[str] = []
        contacts: list[dict[str, object]] = []
        support_rate: float | None = None

        # 命中缓存就直接把整段答案当成"一次 token"发出去，前端逻辑不变
        cache_key = self._cache_key(question, threshold) if (self.cache and not history) else None
        cached_result = self.cache.get(cache_key) if cache_key else None
        if cached_result is not None:
            yield from self._cached_events(question, cached_result)
            return

        self.live.begin(key)
        try:
            done_event: dict[str, object] | None = None
            for event in self.answerer.stream(question, history_text=history, threshold=threshold):
                kind = event.get("type")
                if kind == "meta":
                    rewritten = str(event.get("rewritten_query", ""))
                    chunk_ids = [str(item) for item in event.get("retrieved_ids", [])]
                elif kind in {"done", "retract"}:
                    answer_text = str(event.get("answer", ""))
                    refused = bool(event.get("refused", kind == "retract"))
                    refusal_reason = event.get("refusal_reason") if kind == "done" else event.get("reason")
                    contacts = list(event.get("contacts") or [])
                    claims = event.get("claims")
                    if isinstance(claims, dict):
                        value = claims.get("support_rate")
                        if isinstance(value, (int, float)):
                            support_rate = float(value)
                    if kind == "done":
                        done_event = event
                yield event
            # 只有正常收尾（done）才进缓存；中断或模型异常不缓存
            if cache_key and done_event is not None and refusal_reason != "llm_error":
                self.cache.set(
                    cache_key,
                    self._entry_from_event(done_event, rewritten=rewritten, chunk_ids=chunk_ids),
                )
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            self.live.end(latency_ms=latency_ms)
            if answer_text:
                self.sessions.record(
                    key,
                    HistoryTurn(
                        question=question,
                        answer=answer_text,
                        rewritten_query=rewritten,
                        refused=refused,
                    ),
                )
                log_qa(
                    {
                        "session_id": key,
                        "question": question,
                        "rewritten_query": rewritten,
                        "retrieved_ids": chunk_ids,
                        "latency_ms": round(latency_ms, 1),
                        "refused": refused,
                        "refusal_reason": refusal_reason,
                        "departments": [str(item.get("id")) for item in contacts],
                        "claims_support": support_rate,
                        "stream": True,
                    }
                )

    # ---- 辅助 ----
    @staticmethod
    def _cache_key(question: str, threshold: float | None) -> str:
        return AnswerCache.key(question, threshold)

    @staticmethod
    def _entry_from_result(result: AnswerResult) -> "CachedAnswer":
        return CachedAnswer(
            answer=result.answer,
            refused=result.refused,
            refusal_reason=result.refusal_reason,
            citations=list(result.citations),
            contacts=list(result.contacts),
            closest_docs=list(result.closest_docs),
            rewritten_query=result.rewritten_query,
            extra_queries=list(result.extra_queries),
            usage_prompt=result.usage.prompt_tokens,
            usage_completion=result.usage.completion_tokens,
            best_score=float(result.best_score or 0.0),
            retrieved=list(result.retrieved),
        )

    @staticmethod
    def _entry_from_event(
        event: dict[str, object],
        *,
        rewritten: str = "",
        chunk_ids: list[str] | None = None,
    ) -> "CachedAnswer":
        """流式 done 帧 → 缓存条目（流式路径不产出 AnswerResult）。"""
        citations = [Citation(**_citation_fields(item)) for item in (event.get("citations") or [])]
        usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        return CachedAnswer(
            answer=str(event.get("answer", "")),
            refused=bool(event.get("refused", False)),
            refusal_reason=event.get("refusal_reason"),  # type: ignore[arg-type]
            citations=citations,
            contacts=list(event.get("contacts") or []),
            closest_docs=list(event.get("closest_docs") or []),
            rewritten_query=rewritten,
            extra_queries=[],
            usage_prompt=int(usage.get("prompt_tokens") or 0),
            usage_completion=int(usage.get("completion_tokens") or 0),
            best_score=0.0,
            retrieved=[],
        )

    @staticmethod
    def _cached_events(question: str, entry: "CachedAnswer"):
        """把缓存条目还原成 meta + token + done 三帧（前端不用改）。"""
        yield {
            "type": "meta",
            "question": question,
            "rewritten_query": entry.rewritten_query or question,
            "extra_queries": list(entry.extra_queries),
            "retrieved_ids": [citation.chunk_id for citation in entry.citations],
            "closest_docs": list(entry.closest_docs),
            "cached": True,
        }
        if entry.answer:
            yield {"type": "token", "text": entry.answer}
        yield {
            "type": "done",
            "answer": entry.answer,
            "refused": entry.refused,
            "refusal_reason": entry.refusal_reason,
            "citations": [citation.to_dict() for citation in entry.citations],
            "contacts": list(entry.contacts),
            "claims": {"support_rate": None},
            "cached": True,
            "latency_ms": 0.0,
            "usage": {"prompt_tokens": entry.usage_prompt, "completion_tokens": entry.usage_completion},
        }

    @staticmethod
    def _reply(
        session_id: str,
        question: str,
        entry: "CachedAnswer",
        latency_ms: float,
        *,
        cached: bool = False,
    ) -> ChatReply:
        """把内部结果翻成对外结构（同步与缓存两条路径共用）。"""
        return ChatReply(
            session_id=session_id,
            question=question,
            answer=entry.answer,
            citations=list(entry.citations),
            refused=entry.refused,
            refusal_reason=entry.refusal_reason,
            rewritten_query=entry.rewritten_query,
            extra_queries=list(entry.extra_queries),
            closest_docs=list(entry.closest_docs),
            contacts=list(entry.contacts),
            latency_ms=latency_ms,
            usage_prompt=entry.usage_prompt,
            usage_completion=entry.usage_completion,
            cached=cached,
        )

    @staticmethod
    def _session_key(session_id: str, owner: str | None) -> str:
        """会话按用户隔离。

        session_id 是浏览器自己生成的，可猜也可被抄走；在服务端拼上登录身份之后，
        同一个人刷新页面仍能续上上下文，换个人拿到同一个 id 也读不到别人的历史。
        """
        return f"{owner}::{session_id}" if owner else session_id

    @staticmethod
    def _log(session_id: str, result: AnswerResult | "CachedAnswer", latency_ms: float,
             *, cached: bool = False) -> None:
        retrieval = getattr(result, "diagnostics", {}).get("retrieval") or {}
        claims = getattr(result, "diagnostics", {}).get("claims") or {}
        prompt_tokens = getattr(result, "usage_prompt", None)
        if prompt_tokens is None:
            prompt_tokens = result.usage.prompt_tokens  # type: ignore[union-attr]
        completion_tokens = getattr(result, "usage_completion", None)
        if completion_tokens is None:
            completion_tokens = result.usage.completion_tokens  # type: ignore[union-attr]
        log_qa(
            {
                "session_id": session_id,
                "question": getattr(result, "question", "") or "",
                "rewritten_query": result.rewritten_query,
                "extra_queries": result.extra_queries,
                "retrieved_ids": [citation.chunk_id for citation in result.citations],
                "latency_ms": round(latency_ms, 1),
                "refused": result.refused,
                "refusal_reason": result.refusal_reason,
                "departments": [str(item.get("id")) for item in result.contacts],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "best_score": retrieval.get("best_score", getattr(result, "best_score", None)),
                "claims_support": claims.get("support_rate"),
                "cached": cached,
            }
        )

    def reset(self, session_id: str, *, owner: str | None = None) -> None:
        """清空某个会话的上下文。"""
        self.sessions.reset(self._session_key(session_id, owner))

    def close(self) -> None:
        """释放底层资源（会话存储、向量库）。"""
        store = self.sessions.store
        close = getattr(store, "close", None)
        if callable(close):
            close()
        self.kb.close()
