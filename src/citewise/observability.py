"""Opt-in LangSmith/Langfuse tracing callbacks and per-node latency/token logging."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from citewise.config import Settings, get_settings

logger = logging.getLogger(__name__)


class NodeTelemetryCallback(BaseCallbackHandler):
    """Records per-node wall-clock latency (ms) and LLM token usage without logging text."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._node_starts: dict[UUID, tuple[str, float]] = {}
        self.node_timings_ms: list[dict[str, Any]] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        node_name = str((metadata or {}).get("langgraph_node") or "")
        if node_name:
            with self._lock:
                self._node_starts[run_id] = (node_name, time.perf_counter())

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        with self._lock:
            started = self._node_starts.pop(run_id, None)
        if started is None:
            return
        node_name, t0 = started
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        entry = {"node": node_name, "latency_ms": elapsed_ms}
        with self._lock:
            self.node_timings_ms.append(entry)
        logger.info("node_complete node=%s latency_ms=%.2f", node_name, elapsed_ms)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        with self._lock:
            started = self._node_starts.pop(run_id, None)
        if started is not None:
            node_name, t0 = started
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning(
                "node_error node=%s latency_ms=%.2f error_type=%s",
                node_name,
                elapsed_ms,
                type(error).__name__,
            )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        in_tok = 0
        out_tok = 0
        tot_tok = 0

        llm_out = response.llm_output or {}
        usage = llm_out.get("token_usage") or llm_out.get("usage_metadata") or {}
        if isinstance(usage, dict):
            in_tok += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            out_tok += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            tot_tok += int(usage.get("total_tokens") or 0)

        if tot_tok == 0 and in_tok == 0 and out_tok == 0:
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    meta = getattr(msg, "usage_metadata", None)
                    if isinstance(meta, dict):
                        in_tok += int(meta.get("input_tokens") or 0)
                        out_tok += int(meta.get("output_tokens") or 0)
                        tot_tok += int(meta.get("total_tokens") or 0)

        if tot_tok == 0 and (in_tok or out_tok):
            tot_tok = in_tok + out_tok

        if in_tok or out_tok or tot_tok:
            with self._lock:
                self.input_tokens += in_tok
                self.output_tokens += out_tok
                self.total_tokens += tot_tok
            logger.info(
                "llm_usage input_tokens=%d output_tokens=%d total_tokens=%d",
                in_tok,
                out_tok,
                tot_tok,
            )

    def summary(self) -> dict[str, Any]:
        """Return safe aggregate latency and token usage metadata."""
        with self._lock:
            return {
                "node_timings_ms": list(self.node_timings_ms),
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
            }


def build_tracing_callbacks(
    settings: Settings | None = None,
    *,
    include_telemetry: bool = True,
) -> tuple[list[BaseCallbackHandler], NodeTelemetryCallback | None]:
    """Build LangChain callbacks for telemetry and opt-in LangSmith/Langfuse tracing.

    External tracing is strictly disabled unless ``settings.tracing_enabled`` is ``True``.
    """
    s = settings or get_settings()
    callbacks: list[BaseCallbackHandler] = []
    telemetry: NodeTelemetryCallback | None = None
    if include_telemetry:
        telemetry = NodeTelemetryCallback()
        callbacks.append(telemetry)

    if not s.tracing_enabled:
        return callbacks, telemetry

    provider = s.tracing_provider.lower()
    if provider == "langsmith":
        if not s.langsmith_api_key.strip():
            logger.warning("TRACING_ENABLED=true (langsmith) but LANGSMITH_API_KEY is empty.")
            return callbacks, telemetry
        try:
            from langchain_core.tracers import LangChainTracer
            from langsmith import Client as LangSmithClient

            ls_client = LangSmithClient(api_key=s.langsmith_api_key)
            callbacks.append(LangChainTracer(project_name=s.langsmith_project, client=ls_client))
        except Exception as exc:
            logger.warning("Could not initialize LangSmith tracer: %s", exc)
    elif provider == "langfuse":
        if not (s.langfuse_public_key.strip() and s.langfuse_secret_key.strip()):
            logger.warning("TRACING_ENABLED=true (langfuse) but Langfuse keys are empty.")
            return callbacks, telemetry
        try:
            from langfuse.langchain import CallbackHandler as LangfuseHandler  # type: ignore[import-not-found]

            kwargs: dict[str, Any] = {
                "public_key": s.langfuse_public_key,
                "secret_key": s.langfuse_secret_key,
            }
            if s.langfuse_host.strip():
                kwargs["host"] = s.langfuse_host.strip()
            callbacks.append(LangfuseHandler(**kwargs))
        except Exception as exc:
            logger.warning("Could not initialize Langfuse tracer: %s", exc)
    elif provider != "none":
        logger.warning("Unknown tracing_provider=%r; external tracing skipped.", provider)

    return callbacks, telemetry
