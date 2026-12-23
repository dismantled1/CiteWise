"""Main chat interface component with progress steps, citation chips, trace, and feedback."""

from __future__ import annotations

import uuid
from typing import Any
from urllib.parse import quote, urlparse

import streamlit as st

from citewise.cache import SessionAnswerCache
from citewise.config import Settings
from citewise.feedback import FeedbackStore
from citewise.graph.builder import stream_graph_events
from citewise.ingestion.uploads import escape_markdown_text
from citewise.schemas import AnswerResult, Citation, confidence_label

from .api_client import CiteWiseAPIClient, CiteWiseAPIError
from .resources import ConfigurationError, format_chunk_count, resolve_compiled_graph


def _safe_http_url(url: str | None) -> str | None:
    """Allow only well-formed http/https URLs and encode markdown-breaking characters."""
    if not url:
        return None
    raw = url.strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return quote(raw, safe=":/?#@!$&'*+,;=-._~%")


def _escape_md_label(text: str) -> str:
    """Escape Markdown link-label metacharacters in untrusted URLs or titles."""
    escaped = text
    for ch in ("\\", "[", "]", "(", ")"):
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


def _format_citation_chip_label(index: int, cit: Citation) -> str:
    """Create a concise human-readable label for a citation chip."""
    loc_parts: list[str] = []
    if cit.table_name:
        loc_parts.append(f"table {cit.table_name}")
    elif cit.sheet:
        loc_parts.append(f"sheet {cit.sheet}")
    elif cit.page is not None:
        loc_parts.append(f"page {cit.page}")
    loc_str = f" · {', '.join(loc_parts)}" if loc_parts else ""
    return f"[{index}] {cit.source_file}{loc_str}"


def _render_document_citations(doc_citations: list[Citation]) -> None:
    """Render expandable citation chips for document and tabular sources."""
    if not doc_citations:
        return
    st.caption("Sources & Citations")
    for idx, cit in enumerate(doc_citations, start=1):
        label = _format_citation_chip_label(idx, cit)
        with st.expander(label, expanded=False):
            meta_line = f"**File:** `{cit.source_file}`"
            if cit.page is not None:
                meta_line += f" · **Page:** `{cit.page}`"
            if cit.sheet:
                meta_line += f" · **Sheet:** `{cit.sheet}`"
            if cit.table_name:
                meta_line += f" · **Table:** `{cit.table_name}`"
            st.markdown(meta_line)

            if cit.columns_used:
                cols_fmt = ", ".join(f"`{c}`" for c in cit.columns_used)
                st.markdown(f"**Columns used:** {cols_fmt}")
            if cit.sql:
                st.code(cit.sql, language="sql")

            exact_text = cit.chunk_text or cit.snippet
            st.text(exact_text)


def _render_web_citations(web_citations: list[Citation], used_web: bool) -> None:
    """Render web fallback warning banner and clearly labelled web sources."""
    if not (used_web or web_citations):
        return
    st.warning("Not found in your documents; this answer uses web results.")
    if not web_citations:
        return
    st.caption("Web Sources (External)")
    for idx, cit in enumerate(web_citations, start=1):
        label = f"[{idx}] Web · {cit.source_file}"
        with st.expander(label, expanded=False):
            if cit.url:
                safe_url = _safe_http_url(cit.url)
                if safe_url:
                    escaped_label = _escape_md_label(cit.url)
                    st.markdown(f"**URL:** [{escaped_label}]({safe_url})")
                else:
                    st.text(f"URL: {cit.url}")
            st.text(cit.chunk_text or cit.snippet)


def _render_how_answered_expander(result: AnswerResult) -> None:
    """Render 'How CiteWise answered' provenance and telemetry expander."""
    badge = confidence_label(result.confidence)
    badge_icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}[badge]

    with st.expander("How CiteWise answered", expanded=False):
        col1, col2, col3 = st.columns(3)
        col1.metric("Route", result.route or "unknown")
        col2.metric(
            "Chunks (Retrieved / Passed)",
            f"{result.retrieved_count} / {result.passed_count}",
        )
        col3.metric(
            "Retries (Query / Verify)",
            f"{result.retries} / {result.generation_retries}",
        )

        st.markdown(f"**Confidence:** {badge_icon} **{badge}** (`{result.confidence:.2f}`)")
        trace_str = " -> ".join(result.trace) if result.trace else "(none)"
        st.markdown(f"**Trace:** `{trace_str}`")


def _render_feedback_controls(
    *,
    message_id: str,
    thread_id: str,
    question: str,
    result: AnswerResult,
    feedback_store: FeedbackStore | None,
    api_client: CiteWiseAPIClient | None = None,
) -> None:
    """Render Thumbs Up and Thumbs Down buttons backed by SQLite or the FastAPI backend."""
    api_ratings: dict[str, str] = st.session_state.setdefault("api_feedback_ratings", {})
    current_rating: str | None
    if api_client is not None:
        current_rating = api_ratings.get(message_id)
    elif feedback_store is not None:
        existing = feedback_store.get_feedback(message_id)
        current_rating = existing.rating if existing else None
    else:
        current_rating = None

    c1, c2, c3 = st.columns([1, 1, 6])
    up_label = "👍 Helpful" if current_rating == "up" else "👍"
    down_label = "👎 Not helpful" if current_rating == "down" else "👎"

    def _persist(rating: str) -> None:
        if rating not in ("up", "down"):
            return
        if api_client is not None:
            try:
                api_client.save_feedback(
                    message_id=message_id,
                    thread_id=thread_id,
                    question=question,
                    answer=result.answer,
                    trace=result.trace,
                    rating=rating,  # type: ignore[arg-type]
                )
                api_ratings[message_id] = rating
                st.rerun()
            except CiteWiseAPIError as exc:
                st.error(f"Could not save feedback: {exc}")
        elif feedback_store is not None:
            feedback_store.save_feedback(
                message_id=message_id,
                thread_id=thread_id,
                question=question,
                answer=result.answer,
                trace=result.trace,
                rating=rating,  # type: ignore[arg-type]
            )
            st.rerun()

    if c1.button(
        up_label,
        key=f"fb_up_{message_id}",
        type="primary" if current_rating == "up" else "secondary",
        help="Mark this answer helpful",
    ):
        _persist("up")

    if c2.button(
        down_label,
        key=f"fb_down_{message_id}",
        type="primary" if current_rating == "down" else "secondary",
        help="Mark this answer unhelpful",
    ):
        _persist("down")

    if current_rating:
        c3.caption(f"Saved feedback: `{current_rating}`")


def render_assistant_extras(
    *,
    message_id: str,
    thread_id: str,
    question: str,
    result: AnswerResult,
    feedback_store: FeedbackStore | None = None,
    api_client: CiteWiseAPIClient | None = None,
) -> None:
    """Render citations, web source banner, trace expander, and feedback controls."""
    doc_citations = [c for c in result.citations if not c.is_web]
    web_citations = [c for c in result.citations if c.is_web]

    _render_document_citations(doc_citations)
    _render_web_citations(web_citations, result.used_web)
    _render_how_answered_expander(result)
    _render_feedback_controls(
        message_id=message_id,
        thread_id=thread_id,
        question=question,
        result=result,
        feedback_store=feedback_store,
        api_client=api_client,
    )


def render_upload_insights() -> None:
    """Display summary and 3 clickable starter questions for uploaded documents."""
    insights: list[dict[str, Any]] = st.session_state.get("upload_insights", [])
    if not insights:
        return

    with st.expander("Uploaded Document Summaries & Suggested Questions", expanded=True):
        for idx, item in enumerate(insights):
            fname = escape_markdown_text(
                str(item.get("display_name") or item.get("file_name", "Document"))
            )
            chunks = item.get("chunk_count", 0)
            summary = item.get("summary", "")
            questions: list[str] = item.get("suggested_questions", [])

            st.markdown(f"#### {fname} (`{format_chunk_count(int(chunks))}`)")
            if summary:
                st.write(summary)

            if questions:
                st.caption("Suggested questions:")
                cols = st.columns(min(3, len(questions)))
                for q_idx, q_text in enumerate(questions[:3]):
                    if cols[q_idx].button(
                        q_text,
                        key=f"suggest_q_{idx}_{q_idx}",
                        use_container_width=True,
                    ):
                        st.session_state["pending_prompt"] = q_text
                        st.rerun()
            if idx < len(insights) - 1:
                st.divider()


_MAX_CHAT_HISTORY_PAIRS = 20


def _chat_history_pairs(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Extract up to the last 20 (human, assistant) turn pairs from session messages.

    Skips persisted assistant error banners so they are never treated as prior answers.
    """
    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None
    for msg in messages:
        if msg.get("role") == "user":
            pending_user = str(msg.get("content", ""))
        elif msg.get("role") == "assistant" and pending_user is not None:
            if not msg.get("is_error"):
                pairs.append((pending_user, str(msg.get("content", ""))))
            pending_user = None
    return pairs[-_MAX_CHAT_HISTORY_PAIRS:]


def render_chat_area(
    *,
    settings: Settings,
    feedback_store: FeedbackStore | None = None,
    doc_filter_ids: list[str],
    api_client: CiteWiseAPIClient | None = None,
) -> None:
    """Render conversation history, step-by-step progress via st.status, and verified answers."""
    st.title("Ask CiteWise")

    if doc_filter_ids:
        st.info(f"Document filter active: restricting search to {len(doc_filter_ids)} file(s).")

    render_upload_insights()

    thread_id: str = st.session_state.setdefault("thread_id", uuid.uuid4().hex)
    messages: list[dict[str, Any]] = st.session_state.setdefault("messages", [])

    # Render prior messages
    for msg in messages:
        role = msg["role"]
        with st.chat_message(role):
            if role == "assistant" and msg.get("is_error"):
                st.error(msg["content"])
                continue
            st.markdown(msg["content"])
            if role == "assistant" and msg.get("result") is not None:
                render_assistant_extras(
                    message_id=msg["id"],
                    thread_id=thread_id,
                    question=msg.get("question", ""),
                    result=msg["result"],
                    feedback_store=feedback_store,
                    api_client=api_client,
                )

    typed_prompt = st.chat_input("Ask a question about your documents...")
    suggested_prompt = st.session_state.pop("pending_prompt", None)
    prompt = typed_prompt or suggested_prompt

    if not prompt:
        return

    prior_history = _chat_history_pairs(messages)

    with st.chat_message("user"):
        st.markdown(prompt)
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})

    with st.chat_message("assistant"):
        try:
            final_result: AnswerResult | None = None
            answer_cache: SessionAnswerCache = st.session_state.setdefault(
                "session_answer_cache",
                SessionAnswerCache(
                    max_entries=128,
                    ttl_seconds=float(settings.answer_cache_ttl_seconds),
                ),
            )
            cache_key = ""
            if settings.answer_cache_enabled and not prior_history:
                cache_key = SessionAnswerCache.make_key(
                    prompt,
                    thread_id=thread_id,
                    doc_filter=doc_filter_ids,
                    web_fallback=settings.web_fallback_enabled,
                    model_name=settings.llm_model_name,
                    index_version=str(len(st.session_state.get("upload_insights", []))),
                )
                cached_answer = answer_cache.get(cache_key)
                if cached_answer is not None:
                    final_result = cached_answer

            if final_result is None:
                if api_client is not None:
                    model_override = (
                        str(st.session_state.get("api_model_override", "")).strip() or None
                    )
                    events = api_client.ask_stream(
                        prompt,
                        thread_id=thread_id,
                        doc_ids=doc_filter_ids or None,
                        web_fallback=settings.web_fallback_enabled,
                        top_k=settings.top_k_final,
                        model_name=model_override,
                        chat_history=prior_history,
                    )
                else:
                    app = resolve_compiled_graph(settings)
                    events = stream_graph_events(
                        prompt,
                        app=app,
                        chat_history=prior_history,
                        thread_id=thread_id,
                        doc_filter=doc_filter_ids,
                        settings=settings,
                    )

                with st.status("Running CiteWise workflow...", expanded=False) as status:
                    for event_type, payload in events:
                        if event_type == "node":
                            status.write(f"Completed step: `{payload}`")
                        elif event_type == "result":
                            final_result = payload
                    status.update(label="Answer ready", state="complete")

                if cache_key and final_result is not None and final_result.confidence > 0.0:
                    answer_cache.put(cache_key, final_result)

            if final_result is None:
                err_msg = "No response was produced by the workflow. Please try again."
                st.error(err_msg)
                messages.append(
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": err_msg,
                        "question": prompt,
                        "is_error": True,
                    }
                )
                return

            st.markdown(final_result.answer)

            msg_id = uuid.uuid4().hex
            messages.append(
                {
                    "id": msg_id,
                    "role": "assistant",
                    "content": final_result.answer,
                    "question": prompt,
                    "result": final_result,
                }
            )
            render_assistant_extras(
                message_id=msg_id,
                thread_id=thread_id,
                question=prompt,
                result=final_result,
                feedback_store=feedback_store,
                api_client=api_client,
            )
        except (ConfigurationError, CiteWiseAPIError) as exc:
            err_msg = str(exc)
            st.error(err_msg)
            messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": err_msg,
                    "question": prompt,
                    "is_error": True,
                }
            )
        except Exception as exc:
            err_msg = (
                f"Something went wrong while answering your question: {exc}. "
                "Please check your settings and try again."
            )
            st.error(err_msg)
            messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": err_msg,
                    "question": prompt,
                    "is_error": True,
                }
            )
