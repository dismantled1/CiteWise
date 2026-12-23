"""Optional HTTP client allowing Streamlit to delegate to the FastAPI backend."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from citewise.feedback import FeedbackRecord
from citewise.ingestion.registry import DocRecord
from citewise.schemas import AnswerResult


class CiteWiseAPIError(RuntimeError):
    """Raised when the CiteWise FastAPI backend returns an error or is unreachable."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def validate_api_base_url(base_url: str) -> str:
    """Validate API base URL scheme, host, and absence of embedded credentials."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            "API Base URL must start with http:// or https:// and include a host "
            f"(got {base_url!r})."
        )
    if parsed.username or parsed.password:
        raise ValueError("API Base URL must not contain embedded credentials.")
    return cleaned


def _extract_error(resp: httpx.Response) -> CiteWiseAPIError:
    code: str | None = None
    message = f"API request failed (HTTP {resp.status_code})."
    try:
        data = resp.json()
    except ValueError:
        text = resp.text.strip()
        if text:
            message = text[:300]
        return CiteWiseAPIError(message, status_code=resp.status_code, code=code)

    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or "") or None
            if err.get("message"):
                message = str(err["message"])
        elif data.get("detail"):
            message = str(data["detail"])
    return CiteWiseAPIError(message, status_code=resp.status_code, code=code)


def _iter_sse_events(lines: Iterator[str]) -> Iterator[tuple[str, str]]:
    """Parse SSE ``event:`` / ``data:`` lines into ``(event_name, data_str)`` tuples."""
    event_name = "message"
    data_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip("\r")
        if line == "":
            if data_lines:
                yield event_name, "\n".join(data_lines)
            event_name = "message"
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            val = line[len("event:") :]
            event_name = (val[1:] if val.startswith(" ") else val).strip() or "message"
        elif line.startswith("data:"):
            # Per SSE spec, strip at most one optional leading space after "data:".
            val = line[len("data:") :]
            data_lines.append(val[1:] if val.startswith(" ") else val)

    if data_lines:
        yield event_name, "\n".join(data_lines)


class CiteWiseAPIClient:
    """Thin typed ``httpx`` client with connection reuse for CiteWise FastAPI endpoints."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = validate_api_base_url(base_url)
        self._api_key = api_key.strip()
        self._timeout = timeout
        self._transport = transport
        self._http: httpx.Client | None = None

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        return headers

    def _client(self) -> httpx.Client:
        if self._http is None or self._http.is_closed:
            self._http = httpx.Client(
                base_url=self.base_url,
                headers=self._headers(),
                timeout=self._timeout,
                transport=self._transport,
                follow_redirects=False,
            )
        return self._http

    def close(self) -> None:
        """Close the underlying pooled ``httpx.Client``."""
        if self._http is not None and not self._http.is_closed:
            self._http.close()

    def __enter__(self) -> CiteWiseAPIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        """Call ``GET /health``."""
        try:
            resp = self._client().get("/health")
        except httpx.HTTPError as exc:
            raise CiteWiseAPIError(f"Could not reach API at {self.base_url}: {exc}") from exc
        if resp.is_error:
            raise _extract_error(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise CiteWiseAPIError(f"Malformed JSON response from API: {exc}") from exc
        return data if isinstance(data, dict) else {}

    def list_documents(self) -> list[DocRecord]:
        """Call ``GET /documents`` and convert rows into ``DocRecord`` models."""
        try:
            resp = self._client().get("/documents")
        except httpx.HTTPError as exc:
            raise CiteWiseAPIError(f"Could not reach API at {self.base_url}: {exc}") from exc
        if resp.is_error:
            raise _extract_error(resp)
        try:
            payload = resp.json()
            raw_docs = payload.get("documents", []) if isinstance(payload, dict) else []
            return [DocRecord(**item) for item in raw_docs]
        except (ValueError, TypeError, ValidationError) as exc:
            raise CiteWiseAPIError(f"Malformed document list from API: {exc}") from exc

    def upload_document(self, file_name: str, raw_bytes: bytes) -> dict[str, Any]:
        """Call ``POST /documents`` with multipart file upload."""
        try:
            resp = self._client().post(
                "/documents",
                files={"file": (file_name, raw_bytes, "application/octet-stream")},
            )
        except httpx.HTTPError as exc:
            raise CiteWiseAPIError(f"Could not upload '{file_name}' to API: {exc}") from exc
        if resp.is_error:
            raise _extract_error(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise CiteWiseAPIError(f"Malformed upload response from API: {exc}") from exc
        return data if isinstance(data, dict) else {}

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """Call ``DELETE /documents/{doc_id}``."""
        try:
            resp = self._client().delete(f"/documents/{doc_id}")
        except httpx.HTTPError as exc:
            raise CiteWiseAPIError(f"Could not reach API to delete document: {exc}") from exc
        if resp.is_error:
            raise _extract_error(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise CiteWiseAPIError(f"Malformed delete response from API: {exc}") from exc
        return data if isinstance(data, dict) else {}

    def ask(
        self,
        question: str,
        *,
        thread_id: str | None = None,
        doc_ids: list[str] | None = None,
        web_fallback: bool | None = None,
        top_k: int | None = None,
        model_name: str | None = None,
        chat_history: list[tuple[str, str]] | None = None,
    ) -> AnswerResult:
        """Call ``POST /ask`` and return ``AnswerResult``."""
        body: dict[str, Any] = {
            "question": question,
            "thread_id": thread_id,
            "doc_ids": doc_ids,
            "web_fallback": web_fallback,
            "top_k": top_k,
            "model_name": model_name,
            "chat_history": chat_history,
        }
        try:
            resp = self._client().post("/ask", json=body)
        except httpx.HTTPError as exc:
            raise CiteWiseAPIError(f"Could not reach API at {self.base_url}: {exc}") from exc
        if resp.is_error:
            raise _extract_error(resp)
        try:
            return AnswerResult.model_validate(resp.json())
        except (ValueError, ValidationError) as exc:
            raise CiteWiseAPIError(f"Malformed answer response from API: {exc}") from exc

    def ask_stream(
        self,
        question: str,
        *,
        thread_id: str | None = None,
        doc_ids: list[str] | None = None,
        web_fallback: bool | None = None,
        top_k: int | None = None,
        model_name: str | None = None,
        chat_history: list[tuple[str, str]] | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """Stream ``("node", name)`` and ``("result", AnswerResult)`` from ``POST /ask/stream``."""
        body: dict[str, Any] = {
            "question": question,
            "thread_id": thread_id,
            "doc_ids": doc_ids,
            "web_fallback": web_fallback,
            "top_k": top_k,
            "model_name": model_name,
            "chat_history": chat_history,
        }
        try:
            with self._client().stream("POST", "/ask/stream", json=body) as resp:
                if resp.is_error:
                    resp.read()
                    raise _extract_error(resp)
                for event_name, data_str in _iter_sse_events(resp.iter_lines()):
                    if event_name == "node":
                        try:
                            parsed = json.loads(data_str)
                        except ValueError as exc:
                            raise CiteWiseAPIError(f"Malformed SSE node event: {exc}") from exc
                        yield ("node", str(parsed.get("node", "")))
                    elif event_name == "result":
                        try:
                            yield ("result", AnswerResult.model_validate_json(data_str))
                        except (ValueError, ValidationError) as exc:
                            raise CiteWiseAPIError(f"Malformed SSE result event: {exc}") from exc
                    elif event_name == "error":
                        try:
                            parsed = json.loads(data_str)
                        except ValueError as exc:
                            raise CiteWiseAPIError(f"Malformed SSE error event: {exc}") from exc
                        err = parsed.get("error", {}) if isinstance(parsed, dict) else {}
                        raise CiteWiseAPIError(
                            str(err.get("message") or "Streaming error."),
                            status_code=int(err.get("status_code") or 500),
                            code=str(err.get("code") or "") or None,
                        )
        except httpx.HTTPError as exc:
            raise CiteWiseAPIError(f"API stream failed ({self.base_url}): {exc}") from exc

    def save_feedback(
        self,
        *,
        message_id: str,
        thread_id: str,
        question: str,
        answer: str,
        trace: list[str],
        rating: Literal["up", "down"],
    ) -> FeedbackRecord:
        """Call ``POST /feedback``."""
        body = {
            "message_id": message_id,
            "thread_id": thread_id,
            "question": question,
            "answer": answer,
            "trace": trace,
            "rating": rating,
        }
        try:
            resp = self._client().post("/feedback", json=body)
        except httpx.HTTPError as exc:
            raise CiteWiseAPIError(f"Could not save feedback via API: {exc}") from exc
        if resp.is_error:
            raise _extract_error(resp)
        try:
            return FeedbackRecord.model_validate(resp.json())
        except (ValueError, ValidationError) as exc:
            raise CiteWiseAPIError(f"Malformed feedback response from API: {exc}") from exc
