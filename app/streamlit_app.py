"""CiteWise Streamlit web application."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Ensure src/ and repo root are importable when launched via `streamlit run app/streamlit_app.py`
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.components import (  # noqa: E402
    get_base_settings,
    get_core_stores,
    render_chat_area,
    render_sidebar,
)
from app.components.api_client import CiteWiseAPIClient  # noqa: E402
from app.components.resources import (  # noqa: E402
    build_effective_settings,
    get_cached_api_client,
)


def main() -> None:
    """Entry point for the CiteWise Streamlit application."""
    st.set_page_config(
        page_title="CiteWise — Grounded Document QA",
        page_icon="📚",
        layout="wide",
    )

    base_settings = get_base_settings()
    st.session_state.setdefault("web_fallback_enabled", False)
    st.session_state.setdefault("use_api_backend", bool(base_settings.api_url.strip()))
    st.session_state.setdefault(
        "api_base_url",
        base_settings.api_url.strip() or "http://localhost:8000",
    )
    settings = build_effective_settings(base_settings)

    api_client: CiteWiseAPIClient | None = None
    api_url_error: str | None = None
    stores: dict[str, Any] | None = None
    if settings.api_url:
        try:
            key_fp = hashlib.sha256(settings.api_key.encode("utf-8")).hexdigest()[:12]
            api_client = get_cached_api_client(settings.api_url, key_fp, settings.api_key)
        except ValueError as exc:
            api_url_error = f"Invalid API Base URL: {exc}"
    else:
        try:
            stores = get_core_stores(
                str(base_settings.bm25_index_path),
                str(base_settings.sqlite_db_path),
            )
        except Exception as exc:
            st.error(f"Failed to initialize local stores: {exc}")
            return

    doc_filter_ids = render_sidebar(
        settings=settings,
        registry=stores["registry"] if stores else None,
        bm25=stores["bm25"] if stores else None,
        tabular=stores["tabular"] if stores else None,
        api_client=api_client,
        api_url_error=api_url_error,
    )

    if api_url_error:
        st.title("Ask CiteWise")
        st.error(
            f"{api_url_error} Update **API Base URL** or turn off **Use FastAPI backend** "
            "in the sidebar."
        )
        return

    render_chat_area(
        settings=settings,
        feedback_store=stores["feedback"] if stores else None,
        doc_filter_ids=doc_filter_ids,
        api_client=api_client,
    )


if __name__ == "__main__":
    main()
