"""Streamlit multipage view: CiteWise Evaluation Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = _ROOT / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.components.eval_dashboard import render_evaluation_dashboard  # noqa: E402
from app.components.resources import get_base_settings, get_core_stores  # noqa: E402


def main() -> None:
    """Render the Evaluation dashboard page."""
    st.set_page_config(
        page_title="CiteWise — Evaluation",
        page_icon="📊",
        layout="wide",
    )
    base_settings = get_base_settings()
    try:
        stores = get_core_stores(
            str(base_settings.bm25_index_path),
            str(base_settings.sqlite_db_path),
        )
    except Exception as exc:
        st.error(f"Failed to initialize feedback store: {exc}")
        return

    render_evaluation_dashboard(
        results_dir=_ROOT / "data" / "eval" / "results",
        feedback_store=stores["feedback"],
        candidates_path=_ROOT / "data" / "eval" / "candidates.jsonl",
        golden_path=_ROOT / "data" / "eval" / "golden_set.jsonl",
    )


if __name__ == "__main__":
    main()
