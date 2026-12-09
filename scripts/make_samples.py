"""Generate small sample files in data/samples/ for testing loaders.

Each file contains specific known facts so tests can assert on content.

Usage:
    python scripts/make_samples.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from openpyxl import Workbook

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def _ensure_dir() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


# ── PDF: 3 pages with known facts ────────────────────────────────


def make_pdf() -> Path:
    """Create a 3-page PDF with known facts."""
    path = SAMPLES_DIR / "sample.pdf"
    doc = pymupdf.open()

    pages = [
        (
            "Chapter 1: The Solar System\n\n"
            "The Solar System formed approximately 4.6 billion years ago. "
            "It contains eight major planets orbiting the Sun. "
            "Mercury is the closest planet to the Sun."
        ),
        (
            "Chapter 2: The Inner Planets\n\n"
            "Earth is the third planet from the Sun and the only known planet "
            "to support life. Mars is called the Red Planet due to iron oxide "
            "on its surface. Venus has the hottest surface temperature of any "
            "planet in the Solar System."
        ),
        (
            "Chapter 3: The Outer Planets\n\n"
            "Jupiter is the largest planet in the Solar System with a mass "
            "more than twice that of all other planets combined. "
            "Saturn is famous for its prominent ring system. "
            "Neptune is the farthest known planet from the Sun."
        ),
    ]

    for page_text in pages:
        page = doc.new_page(width=595, height=842)  # A4
        text_rect = pymupdf.Rect(50, 50, 545, 792)
        page.insert_textbox(text_rect, page_text, fontsize=12)

    doc.save(str(path))
    doc.close()
    print(f"  Created {path}")
    return path


# ── DOCX with headings ───────────────────────────────────────────


def make_docx() -> Path:
    """Create a DOCX with Heading 1, Heading 2, and body paragraphs."""
    path = SAMPLES_DIR / "sample.docx"
    doc = DocxDocument()

    doc.add_heading("Introduction", level=1)
    doc.add_paragraph(
        "CiteWise is a document-based question answering system. "
        "It supports PDF, DOCX, TXT, CSV and XLSX files."
    )

    doc.add_heading("Architecture", level=1)
    doc.add_paragraph(
        "The system uses LangGraph for workflow orchestration and "
        "ChromaDB for persistent vector storage."
    )

    doc.add_heading("Retrieval Pipeline", level=2)
    doc.add_paragraph(
        "Documents are retrieved using a hybrid approach combining "
        "BM25 keyword search with dense vector similarity. "
        "A cross-encoder reranker selects the top candidates."
    )

    doc.add_heading("Evaluation", level=1)
    doc.add_paragraph(
        "The system is evaluated using RAGAS metrics including "
        "faithfulness, answer relevancy, and context precision."
    )

    doc.save(str(path))
    print(f"  Created {path}")
    return path


# ── TXT with paragraphs ──────────────────────────────────────────


def make_txt() -> Path:
    """Create a TXT file with multiple paragraphs separated by blank lines."""
    path = SAMPLES_DIR / "sample.txt"
    content = (
        "The Python programming language was created by Guido van Rossum "
        "and first released in 1991. It emphasises code readability.\n\n"
        "Python supports multiple programming paradigms including "
        "procedural, object-oriented, and functional programming.\n\n"
        "The Zen of Python, written by Tim Peters, is a collection of "
        "19 aphorisms that capture the philosophy of Python."
    )
    path.write_text(content, encoding="utf-8")
    print(f"  Created {path}")
    return path


# ── CSV ───────────────────────────────────────────────────────────


def make_csv() -> Path:
    """Create a CSV with planet data."""
    path = SAMPLES_DIR / "planets.csv"
    rows = [
        ["name", "type", "diameter_km", "distance_au", "moons"],
        ["Mercury", "terrestrial", 4879, 0.39, 0],
        ["Venus", "terrestrial", 12104, 0.72, 0],
        ["Earth", "terrestrial", 12756, 1.0, 1],
        ["Mars", "terrestrial", 6792, 1.52, 2],
        ["Jupiter", "gas_giant", 142984, 5.20, 95],
        ["Saturn", "gas_giant", 120536, 9.54, 146],
        ["Uranus", "ice_giant", 51118, 19.19, 28],
        ["Neptune", "ice_giant", 49528, 30.07, 16],
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    print(f"  Created {path}")
    return path


# ── XLSX with multiple sheets ─────────────────────────────────────


def make_xlsx() -> Path:
    """Create an XLSX with two sheets: Cities and Countries."""
    path = SAMPLES_DIR / "world_data.xlsx"
    wb = Workbook()

    # Sheet 1: Cities
    ws1 = wb.active
    ws1.title = "Cities"
    ws1.append(["city", "country", "population", "continent"])
    for row in [
        ["Tokyo", "Japan", 13960000, "Asia"],
        ["Delhi", "India", 11030000, "Asia"],
        ["London", "UK", 8982000, "Europe"],
        ["New York", "USA", 8336000, "North America"],
        ["Paris", "France", 2161000, "Europe"],
        ["Sydney", "Australia", 5312000, "Oceania"],
    ]:
        ws1.append(row)

    # Sheet 2: Countries
    ws2 = wb.create_sheet("Countries")
    ws2.append(["country", "capital", "area_km2", "gdp_trillion_usd"])
    for row in [
        ["Japan", "Tokyo", 377975, 4.23],
        ["India", "New Delhi", 3287263, 3.73],
        ["UK", "London", 243610, 3.07],
        ["USA", "Washington DC", 9833520, 25.46],
        ["France", "Paris", 643801, 2.78],
        ["Australia", "Canberra", 7692024, 1.68],
    ]:
        ws2.append(row)

    wb.save(str(path))
    print(f"  Created {path}")
    return path


# ── Main ──────────────────────────────────────────────────────────


def main() -> None:
    print("Generating sample files in data/samples/ ...")
    _ensure_dir()
    make_pdf()
    make_docx()
    make_txt()
    make_csv()
    make_xlsx()
    print("Done.")


if __name__ == "__main__":
    main()
