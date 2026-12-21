"""Unit and integration tests for multi-format ingestion, validation, and deletion."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest
from docx import Document
from pptx import Presentation

from backend import config
from backend.database.chroma_client import count_chunks, delete_document, list_documents
from backend.ingestion.extractors import sanitize_filename
from backend.ingestion.processor import ingest_file, save_and_ingest_upload


def test_sanitize_filename_blocks_traversal():
    assert sanitize_filename("../../evil/secret.pdf") == "secret.pdf"
    assert sanitize_filename("report (v1).docx") == "report _v1_.docx"
    with pytest.raises(ValueError):
        sanitize_filename("..")


def test_pdf_ingestion_and_deletion(isolated_env):
    col = isolated_env["collection"]
    sample_pdf = config.BASE_DIR / "data" / "sample.pdf"
    assert sample_pdf.is_file()

    res = ingest_file(sample_pdf, collection=col)
    assert res.status == "ingested" and res.chunk_count > 0
    assert count_chunks(collection=col) == res.chunk_count

    deleted = delete_document("sample.pdf", delete_file=False, collection=col)
    assert deleted == res.chunk_count
    assert count_chunks(collection=col) == 0


def test_other_formats_ingestion_preserve_metadata(isolated_env):
    tmp = isolated_env["tmp_path"]
    col = isolated_env["collection"]

    # TXT
    txt_path = tmp / "guide.txt"
    txt_path.write_text("1. Overview\nRAG grounds LLM answers in verified sources.", encoding="utf-8")

    # DOCX
    docx_path = tmp / "design.docx"
    doc = Document()
    doc.add_heading("Architecture", level=1)
    doc.add_paragraph("Modular ingestion and hybrid retrieval.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Stage"
    table.cell(0, 1).text = "Tool"
    table.cell(1, 0).text = "Reranker"
    table.cell(1, 1).text = "CrossEncoder"
    doc.save(str(docx_path))

    # CSV
    csv_path = tmp / "scores.csv"
    pd.DataFrame([{"Model": "RRF", "Hit@3": 1.0}, {"Model": "BM25", "Hit@3": 0.91}]).to_csv(
        csv_path, index=False
    )

    # XLSX
    xlsx_path = tmp / "workbook.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame([{"Metric": "MRR", "Score": 0.958}]).to_excel(
            writer, sheet_name="Summary", index=False
        )

    # PPTX
    pptx_path = tmp / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Hybrid Retrieval"
    slide.placeholders[1].text = "Combines semantic search and BM25."
    slide.notes_slide.notes_text_frame.text = "Speaker note about RRF."
    prs.save(str(pptx_path))

    for p in [txt_path, docx_path, csv_path, xlsx_path, pptx_path]:
        r = ingest_file(p, collection=col)
        assert r.status == "ingested" and r.chunk_count > 0

    docs = {d.document_id: d for d in list_documents(collection=col)}
    assert set(docs.keys()) == {"guide.txt", "design.docx", "scores.csv", "workbook.xlsx", "deck.pptx"}

    metas = col.get(include=["metadatas"])["metadatas"]
    assert any(m.get("sheet") == "Summary" for m in metas)
    assert any(m.get("slide") == 1 for m in metas)
    assert any(m.get("section") == "Architecture" for m in metas)


def test_empty_corrupted_and_duplicate_uploads(isolated_env):
    tmp = isolated_env["tmp_path"]
    col = isolated_env["collection"]

    # Empty upload
    r_empty = save_and_ingest_upload("empty.txt", b"", collection=col)
    assert r_empty.status == "empty" and r_empty.chunk_count == 0

    # Corrupted PDF & DOCX
    bad_pdf = tmp / "corrupted.pdf"
    bad_pdf.write_bytes(b"%PDF-broken-bytes")
    with pytest.raises(ValueError):
        ingest_file(bad_pdf, collection=col)

    bad_docx = tmp / "corrupted.docx"
    bad_docx.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError):
        ingest_file(bad_docx, collection=col)

    # Duplicate upload (same filename + different filename with identical bytes)
    payload = b"1. Cloud Elasticity\nElasticity scales compute capacity up or down automatically."
    r1 = save_and_ingest_upload("cloud.txt", payload, collection=col)
    assert r1.status == "ingested"

    r2 = save_and_ingest_upload("cloud.txt", payload, collection=col)
    assert r2.status == "skipped_duplicate"

    r3 = save_and_ingest_upload("cloud_copy.txt", payload, collection=col)
    assert r3.status == "skipped_duplicate" and r3.document_id == "cloud.txt"
