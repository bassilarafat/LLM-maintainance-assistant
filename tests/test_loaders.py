"""Loader tests for binary/structured formats using generated placeholder files."""

from __future__ import annotations

import json

from radar_assistant.ingest.loaders import classify, load_file
from pathlib import Path


def test_classify():
    assert classify(Path("manuals/TX/a.pdf")) == ("manuals", "TX")
    assert classify(Path("manuals/a.pdf")) == ("manuals", "general")
    assert classify(Path("misc/a.pdf")) == ("general", "misc")
    assert classify(Path("a.pdf")) == ("general", "general")


def test_xlsx_error_codes(tmp_path):
    from openpyxl import Workbook

    d = tmp_path / "error_codes"
    d.mkdir()
    wb = Workbook()
    ws = wb.active
    ws.append(["Alarm ID", "Alarm Name", "Severity", "Corrective Action"])
    ws.append(["A-7", "Placeholder alarm", "Major", "Placeholder action"])
    ws.append([None, None, None, None])
    ws.append([12, "Numeric code", "Minor", "x"])
    wb.save(d / "alarms.xlsx")
    doc = load_file(d / "alarms.xlsx", tmp_path)
    assert [r.code for r in doc.error_codes] == ["A-7", "12"]
    assert doc.error_codes[0].severity == "Major"
    assert all(s.atomic for s in doc.sections)


def test_json_mapping_error_codes(tmp_path):
    d = tmp_path / "error_codes" / "RX"
    d.mkdir(parents=True)
    (d / "codes.json").write_text(json.dumps({
        "R01": {"title": "Placeholder LO unlock", "action": "Check placeholder"},
        "R02": "Placeholder description only",
    }), encoding="utf-8")
    doc = load_file(d / "codes.json", tmp_path)
    assert doc.equipment == "RX"
    assert {r.code for r in doc.error_codes} == {"R01", "R02"}
    assert next(r for r in doc.error_codes if r.code == "R02").description


def test_docx_headings_and_tables(tmp_path):
    import docx

    d = tmp_path / "manuals"
    d.mkdir()
    document = docx.Document()
    document.add_heading("Placeholder Chapter", level=1)
    document.add_paragraph("Placeholder body text.")
    t = document.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Test point", "Expected"
    t.cell(1, 0).text, t.cell(1, 1).text = "TP1", "placeholder V"
    document.save(d / "m.docx")
    doc = load_file(d / "m.docx", tmp_path)
    assert doc.sections[0].heading == "Placeholder Chapter"
    assert any("TP1" in s.text and s.atomic for s in doc.sections)


def test_pdf_with_no_text_warns(tmp_path):
    from pypdf import PdfWriter

    d = tmp_path / "manuals"
    d.mkdir()
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    with open(d / "scan.pdf", "wb") as f:
        w.write(f)
    doc = load_file(d / "scan.pdf", tmp_path)
    assert doc.sections == []
    assert any("OCR" in w for w in doc.warnings)


def test_pdf_cleanup_headers_toc_and_headings():
    from radar_assistant.ingest.loaders import pdf_sections

    header = "Vendor ____ Placeholder Manual"
    pages = [f"{header}\n2\n" + "\n".join(f"1.{i} Item ........ {i}" for i in range(6))]
    pages += [f"{header}\n3\n2 TRANSMISSION SYSTEM\n2.1 Functions\nPlaceholder body one."]
    words = ["alpha", "bravo", "charlie", "delta", "echo"]
    pages += [f"{header}\n{n}\ncontinued {w} text\n{w} 0.2 MHz\nmore about {w}"
              for n, w in enumerate(words, start=4)]
    secs = pdf_sections(pages)
    assert all("Vendor" not in s.text and "......" not in s.text for s in secs)
    assert secs[0].heading == "2.1 Functions" and secs[0].page == 2
    assert secs[-1].heading == "2.1 Functions" and secs[-1].text.startswith("continued")
