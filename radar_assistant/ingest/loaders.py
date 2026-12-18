"""File loaders. Each returns a LoadedDocument with sections (and error-code records for tables).

Folder convention (relative to the data dir):
    <category>/[<equipment>/]<file>
where category is one of: manuals, error_codes, known_issues (anything else -> "general").
"""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import Counter
from pathlib import Path

from .models import ErrorCodeRecord, LoadedDocument, Section

log = logging.getLogger(__name__)

KNOWN_CATEGORIES = {"manuals", "error_codes", "known_issues"}
TEXT_EXT = {".txt", ".log"}
MARKDOWN_EXT = {".md", ".markdown"}
TABLE_EXT = {".csv", ".tsv", ".xlsx", ".xlsm"}
STRUCT_EXT = {".json", ".yaml", ".yml"}
SUPPORTED_EXT = TEXT_EXT | MARKDOWN_EXT | TABLE_EXT | STRUCT_EXT | {".pdf", ".docx"}

# Pages with less extractable text than this are probably scanned images (need OCR).
MIN_PAGE_CHARS = 40

# Column-name aliases for error-code tables (case/space/underscore-insensitive).
COLUMN_ALIASES: dict[str, set[str]] = {
    "code": {"code", "errorcode", "error", "faultcode", "fault", "alarmcode", "alarm", "id",
             "errorid", "faultid", "alarmid", "bitecode", "bitcode", "msgcode"},
    "title": {"title", "name", "message", "errormessage", "alarmname", "faultname", "text",
              "shortdescription"},
    "description": {"description", "desc", "details", "meaning", "explanation", "longdescription"},
    "severity": {"severity", "level", "priority", "class", "category", "criticality"},
    "subsystem": {"subsystem", "module", "unit", "component", "lru", "assembly", "system",
                  "location"},
    "causes": {"cause", "causes", "possiblecause", "possiblecauses", "probablecause", "rootcause",
               "reason"},
    "actions": {"action", "actions", "correctiveaction", "correctiveactions", "remedy", "solution",
                "resolution", "fix", "procedure", "recommendedaction", "troubleshooting"},
}


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def map_columns(headers: list[str]) -> dict[str, str]:
    """Map original header -> canonical field name ('extra' columns map to themselves)."""
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for h in headers:
        n = _norm_col(h)
        for field, aliases in COLUMN_ALIASES.items():
            if n in aliases and field not in used:
                mapping[h] = field
                used.add(field)
                break
    return mapping


def rows_to_error_codes(rows: list[dict[str, str]]) -> list[ErrorCodeRecord]:
    if not rows:
        return []
    headers = list(dict.fromkeys(k for row in rows for k in row))  # union, keeps order
    mapping = map_columns(headers)
    if "code" not in mapping.values():
        raise ValueError(
            f"No error-code column found. Headers: {headers}. "
            f"Rename one column to 'code' (or an alias: {sorted(COLUMN_ALIASES['code'])})."
        )
    records = []
    for row in rows:
        fields: dict[str, str] = {}
        extra: dict[str, str] = {}
        for h, v in row.items():
            v = "" if v is None else str(v).strip()
            if h in mapping:
                fields[mapping[h]] = v
            elif h and v:
                extra[str(h)] = v
        if not fields.get("code"):
            continue
        records.append(ErrorCodeRecord(extra=extra, **fields))
    return records


def row_to_text(row: dict[str, str]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in row.items() if k and v not in (None, ""))


# ---------------------------------------------------------------------------- readers
def read_table(path: Path) -> list[dict[str, str]]:
    ext = path.suffix.lower()
    if ext in {".csv", ".tsv"}:
        raw = path.read_bytes()
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        delimiter = "\t" if ext == ".tsv" else None
        if delimiter is None:
            try:
                delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = ","
        return [dict(r) for r in csv.DictReader(text.splitlines(), delimiter=delimiter)]

    if ext in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        rows: list[dict[str, str]] = []
        for ws in wb.worksheets:
            it = ws.iter_rows(values_only=True)
            header = None
            for values in it:
                if header is None:
                    if values and any(v not in (None, "") for v in values):
                        header = [str(v).strip() if v is not None else f"col{i}"
                                  for i, v in enumerate(values)]
                    continue
                if not any(v not in (None, "") for v in values):
                    continue
                rows.append({header[i]: ("" if v is None else str(v))
                             for i, v in enumerate(values) if i < len(header)})
        wb.close()
        return rows
    raise ValueError(f"Not a table: {path}")


def read_structured(path: Path) -> list[dict[str, str]]:
    """JSON / YAML: a list of objects, or {"error_codes": [...]}, or {CODE: {...}} mapping."""
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        list_val = next((v for v in data.values() if isinstance(v, list)), None)
        if list_val is not None and len(data) == 1:
            data = list_val
        else:  # mapping of code -> details
            data = [{"code": k, **(v if isinstance(v, dict) else {"description": v})}
                    for k, v in data.items()]
    if not isinstance(data, list):
        raise ValueError(f"Unsupported structure in {path}")
    rows = []
    for item in data:
        if isinstance(item, dict):
            rows.append({str(k): (", ".join(map(str, v)) if isinstance(v, list) else
                                  ("" if v is None else str(v))) for k, v in item.items()})
    return rows


def load_pdf(path: Path) -> tuple[list[Section], list[str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    raw_pages: list[str] = []
    low_text_pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to read page %s of %s: %s", i, path, exc)
            text = ""
        text = _clean(text)
        if len(text) < MIN_PAGE_CHARS:
            low_text_pages.append(i)
        raw_pages.append(text)
    sections = pdf_sections(raw_pages)
    warnings = []
    if low_text_pages:
        frac = len(low_text_pages) / max(1, len(reader.pages))
        warnings.append(
            f"{len(low_text_pages)}/{len(reader.pages)} pages have little or no text"
            + (" - file is likely scanned and needs OCR" if frac > 0.5 else "")
        )
    return sections, warnings


# "2.5.6 Pulse Amplifier Unit" or an all-caps chapter line such as "2 TRANSMISSION SYSTEM"
_PDF_HEADING_RE = re.compile(
    r"^(?:[1-9]\d?(?:\.\d{1,2}){1,3}\.?\s+[A-ZА-Я][A-Za-zА-Яа-я].{0,90}"
    r"|[1-9]\d?\s+[A-ZА-Я][A-ZА-Я \-]{5,80})$"
)
_TOC_LEADER_RE = re.compile(r"\.{6,}")


def running_headers(pages: list[str]) -> set[str]:
    """Lines repeated at the top/bottom of most pages (digits ignored)."""
    if len(pages) < 5:
        return set()
    counts: Counter[str] = Counter()
    for text in pages:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        counts.update({re.sub(r"\d+", "#", ln) for ln in lines[:2] + lines[-2:]})
    return {ln for ln, n in counts.items() if n > len(pages) / 2 and ln != "#"}


def pdf_sections(pages: list[str]) -> list[Section]:
    """Drop running headers, page numbers and contents pages; split pages at numbered headings.
    The current heading carries over to following pages."""
    headers = running_headers(pages)
    sections: list[Section] = []
    heading: str | None = None
    for page_no, text in enumerate(pages, start=1):
        if len(_TOC_LEADER_RE.findall(text)) >= 5:
            continue
        lines = [ln.strip() for ln in text.split("\n")]
        if headers:
            lines = [ln for ln in lines if re.sub(r"\d+", "#", ln) not in headers]
            while lines and (not lines[0] or lines[0].isdigit()):
                lines.pop(0)
        buf: list[str] = []

        def flush():
            body = _clean("\n".join(buf))
            # a bare heading with no body is not worth indexing on its own
            if body and not _PDF_HEADING_RE.match(body):
                sections.append(Section(text=body, page=page_no, heading=heading))
            buf.clear()

        for ln in lines:
            if _PDF_HEADING_RE.match(ln):
                flush()
                heading = ln
            buf.append(ln)
        flush()
    return sections


def load_docx(path: Path) -> list[Section]:
    import docx

    d = docx.Document(str(path))
    sections: list[Section] = []
    heading, buf = None, []

    def flush():
        if buf:
            sections.append(Section(text=_clean("\n".join(buf)), heading=heading))
            buf.clear()

    for para in d.paragraphs:
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading") or style == "title":
            flush()
            heading = para.text.strip() or heading
        elif para.text.strip():
            buf.append(para.text)
    flush()
    for t_idx, table in enumerate(d.tables, start=1):
        rows = [[c.text.strip() for c in r.cells] for r in table.rows]
        if len(rows) < 2:
            continue
        header = rows[0]
        for r in rows[1:]:
            txt = row_to_text(dict(zip(header, r)))
            if txt:
                sections.append(Section(text=txt, heading=f"Table {t_idx}", atomic=True))
    return sections


def load_markdown(text: str) -> list[Section]:
    """Split on headings, keeping the heading path (e.g. 'Transmitter > HV supply')."""
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        body = _clean("\n".join(buf))
        if body:
            sections.append(Section(text=body, heading=" > ".join(h for _, h in path) or None))
        buf.clear()

    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            flush()
            level = len(m.group(1))
            path = [(lv, h) for lv, h in path if lv < level] + [(level, m.group(2).strip())]
        else:
            buf.append(line)
    flush()
    return sections


def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------- entry point
def classify(rel_path: Path) -> tuple[str, str]:
    parts = rel_path.parts
    category = parts[0] if len(parts) > 1 and parts[0] in KNOWN_CATEGORIES else "general"
    equipment = "general"
    if category != "general" and len(parts) > 2:
        equipment = parts[1]
    elif category == "general" and len(parts) > 1:
        equipment = parts[0]
    return category, equipment


def load_file(path: Path, data_dir: Path) -> LoadedDocument:
    rel = path.relative_to(data_dir)
    category, equipment = classify(rel)
    doc = LoadedDocument(
        path=rel.as_posix(), category=category, equipment=equipment, title=path.stem
    )
    ext = path.suffix.lower()

    if ext in TABLE_EXT | STRUCT_EXT:
        rows = read_table(path) if ext in TABLE_EXT else read_structured(path)
        if category == "error_codes":
            doc.error_codes = rows_to_error_codes(rows)
            doc.sections = [Section(text=r.to_text(), heading=f"Error code {r.code}", atomic=True)
                            for r in doc.error_codes]
        else:
            doc.sections = [Section(text=t, atomic=True) for t in map(row_to_text, rows) if t]
    elif ext == ".pdf":
        doc.sections, doc.warnings = load_pdf(path)
    elif ext == ".docx":
        doc.sections = load_docx(path)
    elif ext in MARKDOWN_EXT:
        doc.sections = load_markdown(path.read_text(encoding="utf-8", errors="replace"))
    elif ext in TEXT_EXT:
        text = _clean(path.read_text(encoding="utf-8", errors="replace"))
        doc.sections = [Section(text=text)] if text else []
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    if not doc.sections:
        doc.warnings.append("No text extracted")
    return doc
