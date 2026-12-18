# Knowledge base (put your documents here)

Layout: `data/<category>/[<equipment>/]<file>`

| Folder           | What goes in it                                   | Formats                                  |
|------------------|---------------------------------------------------|------------------------------------------|
| `manuals/`       | OEM manuals, maintenance procedures, schematics text | PDF, DOCX, MD, TXT                     |
| `error_codes/`   | Error / alarm / BITE code tables                   | CSV, TSV, XLSX, JSON, YAML               |
| `known_issues/`  | Usual faults, field notes, past incident fixes     | MD (one `##` section per issue), CSV, XLSX, DOCX, TXT |

Optional sub-folder = equipment/radar model, used by the "Equipment" filter, e.g.
`data/manuals/PSR-transmitter/TX_maintenance.pdf`. Files directly in the category folder
are tagged `general` and apply to every equipment.

Files with `.template.` in the name and README files are **not** indexed.

After adding/changing files run `python -m radar_assistant ingest` (or "Knowledge base -> Index" in the web UI).
Only new/changed files are re-processed.

Notes
- Scanned PDFs (images only) have no text layer - they show a warning after indexing and must be OCR'd first.
- Error-code tables need a code column. Recognised header names (case-insensitive):
  code / error code / fault code / alarm code / id ... plus optional title, description, severity,
  subsystem, cause(s), action(s)/remedy/solution. Any other columns are kept as extra fields.
