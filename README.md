# Radar Maintenance Assistant (local RAG)

An AI assistant that helps radar station engineers diagnose faults, interpret error/alarm
codes and follow maintenance procedures. It answers **only from your station documentation**
and cites the document and page for each claim.

**Everything runs on this machine.** The LLM and embeddings run through Ollama on
`127.0.0.1:11434`. The knowledge base is a single SQLite file, and the web UI loads no
external resources (no CDN, fonts or telemetry). After setup the system works fully offline,
including on an air-gapped station PC (see [scripts/offline_bundle.ps1](scripts/offline_bundle.ps1)).

## Architecture

```
data/ (manuals, error-code tables, known issues)
   │  loaders: PDF · DOCX · MD · TXT · CSV/TSV · XLSX · JSON · YAML
   ▼
chunking (page/section-aware, never crosses pages → exact citations)
   ▼
Ollama embeddings (bge-m3) ──► storage/knowledge.db (SQLite)
                                 ├─ chunks + embeddings (numpy cosine search)
                                 ├─ FTS5 BM25 keyword index
                                 └─ error_codes table (exact, spelling-tolerant lookup)
question ─► [follow-up condensed into standalone query]
         ─► exact error-code lookup + vector search + BM25 ─► RRF fusion
         ─► prompt (safety-first, cite-or-say-unknown) ─► Ollama LLM (qwen3.5:4b), streamed
         ─► storage/feedback.db (Q&A log + engineer 👍/👎)
```

Why hybrid search: error codes, part numbers and test-point names are exact strings, and
embedding models handle them poorly. BM25 and the exact error-code table catch those, while
vector search catches symptom descriptions written in the engineer's own words.

## Setup

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1   # venv, deps, ollama pull, check
```
or manually:
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
ollama pull qwen3.5:4b
ollama pull bge-m3
.\.venv\Scripts\python -m radar_assistant check
```

## Usage

1. Put documents in `data/`. See [data/README.md](data/README.md) for the folder layout and
   formats, and the `*.template.*` files for the expected error-code and known-issue formats.
2. Index them:
   ```powershell
   .\.venv\Scripts\python -m radar_assistant ingest
   ```
   Indexing is incremental: only new or changed files are re-embedded, and deleted files are
   removed from the index.
3. Use the assistant:
   - **Web UI:** `scripts\run.ps1`, then open http://127.0.0.1:8000. It has streaming answers,
     clickable `[n]` citations that open the PDF at the cited page, an equipment filter, a
     knowledge-base panel with re-indexing, and 👍/👎 feedback.
   - **CLI:**
     ```powershell
     python -m radar_assistant ask "Console shows E-1234, what should I check?" -e TX
     python -m radar_assistant chat
     python -m radar_assistant search "low forward power"   # inspect retrieval, no LLM
     python -m radar_assistant code E-1234                  # raw error-code table lookup
     python -m radar_assistant docs                         # indexed docs + warnings
     python -m radar_assistant export-feedback log.jsonl
     ```

To serve other PCs on the station LAN, set `RA_HOST=0.0.0.0` in `.env`. The API has no
authentication, so only do this on a trusted network.

## API

| Method | Path | Purpose |
|---|---|---|
| GET  | `/api/health` | Ollama/model availability + index stats |
| POST | `/api/chat` | `{message, history, equipment}` → SSE stream (`status`, `sources`, `token`, `done`, `error`) |
| GET  | `/api/search?q=` | retrieval only |
| GET  | `/api/error-codes/{code}` | exact error-code lookup |
| POST/GET | `/api/ingest` | start indexing / poll progress |
| GET  | `/api/documents`, `/api/equipment` | knowledge-base contents |
| POST/GET | `/api/feedback` | rate an answer / recent interactions |
| GET  | `/api/files/{path}` | open an original document (restricted to `data/`) |

## Configuration

All settings live in `.env`, with the prefix `RA_`. See [.env.example](.env.example) and
[radar_assistant/config.py](radar_assistant/config.py). The main ones:

- `RA_LLM_MODEL`, `RA_EMBED_MODEL`: if you change the embedding model, the next ingest
  rebuilds the index automatically.
- `RA_LLM_NUM_CTX` (8192) and `RA_MAX_CONTEXT_CHARS` (14000): these balance VRAM against
  context size. With 8 GB of VRAM, a 4B model with 8k context plus bge-m3 fits comfortably.
- `RA_TOP_K`, `RA_CHUNK_SIZE`, `RA_CHUNK_OVERLAP`: retrieval tuning. Measure the effect of
  any change with the evaluation harness.
- `RA_LLM_THINK`: enables Qwen3-style reasoning. Accuracy can improve, but answers are slower.

## Evaluation

Copy `eval/questions.template.jsonl` to `eval/questions.jsonl` and fill it with real
questions and the documents or pages that answer them. Then run:

```powershell
python eval/run_eval.py eval/questions.jsonl            # retrieval hit@k, MRR, code lookup
python eval/run_eval.py eval/questions.jsonl --answers  # + checks required keywords in answers
```

Questions logged from engineers (`export-feedback`), especially the 👎 ones, are good
candidates for this set.

## Tests

```powershell
.\.venv\Scripts\python -m pytest
```
The tests run offline. They use a fake embedder and LLM with synthetic placeholder documents,
so Ollama isn't required.

## Still to do (needs the real data)

- [ ] Add manuals, error-code tables and known-issues files to `data/`, then run `ingest`.
- [ ] Check `docs` for warnings. Scanned PDFs need OCR before indexing.
- [ ] If the error-code tables use unusual column names, add them to `COLUMN_ALIASES` in
      [radar_assistant/ingest/loaders.py](radar_assistant/ingest/loaders.py).
- [ ] Build `eval/questions.jsonl` from real fault cases and tune `top_k` and chunk size.
- [ ] Review the system prompt in [radar_assistant/prompts.py](radar_assistant/prompts.py)
      against station safety rules and terminology.
