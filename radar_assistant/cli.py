"""Command-line interface.

    python -m radar_assistant check                 # verify Ollama + models + index
    python -m radar_assistant ingest [--rebuild]    # index the data/ folder
    python -m radar_assistant ask "question" [-e EQUIPMENT]
    python -m radar_assistant chat [-e EQUIPMENT]   # interactive session
    python -m radar_assistant search "query"        # show retrieved passages only (no LLM)
    python -m radar_assistant code E-1234           # look up an error code
    python -m radar_assistant docs                  # list indexed documents
    python -m radar_assistant serve                 # start web UI + API
    python -m radar_assistant export-feedback out.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import get_settings


def _assistant():
    from .assistant import Assistant

    return Assistant(get_settings())


def _print_sources(sources: list[dict]) -> None:
    if not sources:
        print("  (no sources found)")
    for s in sources:
        print(f"  [{s['n']}] {s['label']}  ({s['kind']}, equipment={s['equipment']})")


def cmd_check(_args) -> int:
    from .llm import OllamaClient
    from .store import KnowledgeStore

    s = get_settings()
    h = OllamaClient(s).health()
    ok = True
    if not h.get("ollama"):
        print(f"[FAIL] Ollama not reachable at {s.ollama_url}: {h.get('error')}")
        print("       Start it with:  ollama serve")
        return 1
    print(f"[ OK ] Ollama reachable at {s.ollama_url}")
    for kind in ("llm", "embed"):
        name, avail = h[f"{kind}_model"], h[f"{kind}_available"]
        print(f"[{' OK ' if avail else 'FAIL'}] {kind} model: {name}"
              + ("" if avail else f"   ->  run: ollama pull {name}"))
        ok &= avail
    st = KnowledgeStore(s.knowledge_db).stats()
    print(f"[INFO] Index: {st['documents']} documents, {st['chunks']} chunks, "
          f"{st['error_codes']} error codes (embed model: {st['embed_model']})")
    if st["chunks"] == 0:
        print(f"       Index is empty. Put files in {s.data_path} and run: "
              f"python -m radar_assistant ingest")
    return 0 if ok else 1


def cmd_ingest(args) -> int:
    rep = _assistant().reindex(rebuild=args.rebuild, progress=print)
    for path, err in rep.failed.items():
        print(f"FAILED {path}: {err}", file=sys.stderr)
    return 1 if rep.failed else 0


def cmd_ask(args) -> int:
    a = _assistant()
    sources = []
    for ev in a.answer_stream(args.question, equipment=args.equipment):
        if ev["type"] == "sources":
            sources = ev["sources"]
            if ev["search_query"] != args.question:
                print(f"(search query: {ev['search_query']})")
        elif ev["type"] == "token":
            print(ev["text"], end="", flush=True)
        elif ev["type"] == "error":
            print(f"\nERROR: {ev['message']}", file=sys.stderr)
            return 1
    print("\n\nSources:")
    _print_sources(sources)
    return 0


def cmd_chat(args) -> int:
    from .assistant import Turn

    a = _assistant()
    history: list[Turn] = []
    print("Radar maintenance assistant. Type 'exit' to quit, 'clear' to reset, "
          "'sources' to show last sources.\n")
    last_sources: list[dict] = []
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            return 0
        if q.lower() == "clear":
            history.clear()
            print("(history cleared)")
            continue
        if q.lower() == "sources":
            _print_sources(last_sources)
            continue
        print("assistant> ", end="", flush=True)
        answer = ""
        for ev in a.answer_stream(q, history, args.equipment):
            if ev["type"] == "sources":
                last_sources = ev["sources"]
            elif ev["type"] == "token":
                answer += ev["text"]
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "error":
                print(f"\nERROR: {ev['message']}")
        print("\n")
        history += [Turn("user", q), Turn("assistant", answer)]


def cmd_search(args) -> int:
    a = _assistant()
    res = a.retriever.retrieve(args.query, equipment=args.equipment, top_k=args.k)
    for s in res.sources:
        print(f"\n[{s.n}] {s.label()}  (kind={s.kind}, score={s.score:.4f})")
        print("    " + s.text[:500].replace("\n", "\n    "))
    if not res.sources:
        print("No results.")
    return 0


def cmd_code(args) -> int:
    from .store import KnowledgeStore

    hits = KnowledgeStore(get_settings().knowledge_db).lookup_error_codes(
        args.code, args.equipment, limit=20)
    if not hits:
        print(f"Error code '{args.code}' not found.")
        return 1
    for h in hits:
        print(json.dumps(h, indent=2, ensure_ascii=False))
    return 0


def cmd_docs(_args) -> int:
    from .store import KnowledgeStore

    docs = KnowledgeStore(get_settings().knowledge_db).list_documents()
    if not docs:
        print("No documents indexed.")
    for d in docs:
        warn = f"  WARN: {'; '.join(d['warnings'])}" if d["warnings"] else ""
        print(f"{d['path']:<60} {d['category']:<13} {d['equipment']:<15} "
              f"chunks={d['n_chunks']:<5} codes={d['n_error_codes']}{warn}")
    return 0


def cmd_serve(_args) -> int:
    from .api import main

    main()
    return 0


def cmd_export_feedback(args) -> int:
    from .feedback import FeedbackStore

    rows = FeedbackStore(get_settings().feedback_db).export()
    with open(args.output, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} interactions to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="radar_assistant", description="Local radar maintenance assistant")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Check Ollama, models and index").set_defaults(fn=cmd_check)

    sp = sub.add_parser("ingest", help="Index the data directory")
    sp.add_argument("--rebuild", action="store_true", help="Drop the index and rebuild everything")
    sp.set_defaults(fn=cmd_ingest)

    sp = sub.add_parser("ask", help="Ask one question")
    sp.add_argument("question")
    sp.add_argument("-e", "--equipment")
    sp.set_defaults(fn=cmd_ask)

    sp = sub.add_parser("chat", help="Interactive chat")
    sp.add_argument("-e", "--equipment")
    sp.set_defaults(fn=cmd_chat)

    sp = sub.add_parser("search", help="Retrieval only (debug)")
    sp.add_argument("query")
    sp.add_argument("-e", "--equipment")
    sp.add_argument("-k", type=int, default=8)
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("code", help="Look up an error code")
    sp.add_argument("code")
    sp.add_argument("-e", "--equipment")
    sp.set_defaults(fn=cmd_code)

    sub.add_parser("docs", help="List indexed documents").set_defaults(fn=cmd_docs)
    sub.add_parser("serve", help="Start the web UI / API").set_defaults(fn=cmd_serve)

    sp = sub.add_parser("export-feedback", help="Export interaction log as JSONL")
    sp.add_argument("output")
    sp.set_defaults(fn=cmd_export_feedback)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
