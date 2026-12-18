"""Evaluate retrieval (and optionally answers) against a JSONL question set.

    python eval/run_eval.py eval/questions.jsonl            # retrieval only (fast)
    python eval/run_eval.py eval/questions.jsonl --answers  # also generate answers and check keywords

Each line: {"question": str,
            "expected_sources": [doc path prefix, ...],   # relative to data/
            "expected_pages": [int, ...],                 # optional
            "expected_codes": [str, ...],                 # optional - must be found by exact lookup
            "must_mention": [str, ...],                   # optional - checked in generated answer
            "equipment": str}                             # optional
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar_assistant.assistant import Assistant  # noqa: E402
from radar_assistant.store import normalize_code  # noqa: E402


def first_hit_rank(sources: list, case: dict) -> int | None:
    exp_docs = case.get("expected_sources") or []
    exp_pages = set(case.get("expected_pages") or [])
    for rank, s in enumerate(sources, start=1):
        if exp_docs and not any(s.doc_path.startswith(d) for d in exp_docs):
            continue
        if exp_pages and s.page not in exp_pages:
            continue
        if exp_docs or exp_pages:
            return rank
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--answers", action="store_true")
    args = ap.parse_args()

    cases = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    a = Assistant()
    hits, rr, code_ok, code_total, kw_ok, kw_total = 0, 0.0, 0, 0, 0, 0
    for i, c in enumerate(cases, 1):
        res = a.retriever.retrieve(c["question"], equipment=c.get("equipment"), top_k=args.k)
        rank = first_hit_rank(res.sources, c)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        status = f"hit@{rank}" if rank else "MISS"

        if c.get("expected_codes"):
            found = {normalize_code(s.title.removeprefix("Error code ")) for s in res.sources
                     if s.kind == "error_code"}
            for code in c["expected_codes"]:
                code_total += 1
                code_ok += normalize_code(code) in found

        if args.answers and c.get("must_mention"):
            ans = a.answer(c["question"], equipment=c.get("equipment"))["answer"].lower()
            missing = [m for m in c["must_mention"] if m.lower() not in ans]
            kw_total += 1
            kw_ok += not missing
            if missing:
                status += f"  answer missing: {missing}"
        print(f"[{i:>3}] {status:<10} {c['question'][:90]}")

    n = len(cases) or 1
    print(f"\nRetrieval hit@{args.k}: {hits / n:.1%}   MRR: {rr / n:.3f}   (n={len(cases)})")
    if code_total:
        print(f"Exact error-code lookup: {code_ok}/{code_total}")
    if kw_total:
        print(f"Answers containing all required keywords: {kw_ok}/{kw_total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
