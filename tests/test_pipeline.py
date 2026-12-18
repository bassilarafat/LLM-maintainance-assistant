"""Offline tests: no Ollama needed. Uses a deterministic hashed bag-of-words embedder and
synthetic placeholder documents (NOT real radar data)."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

from radar_assistant.assistant import Assistant, Turn
from radar_assistant.config import Settings
from radar_assistant.feedback import FeedbackStore
from radar_assistant.ingest.chunking import split_text
from radar_assistant.ingest.loaders import load_markdown, map_columns, rows_to_error_codes
from radar_assistant.ingest.pipeline import ingest
from radar_assistant.retrieval import rrf_fuse
from radar_assistant.store import KnowledgeStore, code_candidates, fts_query, normalize_code

DIM = 256


class FakeEmbedder:
    def embed(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


class FakeLLM(FakeEmbedder):
    def __init__(self):
        self.last_messages = None

    def chat(self, messages, temperature=None):
        return "standalone query about fake code TST-042"

    def chat_stream(self, messages, temperature=None):
        self.last_messages = messages
        yield from ["Answer ", "citing ", "[1]."]

    def health(self):
        return {"ollama": True}


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "data"
    (data / "error_codes").mkdir(parents=True)
    (data / "known_issues" / "unitA").mkdir(parents=True)
    (data / "manuals" / "unitA").mkdir(parents=True)
    (data / "error_codes" / "codes.csv").write_text(
        "Fault Code,Message,Remedy,Shelf\n"
        "TST-042,Dummy coolant flow low,Check dummy pump and filter,Rack 3\n"
        "TST-100,Dummy waveguide arc,Inspect dummy waveguide,Rack 1\n",
        encoding="utf-8",
    )
    (data / "known_issues" / "unitA" / "issues.md").write_text(
        "# Issues\n\n## Placeholder overheating\nSymptom: placeholder cabinet gets hot.\n"
        "Fix: clean placeholder fan filter.\n\n## Placeholder noise\nSymptom: humming.\n",
        encoding="utf-8",
    )
    (data / "manuals" / "unitA" / "manual.txt").write_text(
        "Placeholder manual. " * 200 + "The dummy magnetron warm-up time is placeholder minutes.",
        encoding="utf-8",
    )
    (data / "error_codes" / "ignored.template.csv").write_text("code\nX1\n", encoding="utf-8")
    s = Settings(data_dir=data, storage_dir=tmp_path / "storage", chunk_size=400,
                 chunk_overlap=50, top_k=4)
    store = KnowledgeStore(s.knowledge_db)
    return s, store


# ------------------------------------------------------------------ unit tests
def test_normalize_and_candidates():
    assert normalize_code("tst-042") == "TST042"
    c = code_candidates("Console shows TST-042 and e 17 after power-up")
    assert "TST042" in c and "E17" in c


def test_fts_query_is_safe():
    assert fts_query('weird "quotes" AND (parens) *') == '"and" OR "parens" OR "quotes" OR "weird"'
    assert fts_query("!!!") is None


def test_split_text_respects_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = split_text(text, 300, 50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_markdown_heading_path():
    secs = load_markdown("# A\nintro\n## B\nbody b\n### C\nbody c\n## D\nbody d")
    assert [s.heading for s in secs] == ["A", "A > B", "A > B > C", "A > D"]


def test_column_mapping_and_records():
    m = map_columns(["Fault Code", "Message", "Possible Cause", "Remedy", "Shelf"])
    assert m == {"Fault Code": "code", "Message": "title", "Possible Cause": "causes",
                 "Remedy": "actions"}
    recs = rows_to_error_codes([{"Fault Code": "X-1", "Message": "m", "Remedy": "r", "Shelf": "3"}])
    assert recs[0].code == "X-1" and recs[0].extra == {"Shelf": "3"}
    with pytest.raises(ValueError):
        rows_to_error_codes([{"foo": "bar"}])


def test_rrf():
    fused = rrf_fuse([["a", "b", "c"], ["b", "c", "d"]])
    assert fused[0][0] == "b"


# ------------------------------------------------------------------ integration
def test_ingest_search_and_incremental(env):
    s, store = env
    rep = ingest(store, FakeEmbedder(), s)
    assert not rep.failed, rep.failed
    assert sorted(rep.added) == ["error_codes/codes.csv", "known_issues/unitA/issues.md",
                                 "manuals/unitA/manual.txt"]
    st = store.stats()
    assert st["error_codes"] == 2 and st["documents"] == 3

    # exact code lookup tolerates spelling variants
    hits = store.lookup_error_codes("what is tst 042?")
    assert hits and hits[0]["code"] == "TST-042" and hits[0]["actions"].startswith("Check")
    assert hits[0]["extra"] == {"Shelf": "Rack 3"}

    # keyword + vector search
    kw = store.keyword_search("magnetron warm-up", 5)
    assert kw and store.get_chunks([kw[0][0]])[kw[0][0]].doc_path == "manuals/unitA/manual.txt"

    # equipment filter keeps "general" docs + matching equipment only
    assert set(store.equipment_list()) == {"general", "unitA"}
    vec = FakeEmbedder().embed(["overheating"])[0]
    for cid, _ in store.vector_search(vec, 50, equipment="unitB"):
        assert store.get_chunks([cid])[cid].equipment == "general"

    # incremental: nothing changes on second run
    rep2 = ingest(store, FakeEmbedder(), s)
    assert len(rep2.unchanged) == 3 and not rep2.added

    # modify + delete
    (s.data_path / "known_issues" / "unitA" / "issues.md").write_text("## New\ntext", encoding="utf-8")
    (s.data_path / "manuals" / "unitA" / "manual.txt").unlink()
    rep3 = ingest(store, FakeEmbedder(), s)
    assert rep3.updated == ["known_issues/unitA/issues.md"]
    assert rep3.removed == ["manuals/unitA/manual.txt"]
    assert store.keyword_search("magnetron", 5) == []


def test_assistant_end_to_end(env):
    s, store = env
    llm = FakeLLM()
    ingest(store, llm, s)
    a = Assistant(s, llm=llm, store=store, feedback=FeedbackStore(s.feedback_db))

    events = list(a.answer_stream("Console shows TST-042, what now?"))
    types = [e["type"] for e in events]
    assert types[0] == "status" and "sources" in types and types[-1] == "done"
    src = next(e for e in events if e["type"] == "sources")["sources"]
    assert src[0]["kind"] == "error_code" and "TST-042" in src[0]["text"]
    # the error-code row must not also appear duplicated as a chunk
    assert sum("Dummy coolant flow low" in x["text"] for x in src) == 1
    user_msg = llm.last_messages[-1]["content"]
    assert "ERROR-CODE TABLE (exact match)" in user_msg

    # follow-up gets condensed, history included
    out = a.answer("and how long does it take?", history=[Turn("user", "TST-042?"),
                                                          Turn("assistant", "Check pump [1].")])
    assert out["search_query"] == "standalone query about fake code TST-042"
    assert out["answer"] == "Answer citing [1]."
    assert a.feedback.rate(out["interaction_id"], 1, "good")
    assert json.dumps(a.feedback.export())


def test_server_sees_ingest_from_another_process(env):
    """A long-running server must pick up changes made by a separate CLI ingest."""
    s, server_store = env
    emb = FakeEmbedder()
    ingest(server_store, emb, s)
    vec = emb.embed(["magnetron warm-up"])[0]
    assert server_store.vector_search(vec, 50)  # matrix now cached in the "server"

    cli_store = KnowledgeStore(s.knowledge_db)  # separate connection = separate process
    (s.data_path / "manuals" / "unitA" / "manual.txt").unlink()
    ingest(cli_store, emb, s)

    ids = {cid for cid, _ in server_store.vector_search(vec, 50)}
    assert ids and all(server_store.get_chunks([i])[i].doc_path != "manuals/unitA/manual.txt"
                       for i in ids)
