"""Integration tests for the real Postgres + pgvector path — Piece 1 of the
Resolve v2 upgrade.

Everything else in this test suite runs on fakes (InMemoryStore,
FakeEmbedder). These tests prove the claims the README makes about the
production storage path:

1. The pgvector extension is live and the chunks table stores embeddings
   as real vector(384) values that pgvector itself can distance-query.
2. Ingesting the sample KB into PostgresStore persists chunks with
   embeddings (count in SQL matches the store's count).
3. Hybrid search served from PostgresStore returns the expected source
   for a known question (same pipeline the eval harness grades).
4. The data survives a brand new store instance, i.e. it lives in
   Postgres, not in process memory.

Requirements: a reachable Postgres with the pgvector image running, e.g.
`docker compose up -d db` from the repo root. The connection URL comes
from RESOLVE_TEST_DATABASE_URL, defaulting to the compose database on
localhost. If Postgres is unreachable, every test here SKIPS, so the
normal offline run stays green.

Embedder note: FakeEmbedder defaults to dim=1024, but the chunks table
column is vector(384) (the real embedder's size). These tests construct
FakeEmbedder(dim=384) on purpose — the mismatch is exactly the kind of
bug an integration test exists to catch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATABASE_URL = os.environ.get(
    "RESOLVE_TEST_DATABASE_URL",
    "postgresql+psycopg://resolve:resolve@localhost:5432/resolve",
)
KB_DIR = PROJECT_ROOT / "data" / "sample_kb"
EMBEDDING_DIM = 384


def _postgres_reachable() -> bool:
    try:
        from sqlalchemy import text

        from app.db import make_engine

        engine = make_engine(DATABASE_URL)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_reachable(),
    reason="Postgres not reachable (start it with: docker compose up -d db)",
)


@pytest.fixture()
def pg_store():
    """A PostgresStore on a clean chunks table, cleaned again afterwards."""
    from sqlalchemy import text

    from app.db import make_engine
    from app.retrieval.store import PostgresStore

    store = PostgresStore(DATABASE_URL)
    store.init_schema()
    engine = make_engine(DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM chunks"))
    yield store
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM chunks"))
    engine.dispose()


@pytest.fixture()
def ingested(pg_store):
    from app.ingestion.pipeline import ingest_directory
    from app.retrieval.embeddings import FakeEmbedder

    embedder = FakeEmbedder(dim=EMBEDDING_DIM)
    ingest_directory(str(KB_DIR), pg_store, embedder, 800, 120)
    return pg_store, embedder


def _sql_one(sql: str, **params):
    from sqlalchemy import text

    from app.db import make_engine

    engine = make_engine(DATABASE_URL)
    try:
        with engine.connect() as conn:
            return conn.execute(text(sql), params).first()
    finally:
        engine.dispose()


def test_pgvector_extension_live(pg_store):
    row = _sql_one("SELECT extname FROM pg_extension WHERE extname = 'vector'")
    assert row is not None, "pgvector extension is not installed"


def test_ingest_persists_chunks_with_real_vectors(ingested):
    store, _ = ingested
    assert store.count() > 0
    row = _sql_one(
        "SELECT count(*), count(embedding) FROM chunks"
    )
    assert row[0] == store.count()
    assert row[1] == store.count(), "every chunk must carry an embedding"
    dims = _sql_one("SELECT vector_dims(embedding) FROM chunks LIMIT 1")
    assert dims[0] == EMBEDDING_DIM


def test_pgvector_can_distance_query_the_stored_embeddings(ingested):
    store, embedder = ingested
    probe = embedder.embed(["How do I reset my password if I forgot it?"])[0]
    probe_literal = "[" + ",".join(str(x) for x in probe) + "]"
    row = _sql_one(
        "SELECT source FROM chunks ORDER BY embedding <=> :probe LIMIT 1",
        probe=probe_literal,
    )
    assert row is not None
    assert row[0] == "password-reset.md"


def test_search_served_from_postgres_finds_expected_source(ingested):
    store, embedder = ingested
    from app.retrieval.search import HybridSearcher

    searcher = HybridSearcher(store=store, embedder=embedder)
    results = searcher.search("How do I reset my password if I forgot it?", top_k=5)
    sources = [r.chunk.source for r in results]
    assert "password-reset.md" in sources


def test_data_survives_a_fresh_store_instance(ingested):
    store, _ = ingested
    from app.retrieval.store import PostgresStore

    fresh = PostgresStore(DATABASE_URL)
    assert fresh.count() == store.count()
    assert {c.source for c in fresh.all_chunks()} == {
        c.source for c in store.all_chunks()
    }
