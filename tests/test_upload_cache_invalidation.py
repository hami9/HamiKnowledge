"""Tests that uploading a new document invalidates cached query answers.

Regression: the query cache key used a fixed corpus version and ingestion
never invalidated the cache, so asking a question, uploading the document
that answers it, and asking again returned the stale cached abstention.
"""

from __future__ import annotations

import io
import uuid

from fastapi.testclient import TestClient

from apps.api.deps import get_ingestion_service, get_store
from apps.api.main import create_app
from db.cache import global_query_cache
from db.memory_store import MemoryStore
from ingestion.chunker import HeadingAwareChunker
from ingestion.service import IngestionService
from retrieval.embeddings import DeterministicEmbeddingAdapter

DOC_TEXT = (
    "# Pod Security Standards\n\n"
    "Pod Security Standards define three different isolation profiles for workloads:\n"
    "Privileged, Baseline, and Restricted.\n"
    "The Restricted profile enforces hardening best practices."
)
QUESTION = {"query": "What are the Pod Security Standards profiles?", "variant": "B3"}


def _setup_test_client() -> TestClient:
    test_store = MemoryStore()
    app = create_app()
    app.dependency_overrides[get_store] = lambda: test_store
    app.dependency_overrides[get_ingestion_service] = lambda: IngestionService(
        store=test_store,
        chunker=HeadingAwareChunker(),
        embedder=DeterministicEmbeddingAdapter(),
    )
    return TestClient(app)


def _create_workspace(client: TestClient) -> str:
    slug = f"upload-cache-{uuid.uuid4().hex[:8]}"
    resp = client.post("/v1/workspaces", json={"name": "Upload Cache", "slug": slug})
    assert resp.status_code == 201
    return str(resp.json()["workspace_id"])


def _upload(client: TestClient, workspace_id: str) -> dict[str, object]:
    resp = client.post(
        f"/v1/workspaces/{workspace_id}/documents/upload",
        files={"file": ("pod-security.md", io.BytesIO(DOC_TEXT.encode("utf-8")), "text/markdown")},
    )
    assert resp.status_code == 201
    data: dict[str, object] = resp.json()
    return data


def test_upload_invalidates_cached_abstention() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    # 1. Ask before the answering document exists: abstention, now cached.
    before = client.post(f"/v1/workspaces/{workspace_id}/query", json=QUESTION)
    assert before.status_code == 200
    assert before.json()["abstained"]
    assert len(before.json()["citations"]) == 0
    corpus_before = global_query_cache.get_corpus_version(workspace_id)

    # 2. Upload the document that answers the question.
    uploaded = _upload(client, workspace_id)
    assert uploaded["status"] == "READY"
    assert uploaded["is_duplicate"] is False
    assert global_query_cache.get_corpus_version(workspace_id) != corpus_before

    # 3. The same question must now be answered from the new document,
    #    not served the stale cached abstention.
    after = client.post(f"/v1/workspaces/{workspace_id}/query", json=QUESTION)
    assert after.status_code == 200
    assert not after.json()["abstained"]
    assert len(after.json()["citations"]) >= 1
    assert after.json()["citations"][0]["document_id"] == uploaded["document_id"]


def test_duplicate_upload_keeps_cached_answer() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    uploaded = _upload(client, workspace_id)
    assert uploaded["is_duplicate"] is False

    first = client.post(f"/v1/workspaces/{workspace_id}/query", json=QUESTION)
    assert first.status_code == 200
    assert not first.json()["abstained"]
    corpus_before = global_query_cache.get_corpus_version(workspace_id)

    # Re-uploading identical content changes nothing, so the corpus
    # version stays put and the cached answer is still served as-is.
    duplicate = _upload(client, workspace_id)
    assert duplicate["is_duplicate"] is True
    assert duplicate["document_id"] == uploaded["document_id"]
    assert global_query_cache.get_corpus_version(workspace_id) == corpus_before

    second = client.post(f"/v1/workspaces/{workspace_id}/query", json=QUESTION)
    assert second.status_code == 200
    assert second.json() == first.json()
