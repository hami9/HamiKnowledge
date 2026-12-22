"""Tests that only real UTF-8 text documents are ingested.

Regression: SUPPORTED_CONTENT_TYPES was defined but never checked, and a
latin-1 fallback decoded any binary, so a PDF or image uploaded as .md
became a READY document of garbage instead of a clean rejection.
"""

from __future__ import annotations

import io
import uuid

from fastapi.testclient import TestClient
from httpx import Response

from apps.api.deps import get_ingestion_service, get_store
from apps.api.main import create_app
from db.memory_store import MemoryStore
from ingestion.chunker import HeadingAwareChunker
from ingestion.service import IngestionService
from retrieval.embeddings import DeterministicEmbeddingAdapter

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4
DOC_TEXT = (
    "# Pod Security Standards\n\n"
    "Pod Security Standards define three different isolation profiles for workloads:\n"
    "Privileged, Baseline, and Restricted.\n"
    "The Restricted profile enforces hardening best practices."
)
PERSIAN_TEXT = (
    "# استانداردهای امنیتی پاد\n\n"
    "استانداردهای امنیتی پاد سه پروفایل جداسازی برای بارهای کاری تعریف می‌کنند:\n"
    "Privileged و Baseline و Restricted.\n"
    "پروفایل Restricted بهترین روش‌های سخت‌سازی را اعمال می‌کند."
)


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
    slug = f"upload-validation-{uuid.uuid4().hex[:8]}"
    resp = client.post("/v1/workspaces", json={"name": "Upload Validation", "slug": slug})
    assert resp.status_code == 201
    return str(resp.json()["workspace_id"])


def _upload(
    client: TestClient,
    workspace_id: str,
    filename: str,
    content: bytes,
    content_type: str,
) -> Response:
    response: Response = client.post(
        f"/v1/workspaces/{workspace_id}/documents/upload",
        files={"file": (filename, io.BytesIO(content), content_type)},
    )
    return response


def test_binary_upload_is_rejected() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    resp = _upload(client, workspace_id, "doc.md", PNG_BYTES, "text/markdown")
    assert resp.status_code == 400
    assert "UTF-8" in resp.json()["detail"]

    docs = client.get(f"/v1/workspaces/{workspace_id}/documents").json()
    assert all(doc["status"] != "READY" for doc in docs)


def test_nul_bytes_are_rejected() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    resp = _upload(
        client, workspace_id, "doc.md", b"# Title\n\nHello\x00world", "text/markdown"
    )
    assert resp.status_code == 400
    assert "binary" in resp.json()["detail"]


def test_unsupported_content_type_is_rejected() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    resp = _upload(
        client, workspace_id, "doc.md", DOC_TEXT.encode("utf-8"), "application/pdf"
    )
    assert resp.status_code == 400
    assert "Unsupported content type" in resp.json()["detail"]

    docs = client.get(f"/v1/workspaces/{workspace_id}/documents").json()
    assert docs == []


def test_charset_parameter_and_case_are_accepted() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    resp = _upload(
        client,
        workspace_id,
        "doc.md",
        DOC_TEXT.encode("utf-8"),
        "Text/Markdown; charset=UTF-8",
    )
    assert resp.status_code == 201
    assert resp.json()["status"] == "READY"
    assert resp.json()["content_type"] == "text/markdown"


def test_non_utf8_charset_is_rejected() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    resp = _upload(
        client,
        workspace_id,
        "doc.txt",
        "café".encode("latin-1"),
        "text/plain; charset=latin-1",
    )
    assert resp.status_code == 400
    assert "charset" in resp.json()["detail"]


def test_persian_utf8_upload_is_queryable() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    resp = _upload(
        client, workspace_id, "doc.md", PERSIAN_TEXT.encode("utf-8"), "text/markdown"
    )
    assert resp.status_code == 201
    assert resp.json()["status"] == "READY"

    answer = client.post(
        f"/v1/workspaces/{workspace_id}/query",
        json={"query": "استانداردهای امنیتی پاد چه پروفایل‌هایی تعریف می‌کنند؟", "variant": "B3"},
    )
    assert answer.status_code == 200
    assert not answer.json()["abstained"]
    assert len(answer.json()["citations"]) >= 1


def test_binary_reindex_is_rejected_and_old_version_stays() -> None:
    client = _setup_test_client()
    workspace_id = _create_workspace(client)

    uploaded = _upload(
        client, workspace_id, "doc.md", DOC_TEXT.encode("utf-8"), "text/markdown"
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document_id"]

    resp = client.post(
        f"/v1/workspaces/{workspace_id}/documents/{document_id}/reindex",
        files={"file": ("doc.md", io.BytesIO(PNG_BYTES), "text/markdown")},
    )
    assert resp.status_code == 422
    assert "UTF-8" in resp.json()["detail"] or "binary" in resp.json()["detail"]

    # The previous version is still active and answerable.
    docs = client.get(f"/v1/workspaces/{workspace_id}/documents").json()
    assert docs[0]["status"] == "READY"
    answer = client.post(
        f"/v1/workspaces/{workspace_id}/query",
        json={"query": "What are the Pod Security Standards profiles?", "variant": "B3"},
    )
    assert answer.status_code == 200
    assert not answer.json()["abstained"]
    assert answer.json()["citations"][0]["document_id"] == document_id
