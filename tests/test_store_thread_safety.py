"""Concurrency tests for the in-memory store.

Regression: only delete and replace took the store lock. Identical uploads
racing each other each passed the deduplication check and created their
own document, and listing documents while another thread saved one raised
RuntimeError: dictionary changed size during iteration.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from uuid import UUID, uuid4

from db.memory_store import MemoryStore
from db.models import Document, DocumentStatus, Workspace
from ingestion.chunker import HeadingAwareChunker
from ingestion.service import IngestionService
from retrieval.embeddings import DeterministicEmbeddingAdapter

CONTENT = (
    "# Pod Security\n\n" + "Pod security standards define isolation profiles. " * 20
).encode()


def _store_with_workspace() -> tuple[MemoryStore, UUID]:
    store = MemoryStore()
    workspace_id = uuid4()
    store.create_workspace(
        Workspace(workspace_id=workspace_id, name="Concurrent", slug="concurrent-ws")
    )
    return store, workspace_id


def _service(store: MemoryStore) -> IngestionService:
    # A fresh service per thread, like the API dependency does per request.
    return IngestionService(
        store=store,
        chunker=HeadingAwareChunker(),
        embedder=DeterministicEmbeddingAdapter(),
    )


def _run_together(workers: list[Callable[[], None]]) -> list[BaseException]:
    """Start every worker at the same moment; return any errors they raised."""
    barrier = threading.Barrier(len(workers))
    errors: list[BaseException] = []

    def run(worker: Callable[[], None]) -> None:
        try:
            barrier.wait(timeout=30)
            worker()
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(worker,)) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads), "a worker deadlocked"
    return errors


def test_identical_uploads_create_one_document() -> None:
    store, workspace_id = _store_with_workspace()
    results: list[tuple[UUID, bool]] = []

    def upload() -> None:
        doc, is_new = _service(store).ingest_document(workspace_id, "doc.md", CONTENT)
        results.append((doc.document_id, is_new))

    errors = _run_together([upload] * 16)

    assert errors == []
    assert len(results) == 16
    assert sum(1 for _, is_new in results if is_new) == 1
    assert len({document_id for document_id, _ in results}) == 1
    documents = store.list_documents(workspace_id)
    assert len(documents) == 1
    assert documents[0].status == DocumentStatus.READY
    chunks = store.get_active_workspace_chunks(workspace_id)
    assert chunks
    assert set(store.get_active_workspace_embeddings(workspace_id)) == {
        chunk.chunk_id for chunk in chunks
    }


def test_uploads_reads_and_deletes_together() -> None:
    store, workspace_id = _store_with_workspace()
    seeded_ids: list[UUID] = []
    for index in range(8):
        doc, _ = _service(store).ingest_document(
            workspace_id, f"seed-{index}.md", f"# Seed {index}\n\nSeed text {index}.".encode()
        )
        seeded_ids.append(doc.document_id)

    def make_upload(index: int) -> Callable[[], None]:
        def upload() -> None:
            _service(store).ingest_document(
                workspace_id,
                f"doc-{index}.md",
                f"# Doc {index}\n\nUnique text for document {index}.".encode(),
            )

        return upload

    def read() -> None:
        for _ in range(50):
            store.list_documents(workspace_id)
            store.list_workspaces()
            store.get_active_workspace_chunks(workspace_id)
            store.get_active_workspace_embeddings(workspace_id)
            for document_id in seeded_ids:
                store.get_document(workspace_id, document_id)
                store.get_chunks_for_document(workspace_id, document_id)

    def make_delete(document_id: UUID) -> Callable[[], None]:
        def delete() -> None:
            assert store.delete_document(workspace_id, document_id)

        return delete

    workers: list[Callable[[], None]] = [make_upload(i) for i in range(8)]
    workers += [read] * 4
    workers += [make_delete(document_id) for document_id in seeded_ids[:4]]

    errors = _run_together(workers)

    assert errors == []
    documents = store.list_documents(workspace_id)
    # 8 seeded - 4 deleted + 8 uploaded, all READY, no duplicates.
    assert len(documents) == 12
    assert len({doc.document_id for doc in documents}) == 12
    assert all(doc.status == DocumentStatus.READY for doc in documents)
    chunks = store.get_active_workspace_chunks(workspace_id)
    assert set(store.get_active_workspace_embeddings(workspace_id)) == {
        chunk.chunk_id for chunk in chunks
    }


def test_workspace_slug_is_created_once() -> None:
    store = MemoryStore()
    created: list[Workspace] = []

    def create() -> None:
        workspace = store.create_workspace_if_slug_free(
            Workspace(name="Same", slug="same-slug")
        )
        if workspace is not None:
            created.append(workspace)

    errors = _run_together([create] * 16)

    assert errors == []
    assert len(created) == 1
    assert [ws.slug for ws in store.list_workspaces()] == ["same-slug"]


def test_concurrent_reindex_stays_consistent() -> None:
    store, workspace_id = _store_with_workspace()
    doc, _ = _service(store).ingest_document(workspace_id, "doc.md", CONTENT)

    def make_reindex(index: int) -> Callable[[], None]:
        def reindex() -> None:
            _service(store).reindex_document(
                workspace_id,
                doc.document_id,
                f"# Version {index}\n\nReplacement text {index}.".encode(),
                source_version=f"v{index}",
            )

        return reindex

    errors = _run_together([make_reindex(i) for i in range(8)])

    assert errors == []
    final = store.get_document(workspace_id, doc.document_id)
    assert final is not None
    assert final.status == DocumentStatus.READY
    version = store.get_document_version(workspace_id, doc.document_id)
    assert version is not None
    # The active chunks and embeddings belong to the winning version.
    assert version.source_version == final.source_version
    chunks = store.get_chunks_for_document(workspace_id, doc.document_id)
    assert chunks
    assert all(chunk.source_version == final.source_version for chunk in chunks)
    assert set(store.get_active_workspace_embeddings(workspace_id)) == {
        chunk.chunk_id for chunk in chunks
    }


def test_returned_lists_are_copies() -> None:
    store, workspace_id = _store_with_workspace()
    doc, _ = _service(store).ingest_document(workspace_id, "doc.md", CONTENT)

    chunks = store.get_chunks_for_document(workspace_id, doc.document_id)
    chunk_count = len(chunks)
    chunks.clear()
    assert len(store.get_chunks_for_document(workspace_id, doc.document_id)) == chunk_count

    embeddings = store.get_active_workspace_embeddings(workspace_id)
    chunk_id, vector = next(iter(embeddings.items()))
    vector.clear()
    stored = store.get_chunk_embedding(workspace_id, chunk_id)
    assert stored is not None
    assert stored != []


def test_save_and_list_churn() -> None:
    store, workspace_id = _store_with_workspace()

    def make_saver(index: int) -> Callable[[], None]:
        def save() -> None:
            for round_ in range(250):
                store.save_document(
                    Document(
                        document_id=uuid4(),
                        workspace_id=workspace_id,
                        filename=f"doc-{index}-{round_}.md",
                        content_type="text/markdown",
                        content_hash=f"{index}{round_:063d}",
                        status=DocumentStatus.READY,
                        byte_size=1,
                    )
                )

        return save

    def read() -> None:
        for _ in range(250):
            store.list_documents(workspace_id)
            store.get_active_workspace_chunks(workspace_id)
            store.get_active_workspace_embeddings(workspace_id)

    errors = _run_together([make_saver(i) for i in range(4)] + [read] * 4)

    assert errors == []
    assert len(store.list_documents(workspace_id)) == 1000
