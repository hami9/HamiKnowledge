"""In-memory data store for workspaces, documents, and chunks.

Enforces workspace isolation and document lifecycle transitions.

Thread safety: one reentrant lock guards every dict in the store, so each
method is atomic and readers never iterate a dict another thread is
changing. Two check-then-act flows span several store calls, so they take
a per-key lock from the store instead: ingesting the same content twice
(`ingest_lock`) and reindexing or deleting one document (`document_lock`).
Different keys still run in parallel. Lock order is always keyed lock,
then store lock, then the query cache lock; nothing takes them in the
reverse order.
"""

from __future__ import annotations

import datetime as dt
import threading
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING
from uuid import UUID

from db.cache import global_query_cache
from db.models import Document, DocumentStatus, DocumentVersion, Workspace

if TYPE_CHECKING:
    from retrieval.protocols import Chunk

# ("ingest", workspace_id, content_hash) or ("document", workspace_id, document_id)
_KeyedLockKey = tuple[str, UUID, str]


class MemoryStore:
    """Thread-safe in-memory store enforcing tenant boundaries."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.workspaces: dict[UUID, Workspace] = {}
        # (workspace_id, document_id) -> Document
        self.documents: dict[tuple[UUID, UUID], Document] = {}
        # (workspace_id, content_hash) -> Document
        self.documents_by_hash: dict[tuple[UUID, str], Document] = {}
        # (workspace_id, document_id) -> list[DocumentVersion]
        self.versions: dict[tuple[UUID, UUID], list[DocumentVersion]] = {}
        # (workspace_id, document_id) -> list[Chunk]
        self.chunks: dict[tuple[UUID, UUID], list[Chunk]] = {}
        # (workspace_id, chunk_id) -> list[float]
        self.embeddings: dict[tuple[UUID, str], list[float]] = {}
        # Per-key locks with a reference count, so idle keys are dropped.
        self._keyed_locks: dict[_KeyedLockKey, tuple[threading.RLock, int]] = {}

    @contextmanager
    def _keyed_lock(self, key: _KeyedLockKey) -> Iterator[None]:
        with self._lock:
            lock, refs = self._keyed_locks.get(key, (threading.RLock(), 0))
            self._keyed_locks[key] = (lock, refs + 1)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._lock:
                current_lock, refs = self._keyed_locks[key]
                if refs == 1:
                    del self._keyed_locks[key]
                else:
                    self._keyed_locks[key] = (current_lock, refs - 1)

    def ingest_lock(
        self, workspace_id: UUID, content_hash: str
    ) -> AbstractContextManager[None]:
        """Serialize ingests of identical content in one workspace.

        The deduplication check and the ingest that follows it must be one
        unit, or two identical uploads both pass the check and both create
        a document. Use as ``with store.ingest_lock(...):``.
        """
        return self._keyed_lock(("ingest", workspace_id, content_hash))

    def document_lock(
        self, workspace_id: UUID, document_id: UUID
    ) -> AbstractContextManager[None]:
        """Serialize reindex and delete for one document.

        Use as ``with store.document_lock(...):``. `delete_document`
        already takes this lock itself.
        """
        return self._keyed_lock(("document", workspace_id, str(document_id)))

    def create_workspace(self, workspace: Workspace) -> Workspace:
        with self._lock:
            self.workspaces[workspace.workspace_id] = workspace
            return workspace

    def create_workspace_if_slug_free(self, workspace: Workspace) -> Workspace | None:
        """Create a workspace only if no workspace uses its slug yet.

        Returns the workspace, or None when the slug is taken. The check
        and the insert are one atomic step.
        """
        with self._lock:
            if any(ws.slug == workspace.slug for ws in self.workspaces.values()):
                return None
            self.workspaces[workspace.workspace_id] = workspace
            return workspace

    def get_workspace(self, workspace_id: UUID) -> Workspace | None:
        with self._lock:
            return self.workspaces.get(workspace_id)

    def list_workspaces(self) -> list[Workspace]:
        with self._lock:
            return sorted(self.workspaces.values(), key=lambda w: w.created_at)

    def save_document(self, doc: Document) -> Document:
        with self._lock:
            doc.updated_at = dt.datetime.now(dt.UTC)
            self.documents[(doc.workspace_id, doc.document_id)] = doc
            if doc.status == DocumentStatus.READY:
                self.documents_by_hash[(doc.workspace_id, doc.content_hash)] = doc
            elif (
                (doc.workspace_id, doc.content_hash) in self.documents_by_hash
                and doc.status in (DocumentStatus.DELETING, DocumentStatus.FAILED)
            ):
                self.documents_by_hash.pop((doc.workspace_id, doc.content_hash), None)
            return doc

    def get_document(self, workspace_id: UUID, document_id: UUID) -> Document | None:
        with self._lock:
            return self.documents.get((workspace_id, document_id))

    def list_documents(
        self,
        workspace_id: UUID,
        include_deleting: bool = False,
    ) -> list[Document]:
        with self._lock:
            docs: list[Document] = []
            for (ws_id, _), doc in self.documents.items():
                if ws_id == workspace_id:
                    if not include_deleting and doc.status == DocumentStatus.DELETING:
                        continue
                    docs.append(doc)
            return sorted(docs, key=lambda d: d.created_at, reverse=True)

    def find_document_by_hash(self, workspace_id: UUID, content_hash: str) -> Document | None:
        with self._lock:
            doc = self.documents_by_hash.get((workspace_id, content_hash))
            if doc and doc.status == DocumentStatus.READY:
                return doc
            return None

    def save_version(self, version: DocumentVersion) -> DocumentVersion:
        with self._lock:
            key = (version.workspace_id, version.document_id)
            self.versions.setdefault(key, []).append(version)
            return version

    def get_document_version(
        self,
        workspace_id: UUID,
        document_id: UUID,
    ) -> DocumentVersion | None:
        """Return the latest version for a document within the workspace."""
        with self._lock:
            versions = self.versions.get((workspace_id, document_id), [])
            if not versions:
                return None
            return versions[-1]

    def get_document_excerpt(
        self,
        workspace_id: UUID,
        document_id: UUID,
        start_char: int,
        end_char: int,
    ) -> str | None:
        """Return the raw text substring at exact character offsets with authorization checks."""
        with self._lock:
            doc = self.get_document(workspace_id, document_id)
            if not doc or doc.status in (DocumentStatus.DELETING, DocumentStatus.FAILED):
                return None
            version = self.get_document_version(workspace_id, document_id)
            if not version:
                return None
            if start_char < 0 or end_char < start_char or end_char > len(version.raw_text):
                return None
            return version.raw_text[start_char:end_char]

    def save_chunks(
        self,
        workspace_id: UUID,
        document_id: UUID,
        chunks: list[Chunk],
    ) -> None:
        with self._lock:
            self.chunks[(workspace_id, document_id)] = list(chunks)

    def save_embeddings(
        self,
        workspace_id: UUID,
        document_id: UUID,
        embeddings: dict[str, list[float]],
    ) -> None:
        """Persist chunk embeddings scoped to workspace."""
        with self._lock:
            for chunk_id, vector in embeddings.items():
                self.embeddings[(workspace_id, chunk_id)] = list(vector)

    def get_chunk_embedding(
        self,
        workspace_id: UUID,
        chunk_id: str,
    ) -> list[float] | None:
        with self._lock:
            vector = self.embeddings.get((workspace_id, chunk_id))
            return list(vector) if vector is not None else None

    def get_active_workspace_embeddings(
        self,
        workspace_id: UUID,
    ) -> dict[str, list[float]]:
        """Return active chunk embeddings for READY documents in the workspace."""
        with self._lock:
            active_chunks = self.get_active_workspace_chunks(workspace_id)
            active_ids = {c.chunk_id for c in active_chunks}
            return {
                chunk_id: list(vec)
                for (ws_id, chunk_id), vec in self.embeddings.items()
                if ws_id == workspace_id and chunk_id in active_ids
            }

    def get_chunks_for_document(
        self,
        workspace_id: UUID,
        document_id: UUID,
    ) -> list[Chunk]:
        with self._lock:
            return list(self.chunks.get((workspace_id, document_id), []))

    def get_active_workspace_chunks(self, workspace_id: UUID) -> list[Chunk]:
        """Return all chunks in workspace whose document is in READY status."""
        with self._lock:
            active: list[Chunk] = []
            for (ws_id, doc_id), chunk_list in self.chunks.items():
                if ws_id == workspace_id:
                    doc = self.get_document(workspace_id, doc_id)
                    if doc and doc.status == DocumentStatus.READY:
                        active.extend(chunk_list)
            return active

    def delete_document(self, workspace_id: UUID, document_id: UUID) -> bool:
        """Immediately exclude document from queries by marking as DELETING and clearing chunks.

        Invalidates all cached queries and bumps workspace permission version.
        Waits for a reindex of the same document to finish first.
        """
        with self.document_lock(workspace_id, document_id), self._lock:
            key = (workspace_id, document_id)
            doc = self.documents.get(key)
            if not doc:
                return False

            doc.status = DocumentStatus.DELETING
            doc.updated_at = dt.datetime.now(dt.UTC)
            self.documents_by_hash.pop((workspace_id, doc.content_hash), None)
            # Immediately revoke chunks and embeddings from active retrieval queries
            chunks_to_remove = self.chunks.pop(key, [])
            for chunk in chunks_to_remove:
                self.embeddings.pop((workspace_id, chunk.chunk_id), None)

            # Invalidate query cache for this workspace immediately
            global_query_cache.bump_permission_version(workspace_id)
            return True

    def atomic_replace_document_index(
        self,
        workspace_id: UUID,
        document_id: UUID,
        new_doc: Document,
        new_version: DocumentVersion,
        new_chunks: list[Chunk],
        new_embeddings: dict[str, list[float]],
    ) -> None:
        """Atomically activate a newly indexed document version.

        In accordance with roadmap invariants:
        A new index version activates only after every required stage succeeds;
        the previous valid version stays usable through any failed reindex attempt.
        """
        with self._lock:
            key = (workspace_id, document_id)
            # Update versions list
            self.versions.setdefault(key, []).append(new_version)
            # Save new chunks
            self.chunks[key] = list(new_chunks)
            # Save new embeddings
            for chunk_id, vector in new_embeddings.items():
                self.embeddings[(workspace_id, chunk_id)] = list(vector)
            # Update document record
            new_doc.status = DocumentStatus.READY
            new_doc.updated_at = dt.datetime.now(dt.UTC)
            self.documents[key] = new_doc
            self.documents_by_hash[(workspace_id, new_doc.content_hash)] = new_doc
            # Invalidate query cache for this workspace
            global_query_cache.bump_permission_version(workspace_id)


# Global singleton instance for memory-backed operation
global_store = MemoryStore()
