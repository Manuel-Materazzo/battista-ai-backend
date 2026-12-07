from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from connectors.qdrant_vector_store import QdrantVectorStore
from connectors.rustfs_status_publisher import DocumentStatus, RustFSStatusPublisher
from processors.reranked_rag_question_answerer import RerankedRAGQuestionAnswerer
from processors.resilient_document_store import (
    DocumentStatusTracker,
    ResilientQdrantDocumentStore,
)
from server.qa_scoped_rest_server import QAScopedRestServer


class FakeSentenceTransformerModel:
    def encode(self, texts: list[str], **kwargs):
        return [[float(idx + 1), 0.5, 0.25] for idx, _ in enumerate(texts)]


class FakeSentenceTransformerEmbedder:
    def __init__(self):
        self.model = FakeSentenceTransformerModel()
        self.kwargs = {"show_progress_bar": False}


class FakeAsyncSingleEmbedder:
    async def __wrapped__(self, text: str) -> list[float]:
        return [0.25, 0.75, 0.5]


def _make_qdrant_store_recording(requests_log: list, *, fail_upsert: bool = False):
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        requests_log.append((request.method, str(request.url), body))
        if request.method == "GET" and "/collections/" in request.url.path:
            return httpx.Response(200, json={"result": {"status": "green"}})
        if fail_upsert and request.method == "PUT" and "/points" in request.url.path:
            return httpx.Response(500, json={"status": "error"})
        if request.method == "POST" and "/points/search" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "id": "p1",
                            "score": 0.88,
                            "payload": {
                                "text": "Matched chunk",
                                "metadata": {"path": "rules/towny.md"},
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"result": True})

    def sync_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        requests_log.append((request.method, str(request.url), body))
        return httpx.Response(200, json={"result": True})

    return QdrantVectorStore(
        url="http://qdrant:6333",
        collection_name="test_collection",
        client=httpx.Client(transport=httpx.MockTransport(sync_handler)),
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


@pytest.mark.asyncio
async def test_process_document_happy_path_and_rustfs_publish():
    requests_log: list = []
    qdrant = _make_qdrant_store_recording(requests_log)
    mock_s3 = MagicMock()
    publisher = RustFSStatusPublisher(
        endpoint_url="http://rustfs:9000",
        bucket_name="indexing-status",
        s3_client=mock_s3,
    )

    store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=FakeSentenceTransformerEmbedder(),
        vector_store=qdrant,
        parser=lambda raw: [(raw.decode("utf-8"), {"source": "unit"})],
        splitter=lambda text: [(part, {}) for part in text.split("\n\n") if part.strip()],
        status_publisher=publisher,
    )

    result = await store.process_document(
        "file-1",
        b"Chunk one\n\nChunk two",
        {"path": "guides/intro.md", "modified_at": 100, "_file_id": "file-1"},
    )

    assert result["status"] == "READY"
    assert result["chunks"] == 2
    assert result["error"] is None
    assert result["error_stage"] is None
    assert "_file_id" not in result["metadata"]

    upsert_calls = [c for c in requests_log if c[0] == "PUT" and "/points?wait=true" in c[1]]
    assert len(upsert_calls) == 1
    assert len(upsert_calls[0][2]["points"]) == 2

    store.handle_processing_result(result)
    docs = store.status_tracker.list_documents(return_status=True)
    assert len(docs) == 1
    assert docs[0]["_indexing_status"] == "READY"
    assert docs[0]["_chunks"] == 2

    mock_s3.put_object.assert_called_once()
    put_body = json.loads(mock_s3.put_object.call_args.kwargs["Body"].decode("utf-8"))
    assert put_body["status"] == "READY"
    assert put_body["chunks"] == 2
    assert put_body["storage_key"] == "guides/intro.md"


@pytest.mark.asyncio
async def test_process_document_parse_exception_and_empty_failure():
    requests_log: list = []
    qdrant = _make_qdrant_store_recording(requests_log)
    mock_s3 = MagicMock()
    publisher = RustFSStatusPublisher(
        endpoint_url="http://rustfs:9000",
        bucket_name="indexing-status",
        s3_client=mock_s3,
    )

    def failing_parser(_raw: bytes):
        raise ValueError("corrupt PDF stream")

    store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=FakeAsyncSingleEmbedder(),
        vector_store=qdrant,
        parser=failing_parser,
        status_publisher=publisher,
    )

    res = await store.process_document("f-bad", b"bad", {"path": "broken.pdf", "modified_at": 1})
    assert res["status"] == "FAILED"
    assert res["error_stage"] == "parse"
    assert "corrupt PDF stream" in res["error"]
    # Qdrant must not be called when parse fails
    assert requests_log == []

    store.handle_processing_result(res)
    put_body = json.loads(mock_s3.put_object.call_args.kwargs["Body"].decode("utf-8"))
    assert put_body["status"] == "FAILED"
    assert put_body["error_stage"] == "parse"

    empty_store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=FakeAsyncSingleEmbedder(),
        vector_store=qdrant,
        parser=lambda _raw: [("   \n  ", {})],
    )
    res_empty = await empty_store.process_document("f-empty", b"   ", {"path": "empty.pdf"})
    assert res_empty["status"] == "FAILED"
    assert res_empty["error_stage"] == "parse"


@pytest.mark.asyncio
async def test_process_document_split_embed_and_vector_store_failures():
    requests_log: list = []
    qdrant = _make_qdrant_store_recording(requests_log)

    # 1. Split failure (0 chunks)
    split_fail_store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=FakeAsyncSingleEmbedder(),
        vector_store=qdrant,
        parser=lambda _raw: [("hello", {})],
        splitter=lambda _text: [],
    )
    res_split = await split_fail_store.process_document("f-split", b"hello", {"path": "a.txt"})
    assert res_split["status"] == "FAILED"
    assert res_split["error_stage"] == "split"

    # 2. Embed failure (NaN vector)
    embed_fail_store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=lambda _text: [float("nan"), 0.1],
        vector_store=qdrant,
        parser=lambda _raw: [("hello", {})],
        splitter=lambda text: [(text, {})],
    )
    res_embed = await embed_fail_store.process_document("f-embed", b"hello", {"path": "b.txt"})
    assert res_embed["status"] == "FAILED"
    assert res_embed["error_stage"] == "embed"
    assert "NaN" in res_embed["error"]

    # 3. Vector store failure (HTTP 500)
    failing_qdrant = _make_qdrant_store_recording(requests_log, fail_upsert=True)
    vs_fail_store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=FakeAsyncSingleEmbedder(),
        vector_store=failing_qdrant,
        parser=lambda _raw: [("hello", {})],
        splitter=lambda text: [(text, {})],
    )
    res_vs = await vs_fail_store.process_document("f-vs", b"hello", {"path": "c.txt"})
    assert res_vs["status"] == "FAILED"
    assert res_vs["error_stage"] == "vector_store"
    assert "500" in res_vs["error"]


def test_document_deletion_cleans_qdrant_tracker_and_rustfs():
    requests_log: list = []
    qdrant = _make_qdrant_store_recording(requests_log)
    mock_s3 = MagicMock()
    publisher = RustFSStatusPublisher(
        endpoint_url="http://rustfs:9000",
        bucket_name="indexing-status",
        s3_client=mock_s3,
    )
    store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=FakeAsyncSingleEmbedder(),
        vector_store=qdrant,
        status_publisher=publisher,
    )

    store.status_tracker.mark_result(
        "f-del",
        {"path": "guides/old.md"},
        DocumentStatus.READY,
        chunks=3,
    )
    store.handle_document_deleted("f-del")

    assert store.status_tracker.list_documents() == []
    assert any("/points/delete?wait=true" in c[1] for c in requests_log)
    mock_s3.delete_object.assert_called_once_with(
        Bucket="indexing-status",
        Key="guides/old.md.json",
    )


def test_status_tracker_filtered_list_preserves_per_document_status():
    """Regression test for upstream Pathway filter-vs-status zip misalignment bug."""
    tracker = DocumentStatusTracker()
    tracker.mark_result("f1", {"path": "a.md", "group": "alpha"}, DocumentStatus.READY, chunks=4)
    tracker.mark_result(
        "f2",
        {"path": "b.md", "group": "beta"},
        DocumentStatus.FAILED,
        error="bad pdf",
        error_stage="parse",
    )
    tracker.mark_processing("f3", {"path": "c.md", "group": "gamma"})

    filtered_beta = tracker.list_documents(filepath_globpattern="b.md", return_status=True)
    assert len(filtered_beta) == 1
    assert filtered_beta[0]["path"] == "b.md"
    assert filtered_beta[0]["_indexing_status"] == "FAILED"
    assert filtered_beta[0]["_error"] == "bad pdf"
    assert filtered_beta[0]["_error_stage"] == "parse"

    filtered_gamma = tracker.list_documents(metadata_filter="group == `gamma`", return_status=True)
    assert len(filtered_gamma) == 1
    assert filtered_gamma[0]["path"] == "c.md"
    assert filtered_gamma[0]["_indexing_status"] == "PROCESSING"

    stats = tracker.statistics()
    assert stats["file_count"] == 3
    assert stats["ready_count"] == 1
    assert stats["failed_count"] == 1
    assert stats["processing_count"] == 1


def test_status_tracker_mark_processing_respects_modified_at():
    tracker = DocumentStatusTracker()
    assert tracker.mark_processing("f1", {"path": "a.md", "modified_at": 10}) is True
    tracker.mark_result("f1", {"path": "a.md", "modified_at": 10}, DocumentStatus.READY, chunks=2)

    # Same modified_at must NOT downgrade READY back to PROCESSING
    assert tracker.mark_processing("f1", {"path": "a.md", "modified_at": 10}) is False
    assert tracker.get("f1")["status"] == DocumentStatus.READY

    # Newer modified_at MUST transition back to PROCESSING
    assert tracker.mark_processing("f1", {"path": "a.md", "modified_at": 20}) is True
    assert tracker.get("f1")["status"] == DocumentStatus.PROCESSING


@pytest.mark.asyncio
async def test_retrieve_docs_and_server_delegation():
    requests_log: list = []
    qdrant = _make_qdrant_store_recording(requests_log)
    store = ResilientQdrantDocumentStore(
        docs=None,
        embedder=FakeAsyncSingleEmbedder(),
        vector_store=qdrant,
    )

    llm = MagicMock()
    llm.model = "test-model"
    answerer = RerankedRAGQuestionAnswerer(llm=llm, indexer=store)
    server = QAScopedRestServer(host="127.0.0.1", port=9999, rag_question_answerer=answerer)

    docs = await server._retrieve_context_docs("How do I claim a town?", filters=None)
    assert len(docs) == 1
    assert docs[0]["text"] == "Matched chunk"
    assert docs[0]["metadata"]["path"] == "rules/towny.md"
