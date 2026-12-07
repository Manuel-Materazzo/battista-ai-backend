from __future__ import annotations

import json
import httpx
import pytest

from connectors.qdrant_vector_store import (
    QdrantVectorStore,
    make_point_id,
    matches_metadata_filters,
)


def test_make_point_id_is_deterministic():
    id1 = make_point_id("file-1:0")
    id2 = make_point_id("file-1:0")
    id3 = make_point_id("file-1:1")
    assert id1 == id2
    assert id1 != id3


def test_matches_metadata_filters():
    meta = {"path": "docs/rules/towny.md", "category": "rules", "active": True}

    assert matches_metadata_filters(meta) is True
    assert matches_metadata_filters(meta, filepath_globpattern="docs/rules/*.md") is True
    assert matches_metadata_filters(meta, filepath_globpattern="docs/guides/*.md") is False
    assert matches_metadata_filters(meta, metadata_filter="category == `rules`") is True
    assert matches_metadata_filters(meta, metadata_filter="category == `lore`") is False
    assert (
        matches_metadata_filters(
            meta,
            metadata_filter="category == 'rules' && active == true",
            filepath_globpattern="docs/**/*.md",
        )
        is True
    )


def test_sync_ensure_collection_and_upsert_batches():
    calls: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, str(request.url), body))
        if request.method == "GET" and request.url.path == "/collections/test_docs":
            return httpx.Response(404, json={"status": "error"})
        return httpx.Response(200, json={"result": True, "status": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = QdrantVectorStore(
        url="http://qdrant:6333",
        collection_name="test_docs",
        api_key="secret-key",
        batch_size=2,
        client=client,
    )

    points = [
        {"id": make_point_id("f1:0"), "vector": [0.1, 0.2, 0.3], "payload": {"text": "a"}},
        {"id": make_point_id("f1:1"), "vector": [0.4, 0.5, 0.6], "payload": {"text": "b"}},
        {"id": make_point_id("f1:2"), "vector": [0.7, 0.8, 0.9], "payload": {"text": "c"}},
    ]
    store.upsert_points(points)

    # 1 GET collection -> 1 PUT create collection -> 2 PUT index -> 2 PUT points batches
    assert calls[0][0:2] == ("GET", "http://qdrant:6333/collections/test_docs")
    assert calls[1][0:2] == ("PUT", "http://qdrant:6333/collections/test_docs")
    assert calls[1][2] == {"vectors": {"size": 3, "distance": "Cosine"}}

    upsert_calls = [c for c in calls if "/points?wait=true" in c[1]]
    assert len(upsert_calls) == 2
    assert len(upsert_calls[0][2]["points"]) == 2
    assert len(upsert_calls[1][2]["points"]) == 1


def test_sync_delete_and_search_404_graceful():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"status": "error"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = QdrantVectorStore(url="http://qdrant:6333", collection_name="missing", client=client)

    store.delete_by_file_id("f1")
    store.delete_points(["p1"])
    assert store.search([0.1, 0.2], k=3) == []


@pytest.mark.asyncio
async def test_async_upsert_delete_and_filtered_search():
    calls: list[tuple[str, str, dict | None]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, str(request.url), body))
        if request.method == "GET" and request.url.path == "/collections/test_docs":
            return httpx.Response(200, json={"result": {"status": "green"}})
        if request.method == "POST" and request.url.path == "/collections/test_docs/points/search":
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "id": "p1",
                            "score": 0.92,
                            "payload": {
                                "text": "Allowed chunk",
                                "metadata": {"path": "rules/towny.md", "lang": "en"},
                            },
                        },
                        {
                            "id": "p2",
                            "score": 0.98,
                            "payload": {
                                "text": "Filtered out chunk",
                                "metadata": {"path": "lore/history.md", "lang": "it"},
                            },
                        },
                    ]
                },
            )
        return httpx.Response(200, json={"result": True})

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    store = QdrantVectorStore(
        url="http://qdrant:6333",
        collection_name="test_docs",
        async_client=async_client,
    )

    await store.aupsert_points(
        [{"id": make_point_id("f1:0"), "vector": [0.1, 0.2], "payload": {"text": "hi"}}]
    )
    await store.adelete_by_file_id("f1")

    hits = await store.asearch(
        [0.1, 0.2],
        k=3,
        metadata_filter="lang == `en`",
        filepath_globpattern="rules/*.md",
    )

    assert len(hits) == 1
    assert hits[0]["text"] == "Allowed chunk"
    assert hits[0]["metadata"]["path"] == "rules/towny.md"
    assert hits[0]["dist"] == pytest.approx(-0.92)

    delete_calls = [c for c in calls if c[1].endswith("/points/delete?wait=true")]
    assert len(delete_calls) == 1
    assert delete_calls[0][2] == {
        "filter": {"must": [{"key": "_file_id", "match": {"value": "f1"}}]}
    }
