from __future__ import annotations

import fnmatch
import logging
import os
import re
import uuid
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

_SUPPORTED_METRICS = {"Cosine", "Dot", "Euclid", "Manhattan"}


def make_point_id(raw_key: str) -> str:
    """Generate a deterministic UUID string for a chunk key."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"battista-chunk:{raw_key}"))


def _normalize_jmespath_expr(expr: str) -> str:
    """Convert Pathway backtick literals (`` `val` ``) into JMESPath single quotes."""
    return expr.replace("`", "'")


def _resolve_field(data: dict[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.strip().split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _fallback_eval_filter(metadata: dict[str, Any], expr: str) -> bool:
    """Evaluate simple ``&&``-separated ``field == 'val'`` / ``field != 'val'`` filters when jmespath is absent."""
    clauses = [c.strip() for c in expr.split("&&") if c.strip()]
    for clause in clauses:
        match = re.match(r"^\s*([A-Za-z0-9_.]+)\s*(==|!=)\s*(['\"])(.*?)\3\s*$", clause)
        if not match:
            # Handle unquoted booleans/numbers/null if encountered
            match_num = re.match(r"^\s*([A-Za-z0-9_.]+)\s*(==|!=)\s*([^\s]+)\s*$", clause)
            if not match_num:
                return False
            field_path, op, raw_val = match_num.groups()
            actual = _resolve_field(metadata, field_path)
            if raw_val == "true":
                expected: Any = True
            elif raw_val == "false":
                expected = False
            elif raw_val == "null":
                expected = None
            else:
                try:
                    expected = int(raw_val) if "." not in raw_val else float(raw_val)
                except ValueError:
                    expected = raw_val
        else:
            field_path, op, _, expected = match.groups()
            actual = _resolve_field(metadata, field_path)

        if op == "==" and actual != expected:
            return False
        if op == "!=" and actual == expected:
            return False
    return True


def matches_metadata_filters(
    metadata: dict[str, Any],
    metadata_filter: str | None = None,
    filepath_globpattern: str | None = None,
) -> bool:
    """Evaluate optional glob and metadata filters against a document's metadata."""
    if filepath_globpattern:
        path = str(metadata.get("path", ""))
        if not fnmatch.fnmatch(path, filepath_globpattern):
            return False

    if metadata_filter:
        normalized = _normalize_jmespath_expr(metadata_filter)
        try:
            import jmespath

            return bool(jmespath.search(normalized, metadata))
        except ImportError:
            return _fallback_eval_filter(metadata, normalized)
        except Exception as exc:
            logger.warning("Metadata filter %r failed evaluation: %s", metadata_filter, exc)
            return False

    return True


class QdrantVectorStore:
    """
    License-free Qdrant REST client supporting synchronous and asynchronous vector operations.

    Uses Qdrant's HTTP API via ``httpx`` so it works with Pathway Community without requiring
    proprietary connector entitlements.
    """

    def __init__(
        self,
        url: str | None = None,
        collection_name: str | None = None,
        api_key: str | None = None,
        vector_size: int | None = None,
        metric: str = "Cosine",
        batch_size: int = 128,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        raw_url = url if url is not None else (os.environ.get("QDRANT_URL") or "http://localhost:6333")
        self.url = raw_url.rstrip("/")
        self.collection_name = (
            collection_name
            if collection_name is not None
            else (os.environ.get("QDRANT_COLLECTION") or "battista_documents")
        )
        self.api_key = api_key if api_key is not None else os.environ.get("QDRANT_API_KEY")
        self.vector_size = vector_size
        if metric not in _SUPPORTED_METRICS:
            raise ValueError(f"Unsupported Qdrant metric {metric!r}; expected one of {_SUPPORTED_METRICS}")
        self.metric = metric
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.batch_size = batch_size
        self.timeout = timeout

        self._injected_client = client
        self._injected_async_client = async_client
        self._client: httpx.Client | None = client
        self._async_client: httpx.AsyncClient | None = async_client
        self._collection_ready = False

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    def _collection_url(self, suffix: str = "") -> str:
        encoded = quote(self.collection_name, safe="")
        return f"{self.url}/collections/{encoded}{suffix}"

    def _ensure_sync_client(self) -> httpx.Client:
        if self._injected_client is not None:
            return self._injected_client
        if self._client is None or getattr(self._client, "is_closed", False):
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def _ensure_async_client(self) -> httpx.AsyncClient:
        if self._injected_async_client is not None:
            return self._injected_async_client
        if self._async_client is None or getattr(self._async_client, "is_closed", False):
            self._async_client = httpx.AsyncClient(timeout=self.timeout)
        return self._async_client

    def close(self) -> None:
        """Close the internal synchronous HTTP client."""
        if self._client is not None and self._client is not self._injected_client and not self._client.is_closed:
            self._client.close()
            self._client = None

    async def aclose(self) -> None:
        """Close the internal asynchronous HTTP client."""
        if (
            self._async_client is not None
            and self._async_client is not self._injected_async_client
            and not self._async_client.is_closed
        ):
            await self._async_client.aclose()
            self._async_client = None

    def _collection_create_payload(self, vector_size: int) -> dict[str, Any]:
        return {
            "vectors": {
                "size": int(vector_size),
                "distance": self.metric,
            }
        }

    @staticmethod
    def _parse_search_results(
        data: dict[str, Any],
        k: int,
        metadata_filter: str | None = None,
        filepath_globpattern: str | None = None,
    ) -> list[dict[str, Any]]:
        raw_result = data.get("result", [])
        if isinstance(raw_result, dict):
            hits = raw_result.get("points", [])
        elif isinstance(raw_result, list):
            hits = raw_result
        else:
            hits = []

        formatted: list[dict[str, Any]] = []
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            payload = hit.get("payload") or {}
            metadata = payload.get("metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            if not matches_metadata_filters(
                metadata,
                metadata_filter=metadata_filter,
                filepath_globpattern=filepath_globpattern,
            ):
                continue
            score = float(hit.get("score", 0.0))
            formatted.append(
                {
                    "text": str(payload.get("text", "")),
                    "metadata": metadata,
                    "dist": -score,
                }
            )

        formatted.sort(key=lambda item: item["dist"])
        return formatted[:k]

    def ensure_collection(self, vector_size: int) -> None:
        """Ensure the target Qdrant collection and payload indexes exist (sync)."""
        if self._collection_ready:
            return
        client = self._ensure_sync_client()
        headers = self._headers()
        resp = client.get(self._collection_url(), headers=headers)
        if resp.status_code == 404:
            create_resp = client.put(
                self._collection_url(),
                json=self._collection_create_payload(vector_size),
                headers=headers,
            )
            create_resp.raise_for_status()
            for field_name in ("_file_id", "metadata.path"):
                try:
                    idx_resp = client.put(
                        self._collection_url("/index"),
                        json={"field_name": field_name, "field_schema": "keyword"},
                        headers=headers,
                    )
                    if idx_resp.status_code >= 400:
                        logger.debug("Qdrant index creation for %s returned %s", field_name, idx_resp.status_code)
                except Exception as exc:
                    logger.debug("Optional payload index creation for %s skipped: %s", field_name, exc)
        else:
            resp.raise_for_status()

        if self.vector_size is None:
            self.vector_size = int(vector_size)
        self._collection_ready = True

    async def aensure_collection(self, vector_size: int) -> None:
        """Ensure the target Qdrant collection and payload indexes exist (async)."""
        if self._collection_ready:
            return
        client = self._ensure_async_client()
        headers = self._headers()
        resp = await client.get(self._collection_url(), headers=headers)
        if resp.status_code == 404:
            create_resp = await client.put(
                self._collection_url(),
                json=self._collection_create_payload(vector_size),
                headers=headers,
            )
            create_resp.raise_for_status()
            for field_name in ("_file_id", "metadata.path"):
                try:
                    idx_resp = await client.put(
                        self._collection_url("/index"),
                        json={"field_name": field_name, "field_schema": "keyword"},
                        headers=headers,
                    )
                    if idx_resp.status_code >= 400:
                        logger.debug("Qdrant index creation for %s returned %s", field_name, idx_resp.status_code)
                except Exception as exc:
                    logger.debug("Optional payload index creation for %s skipped: %s", field_name, exc)
        else:
            resp.raise_for_status()

        if self.vector_size is None:
            self.vector_size = int(vector_size)
        self._collection_ready = True

    def upsert_points(self, points: list[dict[str, Any]]) -> None:
        """Upsert chunk points into Qdrant in batches with ``wait=true`` (sync)."""
        if not points:
            return
        inferred_size = self.vector_size or len(points[0]["vector"])
        self.ensure_collection(inferred_size)
        client = self._ensure_sync_client()
        headers = self._headers()
        url = self._collection_url("/points?wait=true")
        for start in range(0, len(points), self.batch_size):
            batch = points[start : start + self.batch_size]
            resp = client.put(url, json={"points": batch}, headers=headers)
            resp.raise_for_status()

    async def aupsert_points(self, points: list[dict[str, Any]]) -> None:
        """Upsert chunk points into Qdrant in batches with ``wait=true`` (async)."""
        if not points:
            return
        inferred_size = self.vector_size or len(points[0]["vector"])
        await self.aensure_collection(inferred_size)
        client = self._ensure_async_client()
        headers = self._headers()
        url = self._collection_url("/points?wait=true")
        for start in range(0, len(points), self.batch_size):
            batch = points[start : start + self.batch_size]
            resp = await client.put(url, json={"points": batch}, headers=headers)
            resp.raise_for_status()

    def delete_points(self, point_ids: list[str]) -> None:
        """Delete specific point IDs from Qdrant (sync)."""
        if not point_ids:
            return
        client = self._ensure_sync_client()
        headers = self._headers()
        url = self._collection_url("/points/delete?wait=true")
        for start in range(0, len(point_ids), self.batch_size):
            batch = point_ids[start : start + self.batch_size]
            resp = client.post(url, json={"points": batch}, headers=headers)
            if resp.status_code == 404:
                return
            resp.raise_for_status()

    async def adelete_points(self, point_ids: list[str]) -> None:
        """Delete specific point IDs from Qdrant (async)."""
        if not point_ids:
            return
        client = self._ensure_async_client()
        headers = self._headers()
        url = self._collection_url("/points/delete?wait=true")
        for start in range(0, len(point_ids), self.batch_size):
            batch = point_ids[start : start + self.batch_size]
            resp = await client.post(url, json={"points": batch}, headers=headers)
            if resp.status_code == 404:
                return
            resp.raise_for_status()

    def delete_by_file_id(self, file_id: str) -> None:
        """Delete all Qdrant points belonging to ``file_id`` (sync)."""
        client = self._ensure_sync_client()
        headers = self._headers()
        url = self._collection_url("/points/delete?wait=true")
        payload = {
            "filter": {
                "must": [
                    {
                        "key": "_file_id",
                        "match": {"value": str(file_id)},
                    }
                ]
            }
        }
        resp = client.post(url, json=payload, headers=headers)
        if resp.status_code == 404:
            return
        resp.raise_for_status()

    async def adelete_by_file_id(self, file_id: str) -> None:
        """Delete all Qdrant points belonging to ``file_id`` (async)."""
        client = self._ensure_async_client()
        headers = self._headers()
        url = self._collection_url("/points/delete?wait=true")
        payload = {
            "filter": {
                "must": [
                    {
                        "key": "_file_id",
                        "match": {"value": str(file_id)},
                    }
                ]
            }
        }
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code == 404:
            return
        resp.raise_for_status()

    def search(
        self,
        query_vector: list[float],
        k: int = 6,
        metadata_filter: str | None = None,
        filepath_globpattern: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Qdrant for nearest vectors and apply optional metadata/glob filters (sync)."""
        if k <= 0:
            return []
        has_filters = bool(metadata_filter or filepath_globpattern)
        fetch_limit = max(k * 5, 50) if has_filters else k
        client = self._ensure_sync_client()
        resp = client.post(
            self._collection_url("/points/search"),
            json={
                "vector": [float(x) for x in query_vector],
                "limit": fetch_limit,
                "with_payload": True,
            },
            headers=self._headers(),
        )
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        return self._parse_search_results(
            resp.json(),
            k=k,
            metadata_filter=metadata_filter,
            filepath_globpattern=filepath_globpattern,
        )

    async def asearch(
        self,
        query_vector: list[float],
        k: int = 6,
        metadata_filter: str | None = None,
        filepath_globpattern: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Qdrant for nearest vectors and apply optional metadata/glob filters (async)."""
        if k <= 0:
            return []
        has_filters = bool(metadata_filter or filepath_globpattern)
        fetch_limit = max(k * 5, 50) if has_filters else k
        client = self._ensure_async_client()
        resp = await client.post(
            self._collection_url("/points/search"),
            json={
                "vector": [float(x) for x in query_vector],
                "limit": fetch_limit,
                "with_payload": True,
            },
            headers=self._headers(),
        )
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        return self._parse_search_results(
            resp.json(),
            k=k,
            metadata_filter=metadata_filter,
            filepath_globpattern=filepath_globpattern,
        )
