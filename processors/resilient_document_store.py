from __future__ import annotations

import asyncio
import inspect
import logging
import math
import threading
import warnings
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

import pathway as pw

from connectors.qdrant_vector_store import (
    QdrantVectorStore,
    make_point_id,
    matches_metadata_filters,
)
from connectors.rustfs_status_publisher import DocumentStatus, RustFSStatusPublisher

if not hasattr(pw, "Schema"):
    class Schema:  # type: ignore[no-redef]
        pass

    pw.Schema = Schema  # type: ignore[attr-defined]

if not hasattr(pw, "column_definition"):
    def _col_def(**kwargs: Any) -> Any:
        class ColDef:
            default_value = kwargs.get("default_value")

        return ColDef()

    pw.column_definition = _col_def  # type: ignore[attr-defined]

if not hasattr(pw, "Json"):
    class _ShimJson:  # type: ignore[no-redef]
        def __init__(self, value: Any) -> None:
            self.value = value

        def as_dict(self) -> dict[str, Any]:
            return dict(self.value) if isinstance(self.value, dict) else {}

    pw.Json = _ShimJson  # type: ignore[attr-defined]

if not hasattr(pw, "table_transformer"):
    pw.table_transformer = lambda f: f  # type: ignore[attr-defined]

if not hasattr(pw, "udf"):
    pw.udf = lambda *args, **kwargs: (  # type: ignore[attr-defined]
        args[0] if args and callable(args[0]) else (lambda f: f)
    )

logger = logging.getLogger(__name__)


def _to_dict(value: Any) -> dict[str, Any]:
    """Convert a dict or pw.Json wrapper into a plain Python dictionary."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "as_dict"):
        res = value.as_dict()
        return dict(res) if isinstance(res, dict) else {}
    if hasattr(value, "value") and isinstance(value.value, dict):
        return dict(value.value)
    return {}


def _to_float_list(vec: Any) -> list[float]:
    """Convert an embedding vector into a validated list of finite floats."""
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    if not isinstance(vec, (list, tuple)):
        raise ValueError(f"Expected embedding vector sequence, got {type(vec).__name__}")
    if len(vec) == 0:
        raise ValueError("Embedder returned an empty embedding vector")
    floats = [float(x) for x in vec]
    if any(not math.isfinite(x) for x in floats):
        raise ValueError("Embedder returned non-finite (NaN or Inf) values")
    return floats


async def _embed_texts_async(embedder: Any, texts: list[str]) -> list[list[float]]:
    """Compute finite float embeddings for ``texts`` across SentenceTransformer, Pathway UDFs, or callables."""
    if not texts:
        return []

    # Fast path for SentenceTransformerEmbedder
    if hasattr(embedder, "model") and hasattr(embedder.model, "encode"):
        encode_kwargs = dict(getattr(embedder, "kwargs", {}) or {})
        raw_vectors = await asyncio.to_thread(embedder.model.encode, texts, **encode_kwargs)
        vectors = [_to_float_list(v) for v in raw_vectors]
        if len(vectors) != len(texts):
            raise ValueError(
                f"Embedder returned {len(vectors)} vectors for {len(texts)} inputs"
            )
        return vectors

    embed_fn = getattr(embedder, "__wrapped__", embedder)

    # Batched Pathway UDF (e.g., max_batch_size configured)
    if getattr(embedder, "max_batch_size", None) is not None:
        if inspect.iscoroutinefunction(embed_fn):
            raw_vectors = await embed_fn(texts)
        else:
            raw_vectors = await asyncio.to_thread(embed_fn, texts)
        vectors = [_to_float_list(v) for v in raw_vectors]
        if len(vectors) != len(texts):
            raise ValueError(
                f"Batched embedder returned {len(vectors)} vectors for {len(texts)} inputs"
            )
        return vectors

    # Single-item embedder UDF or callable
    vectors: list[list[float]] = []
    for text in texts:
        if inspect.iscoroutinefunction(embed_fn):
            raw_vec = await embed_fn(text)
        else:
            raw_vec = await asyncio.to_thread(embed_fn, text)
        vectors.append(_to_float_list(raw_vec))
    return vectors


class DocumentStatusTracker:
    """
    Thread-safe registry tracking per-document indexing state, chunk count, and failure details.

    Stores metadata and status in a unified per-document record so filtered document queries
    never suffer from misaligned metadata/status lists.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        cleaned = dict(metadata)
        cleaned.pop("_file_id", None)
        return cleaned

    @staticmethod
    def _storage_key(file_id: str, metadata: dict[str, Any]) -> str:
        path = metadata.get("path")
        return str(path) if path else str(file_id)

    def mark_processing(self, file_id: str, metadata: dict[str, Any]) -> bool:
        """
        Mark ``file_id`` as PROCESSING unless it is already READY/FAILED for the same ``modified_at``.

        Returns True if the state transitioned to PROCESSING, False if skipped.
        """
        clean_meta = self._clean_metadata(metadata)
        modified_at = clean_meta.get("modified_at")
        seen_at = clean_meta.get("seen_at")
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            existing = self._records.get(file_id)
            if (
                existing is not None
                and modified_at is not None
                and existing.get("modified_at") == modified_at
                and existing.get("status") in (DocumentStatus.READY, DocumentStatus.FAILED)
            ):
                return False

            self._records[file_id] = {
                "file_id": file_id,
                "storage_key": self._storage_key(file_id, clean_meta),
                "metadata": clean_meta,
                "status": DocumentStatus.PROCESSING,
                "chunks": 0,
                "error": None,
                "error_stage": None,
                "modified_at": modified_at,
                "seen_at": seen_at,
                "updated_at": now_iso,
            }
            return True

    def mark_result(
        self,
        file_id: str,
        metadata: dict[str, Any],
        status: DocumentStatus,
        *,
        chunks: int = 0,
        error: str | None = None,
        error_stage: str | None = None,
    ) -> dict[str, Any]:
        """Record terminal READY or FAILED state for ``file_id``."""
        clean_meta = self._clean_metadata(metadata)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            record = {
                "file_id": file_id,
                "storage_key": self._storage_key(file_id, clean_meta),
                "metadata": clean_meta,
                "status": status,
                "chunks": int(chunks),
                "error": error,
                "error_stage": error_stage,
                "modified_at": clean_meta.get("modified_at"),
                "seen_at": clean_meta.get("seen_at"),
                "updated_at": now_iso,
            }
            self._records[file_id] = record
            return dict(record)

    def remove(self, file_id: str) -> dict[str, Any] | None:
        """Remove and return the record for ``file_id``, if tracked."""
        with self._lock:
            return self._records.pop(file_id, None)

    def get(self, file_id: str) -> dict[str, Any] | None:
        """Return a copy of the record for ``file_id`` if present."""
        with self._lock:
            rec = self._records.get(file_id)
            return dict(rec) if rec is not None else None

    def list_documents(
        self,
        metadata_filter: str | None = None,
        filepath_globpattern: str | None = None,
        return_status: bool = False,
    ) -> list[dict[str, Any]]:
        """List tracked documents with optional filtering, keeping status aligned with metadata."""
        with self._lock:
            snapshot = [dict(rec) for rec in self._records.values()]

        results: list[dict[str, Any]] = []
        for rec in snapshot:
            meta = rec["metadata"]
            if not matches_metadata_filters(
                meta,
                metadata_filter=metadata_filter,
                filepath_globpattern=filepath_globpattern,
            ):
                continue

            item = dict(meta)
            if return_status:
                status = rec["status"]
                status_val = status.value if isinstance(status, DocumentStatus) else str(status)
                item = {
                    "_indexing_status": status_val,
                    "_chunks": rec["chunks"],
                    "_error": rec["error"],
                    "_error_stage": rec["error_stage"],
                    "_updated_at": rec["updated_at"],
                    **item,
                }
            results.append(item)
        return results

    def statistics(self) -> dict[str, Any]:
        """Compute aggregate document counts and timestamps across tracked documents."""
        with self._lock:
            snapshot = list(self._records.values())

        ready_count = 0
        processing_count = 0
        failed_count = 0
        modified_times: list[int] = []
        indexed_times: list[int] = []

        for rec in snapshot:
            status = rec["status"]
            if status == DocumentStatus.READY:
                ready_count += 1
            elif status == DocumentStatus.PROCESSING:
                processing_count += 1
            elif status == DocumentStatus.FAILED:
                failed_count += 1

            if rec.get("modified_at") is not None:
                modified_times.append(int(rec["modified_at"]))
            if rec.get("seen_at") is not None:
                indexed_times.append(int(rec["seen_at"]))

        return {
            "file_count": len(snapshot),
            "ready_count": ready_count,
            "processing_count": processing_count,
            "failed_count": failed_count,
            "last_modified": max(modified_times) if modified_times else None,
            "last_indexed": max(indexed_times) if indexed_times else None,
        }


class ResilientQdrantDocumentStore:
    """
    Document store backing RAG retrieval with Qdrant and per-stage failure tracking.

    Replaces Pathway's in-memory ``DocumentStore`` + ``UsearchKnnFactory`` while
    exposing the same Pathway table transformer interface (``retrieve_query``,
    ``inputs_query``, ``statistics_query``) plus async ``retrieve_docs`` for SSE streaming.
    """

    class RetrieveQuerySchema(pw.Schema):
        query: str = pw.column_definition(description="Your query for the similarity search")
        k: int = pw.column_definition(description="The number of documents to provide")
        metadata_filter: str | None = pw.column_definition(
            default_value=None, description="Metadata filter in JMESPath format"
        )
        filepath_globpattern: str | None = pw.column_definition(
            default_value=None, description="An optional Glob pattern for the file path"
        )

    class InputsQuerySchema(pw.Schema):
        metadata_filter: str | None = pw.column_definition(
            default_value=None, description="Metadata filter in JMESPath format"
        )
        filepath_globpattern: str | None = pw.column_definition(
            default_value=None, description="An optional Glob pattern for the file path"
        )
        return_status: bool = pw.column_definition(
            default_value=False,
            description="Flag whether _indexing_status should be returned for each file",
        )

    class StatisticsQuerySchema(pw.Schema):
        pass

    class QueryResultSchema(pw.Schema):
        result: pw.Json

    class InputsResultSchema(pw.Schema):
        result: list[pw.Json]

    def __init__(
        self,
        docs: Any = None,
        embedder: Any = None,
        vector_store: QdrantVectorStore | None = None,
        parser: Any | None = None,
        splitter: Any | None = None,
        doc_post_processors: list[Any] | None = None,
        status_publisher: RustFSStatusPublisher | None = None,
        ingestion_capacity: int | None = 2,
    ) -> None:
        self.docs = docs
        self.embedder = embedder
        self.vector_store = vector_store or QdrantVectorStore()
        self.parser = parser if parser is not None else self._default_parser()
        self.splitter = splitter if splitter is not None else self._default_splitter()
        self.doc_post_processors = list(doc_post_processors or [])
        self.status_publisher = status_publisher
        self.ingestion_capacity = ingestion_capacity
        self.status_tracker = DocumentStatusTracker()

        if self.docs is not None:
            self.build_pipeline()

    @staticmethod
    def _default_parser() -> Any:
        try:
            from pathway.xpacks.llm.parsers import Utf8Parser

            return Utf8Parser()
        except Exception:
            def _utf8_parse(contents: bytes | str) -> list[tuple[str, dict[str, Any]]]:
                if isinstance(contents, str):
                    return [(contents, {})]
                return [(contents.decode("utf-8"), {})]

            return _utf8_parse

    @staticmethod
    def _default_splitter() -> Any:
        def _identity_split(text: str) -> list[tuple[str, dict[str, Any]]]:
            return [(text, {})]

        return _identity_split

    @staticmethod
    def _failure_result(
        file_id: str,
        storage_key: str,
        clean_meta: dict[str, Any],
        stage: str,
        error: Exception | str,
    ) -> dict[str, Any]:
        message = f"{type(error).__name__}: {error}" if isinstance(error, Exception) else str(error)
        return {
            "file_id": file_id,
            "storage_key": storage_key,
            "metadata": clean_meta,
            "status": DocumentStatus.FAILED.value,
            "chunks": 0,
            "error": message,
            "error_stage": stage,
        }

    async def _invoke_callable(self, fn_or_udf: Any, *args: Any) -> Any:
        fn = getattr(fn_or_udf, "__wrapped__", fn_or_udf)
        if inspect.iscoroutinefunction(fn):
            return await fn(*args)
        return await asyncio.to_thread(fn, *args)

    @staticmethod
    def _normalize_segments(raw_segments: Any, base_meta: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        if raw_segments is None:
            return []
        if isinstance(raw_segments, str):
            return [(raw_segments, dict(base_meta))]
        segments: list[tuple[str, dict[str, Any]]] = []
        for item in raw_segments:
            if isinstance(item, tuple) and len(item) == 2:
                seg_text, seg_meta = item
                merged = {**base_meta, **(seg_meta if isinstance(seg_meta, dict) else {})}
            else:
                seg_text = item
                merged = dict(base_meta)
            text_str = str(seg_text) if seg_text is not None else ""
            if text_str.strip():
                segments.append((text_str, merged))
        return segments

    async def process_document(
        self,
        file_id: str,
        data: bytes,
        metadata: dict[str, Any] | Any,
    ) -> dict[str, Any]:
        """
        Execute parse -> post-process -> split -> embed -> Qdrant upsert for one document.

        Captures failures at any stage instead of leaving the document stuck in PROCESSING.
        """
        clean_meta = _to_dict(metadata)
        clean_meta.pop("_file_id", None)
        storage_key = str(clean_meta.get("path") or file_id)

        # Stage 1: Parse & post-process
        try:
            raw_parsed = await self._invoke_callable(self.parser, data)
            parsed_segments = self._normalize_segments(raw_parsed, clean_meta)
            for post_processor in self.doc_post_processors:
                next_segments: list[tuple[str, dict[str, Any]]] = []
                for seg_text, seg_meta in parsed_segments:
                    res = await self._invoke_callable(post_processor, seg_text, seg_meta)
                    if isinstance(res, tuple) and len(res) == 2:
                        next_segments.append((str(res[0]), dict(res[1]) if isinstance(res[1], dict) else seg_meta))
                parsed_segments = [s for s in next_segments if s[0].strip()]
            if not parsed_segments:
                raise ValueError("Parser produced empty or whitespace-only content")
        except Exception as exc:
            logger.warning("Document %r failed during parse stage: %s", storage_key, exc)
            return self._failure_result(file_id, storage_key, clean_meta, "parse", exc)

        # Stage 2: Split into chunks
        try:
            chunks: list[tuple[str, dict[str, Any]]] = []
            for seg_text, seg_meta in parsed_segments:
                raw_chunks = await self._invoke_callable(self.splitter, seg_text)
                chunks.extend(self._normalize_segments(raw_chunks, seg_meta))
            if not chunks:
                raise ValueError("Splitter produced 0 non-empty chunks")
        except Exception as exc:
            logger.warning("Document %r failed during split stage: %s", storage_key, exc)
            return self._failure_result(file_id, storage_key, clean_meta, "split", exc)

        # Stage 3: Embed chunks
        chunk_texts = [c[0] for c in chunks]
        try:
            if self.embedder is None:
                raise ValueError("No embedder configured on ResilientQdrantDocumentStore")
            vectors = await _embed_texts_async(self.embedder, chunk_texts)
            if len(vectors) != len(chunks):
                raise ValueError(
                    f"Embedder produced {len(vectors)} vectors for {len(chunks)} chunks"
                )
        except Exception as exc:
            logger.warning("Document %r failed during embed stage: %s", storage_key, exc)
            return self._failure_result(file_id, storage_key, clean_meta, "embed", exc)

        # Stage 4: Delete stale points for file_id and upsert fresh chunks to Qdrant
        try:
            await self.vector_store.adelete_by_file_id(file_id)
            points = [
                {
                    "id": make_point_id(f"{file_id}:{idx}"),
                    "vector": vectors[idx],
                    "payload": {
                        "text": chunk_text,
                        "metadata": chunk_meta,
                        "_file_id": file_id,
                        "_chunk_index": idx,
                    },
                }
                for idx, (chunk_text, chunk_meta) in enumerate(chunks)
            ]
            await self.vector_store.aupsert_points(points)
        except Exception as exc:
            logger.warning("Document %r failed during vector_store stage: %s", storage_key, exc)
            return self._failure_result(file_id, storage_key, clean_meta, "vector_store", exc)

        return {
            "file_id": file_id,
            "storage_key": storage_key,
            "metadata": clean_meta,
            "status": DocumentStatus.READY.value,
            "chunks": len(points),
            "error": None,
            "error_stage": None,
        }

    def handle_processing_result(self, result: dict[str, Any]) -> None:
        """Record terminal status in memory and publish to RustFS if configured."""
        file_id = str(result.get("file_id", ""))
        metadata = _to_dict(result.get("metadata"))
        storage_key = str(result.get("storage_key") or metadata.get("path") or file_id)
        status_str = str(result.get("status", DocumentStatus.FAILED.value))
        status = DocumentStatus(status_str)
        chunks = int(result.get("chunks") or 0)
        error = result.get("error")
        error_stage = result.get("error_stage")

        self.status_tracker.mark_result(
            file_id,
            metadata,
            status,
            chunks=chunks,
            error=error,
            error_stage=error_stage,
        )
        if self.status_publisher is not None:
            self.status_publisher.publish_status(
                storage_key,
                status,
                chunks=chunks,
                error=error,
                error_stage=error_stage,
                modified_at=metadata.get("modified_at"),
            )

    def handle_document_deleted(self, file_id: str) -> None:
        """Delete vectors from Qdrant, drop tracker record, and delete status object from RustFS."""
        try:
            self.vector_store.delete_by_file_id(file_id)
        except Exception as exc:
            logger.warning("Failed to delete Qdrant points for file_id %r: %s", file_id, exc)

        removed = self.status_tracker.remove(file_id)
        if self.status_publisher is not None and removed is not None:
            storage_key = removed.get("storage_key") or file_id
            self.status_publisher.delete_status(str(storage_key))

    @staticmethod
    def _clean_tables(docs: pw.Table | Iterable[pw.Table]) -> list[pw.Table]:
        if isinstance(docs, pw.Table):
            docs_list = [docs]
        else:
            docs_list = list(docs)

        def _clean_table(doc: pw.Table) -> pw.Table:
            if "_metadata" not in doc.column_names():
                warnings.warn(
                    f"`_metadata` column is not present in Table {doc}. Filtering will not work for this Table"
                )
                doc = doc.with_columns(_metadata={})
            return doc.select(pw.this.data, pw.this._metadata)

        return [_clean_table(doc) for doc in docs_list]

    def build_pipeline(self) -> None:
        """Build the reactive Pathway ingestion, indexing, and status-publishing graph."""
        cleaned_tables = self._clean_tables(self.docs)
        if not cleaned_tables:
            raise ValueError("Please provide at least one data source.")

        docs = pw.Table.concat_reindex(*cleaned_tables)

        @pw.udf
        def add_file_id(metadata: pw.Json, row_id: Any) -> dict[str, Any]:
            metadata_dict = _to_dict(metadata)
            metadata_dict["_file_id"] = str(row_id)
            return metadata_dict

        self.input_docs = docs.select(
            data=pw.this.data,
            metadata=add_file_id(pw.this._metadata, pw.this.id),
        ).with_columns(
            file_id=pw.this.metadata["_file_id"].as_str(),
        )

        # Subscribe to raw input additions/deletions for PROCESSING + deletion cleanup
        input_meta_table = self.input_docs.select(
            file_id=pw.this.file_id,
            metadata=pw.this.metadata,
        )

        added_in_batch: set[str] = set()
        deleted_in_batch: set[str] = set()

        def on_input_change(key: Any, row: dict[str, Any], time: int, is_addition: bool) -> None:
            file_id = str(row.get("file_id") or "")
            if not file_id:
                return
            meta = _to_dict(row.get("metadata"))
            if is_addition:
                added_in_batch.add(file_id)
                transitioned = self.status_tracker.mark_processing(file_id, meta)
                if transitioned and self.status_publisher is not None:
                    storage_key = str(meta.get("path") or file_id)
                    self.status_publisher.publish_status(
                        storage_key,
                        DocumentStatus.PROCESSING,
                        chunks=0,
                        error=None,
                        error_stage=None,
                        modified_at=meta.get("modified_at"),
                    )
            else:
                deleted_in_batch.add(file_id)

        def on_input_time_end(time: int) -> None:
            removed_ids = deleted_in_batch - added_in_batch
            added_in_batch.clear()
            deleted_in_batch.clear()
            for file_id in removed_ids:
                self.handle_document_deleted(file_id)

        pw.io.subscribe(
            input_meta_table,
            on_change=on_input_change,
            on_time_end=on_input_time_end,
            name="resilient_docstore_input_tracker",
        )

        udf_kwargs: dict[str, Any] = {"return_type": pw.Json}
        if hasattr(pw, "udfs") and hasattr(pw.udfs, "async_executor"):
            udf_kwargs["executor"] = pw.udfs.async_executor(
                capacity=self.ingestion_capacity
            )

        @pw.udf(**udf_kwargs)
        async def _process_doc_udf(file_id: str, data: bytes, metadata: pw.Json) -> pw.Json:
            res = await self.process_document(file_id, data, metadata)
            return pw.Json(res)

        self.processed_docs = self.input_docs.select(
            file_id=pw.this.file_id,
            result=_process_doc_udf(pw.this.file_id, pw.this.data, pw.this.metadata),
        ).await_futures()

        def on_processed_change(key: Any, row: dict[str, Any], time: int, is_addition: bool) -> None:
            if not is_addition:
                return
            res = _to_dict(row.get("result"))
            if res:
                self.handle_processing_result(res)

        pw.io.subscribe(
            self.processed_docs,
            on_change=on_processed_change,
            name="resilient_docstore_result_publisher",
        )

    async def retrieve_docs(
        self,
        query: str,
        k: int = 6,
        filters: str | None = None,
        filepath_globpattern: str | None = None,
    ) -> list[dict[str, Any]]:
        """Embed ``query`` and retrieve nearest matching chunks from Qdrant."""
        if self.embedder is None:
            raise ValueError("No embedder configured on ResilientQdrantDocumentStore")
        vectors = await _embed_texts_async(self.embedder, [query])
        return await self.vector_store.asearch(
            vectors[0],
            k=k,
            metadata_filter=filters,
            filepath_globpattern=filepath_globpattern,
        )

    @pw.table_transformer
    def retrieve_query(
        self, retrieval_queries: pw.Table[RetrieveQuerySchema]
    ) -> pw.Table[QueryResultSchema]:
        """Query Qdrant for nearest chunks matching each retrieval request."""

        @pw.udf(return_type=pw.Json)
        async def _retrieve_udf(
            query: str,
            k: int,
            metadata_filter: str | None,
            filepath_globpattern: str | None,
        ) -> pw.Json:
            docs = await self.retrieve_docs(
                query=query,
                k=k,
                filters=metadata_filter,
                filepath_globpattern=filepath_globpattern,
            )
            return pw.Json(docs)

        return retrieval_queries.select(
            result=_retrieve_udf(
                pw.this.query,
                pw.this.k,
                pw.this.metadata_filter,
                pw.this.filepath_globpattern,
            )
        ).await_futures()

    @pw.table_transformer
    def inputs_query(
        self, input_queries: pw.Table[InputsQuerySchema]
    ) -> pw.Table[InputsResultSchema]:
        """Query tracked documents and their unified indexing status."""

        @pw.udf(return_type=list[pw.Json])
        def _list_docs_udf(
            metadata_filter: str | None,
            filepath_globpattern: str | None,
            return_status: bool,
        ) -> list[pw.Json]:
            items = self.status_tracker.list_documents(
                metadata_filter=metadata_filter,
                filepath_globpattern=filepath_globpattern,
                return_status=return_status,
            )
            return [pw.Json(item) for item in items]

        return input_queries.select(
            result=_list_docs_udf(
                pw.this.metadata_filter,
                pw.this.filepath_globpattern,
                pw.this.return_status,
            )
        )

    @pw.table_transformer
    def statistics_query(
        self, info_queries: pw.Table[StatisticsQuerySchema]
    ) -> pw.Table[QueryResultSchema]:
        """Query aggregate document indexing statistics."""

        @pw.udf(return_type=pw.Json)
        def _stats_udf(_id: Any) -> pw.Json:
            return pw.Json(self.status_tracker.statistics())

        return info_queries.select(result=_stats_udf(pw.this.id))
