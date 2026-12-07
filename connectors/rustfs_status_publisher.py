from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class DocumentStatus(str, Enum):
    """Canonical document indexing lifecycle states shared with the platform."""

    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


def status_object_key(
    storage_key: str,
    key_prefix: str = "",
    key_suffix: str = ".json",
) -> str:
    """Normalize a source storage key into the status bucket object key."""
    normalized = storage_key.lstrip("/")
    prefix = key_prefix.strip("/")
    if prefix:
        normalized = f"{prefix}/{normalized}" if normalized else prefix
    if key_suffix and not normalized.endswith(key_suffix):
        normalized = f"{normalized}{key_suffix}"
    return normalized


class RustFSStatusPublisher:
    """
    Publishes per-document indexing status JSON objects to a dedicated RustFS (S3) bucket.

    Writes are best-effort and non-blocking to the Pathway pipeline: if RustFS is
    unconfigured or temporarily unavailable, errors are logged without failing
    document processing.
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        bucket_name: str | None = None,
        access_key: str | None = None,
        secret_access_key: str | None = None,
        region: str | None = None,
        key_prefix: str = "",
        key_suffix: str = ".json",
        auto_create_bucket: bool = True,
        enabled: bool = True,
        s3_client: Any | None = None,
    ) -> None:
        self.endpoint_url = (
            endpoint_url
            if endpoint_url is not None
            else os.environ.get("RUSTFS_ENDPOINT")
        )
        self.bucket_name = (
            bucket_name
            if bucket_name is not None
            else (os.environ.get("RUSTFS_STATUS_BUCKET") or "indexing-status")
        )
        self.access_key = (
            access_key
            if access_key is not None
            else os.environ.get("RUSTFS_ACCESS_KEY")
        )
        self.secret_access_key = (
            secret_access_key
            if secret_access_key is not None
            else os.environ.get("RUSTFS_SECRET_KEY")
        )
        self.region = (
            region
            if region is not None
            else (os.environ.get("RUSTFS_REGION") or "us-east-1")
        )
        self.key_prefix = key_prefix
        self.key_suffix = key_suffix
        self.auto_create_bucket = auto_create_bucket
        self.enabled = enabled

        self._injected_client = s3_client
        self._client: Any | None = s3_client
        self._bucket_verified = False
        self._inactive_logged = False
        self._lock = threading.Lock()

        if not self.enabled or (self._injected_client is None and not self.endpoint_url):
            self._active = False
            if not self._inactive_logged:
                logger.info(
                    "RustFSStatusPublisher is inactive (enabled=%s, endpoint_url=%s).",
                    self.enabled,
                    bool(self.endpoint_url),
                )
                self._inactive_logged = True
        else:
            self._active = True

    def _ensure_client(self) -> Any | None:
        if not self._active:
            return None
        with self._lock:
            if self._client is None:
                import boto3
                from botocore.config import Config

                self._client = boto3.client(
                    "s3",
                    endpoint_url=self.endpoint_url,
                    aws_access_key_id=self.access_key,
                    aws_secret_access_key=self.secret_access_key,
                    region_name=self.region,
                    config=Config(s3={"addressing_style": "path"}),
                )
            if self.auto_create_bucket and not self._bucket_verified:
                self._ensure_bucket(self._client)
                self._bucket_verified = True
            return self._client

    def _ensure_bucket(self, client: Any) -> None:
        try:
            client.head_bucket(Bucket=self.bucket_name)
        except Exception:
            try:
                client.create_bucket(Bucket=self.bucket_name)
                logger.info("Created RustFS status bucket %r.", self.bucket_name)
            except Exception as exc:
                logger.warning(
                    "Could not verify/create RustFS status bucket %r: %s",
                    self.bucket_name,
                    exc,
                )

    @staticmethod
    def build_payload(
        storage_key: str,
        status: DocumentStatus | str,
        *,
        chunks: int = 0,
        error: str | None = None,
        error_stage: str | None = None,
        modified_at: int | None = None,
        updated_at: str | None = None,
    ) -> dict[str, Any]:
        """Build the canonical status JSON payload for a document."""
        status_value = status.value if isinstance(status, DocumentStatus) else str(status)
        return {
            "storage_key": storage_key,
            "status": status_value,
            "chunks": int(chunks),
            "error": error,
            "error_stage": error_stage,
            "modified_at": modified_at,
            "updated_at": updated_at or datetime.now(timezone.utc).isoformat(),
        }

    def publish_status(
        self,
        storage_key: str,
        status: DocumentStatus | str,
        *,
        chunks: int = 0,
        error: str | None = None,
        error_stage: str | None = None,
        modified_at: int | None = None,
    ) -> dict[str, Any] | None:
        """Publish an idempotent status JSON object for ``storage_key`` to RustFS."""
        if not self._active:
            return None

        payload = self.build_payload(
            storage_key,
            status,
            chunks=chunks,
            error=error,
            error_stage=error_stage,
            modified_at=modified_at,
        )
        key = status_object_key(
            storage_key,
            key_prefix=self.key_prefix,
            key_suffix=self.key_suffix,
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        try:
            client = self._ensure_client()
            if client is None:
                return None
            client.put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=body,
                ContentType="application/json",
            )
            return payload
        except Exception as exc:
            logger.warning(
                "Failed to publish RustFS status for %r (bucket=%s, key=%s): %s",
                storage_key,
                self.bucket_name,
                key,
                exc,
            )
            return None

    def delete_status(self, storage_key: str) -> bool:
        """Delete the status JSON object for ``storage_key`` when the source file is removed."""
        if not self._active:
            return False

        key = status_object_key(
            storage_key,
            key_prefix=self.key_prefix,
            key_suffix=self.key_suffix,
        )
        try:
            client = self._ensure_client()
            if client is None:
                return False
            client.delete_object(Bucket=self.bucket_name, Key=key)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to delete RustFS status for %r (bucket=%s, key=%s): %s",
                storage_key,
                self.bucket_name,
                key,
                exc,
            )
            return False
