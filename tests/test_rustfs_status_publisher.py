from __future__ import annotations

import json
from unittest.mock import MagicMock

from connectors.rustfs_status_publisher import (
    DocumentStatus,
    RustFSStatusPublisher,
    status_object_key,
)


def test_status_object_key_normalization():
    assert status_object_key("guides/rules.pdf") == "guides/rules.pdf.json"
    assert status_object_key("/guides/rules.pdf") == "guides/rules.pdf.json"
    assert (
        status_object_key("/guides/rules.pdf", key_prefix="/tenant-a/")
        == "tenant-a/guides/rules.pdf.json"
    )
    assert status_object_key("guides/rules.pdf.json") == "guides/rules.pdf.json"
    assert status_object_key("guides/rules.pdf", key_suffix="") == "guides/rules.pdf"


def test_publish_status_writes_json_to_dedicated_bucket():
    mock_s3 = MagicMock()
    publisher = RustFSStatusPublisher(
        endpoint_url="http://rustfs:9000",
        bucket_name="indexing-status",
        s3_client=mock_s3,
    )

    payload = publisher.publish_status(
        "/rules/towny.pdf",
        DocumentStatus.READY,
        chunks=7,
        modified_at=1733580000,
    )

    assert payload is not None
    assert payload["storage_key"] == "/rules/towny.pdf"
    assert payload["status"] == "READY"
    assert payload["chunks"] == 7
    assert payload["error"] is None
    assert payload["error_stage"] is None
    assert payload["modified_at"] == 1733580000
    assert payload["updated_at"]

    mock_s3.head_bucket.assert_called_once_with(Bucket="indexing-status")
    mock_s3.put_object.assert_called_once()
    kwargs = mock_s3.put_object.call_args.kwargs
    assert kwargs["Bucket"] == "indexing-status"
    assert kwargs["Key"] == "rules/towny.pdf.json"
    assert kwargs["ContentType"] == "application/json"
    decoded = json.loads(kwargs["Body"].decode("utf-8"))
    assert decoded == payload


def test_auto_create_bucket_on_head_failure():
    mock_s3 = MagicMock()
    mock_s3.head_bucket.side_effect = RuntimeError("NoSuchBucket")
    publisher = RustFSStatusPublisher(
        endpoint_url="http://rustfs:9000",
        bucket_name="indexing-status",
        auto_create_bucket=True,
        s3_client=mock_s3,
    )

    publisher.publish_status("doc.md", DocumentStatus.PROCESSING)
    publisher.publish_status("doc.md", DocumentStatus.READY, chunks=2)

    # Bucket verification/creation only runs once
    mock_s3.head_bucket.assert_called_once_with(Bucket="indexing-status")
    mock_s3.create_bucket.assert_called_once_with(Bucket="indexing-status")
    assert mock_s3.put_object.call_count == 2


def test_delete_status_removes_object():
    mock_s3 = MagicMock()
    publisher = RustFSStatusPublisher(
        endpoint_url="http://rustfs:9000",
        bucket_name="indexing-status",
        s3_client=mock_s3,
    )

    ok = publisher.delete_status("/folder/doc.txt")
    assert ok is True
    mock_s3.delete_object.assert_called_once_with(
        Bucket="indexing-status",
        Key="folder/doc.txt.json",
    )


def test_inactive_publisher_is_safe_noop(monkeypatch):
    monkeypatch.delenv("RUSTFS_ENDPOINT", raising=False)
    publisher = RustFSStatusPublisher()

    assert publisher.publish_status("doc.txt", DocumentStatus.PROCESSING) is None
    assert publisher.delete_status("doc.txt") is False

    mock_s3 = MagicMock()
    disabled = RustFSStatusPublisher(enabled=False, s3_client=mock_s3)
    assert disabled.publish_status("doc.txt", DocumentStatus.READY, chunks=1) is None
    assert disabled.delete_status("doc.txt") is False
    mock_s3.put_object.assert_not_called()
    mock_s3.delete_object.assert_not_called()


def test_s3_errors_are_caught_and_do_not_raise():
    mock_s3 = MagicMock()
    mock_s3.put_object.side_effect = ConnectionError("rustfs unreachable")
    mock_s3.delete_object.side_effect = ConnectionError("rustfs unreachable")

    publisher = RustFSStatusPublisher(
        endpoint_url="http://rustfs:9000",
        bucket_name="indexing-status",
        s3_client=mock_s3,
    )

    assert publisher.publish_status("doc.txt", DocumentStatus.FAILED, error="boom", error_stage="parse") is None
    assert publisher.delete_status("doc.txt") is False
