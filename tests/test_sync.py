"""Tests for synchronization functionality."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from gmail_to_sqlite import db, sync
from gmail_to_sqlite.message import Message


def _make_message(
    msg_id: str,
    timestamp: datetime,
    is_read: bool = False,
    labels: Optional[List[str]] = None,
) -> Message:
    """Create a populated Message instance for testing."""
    msg = Message()
    msg.id = msg_id
    msg.thread_id = f"thread-{msg_id}"
    msg.sender = {"email": "sender@example.com", "name": "Sender"}
    msg.recipients = {"to": [{"email": "recipient@example.com", "name": "Recipient"}]}
    msg.labels = labels if labels is not None else ["INBOX"]
    msg.subject = f"Subject {msg_id}"
    msg.body = f"Body {msg_id}"
    msg.size = 123
    msg.timestamp = timestamp
    msg.is_read = is_read
    msg.is_outgoing = False
    return msg


class _FakeRequest:
    def __init__(self, response: Dict[str, Any]) -> None:
        self._response = response

    def execute(self, num_retries: int = 0) -> Dict[str, Any]:
        return self._response


class _FakeMessagesResource:
    def __init__(
        self, message_ids: List[str], list_calls: List[Dict[str, Any]]
    ) -> None:
        self._message_ids = message_ids
        self._list_calls = list_calls

    def list(self, **kwargs: Any) -> _FakeRequest:
        self._list_calls.append(kwargs)
        return _FakeRequest(
            {"messages": [{"id": msg_id} for msg_id in self._message_ids]}
        )


class _FakeLabelsResource:
    def list(self, **kwargs: Any) -> _FakeRequest:
        return _FakeRequest({"labels": [{"id": "INBOX", "name": "INBOX"}]})


class _FakeUsersResource:
    def __init__(
        self, message_ids: List[str], list_calls: List[Dict[str, Any]]
    ) -> None:
        self._messages = _FakeMessagesResource(message_ids, list_calls)
        self._labels = _FakeLabelsResource()

    def messages(self) -> _FakeMessagesResource:
        return self._messages

    def labels(self) -> _FakeLabelsResource:
        return self._labels


class _FakeGmailService:
    def __init__(self, message_ids: List[str]) -> None:
        self.list_calls: List[Dict[str, Any]] = []
        self._users = _FakeUsersResource(message_ids, self.list_calls)

    def users(self) -> _FakeUsersResource:
        return self._users


@pytest.fixture
def initialized_db(temp_dir):
    """Initialize a temporary SQLite database and close it after the test."""
    conn = db.init(str(temp_dir))
    try:
        yield conn
    finally:
        conn.close()


class TestIncrementalSync:
    """Tests for incremental and full sync behavior in all_messages."""

    def test_incremental_sync_heals_middle_gap_after_interrupted_sync(
        self, initialized_db
    ):
        """Incremental sync fetches missing messages whose timestamps lie between first and last indexed."""
        msg_old = _make_message(
            "msg-1", datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        )
        msg_mid = _make_message(
            "msg-2", datetime(2024, 1, 2, 10, 0, 0, tzinfo=timezone.utc)
        )
        msg_new = _make_message(
            "msg-3", datetime(2024, 1, 3, 10, 0, 0, tzinfo=timezone.utc)
        )
        all_msgs = {msg.id: msg for msg in (msg_old, msg_mid, msg_new)}

        # Simulate an interrupted parallel sync that saved oldest and newest, leaving a middle gap.
        db.create_message(msg_old)
        db.create_message(msg_new)
        assert set(db.get_all_message_ids()) == {"msg-1", "msg-3"}

        fake_service = _FakeGmailService(["msg-3", "msg-2", "msg-1"])
        fetched_ids: List[str] = []

        def fake_fetch(service, message_id, labels, check_interrupt=None):
            fetched_ids.append(message_id)
            return all_msgs[message_id]

        with (
            patch.object(sync, "_create_service", return_value=fake_service),
            patch.object(sync, "_get_thread_service", return_value=fake_service),
            patch.object(sync, "_fetch_message", side_effect=fake_fetch),
        ):
            synced = sync.all_messages(
                credentials=object(), full_sync=False, num_workers=2
            )

        assert synced == 1
        assert fetched_ids == ["msg-2"]
        assert set(db.get_all_message_ids()) == {"msg-1", "msg-2", "msg-3"}
        # Ensure we did not pass a timestamp-bounded query that could skip middle gaps.
        assert len(fake_service.list_calls) == 1
        assert "q" not in fake_service.list_calls[0]

    def test_incremental_sync_skips_already_synced_messages(self, initialized_db):
        """Incremental sync does not re-fetch messages already stored in SQLite."""
        msg_1 = _make_message(
            "msg-1", datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        )
        msg_2 = _make_message(
            "msg-2", datetime(2024, 1, 2, 10, 0, 0, tzinfo=timezone.utc)
        )
        db.create_message(msg_1)
        db.create_message(msg_2)

        fake_service = _FakeGmailService(["msg-2", "msg-1"])
        fetched_ids: List[str] = []

        def fake_fetch(service, message_id, labels, check_interrupt=None):
            fetched_ids.append(message_id)
            return msg_1

        with (
            patch.object(sync, "_create_service", return_value=fake_service),
            patch.object(sync, "_get_thread_service", return_value=fake_service),
            patch.object(sync, "_fetch_message", side_effect=fake_fetch),
        ):
            synced = sync.all_messages(
                credentials=object(), full_sync=False, num_workers=2
            )

        assert synced == 0
        assert fetched_ids == []

    def test_incremental_sync_does_not_mark_deleted_messages(self, initialized_db):
        """Incremental sync does not run deletion detection (only full_sync does)."""
        msg_1 = _make_message(
            "msg-1", datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        )
        db.create_message(msg_1)

        fake_service = _FakeGmailService([])

        with (
            patch.object(sync, "_create_service", return_value=fake_service),
            patch.object(sync, "_get_thread_service", return_value=fake_service),
            patch.object(sync, "_fetch_message") as mock_fetch,
        ):
            synced = sync.all_messages(
                credentials=object(), full_sync=False, num_workers=2
            )

        assert synced == 0
        mock_fetch.assert_not_called()
        assert db.get_deleted_message_ids() == []

    def test_full_sync_refetches_all_and_marks_deleted(self, initialized_db):
        """Full sync re-fetches existing messages to refresh metadata and marks deleted ones."""
        msg_1_old = _make_message(
            "msg-1",
            datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
            is_read=False,
            labels=["INBOX"],
        )
        msg_deleted = _make_message(
            "msg-deleted", datetime(2024, 1, 2, 10, 0, 0, tzinfo=timezone.utc)
        )
        db.create_message(msg_1_old)
        db.create_message(msg_deleted)

        msg_1_updated = _make_message(
            "msg-1",
            datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
            is_read=True,
            labels=["INBOX", "IMPORTANT"],
        )
        msg_2 = _make_message(
            "msg-2", datetime(2024, 1, 3, 10, 0, 0, tzinfo=timezone.utc)
        )
        gmail_msgs = {"msg-1": msg_1_updated, "msg-2": msg_2}

        fake_service = _FakeGmailService(["msg-2", "msg-1"])
        fetched_ids: List[str] = []

        def fake_fetch(service, message_id, labels, check_interrupt=None):
            fetched_ids.append(message_id)
            return gmail_msgs[message_id]

        with (
            patch.object(sync, "_create_service", return_value=fake_service),
            patch.object(sync, "_get_thread_service", return_value=fake_service),
            patch.object(sync, "_fetch_message", side_effect=fake_fetch),
        ):
            synced = sync.all_messages(
                credentials=object(), full_sync=True, num_workers=2
            )

        assert synced == 2
        assert set(fetched_ids) == {"msg-1", "msg-2"}
        assert set(db.get_all_message_ids()) == {"msg-1", "msg-2", "msg-deleted"}
        assert db.get_deleted_message_ids() == ["msg-deleted"]

        stored_msg_1 = db.Message.get(db.Message.message_id == "msg-1")
        assert stored_msg_1.is_read is True
        assert stored_msg_1.labels == ["INBOX", "IMPORTANT"]

    def test_incremental_sync_respects_shutdown_during_id_collection(
        self, initialized_db
    ):
        """If shutdown is requested during ID collection, sync exits cleanly with 0."""
        fake_service = _FakeGmailService(["msg-1", "msg-2"])

        with (
            patch.object(sync, "_create_service", return_value=fake_service),
            patch.object(sync, "_get_thread_service", return_value=fake_service),
            patch.object(sync, "_fetch_message") as mock_fetch,
        ):
            synced = sync.all_messages(
                credentials=object(),
                full_sync=False,
                num_workers=2,
                check_shutdown=lambda: True,
            )

        assert synced == 0
        mock_fetch.assert_not_called()
