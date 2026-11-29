"""Tests for sync query construction and query forwarding."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from gmail_to_sqlite import main as pkg_main
from gmail_to_sqlite import sync


class TestBuildSyncQuery:
    """Test _build_sync_query combinations."""

    def test_full_sync_no_query(self) -> None:
        assert sync._build_sync_query(None, full_sync=True) == ""
        assert sync._build_sync_query("   ", full_sync=True) == ""

    def test_full_sync_with_query(self) -> None:
        assert (
            sync._build_sync_query("label:Transactional", full_sync=True)
            == "label:Transactional"
        )

    def test_incremental_initial_sync(self) -> None:
        assert sync._build_sync_query(None, full_sync=False) == ""
        assert (
            sync._build_sync_query("label:Transactional", full_sync=False)
            == "label:Transactional"
        )

    def test_incremental_with_last_and_first_no_base_query(self) -> None:
        first = datetime(2025, 1, 1, tzinfo=timezone.utc)
        last = datetime(2025, 6, 1, tzinfo=timezone.utc)
        query = sync._build_sync_query(None, full_sync=False, last=last, first=first)
        assert (
            query == f"after:{int(last.timestamp())} OR before:{int(first.timestamp())}"
        )

    def test_incremental_with_last_and_first_and_base_query(self) -> None:
        first = datetime(2025, 1, 1, tzinfo=timezone.utc)
        last = datetime(2025, 6, 1, tzinfo=timezone.utc)
        query = sync._build_sync_query(
            "label:Transactional", full_sync=False, last=last, first=first
        )
        assert (
            query
            == f"(label:Transactional) (after:{int(last.timestamp())} OR before:{int(first.timestamp())})"
        )

    def test_incremental_with_compound_base_query_and_single_bound(self) -> None:
        last = datetime(2025, 6, 1, tzinfo=timezone.utc)
        query = sync._build_sync_query(
            "from:a@example.com OR from:b@example.com",
            full_sync=False,
            last=last,
        )
        assert (
            query
            == f"(from:a@example.com OR from:b@example.com) after:{int(last.timestamp())}"
        )


class TestQueryForwarding:
    """Test query forwarding in sync helpers and CLI."""

    def test_get_message_ids_from_gmail_passes_query(self) -> None:
        service = MagicMock()
        list_mock = service.users.return_value.messages.return_value.list
        list_mock.return_value.execute.return_value = {
            "messages": [{"id": "m1"}, {"id": "m2"}]
        }

        ids = sync.get_message_ids_from_gmail(service, query="label:Work")
        assert ids == ["m1", "m2"]
        _, kwargs = list_mock.call_args
        assert kwargs["q"] == "label:Work"

    def test_get_message_ids_from_gmail_omits_empty_query(self) -> None:
        service = MagicMock()
        list_mock = service.users.return_value.messages.return_value.list
        list_mock.return_value.execute.return_value = {"messages": []}

        ids = sync.get_message_ids_from_gmail(service, query="")
        assert ids == []
        _, kwargs = list_mock.call_args
        assert "q" not in kwargs

    def test_sync_deleted_messages_forwards_query_and_returns_count(self) -> None:
        with (
            patch.object(sync, "_create_service", return_value=MagicMock()),
            patch.object(
                sync, "get_message_ids_from_gmail", return_value=["m1"]
            ) as mock_get_ids,
            patch.object(
                sync, "_detect_and_mark_deleted_messages", return_value=3
            ) as mock_detect,
        ):
            deleted = sync.sync_deleted_messages(
                credentials=MagicMock(), query="label:Work"
            )
            assert deleted == 3
            _, kwargs = mock_get_ids.call_args
            assert kwargs["query"] == "label:Work"
            mock_detect.assert_called_once_with(["m1"], None)

    def test_cli_accepts_query_argument(self) -> None:
        parser = pkg_main.create_argument_parser()
        args = parser.parse_args(
            ["sync", "--data-dir", "./data", "--query", "label:Transactional"]
        )
        assert args.query == "label:Transactional"
