"""Tests for ConversationManager and Conversation."""

import time
from unittest.mock import patch

from orchestrator.services.conversation import Conversation, ConversationManager


class TestConversation:
    """Unit tests for the Conversation dataclass."""

    def test_add_message_appends_to_messages(self):
        conv = Conversation()
        conv.add_message("user", "hello")
        assert len(conv.messages) == 1
        assert conv.messages[0] == {"role": "user", "content": "hello"}

    def test_add_message_updates_last_activity(self):
        conv = Conversation()
        original_activity = conv.last_activity
        # Ensure time advances
        time.sleep(0.01)
        conv.add_message("user", "hello")
        assert conv.last_activity > original_activity

    def test_get_context_returns_all_when_under_limit(self):
        conv = Conversation()
        conv.add_message("user", "one")
        conv.add_message("assistant", "two")
        context = conv.get_context(max_messages=10)
        assert len(context) == 2

    def test_get_context_respects_max_messages(self):
        conv = Conversation()
        for i in range(10):
            conv.add_message("user", f"message {i}")
        context = conv.get_context(max_messages=3)
        assert len(context) == 3
        # Should return the last 3 messages
        assert context[0]["content"] == "message 7"
        assert context[1]["content"] == "message 8"
        assert context[2]["content"] == "message 9"

    def test_get_context_empty(self):
        conv = Conversation()
        context = conv.get_context(max_messages=5)
        assert context == []

    def test_is_expired_false_when_fresh(self):
        conv = Conversation()
        assert not conv.is_expired(timeout=60.0)

    def test_is_expired_true_when_old(self):
        conv = Conversation()
        # Simulate session created 120 seconds ago
        conv.last_activity = time.time() - 120.0
        assert conv.is_expired(timeout=60.0)

    def test_id_is_auto_generated(self):
        conv = Conversation()
        assert isinstance(conv.id, str)
        assert len(conv.id) == 8


class TestConversationManager:
    """Unit tests for ConversationManager."""

    def test_get_or_create_returns_new_when_no_id(self):
        mgr = ConversationManager(timeout=60.0, max_messages=20)
        conv = mgr.get_or_create(None)
        assert isinstance(conv, Conversation)
        assert conv.id in mgr._conversations

    def test_get_or_create_returns_new_when_empty_string(self):
        mgr = ConversationManager(timeout=60.0)
        conv = mgr.get_or_create("")
        assert isinstance(conv, Conversation)

    def test_get_or_create_returns_existing_when_valid_id(self):
        mgr = ConversationManager(timeout=60.0)
        conv1 = mgr.get_or_create(None)
        conv1.add_message("user", "hi")
        conv2 = mgr.get_or_create(conv1.id)
        assert conv2.id == conv1.id
        assert len(conv2.messages) == 1

    def test_get_or_create_creates_new_when_session_expired(self):
        mgr = ConversationManager(timeout=1.0)
        conv1 = mgr.get_or_create(None)
        conv1_id = conv1.id
        # Expire the session by backdating last_activity
        conv1.last_activity = time.time() - 10.0
        conv2 = mgr.get_or_create(conv1_id)
        assert conv2.id != conv1_id

    def test_get_or_create_creates_new_when_unknown_id(self):
        mgr = ConversationManager(timeout=60.0)
        conv = mgr.get_or_create("nonexistent-id")
        assert isinstance(conv, Conversation)
        # Should have a brand new ID (not "nonexistent-id")
        assert conv.id != "nonexistent-id"

    def test_cleanup_removes_expired_sessions(self):
        mgr = ConversationManager(timeout=1.0)
        conv1 = mgr.get_or_create(None)
        conv2 = mgr.get_or_create(None)
        # Expire conv1 only
        conv1.last_activity = time.time() - 10.0
        purged = mgr.cleanup()
        assert purged == 1
        assert conv1.id not in mgr._conversations
        assert conv2.id in mgr._conversations

    def test_cleanup_returns_zero_when_none_expired(self):
        mgr = ConversationManager(timeout=60.0)
        mgr.get_or_create(None)
        mgr.get_or_create(None)
        purged = mgr.cleanup()
        assert purged == 0

    def test_cleanup_on_empty_manager(self):
        mgr = ConversationManager(timeout=60.0)
        purged = mgr.cleanup()
        assert purged == 0
