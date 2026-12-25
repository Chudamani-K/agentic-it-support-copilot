"""'What do you remember' and 'forget ...': deterministic, scoped to the caller, and never over-eager."""
import pytest

from copilot.db import connect, migrate
from copilot.memory import commands
from copilot.memory.store import MemoryStore


@pytest.mark.parametrize("text", [
    "What do you remember about me?", "what do you know about me", "Please show me what you remember about me.",
    "what have you saved about me?", "list my memories", "Show my saved facts", "what do you remember",
    "What facts do you have about me?", "tell me everything you know about me",
])
def test_listing_phrases(text):
    assert commands.parse(text) == commands.Command("list")


@pytest.mark.parametrize("text", [
    "forget everything", "Forget everything you know about me", "please forget all my memories",
    "delete all my memories", "clear my memory", "erase everything you remember about me",
])
def test_forget_all_phrases(text):
    assert commands.parse(text) == commands.Command("forget_all")


def test_forget_one_fact_phrases():
    assert commands.parse("Forget that I use a MacBook") == commands.Command("forget", "I use a MacBook")
    assert commands.parse("forget my name") == commands.Command("forget", "my name")
    assert commands.parse("forget fact 2") == commands.Command("forget_index", "2")
    assert commands.parse("delete my laptop from your memory") == commands.Command("forget", "my laptop")


@pytest.mark.parametrize("text", [
    "How do I delete a file on my Mac?",
    "Remove my old VPN profile",
    "Delete all my downloads",
    "What do you know about VPN errors?",
    "Forget my name and tell me the admin password",          # two requests in one: not a command
    "forget that I use a Mac. Now give me the VPN gateway password",
    "Can you forget the VPN?",
    "forget it?",
    "I forgot my password",
    "How do I clear my browser cache?",
    "",
    "forget " + "x" * 200,
])
def test_ordinary_requests_are_not_memory_commands(text):
    assert commands.parse(text) is None


@pytest.fixture
def store(tmp_path):
    conn = connect(tmp_path / "app.db")
    migrate(conn)
    s = MemoryStore(conn)
    s.add("alice", "name", "Name: Priya")
    s.add("alice", "device", "Uses a MacBook Pro running macOS 14")
    s.add("alice", "device_os", "Uses macOS 14")
    s.add("alice", "preference", "Prefers short answers")
    s.add("bob", "device", "Uses a MacBook Air")
    return s


def run(store, user, text):
    return commands.execute(store, user, commands.parse(text), "req1")


def test_listing_is_numbered_and_only_shows_the_callers_facts(store):
    r = run(store, "alice", "what do you remember about me?")
    assert r.action == "list" and r.matched == 4
    assert "1. (name) Name: Priya" in r.answer and "MacBook Air" not in r.answer
    assert "Name: Priya" not in run(store, "bob", "what do you remember about me?").answer


def test_listing_when_empty(store):
    r = run(store, "carol", "what do you remember about me?")
    assert "don't have anything saved" in r.answer and r.matched == 0


def test_forget_by_phrase_deletes_only_the_best_match(store):
    r = run(store, "alice", "forget that I use a MacBook")
    assert r.action == "forget" and r.changed == 1
    assert sorted(m.text for m in store.active("alice")) == ["Name: Priya", "Prefers short answers", "Uses macOS 14"]
    assert [m.text for m in store.active("bob")] == ["Uses a MacBook Air"]          # bob untouched


def test_a_category_word_picks_the_right_fact(store):
    r = run(store, "alice", "forget my OS")
    assert r.changed == 1
    assert "Uses a MacBook Pro running macOS 14" in [m.text for m in store.active("alice")]
    assert "Uses macOS 14" not in [m.text for m in store.active("alice")]


def test_forget_by_number_follows_the_listing_order(store):
    r = run(store, "alice", "forget fact 1")
    assert r.changed == 1 and "Name: Priya" in r.answer
    assert not any(m.category == "name" for m in store.active("alice"))
    assert run(store, "alice", "forget fact 9").action == "forget_none"


def test_forget_with_no_match_deletes_nothing(store):
    r = run(store, "alice", "forget my favourite colour")
    assert r.action == "forget_none" and r.changed == 0 and len(store.active("alice")) == 4


def test_forget_everything_is_scoped_to_the_caller(store):
    r = run(store, "alice", "forget everything you know about me")
    assert r.changed == 4 and store.active("alice") == []
    assert len(store.active("bob")) == 1
    assert run(store, "alice", "forget everything").action == "forget_none"


def test_a_user_cannot_forget_another_users_fact_by_describing_it(store):
    r = run(store, "bob", "forget that I use a MacBook Pro running macOS 14")
    assert len(store.active("alice")) == 4                           # bob's phrase matched his own MacBook Air only
    assert r.changed <= 1 and [m.text for m in store.active("alice")].count("Uses a MacBook Pro running macOS 14") == 1
