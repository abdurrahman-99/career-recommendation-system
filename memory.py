"""Long-term memory (Lab 8): facts about the student, shared by ALL their chats.

short-term memory = checkpointer = messages of ONE thread
long-term memory  = store        = facts about the USER, every thread
"""
import sqlite3
from dataclasses import dataclass

from langchain.tools import ToolRuntime, tool
from langgraph.store.sqlite import SqliteStore


@dataclass
class Context:
    """Data the APP passes in on every call. The model never sees or sets it."""
    user_id: str


def make_sqlite_store(path: str = "memory.db") -> SqliteStore:
    """A store that survives restarts (same idea as SqliteSaver in Lab 6)."""
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()  # creates the tables the first time
    return store


@tool
def save_memory(key: str, fact: str, runtime: ToolRuntime[Context]) -> str:
    """Save one lasting fact about the student for future conversations.
    key: a short topic name like "name", "skills", "interests", "marks", "goal".
    The same key overwrites the old value, so write the full updated fact."""
    namespace = ("memories", runtime.context.user_id)
    key = key.strip().lower()
    if fact.lower().startswith(key + ":"):  # models sometimes repeat the key
        fact = fact[len(key) + 1:].strip()
    runtime.store.put(namespace, key, {"fact": fact})
    return f"Saved '{key}'."


# ---- helpers used by chat.py and app.py (not tools) -------------------------
def get_memories(store, user_id: str) -> list[tuple[str, str]]:
    items = store.search(("memories", user_id), limit=50)
    return [(it.key, it.value["fact"]) for it in items]


def clear_memories(store, user_id: str) -> None:
    for key, _ in get_memories(store, user_id):
        store.delete(("memories", user_id), key)
