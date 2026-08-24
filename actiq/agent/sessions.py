"""Lightweight TTL session store (spec §14).

Stores only what is needed to answer follow-ups: recent messages, last tool
names and the plan date. Entries expire after a configurable TTL and can be
cleared explicitly. Everything is JSON-serialisable.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Session:
    session_id: str
    user_id: str
    created_at: float
    updated_at: float
    messages: list[dict[str, Any]] = field(default_factory=list)
    known_preferences: dict[str, Any] = field(default_factory=dict)
    last_tool_results: list[str] = field(default_factory=list)

    def touch(self) -> None:
        self.updated_at = time.time()

    def expired(self, ttl_seconds: int) -> bool:
        return (time.time() - self.updated_at) > ttl_seconds

    def append_message(self, role: str, content_digest: str) -> None:
        """Store a short digest, never full sensitive message bodies."""
        self.messages.append({"role": role, "digest": content_digest[:80]})
        del self.messages[:-20]  # retain only the most recent 20 entries


class SessionStore:
    def __init__(self, ttl_minutes: int = 120) -> None:
        self._ttl = ttl_minutes * 60
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str | None, user_id: str) -> Session:
        with self._lock:
            self._evict_expired()
            if session_id is not None and session_id in self._sessions:
                session = self._sessions[session_id]
                if session.user_id == user_id:
                    session.touch()
                    return session
            new_session = Session(
                session_id=session_id or f"sess_{int(time.time() * 1000)}",
                user_id=user_id,
                created_at=time.time(),
                updated_at=time.time(),
            )
            self._sessions[new_session.session_id] = new_session
            return new_session

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _evict_expired(self) -> None:
        expired = [
            sid for sid, session in self._sessions.items() if session.expired(self._ttl)
        ]
        for sid in expired:
            del self._sessions[sid]

    def __len__(self) -> int:
        with self._lock:
            self._evict_expired()
            return len(self._sessions)
