"""Persistent local SQLite memory worker for facts, custom voice macros, and episodic context."""

from __future__ import annotations

import contextlib
import difflib
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from .brain import DEFAULT_HOME_DIR, _SECRET_RE, scrub_secrets

DEFAULT_MEMORY_PATH = DEFAULT_HOME_DIR / "memory.sqlite"

_SENSITIVE_KEY_RE = re.compile(
    r"\b(?:password|passcode|passphrase|pin|otp|cvv|secret|api[\s_-]*key|token|bearer)\b",
    re.I,
)
_NORM_WS = re.compile(r"\s+")


def _norm_key(text: str) -> str:
    s = _NORM_WS.sub(" ", (text or "").replace("’", "'").strip().lower())
    s = re.sub(r"^(?:my|mera|meri|mere|the|that|ki)\s+", "", s).strip(" .,:;?!'\"")
    return s[:80]


def is_sensitive_memory(key: str, value: str) -> bool:
    """Block secrets, passwords, OTPs, and API keys from entering plain memory."""
    return bool(_SENSITIVE_KEY_RE.search(key or "") or _SECRET_RE.search(value or ""))


class MemoryStore:
    """Thread-safe local SQLite memory store for user facts, macros, and recent task episodes."""

    def __init__(self, path: Path | None = None, *, max_episodes: int = 200) -> None:
        self.path = path or DEFAULT_MEMORY_PATH
        self.max_episodes = max(20, int(max_episodes))
        self._lock = threading.Lock()
        self._ensure_schema()

    @contextlib.contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS facts ("
                        "key TEXT PRIMARY KEY, "
                        "value TEXT NOT NULL, "
                        "category TEXT NOT NULL DEFAULT 'fact', "
                        "updated_at REAL NOT NULL)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS episodes ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts REAL NOT NULL, "
                        "command TEXT NOT NULL, "
                        "outcome TEXT NOT NULL, "
                        "app TEXT NOT NULL DEFAULT '')"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS timers ("
                        "timer_id TEXT PRIMARY KEY, "
                        "fire_at REAL NOT NULL, "
                        "seconds INTEGER NOT NULL, "
                        "message TEXT NOT NULL)"
                    )
            except Exception:
                pass

    def save_timer(self, timer_id: str, fire_at: float, seconds: int, message: str) -> None:
        tid = (timer_id or "").strip()
        if not tid:
            return
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "INSERT INTO timers(timer_id, fire_at, seconds, message) VALUES(?, ?, ?, ?) "
                        "ON CONFLICT(timer_id) DO UPDATE SET fire_at=excluded.fire_at, seconds=excluded.seconds, message=excluded.message",
                        (tid, float(fire_at), int(seconds), scrub_secrets((message or "")[:240])),
                    )
            except Exception:
                pass

    def delete_timer(self, timer_id: str) -> None:
        tid = (timer_id or "").strip()
        if not tid:
            return
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute("DELETE FROM timers WHERE timer_id=?", (tid,))
            except Exception:
                pass

    def list_timers(self) -> list[tuple[str, float, int, str]]:
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT timer_id, fire_at, seconds, message FROM timers ORDER BY fire_at ASC"
                    ).fetchall()
                return [(str(tid), float(fa), int(sec), str(msg)) for tid, fa, sec, msg in rows]
            except Exception:
                return []

    def remember_fact(self, key: str, value: str, *, category: str = "fact") -> tuple[bool, str]:
        k = _norm_key(key)
        raw_v = _NORM_WS.sub(" ", (value or "").strip())
        if not k or not raw_v:
            return False, "Missing memory key or value."
        if is_sensitive_memory(k, raw_v):
            return False, "Refused to store password or API key in plain memory."
        v = scrub_secrets(raw_v)
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "INSERT INTO facts(key, value, category, updated_at) VALUES(?, ?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, category=excluded.category, updated_at=excluded.updated_at",
                        (k, v[:300], category, now),
                    )
            except Exception as exc:
                return False, f"Memory write failed: {exc}"
        return True, f"Remembered {k}: {v[:120]}"

    def save_macro(self, trigger: str, actions_text: str) -> tuple[bool, str]:
        t = _norm_key(trigger)
        act = _NORM_WS.sub(" ", (actions_text or "").strip())
        if not t or not act:
            return False, "Missing shortcut trigger or command."
        if t in {"exit", "quit", "voice", "standby", "shutdown", "restart", "go to sleep", "stop listening"}:
            return False, f"Cannot override reserved command '{t}'."
        return self.remember_fact(t, act, category="macro")

    def resolve_macro(self, text: str) -> tuple[str, str] | None:
        t = _norm_key(text)
        if not t:
            return None
        with self._lock:
            try:
                with self._db() as conn:
                    row = conn.execute(
                        "SELECT key, value FROM facts WHERE category='macro' AND key=?",
                        (t,),
                    ).fetchone()
                    if row:
                        return str(row[0]), str(row[1])
            except Exception:
                return None
        return None

    def recall_fact(self, query: str) -> tuple[str, str, str] | None:
        """Return (key, value, category) matching query cleanly, else None."""
        q = _norm_key(query)
        if not q:
            return None
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT key, value, category FROM facts ORDER BY updated_at DESC"
                    ).fetchall()
            except Exception:
                return None
        if not rows:
            return None
        for k, v, cat in rows:
            if k == q:
                return str(k), str(v), str(cat)
        for k, v, cat in rows:
            if q in k or k in q:
                return str(k), str(v), str(cat)
        keys = [str(r[0]) for r in rows]
        close = difflib.get_close_matches(q, keys, n=1, cutoff=0.72)
        if close:
            for k, v, cat in rows:
                if k == close[0]:
                    return str(k), str(v), str(cat)
        return None

    def list_facts(self, *, category: str | None = None, limit: int = 20) -> list[tuple[str, str, str]]:
        with self._lock:
            try:
                with self._db() as conn:
                    if category:
                        rows = conn.execute(
                            "SELECT key, value, category FROM facts WHERE category=? ORDER BY updated_at DESC LIMIT ?",
                            (category, max(1, int(limit))),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT key, value, category FROM facts ORDER BY updated_at DESC LIMIT ?",
                            (max(1, int(limit)),),
                        ).fetchall()
                return [(str(k), str(v), str(c)) for k, v, c in rows]
            except Exception:
                return []

    def forget(self, target: str) -> tuple[bool, str]:
        q = _norm_key(target)
        if not q:
            return False, "Specify what to forget."
        with self._lock:
            try:
                with self._db() as conn:
                    if q in {"all", "everything", "sab", "all memory", "memory"}:
                        c1 = conn.execute("DELETE FROM facts").rowcount
                        c2 = conn.execute("DELETE FROM episodes").rowcount
                        return True, f"Cleared {c1} saved memory item(s) and {c2} history entry(s)."
                    cur = conn.execute("DELETE FROM facts WHERE key=?", (q,))
                    if cur.rowcount > 0:
                        return True, f"Forgot '{q}'."
                    rows = conn.execute("SELECT key FROM facts").fetchall()
                    keys = [str(r[0]) for r in rows]
                    hit = next((k for k in keys if q in k), None) or (
                        (difflib.get_close_matches(q, keys, n=1, cutoff=0.72) or [None])[0]
                    )
                    if hit:
                        conn.execute("DELETE FROM facts WHERE key=?", (hit,))
                        return True, f"Forgot '{hit}'."
                    return False, f"No saved memory matching '{q}'."
            except Exception as exc:
                return False, f"Memory delete failed: {exc}"

    def log_episode(self, command: str, outcome: str, *, app: str = "") -> None:
        raw_cmd = _NORM_WS.sub(" ", (command or "").strip())[:140]
        raw_out = _NORM_WS.sub(" ", (outcome or "").strip())[:160]
        cmd = scrub_secrets(raw_cmd)[:140]
        out = scrub_secrets(raw_out)[:160]
        app_clean = _NORM_WS.sub(" ", (app or "").strip())[:60]
        if not cmd or not out:
            return
        low = cmd.lower()
        if low.startswith(("set key ", "save key ")) or is_sensitive_memory(raw_cmd, raw_out):
            return
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "INSERT INTO episodes(ts, command, outcome, app) VALUES(?, ?, ?, ?)",
                        (now, cmd, out, app_clean),
                    )
                    conn.execute(
                        "DELETE FROM episodes WHERE id NOT IN (SELECT id FROM episodes ORDER BY id DESC LIMIT ?)",
                        (self.max_episodes,),
                    )
            except Exception:
                pass

    def recent_episodes(self, limit: int = 4) -> list[tuple[str, str, str]]:
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT command, outcome, app FROM episodes ORDER BY id DESC LIMIT ?",
                        (max(1, int(limit)),),
                    ).fetchall()
                return [(str(c), str(o), str(a)) for c, o, a in reversed(rows)]
            except Exception:
                return []

    def format_context(self, query: str = "", *, fact_limit: int = 6, ep_limit: int = 3) -> str:
        """Build a compact prompt-ready memory summary (user facts, shortcuts, and recent episodes)."""
        lines: list[str] = []
        facts = self.list_facts(category="fact", limit=24)
        if facts:
            q_words = {w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
            scored = sorted(
                facts,
                key=lambda item: (len(q_words & set(re.findall(r"[a-z0-9]{3,}", f"{item[0]} {item[1]}".lower()))),),
                reverse=True,
            )
            chosen = scored[:fact_limit]
            lines.append("Saved memory: " + "; ".join(f"{k}={v}" for k, v, _ in chosen))
        macros = self.list_facts(category="macro", limit=4)
        if macros:
            lines.append("Shortcuts: " + "; ".join(f"{k}->{v}" for k, v, _ in macros))
        eps = self.recent_episodes(limit=ep_limit)
        if eps:
            lines.append("Past history: " + " | ".join(f"{c} -> {o}" for c, o, _ in eps))
        joined = "\n".join(lines)
        return joined[:450] if len(joined) > 450 else joined
