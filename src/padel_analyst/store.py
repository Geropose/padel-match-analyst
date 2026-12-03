"""Approved training recommendations, in SQLite (standard library only).

``save`` is an upsert keyed by ``thread_id``: LangGraph may re-run the node
that saves after a resume, and a re-run must not create a second row
(docs/DECISIONS.md D-18).
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recommendations (
    thread_id   TEXT PRIMARY KEY,
    match_id    TEXT NOT NULL,
    player      TEXT NOT NULL,
    focus       TEXT NOT NULL,
    drill_ids   TEXT NOT NULL,
    text        TEXT NOT NULL,
    decision    TEXT NOT NULL,
    saved_utc   TEXT NOT NULL
)
"""


@dataclass(frozen=True)
class StoredRecommendation:
    """One saved recommendation. ``decision`` is ``approve`` or ``edit``."""

    thread_id: str
    match_id: str
    player: str
    focus: str
    drill_ids: tuple[str, ...]
    text: str
    decision: str


class RecommendationStore:
    """Recommendations in a SQLite file, or in memory with ``path=":memory:"``."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(_SCHEMA)
        self._db.commit()

    def save(self, rec: StoredRecommendation) -> None:
        """Insert, or replace the row with the same ``thread_id``."""
        self._db.execute(
            """
            INSERT INTO recommendations VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                match_id = excluded.match_id, player = excluded.player,
                focus = excluded.focus, drill_ids = excluded.drill_ids,
                text = excluded.text, decision = excluded.decision,
                saved_utc = excluded.saved_utc
            """,
            (
                rec.thread_id,
                rec.match_id,
                rec.player,
                rec.focus,
                json.dumps(list(rec.drill_ids)),
                rec.text,
                rec.decision,
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )
        self._db.commit()

    def all(self) -> list[StoredRecommendation]:
        """Every saved recommendation, ordered by ``thread_id``."""
        rows = self._db.execute(
            "SELECT thread_id, match_id, player, focus, drill_ids, text, decision "
            "FROM recommendations ORDER BY thread_id"
        ).fetchall()
        return [
            StoredRecommendation(t, m, p, f, tuple(json.loads(d)), x, dec)
            for t, m, p, f, d, x, dec in rows
        ]
