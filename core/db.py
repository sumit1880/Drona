"""SQLite schema, connection management, and data helpers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    id TEXT PRIMARY KEY,
    drone_id TEXT NOT NULL,
    time TEXT NOT NULL,
    zone TEXT NOT NULL,
    text TEXT,
    battery REAL,
    altitude REAL,
    follow_up_of TEXT
);

CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    type TEXT NOT NULL,
    colour TEXT,
    description TEXT,
    plate TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    zone TEXT NOT NULL,
    zone_since TEXT NOT NULL,
    visit_count INTEGER NOT NULL DEFAULT 1,
    profile_id INTEGER
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id TEXT NOT NULL,
    track_id INTEGER,
    type TEXT NOT NULL,
    colour TEXT,
    description TEXT,
    make TEXT,
    plate TEXT,
    activity TEXT,
    certainty TEXT NOT NULL,
    parser TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER,
    zone TEXT,
    opened_at TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    verification TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id INTEGER NOT NULL,
    rule_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(incident_id, rule_id)
);

CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id INTEGER,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    recommendation TEXT,
    model TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    type TEXT NOT NULL,
    colour TEXT,
    description TEXT,
    plate TEXT,
    zones TEXT NOT NULL,
    from_hour INTEGER NOT NULL,
    to_hour INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_frames_time ON frames(time);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
CREATE INDEX IF NOT EXISTS idx_detections_type ON detections(type);
CREATE INDEX IF NOT EXISTS idx_detections_track_id ON detections(track_id);

CREATE TRIGGER IF NOT EXISTS alerts_no_update
BEFORE UPDATE ON alerts
BEGIN
    SELECT RAISE(ABORT, 'alerts table is append-only');
END;

CREATE TRIGGER IF NOT EXISTS alerts_no_delete
BEFORE DELETE ON alerts
BEGIN
    SELECT RAISE(ABORT, 'alerts table is append-only');
END;
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA recursive_triggers = ON;")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize database schema, indexes, and append-only triggers."""
    conn = get_connection(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def frame_exists(conn: sqlite3.Connection, frame_id: str) -> bool:
    """Return True if a frame with frame_id is already stored."""
    row = conn.execute("SELECT 1 FROM frames WHERE id = ?", (frame_id,)).fetchone()
    return row is not None


def insert_frame(
    conn: sqlite3.Connection,
    frame_id: str,
    drone_id: str,
    time_iso: str,
    zone: str,
    text: Optional[str],
    battery: float,
    altitude: float,
    follow_up_of: Optional[str] = None,
) -> None:
    """Insert a frame row."""
    conn.execute(
        """
        INSERT INTO frames (id, drone_id, time, zone, text, battery, altitude, follow_up_of)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (frame_id, drone_id, time_iso, zone, text, battery, altitude, follow_up_of),
    )
    conn.commit()


def insert_detection(
    conn: sqlite3.Connection,
    frame_id: str,
    track_id: Optional[int],
    obj_type: str,
    colour: Optional[str],
    description: Optional[str],
    make: Optional[str],
    plate: Optional[str],
    activity: Optional[str],
    certainty: str,
    parser: str,
) -> int:
    """Insert a detection row and return its ID."""
    cur = conn.execute(
        """
        INSERT INTO detections (
            frame_id, track_id, type, colour, description, make, plate, activity, certainty, parser
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (frame_id, track_id, obj_type, colour, description, make, plate, activity, certainty, parser),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_track(
    conn: sqlite3.Connection,
    obj_type: str,
    colour: Optional[str],
    description: Optional[str],
    plate: Optional[str],
    first_seen: str,
    last_seen: str,
    zone: str,
    zone_since: str,
    visit_count: int = 1,
    profile_id: Optional[int] = None,
) -> int:
    """Insert a new track row and return its ID."""
    cur = conn.execute(
        """
        INSERT INTO tracks (
            type, colour, description, plate, first_seen, last_seen, zone, zone_since, visit_count, profile_id
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (obj_type, colour, description, plate, first_seen, last_seen, zone, zone_since, visit_count, profile_id),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_incident(
    conn: sqlite3.Connection,
    track_id: Optional[int],
    zone: Optional[str],
    opened_at: str,
    last_seen: str,
    severity: str,
    status: str = "open",
    verification: Optional[str] = None,
) -> int:
    """Insert an incident row and return its ID."""
    cur = conn.execute(
        """
        INSERT INTO incidents (track_id, zone, opened_at, last_seen, severity, status, verification)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (track_id, zone, opened_at, last_seen, severity, status, verification),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_alert(
    conn: sqlite3.Connection,
    incident_id: int,
    rule_id: str,
    frame_id: str,
    severity: str,
    message: str,
    created_at: str,
) -> Optional[int]:
    """Insert an alert if (incident_id, rule_id) has not already fired. Returns alert ID or None."""
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO alerts (incident_id, rule_id, frame_id, severity, message, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (incident_id, rule_id, frame_id, severity, message, created_at),
    )
    conn.commit()
    if cur.rowcount == 0:
        return None
    return int(cur.lastrowid)


def update_incident_status(conn: sqlite3.Connection, incident_id: int, status: str) -> None:
    """Update incident status (e.g., acknowledged or resolved)."""
    conn.execute("UPDATE incidents SET status = ? WHERE id = ?", (status, incident_id))
    conn.commit()


def update_incident_verification(conn: sqlite3.Connection, incident_id: int, verification: str) -> None:
    """Update incident verification state (e.g., confirmed or not_confirmed)."""
    conn.execute("UPDATE incidents SET verification = ? WHERE id = ?", (verification, incident_id))
    conn.commit()


def has_follow_up_frame(conn: sqlite3.Connection, original_frame_id: str) -> bool:
    """Return True if a follow-up frame already exists for original_frame_id."""
    row = conn.execute(
        "SELECT 1 FROM frames WHERE follow_up_of = ? LIMIT 1",
        (original_frame_id,),
    ).fetchone()
    return row is not None


def insert_analysis(
    conn: sqlite3.Connection,
    incident_id: Optional[int],
    kind: str,
    text: str,
    recommendation: Optional[str],
    model: Optional[str],
    created_at: str,
) -> int:
    """Insert an analyst output row and return its ID."""
    cur = conn.execute(
        """
        INSERT INTO analyses (incident_id, kind, text, recommendation, model, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (incident_id, kind, text, recommendation, model, created_at),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_profile(
    conn: sqlite3.Connection,
    label: str,
    obj_type: str,
    colour: Optional[str],
    description: Optional[str],
    plate: Optional[str],
    zones: list[str],
    from_hour: int,
    to_hour: int,
) -> int:
    """Insert an owner profile row and return its ID."""
    cur = conn.execute(
        """
        INSERT INTO profiles (label, type, colour, description, plate, zones, from_hour, to_hour)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (label, obj_type, colour, description, plate, json.dumps(zones), from_hour, to_hour),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_profiles(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all saved profiles with parsed zone lists."""
    rows = conn.execute("SELECT * FROM profiles ORDER BY id").fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["zones"] = json.loads(item["zones"])
        result.append(item)
    return result


def get_track(conn: sqlite3.Connection, track_id: int) -> Optional[dict[str, Any]]:
    """Return a single track row as a dict, or None."""
    row = conn.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone()
    return dict(row) if row is not None else None


def list_tracks(conn: sqlite3.Connection, obj_type: Optional[str] = None) -> list[dict[str, Any]]:
    """Return tracks, optionally filtered by object type."""
    if obj_type is not None:
        rows = conn.execute(
            "SELECT * FROM tracks WHERE type = ? ORDER BY last_seen DESC, id DESC",
            (obj_type,),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM tracks ORDER BY last_seen DESC, id DESC").fetchall()
    return [dict(r) for r in rows]


def update_track(
    conn: sqlite3.Connection,
    track_id: int,
    last_seen: str,
    zone: str,
    zone_since: str,
    visit_count: int,
    colour: Optional[str] = None,
    description: Optional[str] = None,
    plate: Optional[str] = None,
    profile_id: Optional[int] = None,
) -> None:
    """Update mutable tracking state on an existing track."""
    conn.execute(
        """
        UPDATE tracks
        SET last_seen = ?,
            zone = ?,
            zone_since = ?,
            visit_count = ?,
            colour = COALESCE(colour, ?),
            description = COALESCE(description, ?),
            plate = COALESCE(plate, ?),
            profile_id = COALESCE(profile_id, ?)
        WHERE id = ?
        """,
        (last_seen, zone, zone_since, visit_count, colour, description, plate, profile_id, track_id),
    )
    conn.commit()


def get_track_makes(conn: sqlite3.Connection, track_id: int) -> set[str]:
    """Return normalized vehicle makes recorded in detections for a track."""
    rows = conn.execute(
        "SELECT DISTINCT LOWER(TRIM(make)) AS make FROM detections WHERE track_id = ? AND make IS NOT NULL AND TRIM(make) != ''",
        (track_id,),
    ).fetchall()
    return {row["make"] for row in rows}


def get_track_frame_times_on_date(
    conn: sqlite3.Connection, track_id: int, date_prefix: str
) -> list[str]:
    """Return ordered frame timestamps for a track on a given YYYY-MM-DD calendar date."""
    rows = conn.execute(
        """
        SELECT f.time
        FROM detections d
        JOIN frames f ON d.frame_id = f.id
        WHERE d.track_id = ? AND substr(f.time, 1, 10) = ?
        ORDER BY f.time ASC, f.id ASC
        """,
        (track_id, date_prefix),
    ).fetchall()
    return [row["time"] for row in rows]


def get_session_start(conn: sqlite3.Connection) -> Optional[str]:
    """Return the earliest frame timestamp in the database, or None."""
    row = conn.execute("SELECT MIN(time) AS min_time FROM frames").fetchone()
    if row is None:
        return None
    return row["min_time"]


def get_last_zone_observation(conn: sqlite3.Connection, zone: str) -> Optional[str]:
    """Return the latest non-empty frame timestamp for a zone, or None."""
    row = conn.execute(
        """
        SELECT MAX(time) AS max_time
        FROM frames
        WHERE zone = ? AND text IS NOT NULL AND TRIM(text) != ''
        """,
        (zone,),
    ).fetchone()
    if row is None:
        return None
    return row["max_time"]


def find_open_track_incident(conn: sqlite3.Connection, track_id: int) -> Optional[dict[str, Any]]:
    """Return the most recent non-resolved incident for a track, or None."""
    row = conn.execute(
        """
        SELECT * FROM incidents
        WHERE track_id = ? AND status != 'resolved'
        ORDER BY last_seen DESC, id DESC
        LIMIT 1
        """,
        (track_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def find_open_zone_incident(conn: sqlite3.Connection, zone: str) -> Optional[dict[str, Any]]:
    """Return the most recent non-resolved zone/drone incident (track_id IS NULL), or None."""
    row = conn.execute(
        """
        SELECT * FROM incidents
        WHERE track_id IS NULL AND zone = ? AND status != 'resolved'
        ORDER BY last_seen DESC, id DESC
        LIMIT 1
        """,
        (zone,),
    ).fetchone()
    return dict(row) if row is not None else None


def update_incident(
    conn: sqlite3.Connection,
    incident_id: int,
    last_seen: str,
    severity: str,
    verification: Optional[str] = None,
) -> None:
    """Update incident last_seen, severity, and optionally verification."""
    if verification is not None:
        conn.execute(
            "UPDATE incidents SET last_seen = ?, severity = ?, verification = ? WHERE id = ?",
            (last_seen, severity, verification, incident_id),
        )
    else:
        conn.execute(
            "UPDATE incidents SET last_seen = ?, severity = ? WHERE id = ?",
            (last_seen, severity, incident_id),
        )
    conn.commit()


def list_alerts(conn: sqlite3.Connection, incident_id: Optional[int] = None) -> list[dict[str, Any]]:
    """Return alerts ordered by id, optionally filtered by incident_id."""
    if incident_id is not None:
        rows = conn.execute(
            "SELECT * FROM alerts WHERE incident_id = ? ORDER BY id ASC", (incident_id,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM alerts ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def list_incidents(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all incidents ordered by id."""
    rows = conn.execute("SELECT * FROM incidents ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def list_frames(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all indexed frames ordered by time and id."""
    rows = conn.execute("SELECT * FROM frames ORDER BY time ASC, id ASC").fetchall()
    return [dict(r) for r in rows]


_SEARCH_STOPWORDS = {
    "show",
    "all",
    "find",
    "list",
    "get",
    "search",
    "events",
    "event",
    "frames",
    "frame",
    "observations",
    "observation",
    "logs",
    "log",
    "the",
    "a",
    "an",
    "for",
    "of",
    "in",
    "on",
    "with",
    "please",
    "me",
}


def _extract_search_terms(query: str) -> list[str]:
    tokens = [t.lower() for t in query.strip().split() if t.strip()]
    meaningful = [t for t in tokens if t not in _SEARCH_STOPWORDS]
    return meaningful if meaningful else tokens


_STRICT_TYPE_WORDS = {"person", "vehicle", "animal", "fire", "smoke"}


def search_observations(
    conn: sqlite3.Connection,
    query: Optional[str] = None,
    obj_type: Optional[str] = None,
    zone: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    severity: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Search indexed frames and detections by text query, type, zone, time range, and severity."""
    has_query = bool(query and query.strip())
    join_clause = (
        "INNER JOIN detections d ON d.frame_id = f.id"
        if (has_query or obj_type)
        else "LEFT JOIN detections d ON d.frame_id = f.id"
    )
    sql = f"""
        SELECT
            f.id AS frame_id,
            f.drone_id,
            f.time,
            f.zone,
            f.text,
            f.battery,
            f.altitude,
            d.id AS detection_id,
            d.track_id,
            d.type AS type,
            d.colour,
            d.description,
            d.make,
            d.plate,
            d.activity,
            d.certainty,
            d.parser,
            (
                SELECT GROUP_CONCAT(a.rule_id || ':' || a.severity, ', ')
                FROM alerts a
                WHERE a.frame_id = f.id
            ) AS alerts_summary
        FROM frames f
        {join_clause}
        WHERE 1=1
    """
    params: list[Any] = []

    if obj_type:
        sql += " AND d.type = ?"
        params.append(obj_type)
    if zone:
        sql += " AND f.zone = ?"
        params.append(zone)
    if start:
        sql += " AND f.time >= ?"
        params.append(start)
    if end:
        sql += " AND f.time <= ?"
        params.append(end)
    if severity:
        sql += " AND EXISTS (SELECT 1 FROM alerts a WHERE a.frame_id = f.id AND a.severity = ?)"
        params.append(severity)

    if has_query:
        assert query is not None
        terms = _extract_search_terms(query)
        for term in terms:
            if term in _STRICT_TYPE_WORDS:
                sql += " AND LOWER(COALESCE(d.type, '')) = ?"
                params.append(term)
            else:
                like = f"%{term}%"
                sql += """
                    AND (
                        LOWER(COALESCE(d.type, '')) LIKE ?
                        OR LOWER(COALESCE(d.make, '')) LIKE ?
                        OR LOWER(COALESCE(d.description, '')) LIKE ?
                        OR LOWER(COALESCE(d.colour, '')) LIKE ?
                        OR LOWER(COALESCE(d.plate, '')) LIKE ?
                        OR LOWER(COALESCE(f.text, '')) LIKE ?
                    )
                """
                params.extend([like, like, like, like, like, like])

    sql += " ORDER BY f.time ASC, f.id ASC, d.id ASC"
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def get_incident(conn: sqlite3.Connection, incident_id: int) -> Optional[dict[str, Any]]:
    """Return a single incident row by ID, or None."""
    row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
    return dict(row) if row is not None else None


def list_analyses(
    conn: sqlite3.Connection,
    incident_id: Optional[int] = None,
    kind: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return saved analyst outputs, optionally filtered by incident_id and/or kind."""
    sql = "SELECT * FROM analyses WHERE 1=1"
    params: list[Any] = []
    if incident_id is not None:
        sql += " AND incident_id = ?"
        params.append(incident_id)
    if kind is not None:
        sql += " AND kind = ?"
        params.append(kind)
    sql += " ORDER BY id ASC"
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_alerts(
    conn: sqlite3.Connection,
    severity: Optional[str] = None,
    since: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return alerts joined with incident zone/status, optionally filtered by severity and timestamp."""
    sql = """
        SELECT
            a.id,
            a.incident_id,
            a.rule_id,
            a.frame_id,
            a.severity,
            a.message,
            a.created_at,
            i.zone,
            i.status AS incident_status,
            i.track_id
        FROM alerts a
        JOIN incidents i ON i.id = a.incident_id
        WHERE 1=1
    """
    params: list[Any] = []
    if severity:
        sql += " AND UPPER(a.severity) = UPPER(?)"
        params.append(severity)
    if since:
        sql += " AND a.created_at >= ?"
        params.append(since)
    sql += " ORDER BY a.created_at ASC, a.id ASC"
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def query_visits(
    conn: sqlite3.Connection,
    obj_type: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return tracked object visits along with associated frame IDs."""
    sql = """
        SELECT
            t.*,
            (
                SELECT GROUP_CONCAT(d.frame_id, ', ')
                FROM detections d
                WHERE d.track_id = t.id
            ) AS frame_ids
        FROM tracks t
        WHERE 1=1
    """
    params: list[Any] = []
    if obj_type:
        sql += " AND LOWER(t.type) = LOWER(?)"
        params.append(obj_type)
    sql += " ORDER BY t.last_seen DESC, t.id DESC"
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]
