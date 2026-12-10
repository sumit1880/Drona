"""Python object tracker for vehicles, people, and visit/dwell computation."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal, Optional

from core.db import (
    get_track,
    get_track_frame_times_on_date,
    get_track_makes,
    insert_detection,
    insert_track,
    list_profiles,
    list_tracks,
    update_track,
)
from core.models import AppConfig, DetectedObject, FrameInput, TrackRecord

_CLOTHING_WORDS = {
    "hoodie",
    "jacket",
    "coat",
    "vest",
    "shirt",
    "t-shirt",
    "sweater",
    "uniform",
    "coveralls",
    "suit",
    "cap",
    "hat",
    "beanie",
    "mask",
    "dress",
    "jeans",
    "pants",
}

_COLOUR_WORDS = {
    "black",
    "white",
    "silver",
    "grey",
    "gray",
    "blue",
    "red",
    "green",
    "yellow",
    "brown",
    "orange",
    "tan",
    "beige",
    "gold",
    "purple",
    "pink",
    "dark",
}


@dataclass
class TrackedDetection:
    """A persisted detection paired with its track, dwell, and same-day visit count."""

    detection: DetectedObject
    parser: Literal["gemini", "keyword", "cache"]
    detection_id: int
    track_id: Optional[int]
    track: Optional[TrackRecord]
    dwell_s: float
    visits_today: int


def _norm(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    cleaned = val.strip().lower()
    return cleaned if cleaned else None


def _norm_plate(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    cleaned = re.sub(r"[\s-]+", "", val.strip().upper())
    return cleaned if cleaned else None


def _tokens(text: Optional[str]) -> set[str]:
    if not text:
        return set()
    return set(re.findall(r"[a-z0-9-]+", text.lower()))


def clothing_conflicts(det: DetectedObject, track: dict[str, Any]) -> bool:
    """Return True if person clothing colour or garment descriptions conflict."""
    det_colour = _norm(det.colour)
    trk_colour = _norm(track.get("colour"))
    if det_colour and trk_colour and det_colour != trk_colour:
        return True

    det_desc = _norm(det.description)
    trk_desc = _norm(track.get("description"))
    if det_desc and trk_desc:
        if det_desc in trk_desc or trk_desc in det_desc:
            return False
        det_toks = _tokens(det_desc)
        trk_toks = _tokens(trk_desc)

        det_colours = {("grey" if c == "gray" else c) for c in det_toks & _COLOUR_WORDS}
        trk_colours = {("grey" if c == "gray" else c) for c in trk_toks & _COLOUR_WORDS}
        if det_colours and trk_colours and not (det_colours & trk_colours):
            return True

        det_garments = det_toks & _CLOTHING_WORDS
        trk_garments = trk_toks & _CLOTHING_WORDS
        if det_garments and trk_garments and not (det_garments & trk_garments):
            return True

    return False


def match_db_profile_for_track(
    conn: sqlite3.Connection,
    obj: DetectedObject,
) -> Optional[int]:
    """Return the first matching DB profile ID for a new track, or None."""
    det_plate = _norm_plate(obj.plate)
    det_colour = _norm(obj.colour)
    det_desc = _norm(obj.description)
    det_make = _norm(obj.make)

    for prof in list_profiles(conn):
        if prof["type"] != obj.type:
            continue
        prof_plate = _norm_plate(prof.get("plate"))
        prof_colour = _norm(prof.get("colour"))
        prof_desc = _norm(prof.get("description"))

        if prof_plate:
            if det_plate and det_plate == prof_plate:
                return int(prof["id"])
            if det_plate and det_plate != prof_plate:
                continue

        if obj.type == "vehicle":
            if prof_colour and det_colour != prof_colour:
                continue
            if prof_desc and det_make and prof_desc not in (det_desc or "") and det_make not in prof_desc:
                continue
            if prof_colour or prof_desc:
                return int(prof["id"])
        else:
            if prof_colour and det_colour and prof_colour != det_colour:
                continue
            if prof_colour and not det_colour and not (det_desc and prof_colour in det_desc):
                continue
            if prof_desc:
                combined = " ".join(p for p in (det_colour, det_desc) if p)
                if prof_desc not in combined and not (_tokens(prof_desc) & _tokens(combined)):
                    continue
            if prof_colour or prof_desc:
                return int(prof["id"])

    return None


def count_visits_on_date(
    conn: sqlite3.Connection,
    track_id: int,
    target_date: date,
    visit_gap_s: int,
) -> int:
    """Count visits for a track on target_date using frame timestamps."""
    iso_times = get_track_frame_times_on_date(conn, track_id, target_date.isoformat())
    if not iso_times:
        return 0
    parsed = [datetime.fromisoformat(ts) for ts in iso_times]
    visits = 1
    for prev_dt, curr_dt in zip(parsed, parsed[1:]):
        if (curr_dt - prev_dt).total_seconds() > visit_gap_s:
            visits += 1
    return visits


def _match_vehicle_track(
    conn: sqlite3.Connection,
    obj: DetectedObject,
    used_track_ids: set[int],
) -> Optional[dict[str, Any]]:
    vehicle_tracks = [t for t in list_tracks(conn, "vehicle") if t["id"] not in used_track_ids]
    det_plate = _norm_plate(obj.plate)
    det_colour = _norm(obj.colour)
    det_make = _norm(obj.make)

    if det_plate:
        for trk in vehicle_tracks:
            if _norm_plate(trk.get("plate")) == det_plate:
                return trk
        return None

    # Without a plate: missing colour always starts a new track.
    if not det_colour:
        return None

    for trk in vehicle_tracks:
        if _norm(trk.get("colour")) != det_colour:
            continue
        if det_make:
            known_makes = get_track_makes(conn, int(trk["id"]))
            if known_makes and det_make not in known_makes:
                continue
        return trk

    return None


def _match_person_track(
    conn: sqlite3.Connection,
    obj: DetectedObject,
    frame_zone: str,
    frame_time: datetime,
    reid_window_s: int,
    used_track_ids: set[int],
) -> Optional[dict[str, Any]]:
    candidates = []
    for trk in list_tracks(conn, "person"):
        if trk["zone"] != frame_zone:
            continue
        last_seen = datetime.fromisoformat(trk["last_seen"])
        elapsed = (frame_time - last_seen).total_seconds()
        if 0 <= elapsed <= reid_window_s:
            candidates.append(trk)

    if len(candidates) != 1:
        return None

    candidate = candidates[0]
    if candidate["id"] in used_track_ids:
        return None
    if clothing_conflicts(obj, candidate):
        return None
    return candidate


def track_detections(
    conn: sqlite3.Connection,
    frame: FrameInput,
    detections: list[tuple[DetectedObject, Literal["gemini", "keyword", "cache"]]],
    cfg: AppConfig,
) -> list[TrackedDetection]:
    """Assign tracks, update dwell and visits, and persist detections to SQLite."""
    frame_iso = frame.time.isoformat()
    used_track_ids: set[int] = set()
    tracked: list[TrackedDetection] = []

    for obj, parser in detections:
        if obj.type in ("fire", "smoke"):
            det_id = insert_detection(
                conn=conn,
                frame_id=frame.frame_id,
                track_id=None,
                obj_type=obj.type,
                colour=obj.colour,
                description=obj.description,
                make=obj.make,
                plate=obj.plate,
                activity=obj.activity,
                certainty=obj.certainty,
                parser=parser,
            )
            tracked.append(
                TrackedDetection(
                    detection=obj,
                    parser=parser,
                    detection_id=det_id,
                    track_id=None,
                    track=None,
                    dwell_s=0.0,
                    visits_today=0,
                )
            )
            continue

        matched_row: Optional[dict[str, Any]] = None
        if obj.type == "vehicle":
            matched_row = _match_vehicle_track(conn, obj, used_track_ids)
        elif obj.type == "person":
            matched_row = _match_person_track(
                conn,
                obj,
                frame.zone,
                frame.time,
                cfg.thresholds.person_reid_window_s,
                used_track_ids,
            )

        if matched_row is not None:
            track_id = int(matched_row["id"])
            prev_last = datetime.fromisoformat(matched_row["last_seen"])
            prev_zone = matched_row["zone"]
            prev_zone_since = datetime.fromisoformat(matched_row["zone_since"])
            gap_s = (frame.time - prev_last).total_seconds()

            visit_count = int(matched_row["visit_count"]) + (
                1 if gap_s > cfg.thresholds.visit_gap_s else 0
            )
            zone_since = (
                frame.time
                if (frame.zone != prev_zone or gap_s > cfg.thresholds.dwell_gap_s)
                else prev_zone_since
            )
            profile_id = matched_row.get("profile_id")
            if profile_id is None:
                profile_id = match_db_profile_for_track(conn, obj)

            update_track(
                conn=conn,
                track_id=track_id,
                last_seen=frame_iso,
                zone=frame.zone,
                zone_since=zone_since.isoformat(),
                visit_count=visit_count,
                colour=obj.colour,
                description=obj.description,
                plate=obj.plate,
                profile_id=profile_id,
            )
        else:
            profile_id = match_db_profile_for_track(conn, obj)
            track_id = insert_track(
                conn=conn,
                obj_type=obj.type,
                colour=obj.colour,
                description=obj.description,
                plate=obj.plate,
                first_seen=frame_iso,
                last_seen=frame_iso,
                zone=frame.zone,
                zone_since=frame_iso,
                visit_count=1,
                profile_id=profile_id,
            )
            zone_since = frame.time

        used_track_ids.add(track_id)

        det_id = insert_detection(
            conn=conn,
            frame_id=frame.frame_id,
            track_id=track_id,
            obj_type=obj.type,
            colour=obj.colour,
            description=obj.description,
            make=obj.make,
            plate=obj.plate,
            activity=obj.activity,
            certainty=obj.certainty,
            parser=parser,
        )

        row = get_track(conn, track_id)
        assert row is not None
        track_rec = TrackRecord.model_validate(row)
        dwell_s = max(0.0, (frame.time - zone_since).total_seconds())
        visits_today = count_visits_on_date(
            conn, track_id, frame.time.date(), cfg.thresholds.visit_gap_s
        )

        tracked.append(
            TrackedDetection(
                detection=obj,
                parser=parser,
                detection_id=det_id,
                track_id=track_id,
                track=track_rec,
                dwell_s=dwell_s,
                visits_today=visits_today,
            )
        )

    return tracked


def _ordinal(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def format_visit_log(
    obj: DetectedObject,
    zone: str,
    frame_time: datetime,
    visits_today: int,
) -> str:
    """Format a concise visit log line, e.g. 'Blue Ford F150 at garage, 12:00 (2nd visit today)'."""
    parts = [p for p in (obj.colour.capitalize() if obj.colour else None, obj.make, obj.description) if p]
    label = " ".join(parts) if parts else obj.type.capitalize()
    time_str = frame_time.strftime("%H:%M")
    return f"{label} at {zone}, {time_str} ({_ordinal(visits_today)} visit today)"
