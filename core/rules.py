"""Pure Python security & telemetry rules, incident grouping, profiles, and blind spots."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from core.db import (
    find_open_track_incident,
    find_open_zone_incident,
    get_last_zone_observation,
    get_session_start,
    insert_alert,
    insert_incident,
    list_profiles,
    update_incident,
)
from core.models import (
    AlertRecord,
    AppConfig,
    FrameInput,
    NightHoursConfig,
    SeverityType,
)
from core.tracker import TrackedDetection

SEVERITY_RANK: dict[SeverityType, int] = {
    "WARNING": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


@dataclass
class ProfileMatch:
    """Details of an active profile match silencing R2/R3/R6/R7."""

    label: str
    source: str  # "profile" or "owner_vehicle"
    profile_id: Optional[int]
    weak_clothing_match: bool = False


@dataclass
class BlindSpotStatus:
    """Observation status for a configured key zone."""

    zone: str
    last_seen: Optional[datetime]
    minutes_since: float
    is_blind_spot: bool


@dataclass
class SecondLookRequest:
    """Request for a follow-up look on an unclear detection."""

    incident_id: Optional[int]
    track_id: Optional[int]
    zone: str
    obj_type: str
    reason: str


@dataclass
class EvaluationResult:
    """Result of evaluating all rules on one processed frame."""

    alerts: list[AlertRecord] = field(default_factory=list)
    incidents_opened: list[int] = field(default_factory=list)
    incidents_escalated: list[int] = field(default_factory=list)
    second_look_requests: list[SecondLookRequest] = field(default_factory=list)
    blind_spots: list[BlindSpotStatus] = field(default_factory=list)
    profile_matches: list[ProfileMatch] = field(default_factory=list)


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


def is_night(dt: datetime, night_hours: NightHoursConfig) -> bool:
    """Return True if dt falls within configured night hours."""
    hour = dt.hour
    if night_hours.start > night_hours.end:
        return hour >= night_hours.start or hour < night_hours.end
    if night_hours.start < night_hours.end:
        return night_hours.start <= hour < night_hours.end
    return False


def is_hour_in_range(hour: int, from_hour: int, to_hour: int) -> bool:
    """Return True if hour falls inside [from_hour, to_hour)."""
    if from_hour == 0 and to_hour == 24:
        return True
    if from_hour <= to_hour:
        return from_hour <= hour < to_hour
    return hour >= from_hour or hour < to_hour


def _max_severity(a: SeverityType, b: SeverityType) -> SeverityType:
    return a if SEVERITY_RANK[a] >= SEVERITY_RANK[b] else b


def _matches_owner_vehicle(td: TrackedDetection, cfg: AppConfig) -> bool:
    ov = cfg.owner_vehicle
    obj = td.detection
    if obj.type != "vehicle":
        return False

    det_plate = _norm_plate(obj.plate) or (
        _norm_plate(td.track.plate) if td.track else None
    )
    ov_plate = _norm_plate(ov.plate)
    if det_plate and ov_plate:
        return det_plate == ov_plate

    det_colour = _norm(obj.colour) or (_norm(td.track.colour) if td.track else None)
    ov_colour = _norm(ov.colour)
    det_make = _norm(obj.make)
    ov_make = _norm(ov.make)

    if ov_colour and det_colour != ov_colour:
        return False
    if ov_make and det_make and det_make != ov_make:
        return False
    if ov_plate and ov_make and not det_make and not det_plate:
        # Without either plate or make, colour alone is not enough to identify the owner's plate-registered vehicle.
        return False
    return bool(ov_colour and det_colour == ov_colour)


def _matches_db_profile(td: TrackedDetection, prof: dict[str, Any]) -> bool:
    obj = td.detection
    if prof["type"] != obj.type:
        return False

    det_plate = _norm_plate(obj.plate) or (_norm_plate(td.track.plate) if td.track else None)
    prof_plate = _norm_plate(prof.get("plate"))
    if det_plate and prof_plate:
        return det_plate == prof_plate
    if det_plate and prof_plate is None:
        pass
    elif prof_plate and det_plate and det_plate != prof_plate:
        return False

    det_colour = _norm(obj.colour) or (_norm(td.track.colour) if td.track else None)
    det_desc = _norm(obj.description) or (_norm(td.track.description) if td.track else None)
    det_make = _norm(obj.make)

    prof_colour = _norm(prof.get("colour"))
    prof_desc = _norm(prof.get("description"))

    if obj.type == "vehicle":
        if prof_colour and det_colour != prof_colour:
            return False
        if prof_desc:
            combined = " ".join(p for p in (det_desc, det_make) if p)
            if prof_desc not in combined and not (_tokens(prof_desc) & _tokens(combined)):
                return False
        return bool(prof_colour or prof_desc)

    # Person / other profile matching (weak clothing match).
    if prof_colour and det_colour and prof_colour != det_colour:
        return False
    if prof_colour and not det_colour and not (det_desc and prof_colour in det_desc):
        return False
    if prof_desc:
        combined = " ".join(p for p in (det_colour, det_desc) if p)
        if prof_desc not in combined and not (_tokens(prof_desc) & _tokens(combined)):
            return False
    return bool(prof_colour or prof_desc)


def match_active_profile(
    conn: sqlite3.Connection,
    td: TrackedDetection,
    zone: str,
    dt: datetime,
    cfg: AppConfig,
) -> Optional[ProfileMatch]:
    """Return an active profile match if one covers this detection, zone, and hour."""
    if td.detection.type not in ("person", "vehicle"):
        return None

    for prof in list_profiles(conn):
        if not _matches_db_profile(td, prof):
            continue
        allowed_zones = prof.get("zones") or []
        if zone not in allowed_zones:
            continue
        if not is_hour_in_range(dt.hour, int(prof["from_hour"]), int(prof["to_hour"])):
            continue
        return ProfileMatch(
            label=prof["label"],
            source="profile",
            profile_id=int(prof["id"]),
            weak_clothing_match=(td.detection.type == "person"),
        )

    ov = cfg.owner_vehicle
    if _matches_owner_vehicle(td, cfg):
        if zone in ov.zones and is_hour_in_range(dt.hour, ov.from_hour, ov.to_hour):
            return ProfileMatch(
                label=ov.label,
                source="owner_vehicle",
                profile_id=None,
                weak_clothing_match=False,
            )

    return None


def get_blind_spots(
    conn: sqlite3.Connection,
    now: datetime,
    cfg: AppConfig,
) -> list[BlindSpotStatus]:
    """Compute observation age for every configured key zone."""
    session_start_iso = get_session_start(conn)
    session_start = datetime.fromisoformat(session_start_iso) if session_start_iso else now

    statuses: list[BlindSpotStatus] = []
    for zone_name, zone_cfg in cfg.zones.items():
        if not zone_cfg.key_zone:
            continue
        last_iso = get_last_zone_observation(conn, zone_name)
        if last_iso is not None:
            last_seen: Optional[datetime] = datetime.fromisoformat(last_iso)
            minutes_since = max(0.0, (now - last_seen).total_seconds() / 60.0)
        else:
            last_seen = None
            minutes_since = max(0.0, (now - session_start).total_seconds() / 60.0)
        statuses.append(
            BlindSpotStatus(
                zone=zone_name,
                last_seen=last_seen,
                minutes_since=minutes_since,
                is_blind_spot=minutes_since >= cfg.thresholds.blind_spot_minutes,
            )
        )
    return statuses


def _get_or_create_incident(
    conn: sqlite3.Connection,
    track_id: Optional[int],
    zone: str,
    frame_time: datetime,
    initial_severity: SeverityType,
    incident_window_s: int,
    verification: Optional[str] = None,
) -> tuple[int, bool, bool]:
    """Find an open incident within incident_window_s or create a new one.

    Returns (incident_id, was_opened, was_escalated).
    """
    existing = (
        find_open_track_incident(conn, track_id)
        if track_id is not None
        else find_open_zone_incident(conn, zone)
    )
    frame_iso = frame_time.isoformat()

    if existing is not None:
        prev_last = datetime.fromisoformat(existing["last_seen"])
        if 0 <= (frame_time - prev_last).total_seconds() <= incident_window_s:
            old_sev: SeverityType = existing["severity"]
            new_sev = _max_severity(old_sev, initial_severity)
            escalated = SEVERITY_RANK[new_sev] > SEVERITY_RANK[old_sev]
            new_verif = verification if (verification and not existing.get("verification")) else None
            update_incident(
                conn,
                int(existing["id"]),
                last_seen=frame_iso,
                severity=new_sev,
                verification=new_verif,
            )
            return int(existing["id"]), False, escalated

    inc_id = insert_incident(
        conn=conn,
        track_id=track_id,
        zone=zone,
        opened_at=frame_iso,
        last_seen=frame_iso,
        severity=initial_severity,
        status="open",
        verification=verification,
    )
    return inc_id, True, False


def _record_rule_alert(
    conn: sqlite3.Connection,
    result: EvaluationResult,
    track_id: Optional[int],
    incident_zone: str,
    frame: FrameInput,
    rule_id: str,
    severity: SeverityType,
    message: str,
    incident_window_s: int,
    verification: Optional[str] = None,
) -> int:
    inc_id, opened, escalated = _get_or_create_incident(
        conn=conn,
        track_id=track_id,
        zone=incident_zone,
        frame_time=frame.time,
        initial_severity=severity,
        incident_window_s=incident_window_s,
        verification=verification,
    )
    if opened and inc_id not in result.incidents_opened:
        result.incidents_opened.append(inc_id)
    if escalated and inc_id not in result.incidents_escalated:
        result.incidents_escalated.append(inc_id)

    alert_id = insert_alert(
        conn=conn,
        incident_id=inc_id,
        rule_id=rule_id,
        frame_id=frame.frame_id,
        severity=severity,
        message=message,
        created_at=frame.time.isoformat(),
    )
    if alert_id is not None:
        result.alerts.append(
            AlertRecord(
                id=alert_id,
                incident_id=inc_id,
                rule_id=rule_id,
                frame_id=frame.frame_id,
                severity=severity,
                message=message,
                created_at=frame.time,
            )
        )
    return inc_id


def evaluate_rules(
    conn: sqlite3.Connection,
    frame: FrameInput,
    tracked_detections: list[TrackedDetection],
    cfg: AppConfig,
) -> EvaluationResult:
    """Evaluate rules R1-R12 on a frame and its tracked detections."""
    result = EvaluationResult()
    win_s = cfg.thresholds.incident_window_s
    night = is_night(frame.time, cfg.night_hours)
    zone_cfg = cfg.zones.get(frame.zone)

    # --- Drone & frame health rules: R8, R9, R10, R12 ---
    drone_incident_zone = f"drone:{frame.drone_id}"
    invalid_reasons: list[str] = []
    if frame.text is None or not frame.text.strip():
        invalid_reasons.append("empty frame text")
    if zone_cfg is None:
        invalid_reasons.append(f"unknown zone '{frame.zone}'")
    if frame.battery < 0 or frame.battery > 100:
        invalid_reasons.append(f"invalid battery {frame.battery}%")
    if frame.altitude_m < 0:
        invalid_reasons.append(f"invalid altitude {frame.altitude_m} m")

    if invalid_reasons:
        _record_rule_alert(
            conn,
            result,
            track_id=None,
            incident_zone=drone_incident_zone,
            frame=frame,
            rule_id="R12",
            severity="WARNING",
            message=f"Empty or invalid frame ({'; '.join(invalid_reasons)})",
            incident_window_s=win_s,
        )

    if 0 <= frame.battery <= cfg.thresholds.battery_critical_pct:
        _record_rule_alert(
            conn,
            result,
            track_id=None,
            incident_zone=drone_incident_zone,
            frame=frame,
            rule_id="R9",
            severity="CRITICAL",
            message=f"Drone {frame.drone_id} battery critical at {frame.battery:.0f}%",
            incident_window_s=win_s,
        )
    elif cfg.thresholds.battery_critical_pct < frame.battery <= cfg.thresholds.battery_warning_pct:
        _record_rule_alert(
            conn,
            result,
            track_id=None,
            incident_zone=drone_incident_zone,
            frame=frame,
            rule_id="R8",
            severity="WARNING",
            message=f"Drone {frame.drone_id} battery low at {frame.battery:.0f}%",
            incident_window_s=win_s,
        )

    if frame.altitude_m > cfg.thresholds.max_altitude_m:
        _record_rule_alert(
            conn,
            result,
            track_id=None,
            incident_zone=drone_incident_zone,
            frame=frame,
            rule_id="R10",
            severity="WARNING",
            message=(
                f"Drone {frame.drone_id} altitude {frame.altitude_m:.0f} m exceeds "
                f"{cfg.thresholds.max_altitude_m:.0f} m"
            ),
            incident_window_s=win_s,
        )

    # --- Object rules: R1-R7 ---
    for td in tracked_detections:
        obj = td.detection
        unclear = obj.certainty == "unclear"
        unverified_tag = " [unverified]" if unclear else ""
        verif_init = "pending_second_look" if unclear else None

        profile_match = match_active_profile(conn, td, frame.zone, frame.time, cfg)
        if profile_match is not None:
            result.profile_matches.append(profile_match)
        silenced = profile_match is not None

        candidate_rules: list[tuple[str, SeverityType, str, Optional[int], str]] = []

        if obj.type == "person" and zone_cfg is not None:
            if zone_cfg.type in ("entry", "restricted") and night:
                # R1 is NEVER silenced by profiles.
                candidate_rules.append(
                    (
                        "R1",
                        "HIGH",
                        f"Person in {zone_cfg.type} zone {frame.zone} at night{unverified_tag}",
                        td.track_id,
                        frame.zone,
                    )
                )
            if zone_cfg.type == "open" and night:
                # R13: Person in an open zone at night = MEDIUM.
                candidate_rules.append(
                    (
                        "R13",
                        "MEDIUM",
                        f"Person in open zone {frame.zone} at night{unverified_tag}",
                        td.track_id,
                        frame.zone,
                    )
                )
            if zone_cfg.type == "restricted" and not silenced:
                candidate_rules.append(
                    (
                        "R2",
                        "MEDIUM",
                        f"Unprofiled person in restricted zone {frame.zone}{unverified_tag}",
                        td.track_id,
                        frame.zone,
                    )
                )
            if (
                zone_cfg.type in ("entry", "restricted")
                and td.dwell_s >= cfg.thresholds.loiter_threshold_s
                and not silenced
            ):
                candidate_rules.append(
                    (
                        "R3",
                        "HIGH",
                        f"Person loitering in {frame.zone} for {td.dwell_s:.0f} s{unverified_tag}",
                        td.track_id,
                        frame.zone,
                    )
                )

        elif obj.type == "vehicle":
            if night and not silenced:
                candidate_rules.append(
                    (
                        "R6",
                        "MEDIUM",
                        f"Unknown vehicle in {frame.zone} at night{unverified_tag}",
                        td.track_id,
                        frame.zone,
                    )
                )
            if td.visits_today >= cfg.thresholds.unknown_vehicle_visit_threshold and not silenced:
                candidate_rules.append(
                    (
                        "R7",
                        "MEDIUM",
                        f"Unknown vehicle visit #{td.visits_today} today at {frame.zone}{unverified_tag}",
                        td.track_id,
                        frame.zone,
                    )
                )

        elif obj.type == "fire":
            candidate_rules.append(
                (
                    "R4",
                    "CRITICAL",
                    f"Fire detected in {frame.zone}{unverified_tag}",
                    None,
                    frame.zone,
                )
            )

        elif obj.type == "smoke":
            candidate_rules.append(
                (
                    "R5",
                    "HIGH",
                    f"Smoke detected in {frame.zone}{unverified_tag}",
                    None,
                    frame.zone,
                )
            )

        prev_verification: Optional[str] = None
        if td.track_id is not None:
            prev_inc = find_open_track_incident(conn, td.track_id)
            if prev_inc is not None:
                prev_last = datetime.fromisoformat(prev_inc["last_seen"])
                if 0 <= (frame.time - prev_last).total_seconds() <= win_s:
                    prev_verification = prev_inc.get("verification")
        elif obj.type in ("fire", "smoke"):
            prev_inc = find_open_zone_incident(conn, frame.zone)
            if prev_inc is not None:
                prev_last = datetime.fromisoformat(prev_inc["last_seen"])
                if 0 <= (frame.time - prev_last).total_seconds() <= win_s:
                    prev_verification = prev_inc.get("verification")

        matched_inc_id: Optional[int] = None
        if candidate_rules:
            for rule_id, sev, msg, inc_track_id, inc_zone in candidate_rules:
                matched_inc_id = _record_rule_alert(
                    conn,
                    result,
                    track_id=inc_track_id,
                    incident_zone=inc_zone,
                    frame=frame,
                    rule_id=rule_id,
                    severity=sev,
                    message=msg,
                    incident_window_s=win_s,
                    verification=verif_init,
                )
        elif td.track_id is not None:
            # Keep an already-open track incident alive while the track is still seen within 10 minutes.
            existing = find_open_track_incident(conn, td.track_id)
            if existing is not None:
                prev_last = datetime.fromisoformat(existing["last_seen"])
                if 0 <= (frame.time - prev_last).total_seconds() <= win_s:
                    update_incident(
                        conn,
                        int(existing["id"]),
                        last_seen=frame.time.isoformat(),
                        severity=existing["severity"],
                    )
                    matched_inc_id = int(existing["id"])

        # Second look request: unclear person, fire, smoke, or unknown (max once per incident).
        if unclear and obj.type in ("person", "fire", "smoke", "unknown"):
            already_requested = prev_verification in (
                "pending_second_look",
                "confirmed",
                "not_confirmed",
            )
            if not already_requested:
                result.second_look_requests.append(
                    SecondLookRequest(
                        incident_id=matched_inc_id,
                        track_id=td.track_id,
                        zone=frame.zone,
                        obj_type=obj.type,
                        reason=f"Unclear {obj.type} detection in {frame.zone} (parser={td.parser})",
                    )
                )

    # --- Blind-spot rule: R11 ---
    blind_spots = get_blind_spots(conn, frame.time, cfg)
    result.blind_spots = blind_spots
    for bs in blind_spots:
        if bs.is_blind_spot:
            _record_rule_alert(
                conn,
                result,
                track_id=None,
                incident_zone=bs.zone,
                frame=frame,
                rule_id="R11",
                severity="WARNING",
                message=f"Key zone {bs.zone} not observed for {bs.minutes_since:.0f} minutes",
                incident_window_s=win_s,
            )

    return result
