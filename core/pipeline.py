"""End-to-end frame processing pipeline: validate, parse, track, rules."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from core.analyst import explain_incident
from core.db import (
    frame_exists,
    get_incident,
    has_follow_up_frame,
    insert_frame,
    list_alerts,
    update_incident_verification,
)
from core.models import AnalysisRecord, AppConfig, DetectedObject, FrameInput, load_config
from core.perception import DEFAULT_CACHE_PATH, parse_keywords, perceive_batch, perceive_frame
from core.rules import SEVERITY_RANK, EvaluationResult, SecondLookRequest, evaluate_rules
from core.tracker import TrackedDetection, track_detections

DEFAULT_SCENARIOS_PATH = Path(__file__).resolve().parent.parent / "data" / "scenarios.json"
PARSER_LABEL = "keyword parser"


def parse_custom_frame(
    frame_id: str,
    drone_id: str,
    time_str: str,
    zone: str,
    battery: float,
    altitude_m: float,
    text: Optional[str],
) -> tuple[Optional[FrameInput], Optional[str]]:
    """Validate custom form inputs into a naive-timestamp FrameInput or return an error message."""
    cleaned_id = frame_id.strip()
    if not cleaned_id:
        return None, "Frame ID cannot be empty."
    cleaned_drone = drone_id.strip()
    if not cleaned_drone:
        return None, "Drone ID cannot be empty."
    cleaned_time = time_str.strip()
    if not cleaned_time:
        return None, "Time cannot be empty. Use ISO format like 2026-12-10T12:00:00."
    try:
        parsed_dt = datetime.fromisoformat(cleaned_time)
    except ValueError:
        return None, f"Invalid time '{cleaned_time}'. Use ISO format like 2026-12-10T12:00:00."
    if parsed_dt.tzinfo is not None:
        parsed_dt = parsed_dt.replace(tzinfo=None)

    frame = FrameInput(
        frame_id=cleaned_id,
        drone_id=cleaned_drone,
        time=parsed_dt,
        zone=zone,
        battery=float(battery),
        altitude_m=float(altitude_m),
        text=text,
    )
    return frame, None


def sort_alerts_critical_first(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort alert dicts by severity descending (CRITICAL first), then newest ID first."""
    return sorted(
        alerts,
        key=lambda a: (SEVERITY_RANK.get(a.get("severity", "WARNING"), 0), int(a.get("id", 0))),
        reverse=True,
    )


def partition_monitor_alerts(
    alerts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split sorted alerts into (CRITICAL/HIGH/MEDIUM priority alerts, WARNING alerts)."""
    ordered = sort_alerts_critical_first(alerts)
    priority = [a for a in ordered if a.get("severity") in ("CRITICAL", "HIGH", "MEDIUM")]
    warnings = [a for a in ordered if a.get("severity") == "WARNING"]
    return priority, warnings


@dataclass
class SecondLookOutcome:
    """Before/after summary for a simulated second-look follow-up frame."""

    original_frame_id: str
    follow_up_frame_id: str
    zone: str
    obj_type: str
    outcome: str  # "confirmed" or "not_confirmed"
    before_text: str
    after_text: str
    before_alerts: list[str]
    after_alerts: list[str]
    incident_id: Optional[int] = None
    simulated_note: str = "drone movement simulated"


@dataclass
class FrameResult:
    """Output of processing a single drone frame through the pipeline."""

    frame: FrameInput
    ignored_duplicate: bool = False
    parser_label: str = PARSER_LABEL
    ai_unavailable: bool = False
    ai_error: Optional[str] = None
    detections: list[TrackedDetection] = field(default_factory=list)
    evaluation: EvaluationResult = field(default_factory=EvaluationResult)
    analyses: list[AnalysisRecord] = field(default_factory=list)
    second_looks: list[SecondLookOutcome] = field(default_factory=list)
    pending_second_looks: list[SecondLookRequest] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)


def _ordinal(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _object_label(obj: DetectedObject) -> str:
    if obj.type == "vehicle":
        desc = obj.description
        if desc and (
            (obj.make and obj.make.lower() in desc.lower())
            or (obj.colour and obj.colour.lower() in desc.lower())
        ):
            return desc
        parts = [
            obj.colour.capitalize() if obj.colour else None,
            obj.make,
            desc,
        ]
        label = " ".join(p for p in parts if p)
        return label if label else "Vehicle"
    if obj.type == "person":
        if obj.description:
            return f"Person ({obj.description})"
        if obj.colour:
            return f"Person ({obj.colour})"
        return "Person"
    if obj.type == "animal":
        return obj.description.capitalize() if obj.description else "Animal"
    return obj.type.capitalize()


def format_detection_log(
    td: TrackedDetection,
    zone: str,
    frame_time: datetime,
) -> str:
    """Format a human-readable observation log line for a tracked detection."""
    label = _object_label(td.detection)
    time_str = frame_time.strftime("%H:%M")
    if td.visits_today >= 2:
        return f"{label} spotted at {zone}, {time_str} ({_ordinal(td.visits_today)} visit today)"
    return f"{label} spotted at {zone}, {time_str}"


def _second_look_confirmed(
    requested_types: set[str],
    follow_up_detections: list[TrackedDetection],
) -> bool:
    """Return True if the follow-up frame confirms any requested unclear object type."""
    detected_types = {td.detection.type for td in follow_up_detections}
    for req_type in requested_types:
        if req_type == "unknown":
            if detected_types & {"person", "vehicle", "fire", "smoke"}:
                return True
            if any(
                td.detection.type == "unknown" and td.detection.certainty == "clear"
                for td in follow_up_detections
            ):
                return True
        elif req_type == "smoke":
            if detected_types & {"smoke", "fire"}:
                return True
        elif req_type in detected_types:
            return True
    return False


def _next_follow_up_frame_id(conn: sqlite3.Connection, orig_frame_id: str) -> str:
    candidate = f"{orig_frame_id}-2"
    if not frame_exists(conn, candidate):
        return candidate
    idx = 3
    while frame_exists(conn, f"{orig_frame_id}-{idx}"):
        idx += 1
    return f"{orig_frame_id}-{idx}"


def submit_second_look(
    conn: sqlite3.Connection,
    orig_frame: FrameInput,
    follow_up_text: str,
    requests: list[SecondLookRequest],
    cfg: Optional[AppConfig] = None,
    *,
    use_ai: bool = True,
    run_analyst: bool = True,
    api_key: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
    perception_client: Any = None,
    analyst_client: Any = None,
) -> Optional[SecondLookOutcome]:
    """Save and evaluate a follow-up frame for an unclear detection (max once per incident)."""
    config = cfg or load_config()
    if not follow_up_text or not follow_up_text.strip() or not requests:
        return None
    if has_follow_up_frame(conn, orig_frame.frame_id):
        return None

    for req in requests:
        if req.incident_id is not None:
            inc = get_incident(conn, req.incident_id)
            if inc is not None and inc.get("verification") in ("confirmed", "not_confirmed"):
                return None

    follow_up_id = _next_follow_up_frame_id(conn, orig_frame.frame_id)
    follow_up_frame = FrameInput(
        frame_id=follow_up_id,
        drone_id=orig_frame.drone_id,
        time=orig_frame.time + timedelta(seconds=15),
        zone=orig_frame.zone,
        battery=orig_frame.battery,
        altitude_m=orig_frame.altitude_m,
        text=follow_up_text.strip(),
        follow_up=None,
        follow_up_of=orig_frame.frame_id,
    )

    follow_res = process_frame(
        conn,
        follow_up_frame,
        config,
        use_ai=use_ai,
        run_analyst=run_analyst,
        auto_second_look=False,
        api_key=api_key,
        cache_path=cache_path,
        perception_client=perception_client,
        analyst_client=analyst_client,
    )

    requested_types = {r.obj_type for r in requests}
    confirmed = _second_look_confirmed(requested_types, follow_res.detections)
    outcome = "confirmed" if confirmed else "not_confirmed"

    target_incident_id: Optional[int] = None
    for req in requests:
        if req.incident_id is not None:
            update_incident_verification(conn, req.incident_id, outcome)
            target_incident_id = req.incident_id
    for al in follow_res.evaluation.alerts:
        if al.rule_id != "R11":
            update_incident_verification(conn, al.incident_id, outcome)
            if target_incident_id is None:
                target_incident_id = al.incident_id

    before_alerts = [
        f"{a['rule_id']} ({a['severity']}): {a['message']}"
        for a in list_alerts(conn)
        if a["frame_id"] == orig_frame.frame_id and a["rule_id"] != "R11"
    ]
    after_alerts = [
        f"{a['rule_id']} ({a['severity']}): {a['message']}"
        for a in list_alerts(conn)
        if a["frame_id"] in (orig_frame.frame_id, follow_up_id) and a["rule_id"] != "R11"
    ]

    return SecondLookOutcome(
        original_frame_id=orig_frame.frame_id,
        follow_up_frame_id=follow_up_id,
        zone=orig_frame.zone,
        obj_type=", ".join(sorted(requested_types)),
        outcome=outcome,
        before_text=orig_frame.text or "",
        after_text=follow_up_text.strip(),
        before_alerts=before_alerts,
        after_alerts=after_alerts,
        incident_id=target_incident_id,
        simulated_note="drone movement simulated",
    )


def process_frame(
    conn: sqlite3.Connection,
    raw_frame: FrameInput | dict[str, Any],
    cfg: Optional[AppConfig] = None,
    *,
    use_ai: bool = True,
    run_analyst: bool = True,
    auto_second_look: bool = True,
    api_key: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
    perception_client: Any = None,
    analyst_client: Any = None,
) -> FrameResult:
    """Run validate -> perceive -> track -> rules -> second look -> analyst explain for a single frame."""
    config = cfg or load_config()
    active_cache_path = cache_path if cache_path is not None else DEFAULT_CACHE_PATH
    frame = (
        raw_frame
        if isinstance(raw_frame, FrameInput)
        else FrameInput.model_validate(raw_frame)
    )

    # Step 1: Validate & ignore duplicate frame_id.
    if frame_exists(conn, frame.frame_id):
        return FrameResult(
            frame=frame,
            ignored_duplicate=True,
            parser_label=PARSER_LABEL,
            logs=[f"Duplicate frame {frame.frame_id} ignored"],
        )

    insert_frame(
        conn=conn,
        frame_id=frame.frame_id,
        drone_id=frame.drone_id,
        time_iso=frame.time.isoformat(),
        zone=frame.zone,
        text=frame.text,
        battery=frame.battery,
        altitude=frame.altitude_m,
        follow_up_of=frame.follow_up_of,
    )

    # Step 2: Perceive (Gemini + cache + safety net, or keyword fallback).
    ai_error: Optional[str] = None
    if use_ai:
        perc = perceive_frame(
            frame.text,
            config,
            api_key=api_key,
            cache_path=active_cache_path,
            client=perception_client,
        )
        parsed = perc.detections
        parser_label = perc.parser_label
        ai_unavailable = perc.ai_unavailable
        ai_error = perc.ai_error
    else:
        objs = parse_keywords(frame.text)
        parsed = [(obj, "keyword") for obj in objs]
        parser_label = PARSER_LABEL
        ai_unavailable = False

    # Step 3: Track.
    tracked = track_detections(conn, frame, parsed, config)

    # Step 4: Rules (alerts are saved to SQLite BEFORE analyst is called).
    evaluation = evaluate_rules(conn, frame, tracked, config)

    # Step 6: Analyst explains newly opened or escalated incidents.
    analyses: list[AnalysisRecord] = []
    analyst_errors: list[str] = []
    if run_analyst:
        explain_ids: list[int] = []
        for inc_id in evaluation.incidents_opened + evaluation.incidents_escalated:
            if inc_id not in explain_ids:
                explain_ids.append(inc_id)
        for inc_id in explain_ids:
            analyses.append(
                explain_incident(
                    conn,
                    inc_id,
                    config,
                    api_key=api_key,
                    cache_path=active_cache_path,
                    client=analyst_client,
                    error_out=analyst_errors,
                )
            )
    if not ai_error and analyst_errors:
        ai_error = analyst_errors[0]

    # Step 5: Second look (if unclear person, fire, smoke, or unknown).
    second_looks: list[SecondLookOutcome] = []
    pending_second_looks: list[SecondLookRequest] = []
    if evaluation.second_look_requests:
        if auto_second_look and frame.follow_up and frame.follow_up.strip():
            outcome = submit_second_look(
                conn,
                frame,
                frame.follow_up,
                evaluation.second_look_requests,
                config,
                use_ai=use_ai,
                run_analyst=run_analyst,
                api_key=api_key,
                cache_path=active_cache_path,
                perception_client=perception_client,
                analyst_client=analyst_client,
            )
            if outcome is not None:
                second_looks.append(outcome)
        else:
            pending_second_looks = list(evaluation.second_look_requests)

    # Build event logs.
    time_str = frame.time.strftime("%H:%M")
    if tracked:
        logs = [format_detection_log(td, frame.zone, frame.time) for td in tracked]
    else:
        logs = [f"Clear at {frame.zone}, {time_str} ({frame.frame_id})"]

    return FrameResult(
        frame=frame,
        ignored_duplicate=False,
        parser_label=parser_label,
        ai_unavailable=ai_unavailable,
        ai_error=ai_error,
        detections=tracked,
        evaluation=evaluation,
        analyses=analyses,
        second_looks=second_looks,
        pending_second_looks=pending_second_looks,
        logs=logs,
    )


def load_scenario_frames(
    name: str = "demo",
    path: str | Path = DEFAULT_SCENARIOS_PATH,
) -> list[FrameInput]:
    """Load and validate frames for a named scenario from scenarios.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_frames = data[name]
    return [FrameInput.model_validate(item) for item in raw_frames]


def run_scenario(
    conn: sqlite3.Connection,
    frames: list[FrameInput | dict[str, Any]],
    cfg: Optional[AppConfig] = None,
    *,
    use_ai: bool = True,
    run_analyst: bool = True,
    batch_cache: bool = True,
    api_key: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
    perception_client: Any = None,
    analyst_client: Any = None,
) -> list[FrameResult]:
    """Process a sequence of frames in order, optionally batch-caching uncached frames first."""
    config = cfg or load_config()
    active_cache_path = cache_path if cache_path is not None else DEFAULT_CACHE_PATH
    validated = [
        f if isinstance(f, FrameInput) else FrameInput.model_validate(f)
        for f in frames
    ]
    batch_err: Optional[str] = None
    if use_ai and batch_cache:
        batch_inputs = list(validated)
        for f in validated:
            if f.follow_up and f.follow_up.strip():
                batch_inputs.append(
                    FrameInput(
                        frame_id=f"{f.frame_id}-2",
                        drone_id=f.drone_id,
                        time=f.time + timedelta(seconds=15),
                        zone=f.zone,
                        battery=f.battery,
                        altitude_m=f.altitude_m,
                        text=f.follow_up,
                    )
                )
        _, batch_err = perceive_batch(
            batch_inputs,
            config,
            api_key=api_key,
            cache_path=active_cache_path,
            client=perception_client,
        )
    results = [
        process_frame(
            conn,
            frame,
            config,
            use_ai=use_ai,
            run_analyst=run_analyst,
            api_key=api_key,
            cache_path=active_cache_path,
            perception_client=perception_client,
            analyst_client=analyst_client,
        )
        for frame in validated
    ]
    if batch_err:
        for res in results:
            if res.ai_unavailable and not res.ai_error:
                res.ai_error = batch_err
    return results
