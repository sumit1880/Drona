"""End-to-end frame processing pipeline: validate, parse, track, rules."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from core.db import frame_exists, insert_frame
from core.models import AppConfig, DetectedObject, FrameInput, load_config
from core.perception import parse_keywords
from core.rules import SEVERITY_RANK, EvaluationResult, evaluate_rules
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


@dataclass
class FrameResult:
    """Output of processing a single drone frame through the pipeline."""

    frame: FrameInput
    ignored_duplicate: bool = False
    parser_label: str = PARSER_LABEL
    detections: list[TrackedDetection] = field(default_factory=list)
    evaluation: EvaluationResult = field(default_factory=EvaluationResult)
    logs: list[str] = field(default_factory=list)


def _ordinal(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _object_label(obj: DetectedObject) -> str:
    if obj.type == "vehicle":
        parts = [
            obj.colour.capitalize() if obj.colour else None,
            obj.make,
            obj.description,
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


def process_frame(
    conn: sqlite3.Connection,
    raw_frame: FrameInput | dict[str, Any],
    cfg: Optional[AppConfig] = None,
) -> FrameResult:
    """Run Steps 1-4 (validate, parse, track, rules) for a single frame."""
    config = cfg or load_config()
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
        follow_up_of=frame.follow_up,
    )

    # Step 2: Perceive (Step 3 uses deterministic keyword parser only; no Gemini yet).
    objs = parse_keywords(frame.text)
    parsed = [(obj, "keyword") for obj in objs]

    # Step 3: Track.
    tracked = track_detections(conn, frame, parsed, config)

    # Step 4: Rules.
    evaluation = evaluate_rules(conn, frame, tracked, config)

    # Build event logs.
    time_str = frame.time.strftime("%H:%M")
    if tracked:
        logs = [format_detection_log(td, frame.zone, frame.time) for td in tracked]
    else:
        logs = [f"Clear at {frame.zone}, {time_str} ({frame.frame_id})"]

    return FrameResult(
        frame=frame,
        ignored_duplicate=False,
        parser_label=PARSER_LABEL,
        detections=tracked,
        evaluation=evaluation,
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
) -> list[FrameResult]:
    """Process a sequence of frames in order."""
    config = cfg or load_config()
    return [process_frame(conn, frame, config) for frame in frames]
