"""Pydantic data models and configuration loader."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"

ObjectType = Literal["person", "vehicle", "animal", "fire", "smoke", "unknown"]
CertaintyType = Literal["clear", "unclear"]
SeverityType = Literal["WARNING", "MEDIUM", "HIGH", "CRITICAL"]
ZoneKind = Literal["entry", "restricted", "open"]
IncidentStatus = Literal["open", "acknowledged", "resolved"]
VerificationStatus = Literal["verified", "unverified", "pending_second_look", "confirmed", "not_confirmed"]


class ZoneConfig(BaseModel):
    """Configuration for a monitored property zone."""

    type: ZoneKind
    key_zone: bool


class NightHoursConfig(BaseModel):
    """Start and end hours (24h clock) defining night time."""

    start: int = Field(ge=0, le=23)
    end: int = Field(ge=0, le=23)


class ThresholdsConfig(BaseModel):
    """Operational thresholds for perception, tracking, and rules."""

    gemini_timeout_s: int = Field(default=8, ge=1)
    person_reid_window_s: int = Field(default=120, ge=1)
    visit_gap_s: int = Field(default=600, ge=1)
    dwell_gap_s: int = Field(default=120, ge=1)
    loiter_threshold_s: int = Field(default=120, ge=1)
    unknown_vehicle_visit_threshold: int = Field(default=3, ge=1)
    battery_warning_pct: int = Field(default=20, ge=0, le=100)
    battery_critical_pct: int = Field(default=10, ge=0, le=100)
    max_altitude_m: float = Field(default=120.0, gt=0)
    blind_spot_minutes: int = Field(default=30, ge=1)
    incident_window_s: int = Field(default=600, ge=1)


class OwnerVehicleConfig(BaseModel):
    """Owner's known vehicle configured in config.json."""

    label: str = "Owner vehicle"
    type: Literal["vehicle"] = "vehicle"
    colour: Optional[str] = None
    make: Optional[str] = None
    plate: Optional[str] = None
    zones: list[str] = Field(default_factory=list)
    from_hour: int = Field(default=0, ge=0, le=24)
    to_hour: int = Field(default=24, ge=0, le=24)


class AppConfig(BaseModel):
    """Top-level application configuration loaded from config.json."""

    zones: dict[str, ZoneConfig]
    night_hours: NightHoursConfig
    thresholds: ThresholdsConfig
    model: str
    prompt_version: str = "v1"
    owner_vehicle: OwnerVehicleConfig


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate config.json."""
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return AppConfig.model_validate(data)


class FrameInput(BaseModel):
    """Simulated drone frame and telemetry input."""

    frame_id: str = Field(min_length=1)
    drone_id: str = Field(min_length=1)
    time: datetime
    zone: str = Field(min_length=1)
    battery: float
    altitude_m: float
    text: Optional[str] = None
    follow_up: Optional[str] = None
    follow_up_of: Optional[str] = None

    @field_validator("time", mode="after")
    @classmethod
    def _strip_timezone(cls, value: datetime) -> datetime:
        """Remove timezone info so all stored frame timestamps remain naive ISO."""
        if value.tzinfo is not None:
            return value.replace(tzinfo=None)
        return value


class DetectedObject(BaseModel):
    """Single object perceived by Gemini or the keyword safety net."""

    type: ObjectType
    colour: Optional[str] = None
    description: Optional[str] = None
    make: Optional[str] = None
    plate: Optional[str] = None
    activity: Optional[str] = None
    certainty: CertaintyType = "clear"


class GeminiPerceptionOutput(BaseModel):
    """JSON payload schema returned by Gemini perception."""

    objects: list[DetectedObject] = Field(default_factory=list)


class DetectionRecord(DetectedObject):
    """Stored detection record with parser attribution and optional track ID."""

    id: Optional[int] = None
    frame_id: str
    track_id: Optional[int] = None
    parser: Literal["gemini", "keyword", "cache"]


class TrackRecord(BaseModel):
    """Tracked object state in SQLite."""

    id: Optional[int] = None
    type: ObjectType
    colour: Optional[str] = None
    description: Optional[str] = None
    plate: Optional[str] = None
    first_seen: datetime
    last_seen: datetime
    zone: str
    zone_since: datetime
    visit_count: int = 1
    profile_id: Optional[int] = None


class IncidentRecord(BaseModel):
    """Security or drone-health incident grouping related alerts."""

    id: Optional[int] = None
    track_id: Optional[int] = None
    zone: Optional[str] = None
    opened_at: datetime
    last_seen: datetime
    severity: SeverityType
    status: IncidentStatus = "open"
    verification: Optional[str] = None


class AlertRecord(BaseModel):
    """Append-only rule alert belonging to an incident."""

    id: Optional[int] = None
    incident_id: int
    rule_id: str
    frame_id: str
    severity: SeverityType
    message: str
    created_at: datetime


class AnalysisRecord(BaseModel):
    """Analyst agent explanation, summary, or Q&A output."""

    id: Optional[int] = None
    incident_id: Optional[int] = None
    kind: str
    text: str
    recommendation: Optional[str] = None
    model: Optional[str] = None
    created_at: datetime


class ProfileRecord(BaseModel):
    """Saved owner profile for trusted people or vehicles."""

    id: Optional[int] = None
    label: str
    type: ObjectType
    colour: Optional[str] = None
    description: Optional[str] = None
    plate: Optional[str] = None
    zones: list[str] = Field(default_factory=list)
    from_hour: int = Field(default=0, ge=0, le=24)
    to_hour: int = Field(default=24, ge=0, le=24)
