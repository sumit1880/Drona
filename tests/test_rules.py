"""Unit tests for config, models, database schema, and rules."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.db import (
    frame_exists,
    init_db,
    insert_alert,
    insert_frame,
    insert_incident,
    insert_profile,
    list_alerts,
    list_incidents,
    list_profiles,
    list_tracks,
)
from core.models import AppConfig, DetectedObject, FrameInput, GeminiPerceptionOutput, load_config
from core.perception import parse_keywords
from core.rules import EvaluationResult, evaluate_rules
from core.tracker import format_visit_log, track_detections

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _process_step2_frame(conn, frame: FrameInput, cfg: AppConfig) -> EvaluationResult:
    """Helper to run frame storage -> keyword perception -> tracking -> rules."""
    insert_frame(
        conn,
        frame.frame_id,
        frame.drone_id,
        frame.time.isoformat(),
        frame.zone,
        frame.text,
        frame.battery,
        frame.altitude_m,
        frame.follow_up,
    )
    objs = parse_keywords(frame.text)
    tracked = track_detections(conn, frame, [(o, "keyword") for o in objs], cfg)
    return evaluate_rules(conn, frame, tracked, cfg)


def test_load_config() -> None:
    cfg = load_config(Path(__file__).resolve().parent.parent / "config.json")
    assert set(cfg.zones.keys()) == {"main_gate", "back_gate", "storage_shed", "driveway", "garage"}
    assert cfg.zones["main_gate"].type == "entry"
    assert cfg.zones["main_gate"].key_zone is True
    assert cfg.zones["storage_shed"].type == "restricted"
    assert cfg.zones["storage_shed"].key_zone is True
    assert cfg.zones["driveway"].type == "open"
    assert cfg.zones["driveway"].key_zone is False
    assert cfg.night_hours.start == 22
    assert cfg.night_hours.end == 6
    assert cfg.thresholds.battery_warning_pct == 20
    assert cfg.thresholds.battery_critical_pct == 10
    assert cfg.thresholds.blind_spot_minutes == 30
    assert cfg.owner_vehicle.type == "vehicle"


def test_models_validation() -> None:
    frame = FrameInput(
        frame_id="F001",
        drone_id="D1",
        time="2026-12-10T02:00:00",
        zone="main_gate",
        battery=78,
        altitude_m=30,
        text="A person in a black hoodie is standing near the gate.",
        follow_up=None,
    )
    assert frame.frame_id == "F001"
    assert frame.time.hour == 2

    parsed = GeminiPerceptionOutput.model_validate(
        {
            "objects": [
                {
                    "type": "person",
                    "colour": "black",
                    "description": "hoodie",
                    "make": None,
                    "plate": None,
                    "activity": "standing",
                    "certainty": "clear",
                }
            ]
        }
    )
    assert len(parsed.objects) == 1
    assert parsed.objects[0].type == "person"


def test_db_schema_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    conn = init_db(db_path)

    tables = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    assert tables == {
        "frames",
        "detections",
        "tracks",
        "incidents",
        "alerts",
        "analyses",
        "profiles",
    }

    indexes = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    assert {
        "idx_frames_time",
        "idx_frames_zone",
        "idx_detections_type",
        "idx_detections_track_id",
    }.issubset(indexes)
    conn.close()


def test_alerts_append_only_blocks_update_and_delete(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "alerts.db")
    insert_frame(conn, "F001", "D1", "2026-12-10T02:00:00", "main_gate", "Person at gate", 80, 30)
    inc_id = insert_incident(conn, None, "main_gate", "2026-12-10T02:00:00", "2026-12-10T02:00:00", "HIGH")
    alert_id = insert_alert(
        conn, inc_id, "R1", "F001", "HIGH", "Person in entry zone at night", "2026-12-10T02:00:00"
    )
    assert alert_id is not None
    assert frame_exists(conn, "F001") is True

    dup_id = insert_alert(
        conn, inc_id, "R1", "F001", "HIGH", "Duplicate rule on same incident", "2026-12-10T02:01:00"
    )
    assert dup_id is None

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE alerts SET message = 'tampered' WHERE id = ?", (alert_id,))

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM alerts WHERE id = ?", (alert_id,))

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(
            """
            INSERT OR REPLACE INTO alerts (id, incident_id, rule_id, frame_id, severity, message, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (alert_id, inc_id, "R1", "F001", "LOW", "replaced", "2026-12-10T02:05:00"),
        )

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(
            """
            INSERT OR REPLACE INTO alerts (incident_id, rule_id, frame_id, severity, message, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (inc_id, "R1", "F001", "LOW", "replaced via unique key", "2026-12-10T02:05:00"),
        )

    row = conn.execute("SELECT message FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    assert row["message"] == "Person in entry zone at night"

    conn.close()


def test_profile_insert_and_list(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "profiles.db")
    pid = insert_profile(
        conn,
        label="Gardener",
        obj_type="person",
        colour="green",
        description="green vest",
        plate=None,
        zones=["driveway", "garage"],
        from_hour=7,
        to_hour=17,
    )
    assert pid > 0
    profiles = list_profiles(conn)
    assert len(profiles) == 1
    assert profiles[0]["label"] == "Gardener"
    assert profiles[0]["zones"] == ["driveway", "garage"]
    conn.close()


def test_r1_night_person_high_and_daytime_delivery_no_alert(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "r1.db")

    night_frame = FrameInput(
        frame_id="F001",
        drone_id="D1",
        time="2026-12-10T02:00:00",
        zone="main_gate",
        battery=85,
        altitude_m=30,
        text="A person in a black hoodie is standing near the gate.",
    )
    res1 = _process_step2_frame(conn, night_frame, cfg)
    assert [(a.rule_id, a.severity) for a in res1.alerts] == [("R1", "HIGH")]

    day_frame = FrameInput(
        frame_id="F002",
        drone_id="D1",
        time="2026-12-10T11:00:00",
        zone="main_gate",
        battery=82,
        altitude_m=30,
        text="Delivery driver dropping off a package near the gate.",
    )
    res2 = _process_step2_frame(conn, day_frame, cfg)
    assert [a for a in res2.alerts if a.rule_id != "R11"] == []
    conn.close()


def test_r13_person_in_open_zone_at_night_medium(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "r13.db")

    res = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F050",
            drone_id="D1",
            time="2026-12-10T23:30:00",
            zone="driveway",
            battery=90,
            altitude_m=25,
            text="A person in a black hoodie walking across the driveway.",
        ),
        cfg,
    )
    assert [(a.rule_id, a.severity) for a in res.alerts] == [("R13", "MEDIUM")]
    conn.close()


def test_r3_loiter_three_minutes_one_incident(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "r3.db")

    frames = [
        ("F001", "2026-12-10T14:00:00", "A person in a red jacket is standing at the gate."),
        ("F002", "2026-12-10T14:01:30", "A person in a red jacket is still waiting at the gate."),
        ("F003", "2026-12-10T14:03:00", "A person in a red jacket is loitering at the gate."),
    ]
    all_alerts = []
    for fid, ts, txt in frames:
        res = _process_step2_frame(
            conn,
            FrameInput(
                frame_id=fid,
                drone_id="D1",
                time=ts,
                zone="main_gate",
                battery=90,
                altitude_m=25,
                text=txt,
            ),
            cfg,
        )
        all_alerts.extend(res.alerts)

    assert [(a.rule_id, a.severity) for a in all_alerts] == [("R3", "HIGH")]
    assert len(list_tracks(conn, "person")) == 1
    assert len(list_incidents(conn)) == 1
    conn.close()


def test_r4_fire_critical_and_r5_smoke_high(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "fire_smoke.db")

    res = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F010",
            drone_id="D1",
            time="2026-12-10T13:00:00",
            zone="storage_shed",
            battery=80,
            altitude_m=25,
            text="Small flames and thick smoke rising from behind the shed.",
        ),
        cfg,
    )
    by_rule = {a.rule_id: a.severity for a in res.alerts}
    assert by_rule["R4"] == "CRITICAL"
    assert by_rule["R5"] == "HIGH"
    incidents = list_incidents(conn)
    assert len(incidents) == 1
    assert incidents[0]["severity"] == "CRITICAL"
    conn.close()


def test_r6_unknown_vehicle_at_night_and_owner_vehicle_known(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "r6.db")

    res_unknown = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F020",
            drone_id="D1",
            time="2026-12-10T23:15:00",
            zone="driveway",
            battery=75,
            altitude_m=30,
            text="A blue Ford F150 is parked in the driveway.",
        ),
        cfg,
    )
    assert [(a.rule_id, a.severity) for a in res_unknown.alerts] == [("R6", "MEDIUM")]

    res_owner = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F021",
            drone_id="D1",
            time="2026-12-10T23:20:00",
            zone="driveway",
            battery=74,
            altitude_m=30,
            text="Silver Toyota with plate OWN-101 entering the driveway.",
        ),
        cfg,
    )
    assert res_owner.alerts == []
    conn.close()


def test_r7_counts_visits_on_same_calendar_date_using_frame_times(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "r7.db")

    # Day 1: two visits (gap > 10 minutes) -> below threshold of 3.
    day1_frames = [
        ("F101", "2026-12-09T10:00:00", "Blue Ford F150 parked at garage."),
        ("F102", "2026-12-09T10:30:00", "Blue Ford F150 at garage."),
    ]
    for fid, ts, txt in day1_frames:
        res = _process_step2_frame(
            conn,
            FrameInput(
                frame_id=fid,
                drone_id="D1",
                time=ts,
                zone="garage",
                battery=90,
                altitude_m=20,
                text=txt,
            ),
            cfg,
        )
        assert [a for a in res.alerts if a.rule_id != "R11"] == []

    # Day 2: 1st and 2nd visits should NOT fire R7 despite Day 1 visits; 3rd visit on Day 2 DOES fire R7.
    res_d2_v1 = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F103",
            drone_id="D1",
            time="2026-12-10T09:00:00",
            zone="garage",
            battery=90,
            altitude_m=20,
            text="Blue Ford F150 at garage.",
        ),
        cfg,
    )
    assert [a for a in res_d2_v1.alerts if a.rule_id != "R11"] == []

    res_d2_v2 = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F104",
            drone_id="D1",
            time="2026-12-10T12:00:00",
            zone="garage",
            battery=88,
            altitude_m=20,
            text="Blue Ford F150 at garage.",
        ),
        cfg,
    )
    assert [a for a in res_d2_v2.alerts if a.rule_id != "R11"] == []

    log_line = format_visit_log(
        DetectedObject(type="vehicle", colour="blue", make="Ford", description="F150"),
        "garage",
        FrameInput(
            frame_id="F104",
            drone_id="D1",
            time="2026-12-10T12:00:00",
            zone="garage",
            battery=88,
            altitude_m=20,
        ).time,
        2,
    )
    assert log_line == "Blue Ford F150 at garage, 12:00 (2nd visit today)"

    res_d2_v3 = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F105",
            drone_id="D1",
            time="2026-12-10T15:00:00",
            zone="garage",
            battery=85,
            altitude_m=20,
            text="Blue Ford F150 at garage.",
        ),
        cfg,
    )
    assert [(a.rule_id, a.severity) for a in res_d2_v3.alerts if a.rule_id != "R11"] == [
        ("R7", "MEDIUM")
    ]
    conn.close()


def test_drone_health_battery_8_altitude_and_invalid_frame(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "health.db")

    res_warn = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F201",
            drone_id="D1",
            time="2026-12-10T12:00:00",
            zone="driveway",
            battery=18,
            altitude_m=150,
            text="Empty driveway.",
        ),
        cfg,
    )
    assert {(a.rule_id, a.severity) for a in res_warn.alerts} == {
        ("R8", "WARNING"),
        ("R10", "WARNING"),
    }

    res_crit = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F202",
            drone_id="D1",
            time="2026-12-10T12:02:00",
            zone="driveway",
            battery=8,
            altitude_m=40,
            text="Empty driveway.",
        ),
        cfg,
    )
    assert [(a.rule_id, a.severity) for a in res_crit.alerts] == [("R9", "CRITICAL")]

    res_invalid = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F203",
            drone_id="D1",
            time="2026-12-10T12:04:00",
            zone="driveway",
            battery=50,
            altitude_m=40,
            text="   ",
        ),
        cfg,
    )
    assert [(a.rule_id, a.severity) for a in res_invalid.alerts] == [("R12", "WARNING")]
    conn.close()


def test_r11_blind_spot_at_35_minutes(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "blind_spot.db")

    res1 = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F301",
            drone_id="D1",
            time="2026-12-10T09:00:00",
            zone="main_gate",
            battery=90,
            altitude_m=30,
            text="Main gate clear.",
        ),
        cfg,
    )
    assert res1.alerts == []

    res2 = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F302",
            drone_id="D1",
            time="2026-12-10T09:35:00",
            zone="main_gate",
            battery=85,
            altitude_m=30,
            text="Main gate clear.",
        ),
        cfg,
    )
    r11_zones = {a.message for a in res2.alerts if a.rule_id == "R11"}
    assert len(r11_zones) == 2
    assert any("back_gate" in m for m in r11_zones)
    assert any("storage_shed" in m for m in r11_zones)
    conn.close()


def test_profile_works_on_later_day_and_never_silences_r1_or_fire(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "profile_rules.db")

    insert_profile(
        conn,
        label="Gardener",
        obj_type="person",
        colour="green",
        description="green vest",
        plate=None,
        zones=["storage_shed"],
        from_hour=7,
        to_hour=18,
    )

    # Later day during allowed hours: R2 in restricted zone is silenced.
    res_day = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F401",
            drone_id="D1",
            time="2026-12-12T10:00:00",
            zone="storage_shed",
            battery=90,
            altitude_m=20,
            text="A person in a green vest walking near the shed.",
        ),
        cfg,
    )
    assert res_day.alerts == []
    assert len(res_day.profile_matches) == 1
    assert res_day.profile_matches[0].weak_clothing_match is True

    # At night: R1 still fires even if a profile covers 24h!
    insert_profile(
        conn,
        label="Night Guard",
        obj_type="person",
        colour="blue",
        description="blue uniform",
        plate=None,
        zones=["main_gate"],
        from_hour=0,
        to_hour=24,
    )
    res_night = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F402",
            drone_id="D1",
            time="2026-12-12T23:00:00",
            zone="main_gate",
            battery=88,
            altitude_m=20,
            text="A person in a blue uniform standing at the main gate.",
        ),
        cfg,
    )
    assert [(a.rule_id, a.severity) for a in res_night.alerts if a.rule_id != "R11"] == [
        ("R1", "HIGH")
    ]

    # Fire is never silenced.
    res_fire = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F403",
            drone_id="D1",
            time="2026-12-12T11:00:00",
            zone="storage_shed",
            battery=85,
            altitude_m=20,
            text="A person in a green vest near flames at the shed.",
        ),
        cfg,
    )
    assert [(a.rule_id, a.severity) for a in res_fire.alerts if a.rule_id != "R11"] == [
        ("R4", "CRITICAL")
    ]
    conn.close()


def test_unclear_object_requests_second_look_once_per_incident(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "second_look.db")

    res1 = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F501",
            drone_id="D1",
            time="2026-12-10T01:00:00",
            zone="storage_shed",
            battery=90,
            altitude_m=25,
            text="A shadowy figure might be near the shed, hard to tell.",
        ),
        cfg,
    )
    assert any(a.rule_id == "R1" and "[unverified]" in a.message for a in res1.alerts)
    assert len(res1.second_look_requests) == 1

    # Next frame on the same incident should NOT request a second look again.
    res2 = _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F502",
            drone_id="D1",
            time="2026-12-10T01:00:40",
            zone="storage_shed",
            battery=89,
            altitude_m=25,
            text="Blurry figure still near the shed.",
        ),
        cfg,
    )
    assert res2.second_look_requests == []
    conn.close()


def test_tracking_edge_cases_person_reid_and_vehicle_colour(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "tracking.db")

    # Two people in conflict clothing -> two tracks.
    _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F601",
            drone_id="D1",
            time="2026-12-10T10:00:00",
            zone="driveway",
            battery=90,
            altitude_m=25,
            text="A person in a black hoodie walking in driveway.",
        ),
        cfg,
    )
    _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F602",
            drone_id="D1",
            time="2026-12-10T10:00:30",
            zone="driveway",
            battery=90,
            altitude_m=25,
            text="A person in a yellow jacket walking in driveway.",
        ),
        cfg,
    )
    assert len(list_tracks(conn, "person")) == 2

    # Next person in same zone within 120s cannot reuse because 2 people were seen.
    _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F603",
            drone_id="D1",
            time="2026-12-10T10:01:00",
            zone="driveway",
            battery=90,
            altitude_m=25,
            text="A person in a black hoodie walking in driveway.",
        ),
        cfg,
    )
    assert len(list_tracks(conn, "person")) == 3

    # Vehicles without colour or plate always create new tracks.
    _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F604",
            drone_id="D1",
            time="2026-12-10T10:05:00",
            zone="driveway",
            battery=90,
            altitude_m=25,
            text="A sedan parked in the driveway.",
        ),
        cfg,
    )
    _process_step2_frame(
        conn,
        FrameInput(
            frame_id="F605",
            drone_id="D1",
            time="2026-12-10T10:06:00",
            zone="driveway",
            battery=90,
            altitude_m=25,
            text="A sedan parked in the driveway.",
        ),
        cfg,
    )
    assert len(list_tracks(conn, "vehicle")) == 2
    assert len(list_alerts(conn)) == 0
    conn.close()
