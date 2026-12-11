"""End-to-end tests for the Step 3 pipeline, demo scenario, and search."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

from core.db import init_db, list_alerts, list_frames, list_incidents, list_tracks, search_observations
from core.models import FrameInput, load_config
from core.pipeline import (
    PARSER_LABEL,
    load_scenario_frames,
    parse_custom_frame,
    process_frame,
    run_scenario,
    sort_alerts_critical_first,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
SCENARIOS_PATH = Path(__file__).resolve().parent.parent / "data" / "scenarios.json"


def test_demo_scenario_end_to_end(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "demo.db")
    demo_frames = load_scenario_frames("demo", SCENARIOS_PATH)

    results = run_scenario(conn, demo_frames, cfg)
    assert len(results) == len(demo_frames)
    assert all(r.parser_label == PARSER_LABEL for r in results)

    all_logs = [line for r in results for line in r.logs]
    assert "Blue Ford F150 spotted at garage, 12:00" in all_logs
    assert "Blue Ford F150 spotted at garage, 14:30 (2nd visit today)" in all_logs
    assert "Silver Toyota spotted at main_gate, 11:45" in all_logs
    assert not any("Toyota toyota" in line for line in all_logs)

    # Person loitering at main gate from 00:01 -> one incident with R1 and R3.
    person_tracks = [t for t in list_tracks(conn, "person") if t["zone"] == "main_gate"]
    assert len(person_tracks) == 1
    gate_incidents = [inc for inc in list_incidents(conn) if inc["track_id"] == person_tracks[0]["id"]]
    assert len(gate_incidents) == 1
    gate_alert_rules = {a["rule_id"] for a in list_alerts(conn, gate_incidents[0]["id"])}
    assert gate_alert_rules == {"R1", "R3"}

    # Fire hydrant trap in F010 should not fire R4; F013 fire frame DOES fire R4 CRITICAL.
    all_alerts = list_alerts(conn)
    assert not any(a["rule_id"] == "R4" and a["frame_id"] == "F010" for a in all_alerts)
    assert any(
        a["rule_id"] == "R4" and a["frame_id"] == "F013" and a["severity"] == "CRITICAL"
        for a in all_alerts
    )

    # Smoke + low battery in F012 should fire R5 and R8.
    f012_rules = {a["rule_id"] for a in all_alerts if a["frame_id"] == "F012"}
    assert {"R5", "R8"}.issubset(f012_rules)

    # All demo frames are indexed in SQLite.
    assert len(list_frames(conn)) == len(demo_frames)
    conn.close()


def test_repeated_frame_id_is_ignored(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "dup.db")

    frame = FrameInput(
        frame_id="F900",
        drone_id="D1",
        time="2026-12-10T02:00:00",
        zone="main_gate",
        battery=90,
        altitude_m=30,
        text="A person in a black hoodie is standing near the gate.",
    )
    first = process_frame(conn, frame, cfg)
    second = process_frame(conn, frame, cfg)

    assert first.ignored_duplicate is False
    assert second.ignored_duplicate is True
    assert len(list_frames(conn)) == 1
    assert len(list_alerts(conn)) == 1
    conn.close()


def test_show_all_truck_events_matches_type_make_description_and_text(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "search.db")

    frames = [
        # Matches "truck" via frame text (description is F150, type is vehicle, make is Ford).
        FrameInput(
            frame_id="S001",
            drone_id="D1",
            time="2026-12-10T12:00:00",
            zone="garage",
            battery=90,
            altitude_m=25,
            text="Blue Ford F150 truck parked at the garage.",
        ),
        # Matches "truck" via description="truck" (and text).
        FrameInput(
            frame_id="S002",
            drone_id="D1",
            time="2026-12-10T12:05:00",
            zone="main_gate",
            battery=89,
            altitude_m=25,
            text="White delivery truck stopped at the main gate.",
        ),
        # Unrelated person frame.
        FrameInput(
            frame_id="S003",
            drone_id="D1",
            time="2026-12-10T12:10:00",
            zone="main_gate",
            battery=88,
            altitude_m=25,
            text="A person in a black hoodie walking near the gate.",
        ),
    ]
    run_scenario(conn, frames, cfg)

    # Also insert a synthetic detection whose type/make/description contains "truck" even without "truck" in text.
    conn.execute(
        """
        INSERT INTO frames (id, drone_id, time, zone, text, battery, altitude, follow_up_of)
        VALUES ('S004', 'D1', '2026-12-10T12:15:00', 'driveway', 'Commercial vehicle arrived.', 87, 25, NULL)
        """
    )
    conn.execute(
        """
        INSERT INTO detections (frame_id, track_id, type, colour, description, make, plate, activity, certainty, parser)
        VALUES ('S004', NULL, 'vehicle', 'red', 'box truck', 'Isuzu', NULL, 'arrived', 'clear', 'keyword')
        """
    )
    conn.commit()

    # Natural-language query "Show all truck events"
    nl_hits = search_observations(conn, query="Show all truck events")
    assert [row["frame_id"] for row in nl_hits] == ["S001", "S002", "S004"]

    # Direct query "truck"
    direct_hits = search_observations(conn, query="truck")
    assert [row["frame_id"] for row in direct_hits] == ["S001", "S002", "S004"]

    # Make query "Ford"
    make_hits = search_observations(conn, query="Ford")
    assert [row["frame_id"] for row in make_hits] == ["S001"]

    # Type query "person"
    type_hits = search_observations(conn, query="person")
    assert [row["frame_id"] for row in type_hits] == ["S003"]

    # Combined time + object search
    time_obj_hits = search_observations(
        conn,
        obj_type="vehicle",
        start="2026-12-10T12:04:00",
        end="2026-12-10T12:16:00",
    )
    assert [row["frame_id"] for row in time_obj_hits] == ["S002", "S004"]
    conn.close()


def test_text_search_detections_only_and_strict_type_words(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "strict_search.db")

    run_scenario(
        conn,
        [
            # No detections at all, even though text mentions person and truck.
            FrameInput(
                frame_id="T001",
                drone_id="D1",
                time="2026-12-10T10:00:00",
                zone="main_gate",
                battery=90,
                altitude_m=25,
                text="No person or truck visible at the gate.",
            ),
            # Detection is animal (dog), while text contains the word "person" and "fire".
            FrameInput(
                frame_id="T002",
                drone_id="D1",
                time="2026-12-10T10:05:00",
                zone="driveway",
                battery=90,
                altitude_m=25,
                text="No person visible, only a dog near a red fire hydrant.",
            ),
            # Actual fire detection.
            FrameInput(
                frame_id="T003",
                drone_id="D1",
                time="2026-12-10T10:10:00",
                zone="storage_shed",
                battery=90,
                altitude_m=25,
                text="Orange flames behind the shed.",
            ),
            # Truck detection.
            FrameInput(
                frame_id="T004",
                drone_id="D1",
                time="2026-12-10T10:15:00",
                zone="garage",
                battery=90,
                altitude_m=25,
                text="Blue Ford F150 truck parked at the garage.",
            ),
        ],
        cfg,
    )

    assert search_observations(conn, query="truck") == [
        row for row in search_observations(conn, query="Show all truck events")
    ]
    assert [r["frame_id"] for r in search_observations(conn, query="Show all truck events")] == ["T004"]
    assert [r["frame_id"] for r in search_observations(conn, query="fire")] == ["T003"]
    assert [r["frame_id"] for r in search_observations(conn, query="person")] == []
    assert [r["frame_id"] for r in search_observations(conn, query="animal")] == ["T002"]
    assert [r["frame_id"] for r in search_observations(conn, query="vehicle")] == ["T004"]
    assert [r["frame_id"] for r in search_observations(conn, query="smoke")] == []
    conn.close()


def test_custom_frame_validation_and_timezone_removal(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "custom.db")

    frame_empty_id, err1 = parse_custom_frame("", "D1", "2026-12-10T12:00:00", "garage", 85, 25, "ok")
    assert frame_empty_id is None
    assert err1 is not None

    frame_bad_time, err2 = parse_custom_frame("C001", "D1", "not-a-date", "garage", 85, 25, "ok")
    assert frame_bad_time is None
    assert err2 is not None

    frame_tz, err3 = parse_custom_frame(
        "C002", "D1", "2026-12-10T12:00:00+05:30", "garage", 85, 25, "Blue Ford F150 parked."
    )
    assert err3 is None
    assert frame_tz is not None
    assert frame_tz.time.tzinfo is None

    frame_utc = FrameInput(
        frame_id="C003",
        drone_id="D1",
        time="2026-12-10T12:05:00Z",
        zone="garage",
        battery=85,
        altitude_m=25,
        text="Garage clear.",
    )
    assert frame_utc.time.tzinfo is None

    process_frame(conn, frame_tz, cfg)
    process_frame(conn, frame_utc, cfg)
    stored = list_frames(conn)
    assert [row["time"] for row in stored] == ["2026-12-10T12:00:00", "2026-12-10T12:05:00"]
    conn.close()


def test_monitor_alerts_sorted_critical_first() -> None:
    sample = [
        {"id": 1, "severity": "WARNING"},
        {"id": 2, "severity": "MEDIUM"},
        {"id": 3, "severity": "HIGH"},
        {"id": 4, "severity": "CRITICAL"},
        {"id": 5, "severity": "HIGH"},
    ]
    ordered = sort_alerts_critical_first(sample)
    assert [(a["severity"], a["id"]) for a in ordered] == [
        ("CRITICAL", 4),
        ("HIGH", 5),
        ("HIGH", 3),
        ("MEDIUM", 2),
        ("WARNING", 1),
    ]


def test_requirements_pinned_to_installed_versions() -> None:
    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    lines = [ln.strip() for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4
    for line in lines:
        assert "==" in line
        pkg, pinned = line.split("==", 1)
        assert version(pkg) == pinned
