"""End-to-end tests for the Step 3 pipeline, demo scenario, and search."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

from core.analyst import ask_analyst, explain_incident, summarise_session
from core.db import (
    init_db,
    list_alerts,
    list_analyses,
    list_frames,
    list_incidents,
    list_tracks,
    search_observations,
)
from core.models import FrameInput, load_config
from core.perception import perceive_batch, perceive_frame
from core.pipeline import (
    PARSER_LABEL,
    load_scenario_frames,
    parse_custom_frame,
    partition_monitor_alerts,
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

    results = run_scenario(conn, demo_frames, cfg, use_ai=False, run_analyst=False)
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

    # Demo Second Look cases (F005A confirmed R1, F005B not_confirmed but R5 retained).
    frames_by_id = {f["id"]: f for f in list_frames(conn)}
    assert frames_by_id["F005A"]["follow_up_of"] is None
    assert frames_by_id["F005A-2"]["follow_up_of"] == "F005A"
    assert frames_by_id["F005B"]["follow_up_of"] is None
    assert frames_by_id["F005B-2"]["follow_up_of"] == "F005B"

    second_looks = [sl for r in results for sl in r.second_looks]
    sl_by_orig = {sl.original_frame_id: sl for sl in second_looks}
    assert sl_by_orig["F005A"].outcome == "confirmed"
    assert sl_by_orig["F005A"].simulated_note == "drone movement simulated"
    assert any(a["rule_id"] == "R1" and a["frame_id"] == "F005A-2" for a in all_alerts)

    assert sl_by_orig["F005B"].outcome == "not_confirmed"
    assert any(a["rule_id"] == "R5" and a["frame_id"] == "F005B" for a in all_alerts)

    # All demo frames + 2 follow-up frames are indexed in SQLite.
    assert len(list_frames(conn)) == len(demo_frames) + 2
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


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _FakeClient:
    def __init__(self, handler) -> None:
        self.models = _FakeModels(handler)


def test_pipeline_with_batch_cache_and_analyst(tmp_path: Path) -> None:
    import json

    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "ai_pipe.db")
    cache_path = tmp_path / "ai_cache.json"
    demo_frames = load_scenario_frames("demo", SCENARIOS_PATH)

    def perc_handler(kwargs):
        # Single batch request returning objects for demo frames (including follow-ups).
        items = []
        for f in demo_frames:
            if f.frame_id in ("F001", "F002", "F003"):
                objs = [{"type": "person", "colour": "black", "description": "black hoodie", "certainty": "clear"}]
            elif f.frame_id == "F005A":
                objs = [{"type": "unknown", "certainty": "unclear"}]
            elif f.frame_id == "F005B":
                objs = [{"type": "smoke", "certainty": "unclear"}]
            elif f.frame_id == "F006":
                objs = [{"type": "vehicle", "colour": "silver", "make": "Toyota", "plate": "OWN-101", "certainty": "clear"}]
            elif f.frame_id == "F008":
                objs = [{"type": "person", "colour": "green", "description": "green vest", "certainty": "clear"}]
            elif f.frame_id in ("F009", "F011"):
                objs = [{"type": "vehicle", "colour": "blue", "make": "Ford", "description": "F150", "certainty": "clear"}]
            elif f.frame_id == "F012":
                objs = [{"type": "smoke", "certainty": "clear"}]
            elif f.frame_id == "F013":
                objs = [{"type": "fire", "certainty": "clear"}]
            else:
                objs = []
            items.append({"frame_id": f.frame_id, "objects": objs})
            if f.follow_up:
                fu_objs = (
                    [{"type": "person", "colour": "dark", "description": "dark clothes", "certainty": "clear"}]
                    if f.frame_id == "F005A"
                    else []
                )
                items.append({"frame_id": f"{f.frame_id}-2", "objects": fu_objs})
        return _FakeResponse(json.dumps({"items": items}))

    perc_client = _FakeClient(perc_handler)

    def analyst_handler(kwargs):
        cfg_arg = kwargs["config"]
        if getattr(cfg_arg, "response_schema", None) is not None:
            return _FakeResponse(
                json.dumps(
                    {
                        "explanation": "Security event observed in protected zone.",
                        "recommendation": "Dispatch security to verify.",
                    }
                )
            )
        if getattr(cfg_arg, "tools", None):
            # Invoke read-only tool to verify tool wiring and cite frame IDs.
            tools_by_name = {fn.__name__: fn for fn in cfg_arg.tools}
            rows = tools_by_name["search_observations"](type="vehicle")
            fids = ", ".join(r["frame_id"] for r in rows)
            return _FakeResponse(f"Vehicles were observed in frames: {fids}.")
        return _FakeResponse("Processed 13 frames with night loitering and a storage_shed fire (F001, F013).")

    analyst_client = _FakeClient(analyst_handler)

    results = run_scenario(
        conn,
        demo_frames,
        cfg,
        use_ai=True,
        run_analyst=True,
        batch_cache=True,
        cache_path=cache_path,
        perception_client=perc_client,
        analyst_client=analyst_client,
    )

    # Batch perception made exactly 1 Gemini call; every frame hit cache + safety net.
    assert len(perc_client.models.calls) == 1
    assert cache_path.exists()
    assert all(r.parser_label == "cache + safety net" for r in results)

    # Explain called on incident open and escalation, not on every frame.
    explain_rows = list_analyses(conn, kind="explain")
    assert len(explain_rows) >= 4
    assert all(r["model"] == cfg.model for r in explain_rows)

    # Ask with follow-up history.
    ask1 = ask_analyst(conn, "What vehicles were seen?", cfg=cfg, client=analyst_client)
    assert "F009" in ask1.answer
    assert "search_observations" in ask1.tool_calls_used
    ask2 = ask_analyst(
        conn,
        "And which was the second visit?",
        history=[
            {"role": "user", "content": "What vehicles were seen?"},
            {"role": "assistant", "content": ask1.answer},
        ],
        cfg=cfg,
        client=analyst_client,
    )
    assert ask2.model == cfg.model
    assert len(list_analyses(conn, kind="ask")) == 2

    # One-line summary.
    summary = summarise_session(conn, cfg=cfg, cache_path=cache_path, client=analyst_client)
    assert summary.model == cfg.model
    assert "\n" not in summary.text
    assert len(list_analyses(conn, kind="summary")) == 1
    conn.close()


def test_warm_demo_cache_makes_zero_api_calls(tmp_path: Path) -> None:
    import json

    cfg = load_config(CONFIG_PATH)
    cache_path = tmp_path / "warm_cache.json"
    demo_frames = load_scenario_frames("demo", SCENARIOS_PATH)

    def perc_handler(_kwargs):
        items = []
        for f in demo_frames:
            items.append({"frame_id": f.frame_id, "objects": []})
            if f.follow_up:
                items.append({"frame_id": f"{f.frame_id}-2", "objects": []})
        return _FakeResponse(json.dumps({"items": items}))

    def analyst_handler(kwargs):
        cfg_arg = kwargs["config"]
        if getattr(cfg_arg, "response_schema", None) is not None:
            return _FakeResponse(
                json.dumps({"explanation": "Cached explanation.", "recommendation": "Cached rec."})
            )
        return _FakeResponse("Cached one-line session summary.")

    # Cold run populates perception, explain, and summary entries in cache_path.
    conn1 = init_db(tmp_path / "cold.db")
    run_scenario(
        conn1,
        demo_frames,
        cfg,
        use_ai=True,
        run_analyst=True,
        batch_cache=True,
        cache_path=cache_path,
        perception_client=_FakeClient(perc_handler),
        analyst_client=_FakeClient(analyst_handler),
    )
    summarise_session(conn1, cfg=cfg, cache_path=cache_path, client=_FakeClient(analyst_handler))
    conn1.close()

    # Warm run with a client that raises on any API call must make ZERO calls.
    def fail_if_called(_kwargs):
        raise AssertionError("Gemini API must not be called on warm cache")

    bomb_client = _FakeClient(fail_if_called)
    conn2 = init_db(tmp_path / "warm.db")
    warm_results = run_scenario(
        conn2,
        demo_frames,
        cfg,
        use_ai=True,
        run_analyst=True,
        batch_cache=True,
        cache_path=cache_path,
        perception_client=bomb_client,
        analyst_client=bomb_client,
    )
    warm_summary = summarise_session(conn2, cfg=cfg, cache_path=cache_path, client=bomb_client)
    assert len(bomb_client.models.calls) == 0
    assert all(r.parser_label == "cache + safety net" for r in warm_results)
    assert warm_summary.model == cfg.model
    assert warm_summary.text == "Cached one-line session summary."
    conn2.close()


def test_partition_monitor_alerts_and_timeout_config() -> None:
    cfg = load_config(CONFIG_PATH)
    assert cfg.thresholds.gemini_timeout_s == 20

    sample = [
        {"id": 1, "severity": "WARNING"},
        {"id": 2, "severity": "MEDIUM"},
        {"id": 3, "severity": "HIGH"},
        {"id": 4, "severity": "CRITICAL"},
        {"id": 5, "severity": "WARNING"},
    ]
    priority, warnings = partition_monitor_alerts(sample)
    assert [(a["severity"], a["id"]) for a in priority] == [
        ("CRITICAL", 4),
        ("HIGH", 3),
        ("MEDIUM", 2),
    ]
    assert [(a["severity"], a["id"]) for a in warnings] == [
        ("WARNING", 5),
        ("WARNING", 1),
    ]


def test_second_look_one_per_incident_and_eval_three_modes(tmp_path: Path) -> None:
    from core.pipeline import submit_second_look
    from eval import run_eval

    cfg = load_config(CONFIG_PATH)
    assert cfg.prompt_version == "v2"
    conn = init_db(tmp_path / "sl_once.db")

    res = process_frame(
        conn,
        FrameInput(
            frame_id="SL01",
            drone_id="D1",
            time="2026-12-10T11:30:00",
            zone="storage_shed",
            battery=85,
            altitude_m=25,
            text="Possible smoke near the shed, hard to tell.",
            follow_up=None,
        ),
        cfg,
        use_ai=False,
        run_analyst=False,
    )
    assert len(res.pending_second_looks) == 1
    first = submit_second_look(
        conn,
        res.frame,
        "It is only morning mist. No smoke.",
        res.pending_second_looks,
        cfg,
        use_ai=False,
        run_analyst=False,
    )
    assert first is not None
    assert first.outcome == "not_confirmed"
    assert any(a["rule_id"] == "R5" for a in list_alerts(conn))

    # Second follow-up on the same incident/frame is blocked (one second look per incident).
    second = submit_second_look(
        conn,
        res.frame,
        "Actually there is smoke.",
        res.pending_second_looks,
        cfg,
        use_ai=False,
        run_analyst=False,
    )
    assert second is None
    conn.close()

    # Eval in Gemini failure case: gemini_only must NOT fall back to keywords.
    def failing_handler(_kwargs):
        raise RuntimeError("AI down")

    reports = run_eval(
        eval_path=Path(__file__).resolve().parent.parent / "data" / "eval_scenarios.json",
        output_path=None,
        cfg=cfg,
        cache_path=tmp_path / "eval_cache.json",
        client=_FakeClient(failing_handler),
        pause_s=0.0,
    )
    by_mode = {r.mode: r for r in reports}
    assert by_mode["gemini_only"].total_ai_failures == 24
    # In S01 (night person), gemini_only must miss R1 when AI fails (never counts keyword output as Gemini),
    # whereas gemini_plus_safety_net catches R1 via the safety net.
    s01_gemini = next(o for o in by_mode["gemini_only"].outcomes if o.scenario_id == "S01")
    s01_net = next(o for o in by_mode["gemini_plus_safety_net"].outcomes if o.scenario_id == "S01")
    assert s01_gemini.missed == ["R1"]
    assert s01_net.passed is True


def test_app_clears_stale_core_modules(monkeypatch) -> None:
    import sys
    import types
    import app as app_mod

    fake_db = types.ModuleType("core.db")
    monkeypatch.setitem(sys.modules, "core.db", fake_db)
    app_mod._clear_stale_core_modules()
    assert "core.db" not in sys.modules
    import core.db
    assert hasattr(core.db, "get_incident")


def test_ai_failure_still_alerts_and_uses_template_analyst(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    conn = init_db(tmp_path / "ai_fail.db")

    def failing_handler(_kwargs):
        raise TimeoutError("Gemini timed out after 8s")

    failing_client = _FakeClient(failing_handler)

    res = process_frame(
        conn,
        FrameInput(
            frame_id="E001",
            drone_id="D1",
            time="2026-12-10T02:00:00",
            zone="main_gate",
            battery=80,
            altitude_m=30,
            text="A person in a black hoodie standing at the gate.",
        ),
        cfg,
        use_ai=True,
        run_analyst=True,
        cache_path=tmp_path / "empty_cache.json",
        perception_client=failing_client,
        analyst_client=failing_client,
    )
    assert res.ai_unavailable is True
    assert "AI unavailable" in res.parser_label
    assert res.ai_error is not None
    assert "TimeoutError" in res.ai_error
    assert [(a.rule_id, a.severity) for a in res.evaluation.alerts] == [("R1", "HIGH")]

    explain_rows = list_analyses(conn, kind="explain")
    assert len(explain_rows) == 1
    assert explain_rows[0]["model"] == "template"
    assert "template" in explain_rows[0]["recommendation"].lower()

    ask_res = ask_analyst(conn, "Any alerts?", cfg=cfg, client=failing_client)
    assert ask_res.model == "template"
    assert "E001" in ask_res.answer

    summary_res = summarise_session(conn, cfg=cfg, client=failing_client)
    assert summary_res.model == "template"
    conn.close()
