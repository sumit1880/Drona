"""Streamlit dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

_APP_ROOT = str(Path(__file__).resolve().parent)
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)


def _clear_stale_core_modules() -> None:
    """Drop stale or shadowed core modules (e.g. after Streamlit Cloud hot git-pull)."""
    core_pkg = sys.modules.get("core")
    wrong_root = core_pkg is not None and _APP_ROOT not in (getattr(core_pkg, "__file__", "") or "")
    if wrong_root:
        for mod_name in list(sys.modules):
            if mod_name == "core" or mod_name.startswith("core."):
                sys.modules.pop(mod_name, None)
        return

    checks = {
        "core.models": lambda m: hasattr(m, "FrameInput") and "follow_up_of" in getattr(m.FrameInput, "model_fields", {}),
        "core.db": lambda m: hasattr(m, "get_incident") and hasattr(m, "has_follow_up_frame"),
        "core.perception": lambda m: hasattr(m, "perceive_frame") and hasattr(m, "sanitize_ai_error"),
        "core.rules": lambda m: hasattr(m, "evaluate_rules"),
        "core.tracker": lambda m: hasattr(m, "track_detections"),
        "core.analyst": lambda m: hasattr(m, "explain_incident"),
        "core.pipeline": lambda m: hasattr(m, "submit_second_look") and hasattr(m, "partition_monitor_alerts"),
    }
    for mod_name, is_fresh in checks.items():
        mod = sys.modules.get(mod_name)
        if mod is not None and not is_fresh(mod):
            sys.modules.pop(mod_name, None)


_clear_stale_core_modules()

from core.analyst import ask_analyst, summarise_session
from core.db import (
    init_db,
    list_alerts,
    list_analyses,
    list_frames,
    list_incidents,
    list_tracks,
    search_observations,
    update_incident_status,
)
from core.models import FrameInput, load_config
from core.perception import get_gemini_api_key
from core.pipeline import (
    PARSER_LABEL,
    FrameResult,
    load_scenario_frames,
    parse_custom_frame,
    partition_monitor_alerts,
    process_frame,
    run_scenario,
    submit_second_look,
)
from core.rules import get_blind_spots


def _new_temp_db_path() -> str:
    tmp_dir = tempfile.mkdtemp(prefix="drona_")
    return str(Path(tmp_dir) / "drona.db")


def _record_logs(results: list[FrameResult]) -> None:
    for res in results:
        if res.ignored_duplicate:
            continue
        st.session_state["last_parser_label"] = res.parser_label
        st.session_state["ai_unavailable"] = res.ai_unavailable
        if res.ai_error:
            st.session_state["ai_error"] = res.ai_error
        elif not res.ai_unavailable:
            st.session_state["ai_error"] = None
        for line in res.logs:
            st.session_state["event_logs"].append(
                {
                    "frame_id": res.frame.frame_id,
                    "time": res.frame.time.strftime("%Y-%m-%d %H:%M"),
                    "zone": res.frame.zone,
                    "parser": res.parser_label,
                    "log": line,
                }
            )
        for sl in res.second_looks:
            st.session_state["second_looks"].append(sl)
        if res.pending_second_looks:
            st.session_state["pending_second_looks"].append(
                (res.frame, res.pending_second_looks)
            )


def _init_session(*, load_demo: bool) -> None:
    db_path = _new_temp_db_path()
    conn = init_db(db_path)
    cfg = load_config()
    demo_frames = load_scenario_frames("demo")
    api_key = get_gemini_api_key()

    st.session_state["db_path"] = db_path
    st.session_state["event_logs"] = []
    st.session_state["second_looks"] = []
    st.session_state["pending_second_looks"] = []
    st.session_state["demo_frames"] = demo_frames
    st.session_state["demo_index"] = 0
    st.session_state["ask_history"] = []
    st.session_state["last_parser_label"] = PARSER_LABEL
    st.session_state["ai_unavailable"] = False
    st.session_state["ai_error"] = None
    st.session_state["session_summary"] = None

    if load_demo:
        results = run_scenario(conn, demo_frames, cfg, api_key=api_key)
        _record_logs(results)
        st.session_state["demo_index"] = len(demo_frames)
        sum_errors: list[str] = []
        summary = summarise_session(conn, cfg, api_key=api_key, error_out=sum_errors)
        if sum_errors and not st.session_state.get("ai_error"):
            st.session_state["ai_error"] = sum_errors[0]
            st.session_state["ai_unavailable"] = True
        st.session_state["session_summary"] = f"{summary.text} ({summary.model})"

    conn.close()


def main() -> None:
    st.set_page_config(page_title="Drona — Drone Security Analyst", layout="wide")
    cfg = load_config()
    api_key = get_gemini_api_key()

    if "db_path" not in st.session_state:
        _init_session(load_demo=True)

    st.title("Drona — Drone Security Analyst")
    active_label = st.session_state.get("last_parser_label", PARSER_LABEL)
    st.caption(f"Model: `{cfg.model}` | Perception mode: **{active_label}**")
    if st.session_state.get("ai_unavailable"):
        reason = st.session_state.get("ai_error")
        msg = (
            f"AI unavailable ({reason}) — running with deterministic keyword parser and template analyst."
            if reason
            else "AI unavailable — running with deterministic keyword parser and template analyst."
        )
        st.warning(msg)

    conn = init_db(st.session_state["db_path"])
    try:
        frames = list_frames(conn)
        incidents = list_incidents(conn)
        alerts = list_alerts(conn)
        latest_time = (
            datetime.fromisoformat(frames[-1]["time"])
            if frames
            else datetime(2026, 12, 10, 0, 0)
        )
        blind_spots = get_blind_spots(conn, latest_time, cfg)

        tab_monitor, tab_alerts, tab_search, tab_ask = st.tabs(
            ["Monitor", "Alerts", "Search & History", "Ask"]
        )

        with tab_monitor:
            st.subheader("Alerts (CRITICAL, HIGH, MEDIUM)")
            priority_alerts, warning_alerts = partition_monitor_alerts(alerts)
            if not priority_alerts:
                st.success("No CRITICAL, HIGH, or MEDIUM alerts.")
            else:
                for al in priority_alerts:
                    line = (
                        f"**{al['severity']}** | `{al['rule_id']}` @ `{al['frame_id']}` "
                        f"({al['created_at']}): {al['message']}"
                    )
                    if al["severity"] == "CRITICAL":
                        st.error(line)
                    else:
                        st.warning(line)

            if warning_alerts:
                with st.expander(f"Warnings ({len(warning_alerts)})", expanded=False):
                    for al in warning_alerts:
                        st.info(
                            f"**{al['severity']}** | `{al['rule_id']}` @ `{al['frame_id']}` "
                            f"({al['created_at']}): {al['message']}"
                        )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Indexed Frames", len(frames))
            c2.metric(
                "Open Incidents",
                sum(1 for inc in incidents if inc["status"] == "open"),
            )
            c3.metric("Total Alerts", len(alerts))
            c4.metric(
                "Blind Spots",
                sum(1 for bs in blind_spots if bs.is_blind_spot),
            )

            demo_frames: list[FrameInput] = st.session_state["demo_frames"]
            demo_idx: int = st.session_state["demo_index"]

            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Next Frame", disabled=(demo_idx >= len(demo_frames))):
                res = process_frame(conn, demo_frames[demo_idx], cfg, api_key=api_key)
                _record_logs([res])
                st.session_state["demo_index"] = demo_idx + 1
                summary = summarise_session(conn, cfg, api_key=api_key)
                st.session_state["session_summary"] = f"{summary.text} ({summary.model})"
                st.rerun()

            if b2.button("Play Remaining Demo", disabled=(demo_idx >= len(demo_frames))):
                results = run_scenario(conn, demo_frames[demo_idx:], cfg, api_key=api_key)
                _record_logs(results)
                st.session_state["demo_index"] = len(demo_frames)
                summary = summarise_session(conn, cfg, api_key=api_key)
                st.session_state["session_summary"] = f"{summary.text} ({summary.model})"
                st.rerun()

            if b3.button("Reload Demo (Fresh DB)"):
                conn.close()
                _init_session(load_demo=True)
                st.rerun()

            if b4.button("Reset (Empty DB)"):
                conn.close()
                _init_session(load_demo=False)
                st.rerun()

            with st.expander("Type your own frame", expanded=False):
                with st.form("custom_frame_form"):
                    fc1, fc2, fc3 = st.columns(3)
                    fid = fc1.text_input("Frame ID", value=f"F{len(frames) + 101:03d}")
                    did = fc2.text_input("Drone ID", value="D1")
                    zone = fc3.selectbox("Zone", options=list(cfg.zones.keys()))

                    fc4, fc5, fc6 = st.columns(3)
                    ts = fc4.text_input(
                        "Time (ISO)",
                        value=latest_time.isoformat(),
                    )
                    battery = fc5.number_input("Battery %", min_value=-10.0, max_value=110.0, value=85.0)
                    altitude = fc6.number_input("Altitude (m)", min_value=-5.0, max_value=300.0, value=30.0)
                    text = st.text_area(
                        "Observation text",
                        value="Blue Ford F150 truck parked at the garage.",
                    )
                    submitted = st.form_submit_button("Submit Frame")

                if submitted:
                    custom_frame, err = parse_custom_frame(
                        frame_id=fid,
                        drone_id=did,
                        time_str=ts,
                        zone=zone,
                        battery=float(battery),
                        altitude_m=float(altitude),
                        text=text,
                    )
                    if err or custom_frame is None:
                        st.error(err or "Invalid frame input.")
                    else:
                        res = process_frame(conn, custom_frame, cfg, api_key=api_key)
                        _record_logs([res])
                        summary = summarise_session(conn, cfg, api_key=api_key)
                        st.session_state["session_summary"] = f"{summary.text} ({summary.model})"
                        st.rerun()

            st.subheader("Session Summary")
            if st.session_state.get("session_summary"):
                st.info(st.session_state["session_summary"])
            elif st.button("Generate Summary"):
                summary = summarise_session(conn, cfg, api_key=api_key)
                st.session_state["session_summary"] = f"{summary.text} ({summary.model})"
                st.rerun()

            pending_sls = st.session_state.get("pending_second_looks", [])
            if pending_sls:
                st.subheader("Pending Second Look (drone movement simulated)")
                for idx_sl, (orig_f, reqs) in enumerate(list(pending_sls)):
                    with st.form(f"second_look_form_{orig_f.frame_id}_{idx_sl}"):
                        st.write(
                            f"Follow-up requested for `{orig_f.frame_id}` in **{orig_f.zone}** "
                            f"({', '.join(r.obj_type for r in reqs)}) — _drone movement simulated_"
                        )
                        fu_text = st.text_input(
                            "Follow-up observation",
                            key=f"fu_text_{orig_f.frame_id}_{idx_sl}",
                            placeholder="Describe what the closer look shows...",
                        )
                        fu_submit = st.form_submit_button("Submit Follow-up")
                    if fu_submit:
                        if not fu_text.strip():
                            st.error("Please enter a follow-up observation.")
                        else:
                            outcome = submit_second_look(
                                conn, orig_f, fu_text, reqs, cfg, api_key=api_key
                            )
                            if outcome is not None:
                                st.session_state["second_looks"].append(outcome)
                            st.session_state["pending_second_looks"] = [
                                item for item in pending_sls if item[0].frame_id != orig_f.frame_id
                            ]
                            st.rerun()

            second_looks = st.session_state.get("second_looks", [])
            if second_looks:
                st.subheader("Second Look Results (drone movement simulated)")
                for sl in reversed(second_looks):
                    with st.expander(
                        f"{sl.original_frame_id} -> {sl.follow_up_frame_id} ({sl.zone}) | "
                        f"{sl.outcome.upper()} | {sl.simulated_note}",
                        expanded=True,
                    ):
                        c_before, c_after = st.columns(2)
                        with c_before:
                            st.markdown("**Before**")
                            st.write(f"Frame `{sl.original_frame_id}`: {sl.before_text}")
                            st.write(
                                "Alerts: "
                                + (", ".join(sl.before_alerts) if sl.before_alerts else "None")
                            )
                        with c_after:
                            st.markdown("**After**")
                            st.write(
                                f"Frame `{sl.follow_up_frame_id}` (`follow_up_of={sl.original_frame_id}`): "
                                f"{sl.after_text}"
                            )
                            st.write(
                                "Alerts (retained + new): "
                                + (", ".join(sl.after_alerts) if sl.after_alerts else "None")
                            )
                        st.caption(f"Outcome: **{sl.outcome}** ({sl.simulated_note})")

            st.subheader(f"Event Logs ({active_label})")
            logs = st.session_state.get("event_logs", [])
            if logs:
                for entry in reversed(logs):
                    st.markdown(
                        f"- `{entry['frame_id']}` **{entry['log']}** — _{entry['parser']}_"
                    )
            else:
                st.info("No frames processed yet. Click Next Frame or Reload Demo.")

            st.subheader("Blind-Spot Status (Key Zones)")
            st.dataframe(
                [
                    {
                        "zone": bs.zone,
                        "last_seen": bs.last_seen.isoformat() if bs.last_seen else "Never",
                        "minutes_since": round(bs.minutes_since, 1),
                        "blind_spot": bs.is_blind_spot,
                    }
                    for bs in blind_spots
                ],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Indexed Frames")
            st.dataframe(frames, use_container_width=True, hide_index=True)

        with tab_alerts:
            st.subheader("Incidents & Append-Only Alerts")
            if not incidents:
                st.info("No incidents recorded.")
            for inc in reversed(incidents):
                inc_alerts = list_alerts(conn, int(inc["id"]))
                header = (
                    f"Incident #{inc['id']} | {inc['severity']} | {inc['status']} | "
                    f"zone={inc['zone']} | track={inc['track_id']}"
                )
                with st.expander(header, expanded=(inc["status"] == "open")):
                    st.write(
                        f"Opened: `{inc['opened_at']}` | Last seen: `{inc['last_seen']}` | "
                        f"Verification: `{inc['verification'] or 'n/a'}`"
                    )
                    for al in inc_alerts:
                        st.warning(
                            f"**{al['rule_id']}** ({al['severity']}) @ `{al['frame_id']}`: "
                            f"{al['message']}"
                        )
                    analyses = list_analyses(conn, incident_id=int(inc["id"]), kind="explain")
                    if analyses:
                        latest_analysis = analyses[-1]
                        st.info(
                            f"**Analyst ({latest_analysis['model']}):** {latest_analysis['text']}\n\n"
                            f"**Recommendation:** {latest_analysis['recommendation'] or 'n/a'}"
                        )
                    ac1, ac2 = st.columns(2)
                    if ac1.button("Acknowledge", key=f"ack_{inc['id']}", disabled=(inc["status"] != "open")):
                        update_incident_status(conn, int(inc["id"]), "acknowledged")
                        st.rerun()
                    if ac2.button("Resolve", key=f"res_{inc['id']}", disabled=(inc["status"] == "resolved")):
                        update_incident_status(conn, int(inc["id"]), "resolved")
                        st.rerun()

        with tab_search:
            st.subheader(f"Search & History ({active_label})")
            sc1, sc2, sc3, sc4 = st.columns(4)
            query_text = sc1.text_input(
                "Search text",
                placeholder="e.g. Show all truck events",
            )
            obj_filter = sc2.selectbox(
                "Object type",
                options=["", "person", "vehicle", "animal", "fire", "smoke", "unknown"],
            )
            zone_filter = sc3.selectbox(
                "Zone",
                options=["", *list(cfg.zones.keys())],
            )
            sev_filter = sc4.selectbox(
                "Alert severity",
                options=["", "WARNING", "MEDIUM", "HIGH", "CRITICAL"],
            )

            sc5, sc6 = st.columns(2)
            start_filter = sc5.text_input("Start time (ISO)", placeholder="2026-12-10T00:00:00")
            end_filter = sc6.text_input("End time (ISO)", placeholder="2026-12-10T23:59:59")

            matches = search_observations(
                conn,
                query=query_text or None,
                obj_type=obj_filter or None,
                zone=zone_filter or None,
                start=start_filter.strip() or None,
                end=end_filter.strip() or None,
                severity=sev_filter or None,
            )
            st.write(f"Found **{len(matches)}** matching row(s) (`{active_label}`).")
            st.dataframe(matches, use_container_width=True, hide_index=True)

            st.subheader("Tracked Objects & Visits")
            st.dataframe(list_tracks(conn), use_container_width=True, hide_index=True)

        with tab_ask:
            st.subheader("Ask Analyst")
            for msg in st.session_state.get("ask_history", []):
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

            question = st.chat_input("Ask about observations, alerts, or visits (e.g. When was the blue truck seen?)")
            if question:
                history = list(st.session_state.get("ask_history", []))
                res = ask_analyst(conn, question, history=history, cfg=cfg, api_key=api_key)
                if res.ai_error:
                    st.session_state["ai_unavailable"] = True
                    st.session_state["ai_error"] = res.ai_error
                st.session_state["ask_history"].append({"role": "user", "content": question})
                st.session_state["ask_history"].append(
                    {"role": "assistant", "content": f"{res.answer}\n\n_({res.model})_"}
                )
                st.rerun()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
