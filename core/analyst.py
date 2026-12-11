"""Read-only Gemini Analyst agent: explain incidents, answer questions, and summarise sessions."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ValidationError

from core.db import (
    get_incident,
    insert_analysis,
    list_alerts,
    list_frames,
    list_incidents,
    query_alerts,
    query_visits,
    search_observations as db_search_observations,
)
from core.models import AnalysisRecord, AppConfig, load_config
from core.perception import (
    DEFAULT_CACHE_PATH as _PERCEPTION_DEFAULT_CACHE_PATH,
    _build_genai_client,
    _strip_json_fences,
    get_gemini_api_key,
    load_ai_cache,
    make_cache_key,
    sanitize_ai_error,
    save_ai_cache,
)

logger = logging.getLogger("drona.ai")
DEFAULT_CACHE_PATH = _PERCEPTION_DEFAULT_CACHE_PATH

RULE_TEMPLATE_RECOMMENDATIONS: dict[str, str] = {
    "R1": "Dispatch security or activate deterrent lighting to verify the person in the protected zone.",
    "R2": "Verify the visitor's identity in the restricted zone and add an owner profile if authorized.",
    "R3": "Issue an audio warning or inspect the zone due to prolonged loitering.",
    "R4": "Contact emergency fire services immediately and clear the affected area.",
    "R5": "Inspect the smoke source promptly to rule out a hidden fire.",
    "R6": "Verify the unknown vehicle's plate and monitor gate or driveway access.",
    "R7": "Review today's repeated vehicle visits and confirm whether the vehicle is authorized.",
    "R8": "Plan drone return-to-home soon for battery recharging.",
    "R9": "Trigger immediate return-to-home or emergency landing due to critical battery.",
    "R10": "Descend the drone below the configured maximum altitude.",
    "R11": "Route the drone to patrol the unobserved key zone immediately.",
    "R12": "Inspect drone telemetry and camera link for empty or invalid frames.",
    "R13": "Monitor the open zone at night and verify the person's identity if unexpected.",
}

_EXPLAIN_SYSTEM_PROMPT = (
    "You are a concise drone security analyst. Report ONLY facts directly present in the incident, "
    "alert, and frame data. Never guess or speculate about causes, motives, or intent. Never call "
    "anyone an 'intruder', 'unauthorized', 'unauthorised', 'trespasser', or 'suspect'. Always use "
    "each alert's own exact severity (CRITICAL, HIGH, MEDIUM, or WARNING) without changing it. "
    "Cite exact frame IDs and provide one practical recommendation."
)

_ASK_SYSTEM_PROMPT = (
    "You are a read-only drone security analyst answering operator questions about recorded "
    "observations, alerts, and visits. Use the provided tools (search_observations, get_alerts, "
    "get_visits) and report ONLY facts directly present in the tool outputs. Never guess causes "
    "or call anyone an 'intruder', 'unauthorized', or 'unauthorised'. Use each alert's own exact "
    "severity and always cite exact frame IDs (e.g. F001) supporting your answer. If nothing matches, "
    "say so clearly."
)

_SUMMARY_SYSTEM_PROMPT = (
    "You are a drone security analyst. Summarise the monitoring session in exactly one factual "
    "sentence using ONLY facts in the data. Never guess causes or call anyone an 'intruder', "
    "'unauthorized', or 'unauthorised'. Preserve each alert's own severity and cite key frame IDs."
)


class _ExplainOutput(BaseModel):
    explanation: str
    recommendation: str


@dataclass
class AskResult:
    """Result returned by ask_analyst."""

    answer: str
    model: str
    analysis_id: int
    tool_calls_used: list[str]
    ai_error: Optional[str] = None


def _sim_now(conn: sqlite3.Connection) -> datetime:
    frames = list_frames(conn)
    if frames:
        return datetime.fromisoformat(frames[-1]["time"])
    return datetime.now().replace(microsecond=0)


def _template_recommendation(alerts: list[dict[str, Any]]) -> str:
    recs: list[str] = []
    for al in alerts:
        rec = RULE_TEMPLATE_RECOMMENDATIONS.get(al["rule_id"])
        if rec and rec not in recs:
            recs.append(rec)
    return " ".join(recs) if recs else "Review the incident details and monitor the zone."


def explain_incident(
    conn: sqlite3.Connection,
    incident_id: int,
    cfg: Optional[AppConfig] = None,
    *,
    api_key: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
    client: Any = None,
    error_out: Optional[list[str]] = None,
) -> AnalysisRecord:
    """Explain an incident and recommend an action; uses cache and saves to analyses."""
    config = cfg or load_config()
    inc = get_incident(conn, incident_id)
    if inc is None:
        raise ValueError(f"Incident {incident_id} not found")

    alerts = list_alerts(conn, incident_id)
    frame_ids = sorted({a["frame_id"] for a in alerts})
    frames_by_id = {f["id"]: f for f in list_frames(conn)}

    # Canonical context excludes volatile auto-increment IDs so warm demos hit cache cleanly.
    canonical_context = {
        "kind": "explain",
        "zone": inc["zone"],
        "severity": inc["severity"],
        "alerts": [
            {
                "rule_id": a["rule_id"],
                "frame_id": a["frame_id"],
                "severity": a["severity"],
                "message": a["message"],
            }
            for a in alerts
        ],
        "frames": [
            {
                "id": frames_by_id[fid]["id"],
                "time": frames_by_id[fid]["time"],
                "zone": frames_by_id[fid]["zone"],
                "text": frames_by_id[fid]["text"],
            }
            for fid in frame_ids
            if fid in frames_by_id
        ],
    }

    now_dt = _sim_now(conn)
    now_iso = now_dt.isoformat()
    explanation: Optional[str] = None
    recommendation: Optional[str] = None
    model_used = "template"

    active_cache_path = cache_path if cache_path is not None else DEFAULT_CACHE_PATH
    cache = load_ai_cache(active_cache_path)
    cache_key = make_cache_key(
        config.model,
        config.prompt_version,
        "explain\n" + json.dumps(canonical_context, sort_keys=True),
    )

    if cache_key in cache:
        cached = cache[cache_key]
        exp_val = str(cached.get("explanation") or "").strip()
        rec_val = str(cached.get("recommendation") or "").strip()
        if exp_val and rec_val:
            explanation = exp_val
            recommendation = rec_val
            model_used = config.model

    if not explanation:
        resolved_key = api_key or get_gemini_api_key()
        if client is not None or resolved_key:
            try:
                from google.genai import types

                active_client = client or _build_genai_client(
                    resolved_key or "", config.thresholds.gemini_timeout_s
                )
                response = active_client.models.generate_content(
                    model=config.model,
                    contents=f"Incident data:\n{json.dumps(canonical_context, indent=2)}",
                    config=types.GenerateContentConfig(
                        system_instruction=_EXPLAIN_SYSTEM_PROMPT,
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=_ExplainOutput,
                    ),
                )
                raw_text = getattr(response, "text", None) or ""
                parsed = _ExplainOutput.model_validate_json(_strip_json_fences(raw_text))
                explanation = parsed.explanation.strip()
                recommendation = parsed.recommendation.strip()
                model_used = config.model
                cache[cache_key] = {
                    "model": config.model,
                    "prompt_version": config.prompt_version,
                    "kind": "explain",
                    "explanation": explanation,
                    "recommendation": recommendation,
                }
                save_ai_cache(cache, active_cache_path)
            except (ValidationError, Exception) as exc:
                reason = sanitize_ai_error(exc, resolved_key)
                logger.warning("Analyst explain failed for incident %s: %s", incident_id, reason)
                if error_out is not None:
                    error_out.append(reason)
                explanation = None
                recommendation = None
                model_used = "template"
        else:
            reason = "missing Gemini API key"
            logger.warning("Analyst explain unavailable for incident %s: %s", incident_id, reason)
            if error_out is not None:
                error_out.append(reason)

    if not explanation:
        rule_desc = "; ".join(f"{a['rule_id']} ({a['severity']} @ {a['frame_id']}): {a['message']}" for a in alerts)
        explanation = (
            f"template: Incident #{incident_id} ({inc['severity']}) in {inc['zone'] or 'unknown'} — "
            f"{rule_desc or 'no alerts recorded'}."
        )
        recommendation = f"template: {_template_recommendation(alerts)}"

    analysis_id = insert_analysis(
        conn=conn,
        incident_id=incident_id,
        kind="explain",
        text=explanation,
        recommendation=recommendation,
        model=model_used,
        created_at=now_iso,
    )
    return AnalysisRecord(
        id=analysis_id,
        incident_id=incident_id,
        kind="explain",
        text=explanation,
        recommendation=recommendation,
        model=model_used,
        created_at=now_dt,
    )


def _build_read_only_tools(conn: sqlite3.Connection, tool_log: list[str]) -> list[Any]:
    """Create the three read-only tool callables bound to conn."""

    def search_observations(
        type: Optional[str] = None,
        zone: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Search recorded frame observations by object type, zone, and ISO time range."""
        tool_log.append("search_observations")
        return db_search_observations(
            conn,
            obj_type=type or None,
            zone=zone or None,
            start=start or None,
            end=end or None,
        )

    def get_alerts(
        severity: Optional[str] = None,
        since: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Get recorded security and drone-health alerts filtered by severity and ISO start time."""
        tool_log.append("get_alerts")
        return query_alerts(conn, severity=severity or None, since=since or None)

    def get_visits(type: Optional[str] = None) -> list[dict[str, Any]]:
        """Get tracked object visit counts, zones, timestamps, and frame IDs by object type."""
        tool_log.append("get_visits")
        return query_visits(conn, obj_type=type or None)

    return [search_observations, get_alerts, get_visits]


def _template_ask_fallback(conn: sqlite3.Connection, question: str) -> str:
    q = question.lower()
    if "alert" in q or "critical" in q or "high" in q:
        rows = query_alerts(conn)
        if not rows:
            return "template: No alerts are currently recorded."
        summary = "; ".join(f"{r['rule_id']} ({r['severity']}) @ {r['frame_id']}: {r['message']}" for r in rows)
        return f"template: Recorded alerts: {summary}"

    if "visit" in q or "truck" in q or "vehicle" in q:
        hits = db_search_observations(conn, query=question)
        if not hits:
            visits = query_visits(conn, obj_type="vehicle")
            if not visits:
                return "template: No matching vehicle visits found."
            summary = "; ".join(
                f"track #{v['id']} ({v['colour'] or ''} {v['description'] or v['type']}) "
                f"visits={v['visit_count']} frames=[{v['frame_ids']}]"
                for v in visits
            )
            return f"template: Vehicle visits: {summary}"
        summary = "; ".join(f"{h['frame_id']} ({h['time']}, {h['zone']}): {h['text']}" for h in hits)
        return f"template: Matching observations: {summary}"

    hits = db_search_observations(conn, query=question)
    if hits:
        summary = "; ".join(f"{h['frame_id']} ({h['time']}, {h['zone']}): {h['text']}" for h in hits)
        return f"template: Matching observations: {summary}"

    frames = list_frames(conn)
    if not frames:
        return "template: No frames have been recorded yet."
    return f"template: {len(frames)} frame(s) recorded (latest: {frames[-1]['id']} at {frames[-1]['time']})."


def ask_analyst(
    conn: sqlite3.Connection,
    question: str,
    history: Optional[list[dict[str, str]]] = None,
    cfg: Optional[AppConfig] = None,
    *,
    api_key: Optional[str] = None,
    client: Any = None,
) -> AskResult:
    """Answer an operator question using Gemini with read-only tools and chat history."""
    config = cfg or load_config()
    now_dt = _sim_now(conn)
    now_iso = now_dt.isoformat()
    tool_log: list[str] = []
    answer: Optional[str] = None
    model_used = "template"
    ai_error: Optional[str] = None

    resolved_key = api_key or get_gemini_api_key()
    if client is not None or resolved_key:
        try:
            from google.genai import types

            active_client = client or _build_genai_client(
                resolved_key or "", config.thresholds.gemini_timeout_s
            )
            tools = _build_read_only_tools(conn, tool_log)
            contents: list[Any] = []
            for turn in history or []:
                role = "model" if turn.get("role") in ("assistant", "model") else "user"
                text = turn.get("content", "")
                if text:
                    contents.append(
                        types.Content(role=role, parts=[types.Part.from_text(text=text)])
                    )
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=question)])
            )

            response = active_client.models.generate_content(
                model=config.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=_ASK_SYSTEM_PROMPT,
                    temperature=0.2,
                    tools=tools,
                ),
            )
            candidate_text = (getattr(response, "text", None) or "").strip()
            if candidate_text:
                answer = candidate_text
                model_used = config.model
            else:
                ai_error = "empty response from Gemini"
                logger.warning("Analyst ask returned empty response")
        except Exception as exc:
            answer = None
            model_used = "template"
            ai_error = sanitize_ai_error(exc, resolved_key)
            logger.warning("Analyst ask failed: %s", ai_error)
    else:
        ai_error = "missing Gemini API key"
        logger.warning("Analyst ask unavailable: %s", ai_error)

    if not answer:
        answer = _template_ask_fallback(conn, question)

    analysis_id = insert_analysis(
        conn=conn,
        incident_id=None,
        kind="ask",
        text=answer,
        recommendation=None,
        model=model_used,
        created_at=now_iso,
    )
    return AskResult(
        answer=answer,
        model=model_used,
        analysis_id=analysis_id,
        tool_calls_used=tool_log,
        ai_error=ai_error,
    )


def summarise_session(
    conn: sqlite3.Connection,
    cfg: Optional[AppConfig] = None,
    *,
    api_key: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
    client: Any = None,
    error_out: Optional[list[str]] = None,
) -> AnalysisRecord:
    """Generate a one-sentence summary for the current session; uses cache and saves to analyses."""
    config = cfg or load_config()
    frames = list_frames(conn)
    incidents = list_incidents(conn)
    alerts = list_alerts(conn)
    now_dt = _sim_now(conn)
    now_iso = now_dt.isoformat()

    canonical_context = {
        "kind": "summary",
        "frame_count": len(frames),
        "frames": [
            {"id": f["id"], "time": f["time"], "zone": f["zone"], "text": f["text"]}
            for f in frames
        ],
        "incidents": [
            {"zone": i["zone"], "severity": i["severity"], "status": i["status"]}
            for i in incidents
        ],
        "alerts": [
            {
                "rule_id": a["rule_id"],
                "frame_id": a["frame_id"],
                "severity": a["severity"],
                "message": a["message"],
            }
            for a in alerts
        ],
    }

    summary_text: Optional[str] = None
    model_used = "template"

    active_cache_path = cache_path if cache_path is not None else DEFAULT_CACHE_PATH
    cache = load_ai_cache(active_cache_path)
    cache_key = make_cache_key(
        config.model,
        config.prompt_version,
        "summary\n" + json.dumps(canonical_context, sort_keys=True),
    )

    if frames and cache_key in cache:
        cached_text = str(cache[cache_key].get("text") or "").strip()
        if cached_text:
            summary_text = cached_text
            model_used = config.model

    if not summary_text and frames:
        resolved_key = api_key or get_gemini_api_key()
        if client is not None or resolved_key:
            try:
                from google.genai import types

                active_client = client or _build_genai_client(
                    resolved_key or "", config.thresholds.gemini_timeout_s
                )
                response = active_client.models.generate_content(
                    model=config.model,
                    contents=f"Session snapshot:\n{json.dumps(canonical_context, indent=2)}",
                    config=types.GenerateContentConfig(
                        system_instruction=_SUMMARY_SYSTEM_PROMPT,
                        temperature=0.2,
                    ),
                )
                raw = (getattr(response, "text", None) or "").strip()
                if raw:
                    summary_text = " ".join(raw.splitlines()).strip()
                    model_used = config.model
                    cache[cache_key] = {
                        "model": config.model,
                        "prompt_version": config.prompt_version,
                        "kind": "summary",
                        "text": summary_text,
                    }
                    save_ai_cache(cache, active_cache_path)
            except Exception as exc:
                reason = sanitize_ai_error(exc, resolved_key)
                logger.warning("Analyst summary failed: %s", reason)
                if error_out is not None:
                    error_out.append(reason)
                summary_text = None
                model_used = "template"
        else:
            reason = "missing Gemini API key"
            logger.warning("Analyst summary unavailable: %s", reason)
            if error_out is not None:
                error_out.append(reason)

    if not summary_text:
        if not frames:
            summary_text = "template: No drone frames have been processed in this session yet."
        else:
            crit_count = sum(1 for a in alerts if a["severity"] == "CRITICAL")
            high_count = sum(1 for a in alerts if a["severity"] == "HIGH")
            summary_text = (
                f"template: Processed {len(frames)} frames ({frames[0]['id']}–{frames[-1]['id']}), "
                f"recording {len(incidents)} incident(s) and {len(alerts)} alert(s) "
                f"({crit_count} CRITICAL, {high_count} HIGH)."
            )

    analysis_id = insert_analysis(
        conn=conn,
        incident_id=None,
        kind="summary",
        text=summary_text,
        recommendation=None,
        model=model_used,
        created_at=now_iso,
    )
    return AnalysisRecord(
        id=analysis_id,
        incident_id=None,
        kind="summary",
        text=summary_text,
        recommendation=None,
        model=model_used,
        created_at=now_dt,
    )
