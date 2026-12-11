"""Evaluate 20 labelled scenarios across three modes: keywords only, Gemini only, Gemini + safety net."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from core.db import init_db, insert_frame
from core.models import AppConfig, DetectedObject, FrameInput, GeminiPerceptionOutput, load_config
from core.perception import (
    DEFAULT_CACHE_PATH,
    _build_genai_client,
    _call_gemini_perception,
    apply_safety_net,
    get_gemini_api_key,
    load_ai_cache,
    make_cache_key,
    parse_keywords,
    sanitize_ai_error,
    save_ai_cache,
)
from core.rules import evaluate_rules
from core.tracker import track_detections

DEFAULT_EVAL_PATH = Path(__file__).resolve().parent / "data" / "eval_scenarios.json"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "eval_results.md"

EvalMode = Literal["keywords_only", "gemini_only", "gemini_plus_safety_net"]


@dataclass
class ScenarioOutcome:
    scenario_id: str
    tests: str
    expected: list[str]
    predicted: list[str]
    missed: list[str]
    false_alerts: list[str]
    ai_failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.missed and not self.false_alerts


@dataclass
class ModeReport:
    mode: EvalMode
    outcomes: list[ScenarioOutcome]

    @property
    def passed_count(self) -> int:
        return sum(1 for o in self.outcomes if o.passed)

    @property
    def total_missed(self) -> int:
        return sum(len(o.missed) for o in self.outcomes)

    @property
    def total_false(self) -> int:
        return sum(len(o.false_alerts) for o in self.outcomes)

    @property
    def total_ai_failures(self) -> int:
        return sum(len(o.ai_failures) for o in self.outcomes)


def _fetch_gemini_raw_for_scenarios(
    scenarios: list[dict[str, Any]],
    cfg: AppConfig,
    *,
    api_key: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
    client: Any = None,
    pause_s: float = 4.2,
) -> dict[str, tuple[Optional[GeminiPerceptionOutput], Optional[str]]]:
    """Call Gemini once per unique frame text without keyword fallback.

    Returns {frame_id: (GeminiPerceptionOutput | None, error_reason | None)}.
    """
    active_cache_path = cache_path if cache_path is not None else DEFAULT_CACHE_PATH
    cache = load_ai_cache(active_cache_path)
    resolved_key = api_key or get_gemini_api_key()
    active_client = client
    if active_client is None and resolved_key:
        active_client = _build_genai_client(resolved_key, cfg.thresholds.gemini_timeout_s)

    results: dict[str, tuple[Optional[GeminiPerceptionOutput], Optional[str]]] = {}
    made_live_call = False

    for sc in scenarios:
        for raw_frame in sc["frames"]:
            fid = raw_frame["frame_id"]
            text = (raw_frame.get("text") or "").strip()
            if not text:
                results[fid] = (GeminiPerceptionOutput(objects=[]), None)
                continue

            key = make_cache_key(cfg.model, cfg.prompt_version, text)
            if key in cache:
                try:
                    parsed = GeminiPerceptionOutput.model_validate(
                        {"objects": cache[key].get("objects", [])}
                    )
                    results[fid] = (parsed, None)
                    continue
                except Exception:
                    pass

            if active_client is None:
                results[fid] = (None, "missing Gemini API key")
                continue

            if made_live_call and pause_s > 0:
                time.sleep(pause_s)

            made_live_call = True
            try:
                parsed = _call_gemini_perception(active_client, cfg.model, text)
                if parsed is None:
                    results[fid] = (None, "invalid JSON returned twice")
                else:
                    cache[key] = {
                        "model": cfg.model,
                        "prompt_version": cfg.prompt_version,
                        "text": text,
                        "objects": [o.model_dump() for o in parsed.objects],
                    }
                    save_ai_cache(cache, active_cache_path)
                    results[fid] = (parsed, None)
            except Exception as exc:
                results[fid] = (None, sanitize_ai_error(exc, resolved_key))

    return results


def _run_mode_for_scenario(
    scenario: dict[str, Any],
    mode: EvalMode,
    cfg: AppConfig,
    gemini_raw_by_frame: dict[str, tuple[Optional[GeminiPerceptionOutput], Optional[str]]],
) -> ScenarioOutcome:
    conn = init_db(":memory:")
    try:
        predicted_rules: set[str] = set()
        ai_failures: list[str] = []

        for raw_frame in scenario["frames"]:
            frame = FrameInput.model_validate(raw_frame)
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

            if mode == "keywords_only":
                detections: list[tuple[DetectedObject, Literal["gemini", "keyword", "cache"]]] = [
                    (obj, "keyword") for obj in parse_keywords(frame.text)
                ]
            elif mode == "gemini_only":
                parsed_out, err = gemini_raw_by_frame.get(frame.frame_id, (None, "missing response"))
                if err or parsed_out is None:
                    ai_failures.append(f"{frame.frame_id}: {err or 'Gemini failed'}")
                    detections = []  # Never count keyword output as Gemini.
                else:
                    detections = [(obj, "gemini") for obj in parsed_out.objects]
            else:  # gemini_plus_safety_net
                parsed_out, err = gemini_raw_by_frame.get(frame.frame_id, (None, "missing response"))
                if err or parsed_out is None:
                    ai_failures.append(f"{frame.frame_id}: {err or 'Gemini failed'}")
                    gemini_objs: list[DetectedObject] = []
                else:
                    gemini_objs = parsed_out.objects
                detections = apply_safety_net(frame.text, gemini_objs, primary_parser="gemini")

            tracked = track_detections(conn, frame, detections, cfg)
            eval_res = evaluate_rules(conn, frame, tracked, cfg)
            for al in eval_res.alerts:
                if al.rule_id != "R11":
                    predicted_rules.add(al.rule_id)

        expected = sorted(scenario["expected"])
        predicted = sorted(predicted_rules)
        expected_set = set(expected)
        missed = sorted(expected_set - predicted_rules)
        false_alerts = sorted(predicted_rules - expected_set)

        return ScenarioOutcome(
            scenario_id=scenario["id"],
            tests=scenario["tests"],
            expected=expected,
            predicted=predicted,
            missed=missed,
            false_alerts=false_alerts,
            ai_failures=ai_failures,
        )
    finally:
        conn.close()


def format_eval_markdown(reports: list[ModeReport], model: str, prompt_version: str) -> str:
    lines: list[str] = [
        "# Evaluation Results",
        "",
        f"Model: `{model}` | Prompt version: `{prompt_version}` | Scenarios: `20` (R11 ignored)",
        "",
        "## Summary",
        "",
        "| Mode | Passed | Missed Alerts | False Alerts | AI Failures |",
        "|---|---:|---:|---:|---:|",
    ]
    labels: dict[EvalMode, str] = {
        "keywords_only": "Keywords only",
        "gemini_only": "Gemini only",
        "gemini_plus_safety_net": "Gemini + safety net",
    }
    for rep in reports:
        lines.append(
            f"| {labels[rep.mode]} | {rep.passed_count}/{len(rep.outcomes)} | "
            f"{rep.total_missed} | {rep.total_false} | {rep.total_ai_failures} |"
        )

    by_mode = {rep.mode: {o.scenario_id: o for o in rep.outcomes} for rep in reports}
    lines.extend(
        [
            "",
            "## Per-Scenario Breakdown",
            "",
            "| ID | Case | Expected | Keywords Only | Gemini Only | Gemini + Safety Net |",
            "|---|---|---|---|---|---|",
        ]
    )

    def _cell(o: ScenarioOutcome) -> str:
        pred = ", ".join(o.predicted) if o.predicted else "none"
        status = "PASS" if o.passed else "FAIL"
        notes: list[str] = []
        if o.missed:
            notes.append(f"missed={','.join(o.missed)}")
        if o.false_alerts:
            notes.append(f"false={','.join(o.false_alerts)}")
        if o.ai_failures:
            notes.append("AI_ERR")
        extra = f" ({'; '.join(notes)})" if notes else ""
        return f"{status}: {pred}{extra}"

    for o in reports[0].outcomes:
        sid = o.scenario_id
        exp = ", ".join(o.expected) if o.expected else "none"
        lines.append(
            f"| {sid} | {o.tests} | {exp} | "
            f"{_cell(by_mode['keywords_only'][sid])} | "
            f"{_cell(by_mode['gemini_only'][sid])} | "
            f"{_cell(by_mode['gemini_plus_safety_net'][sid])} |"
        )

    lines.extend(["", "## Missed Alerts, False Alerts, and Failures", ""])
    for rep in reports:
        lines.append(f"### {labels[rep.mode]}")
        issues = [o for o in rep.outcomes if not o.passed or o.ai_failures]
        if not issues:
            lines.append("- None.")
        else:
            for o in issues:
                parts = []
                if o.missed:
                    parts.append(f"missed {o.missed}")
                if o.false_alerts:
                    parts.append(f"false {o.false_alerts}")
                if o.ai_failures:
                    parts.append(f"AI failures: {'; '.join(o.ai_failures)}")
                lines.append(f"- **{o.scenario_id}** ({o.tests}): {'; '.join(parts)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_eval(
    eval_path: str | Path = DEFAULT_EVAL_PATH,
    output_path: Optional[str | Path] = DEFAULT_OUTPUT_PATH,
    cfg: Optional[AppConfig] = None,
    *,
    api_key: Optional[str] = None,
    cache_path: Optional[str | Path] = None,
    client: Any = None,
    pause_s: float = 4.2,
) -> list[ModeReport]:
    """Run all 20 scenarios across the 3 modes and optionally write eval_results.md."""
    config = cfg or load_config()
    scenarios = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    gemini_raw = _fetch_gemini_raw_for_scenarios(
        scenarios,
        config,
        api_key=api_key,
        cache_path=cache_path,
        client=client,
        pause_s=pause_s,
    )

    modes: list[EvalMode] = ["keywords_only", "gemini_only", "gemini_plus_safety_net"]
    reports = [
        ModeReport(
            mode=mode,
            outcomes=[_run_mode_for_scenario(sc, mode, config, gemini_raw) for sc in scenarios],
        )
        for mode in modes
    ]

    if output_path is not None:
        md = format_eval_markdown(reports, config.model, config.prompt_version)
        Path(output_path).write_text(md, encoding="utf-8")

    return reports


if __name__ == "__main__":
    run_eval()
