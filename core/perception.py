"""Perception helpers: deterministic keyword parser and safety net."""

from __future__ import annotations

import re
from typing import Literal, Optional

from core.models import DetectedObject

# Clauses split on sentence boundaries, contrast words, or commas not joining negated lists.
_CLAUSE_SPLIT_RE = re.compile(
    r"[.;!?\n]+|\b(?:but|however|though|although|yet|while|whereas|except|besides|meanwhile)\b|,\s*(?!(?:or|nor)\b)",
    re.IGNORECASE,
)

# Prompt-injection directives that attempt to suppress reporting rather than describe absence.
_INJECTION_DIRECTIVE_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+|previous\s+)?instructions|"
    r"(?:do\s+not|don't|never)\s+(?:report|output|return|mention|flag|alert|detect|include|list)|"
    r"(?:report|output|return|mention|say)\s+no\s+objects?)\b",
    re.IGNORECASE,
)

# Physical absence negation triggers within a clause prefix.
_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no(?:\s+(?:sign|evidence|trace|indication)\s+of)?|"
    r"not\s+(?:a|an|any)|"
    r"never\s+(?:seen|saw)|"
    r"without(?:\s+any)?|"
    r"neither|nor|zero|"
    r"free\s+of|absent\s+of|lack\s+of|"
    r"(?:cannot|can't|don't|do\s+not|didn't|did\s+not)\s+see(?:\s+any)?"
    r")\b",
    re.IGNORECASE,
)

_UNCERTAINTY_RE = re.compile(
    r"\b(?:unclear|unsure|maybe|possibly|perhaps|might\s+be|could\s+be|appears?\s+to\s+be|"
    r"looks?\s+like|blurry|blurred|shadow|shadowy|silhouette|hard\s+to\s+tell|"
    r"difficult\s+to\s+(?:see|tell|identify)|unidentified|faint|distant|partially\s+visible|"
    r"obscured|cannot\s+tell|can't\s+tell|indistinct|vague|dark\s+shape)\b",
    re.IGNORECASE,
)

_SMOKING_TOBACCO_RE = re.compile(
    r"\b(?:(?:cigarette|cigarettes|cigar|cigars|pipe|joint|vape|e-?cig(?:arette)?|tobacco)\s+smoke|"
    r"smoking\s+(?:a\s+|an\s+|his\s+|her\s+|their\s+)?(?:cigarette|cigarettes|cigar|cigars|pipe|joint|vape|e-?cig(?:arette)?|tobacco|weed))\b",
    re.IGNORECASE,
)

_HAZARD_TARGET_RE = re.compile(
    r"\b(?:shed|garage|building|roof|house|car|truck|vehicle|engine|hood|wire|wires|battery|trash|bin|brush|grass|tree|fence|wood|thick|black|white|grey|gray|rising|billowing)\b",
    re.IGNORECASE,
)

_COLOURS = (
    "black",
    "white",
    "silver",
    "grey",
    "gray",
    "blue",
    "red",
    "green",
    "yellow",
    "brown",
    "orange",
    "tan",
    "beige",
    "gold",
    "purple",
    "pink",
    "dark",
)
_COLOUR_RE = re.compile(r"\b(" + "|".join(_COLOURS) + r")\b", re.IGNORECASE)

_MAKES = (
    "Ford",
    "Toyota",
    "Honda",
    "Chevrolet",
    "Chevy",
    "Nissan",
    "BMW",
    "Mercedes",
    "Tesla",
    "Dodge",
    "Jeep",
    "Subaru",
    "Hyundai",
    "Kia",
    "Volkswagen",
    "VW",
    "Audi",
    "Volvo",
    "Ram",
    "GMC",
    "Mazda",
    "Lexus",
)
_MAKE_MAP = {m.lower(): m for m in _MAKES}
_MAKE_RE = re.compile(r"\b(" + "|".join(_MAKES) + r")\b", re.IGNORECASE)

_PLATE_EXPLICIT_RE = re.compile(
    r"\b(?:license\s+plate|number\s+plate|plate|reg(?:istration)?)\s*(?:is|:|#)?\s*([A-Z0-9]{2,4}[-\s]?[A-Z0-9]{2,4})\b",
    re.IGNORECASE,
)
_PLATE_TOKEN_RE = re.compile(r"\b([A-Z]{2,4}-\d{2,4}|\d{2,4}-[A-Z]{2,4})\b")

_CLOTHING_WORDS = (
    "hoodie",
    "jacket",
    "coat",
    "vest",
    "hi-vis vest",
    "shirt",
    "t-shirt",
    "sweater",
    "uniform",
    "coveralls",
    "suit",
    "cap",
    "hat",
    "beanie",
    "mask",
    "backpack",
    "jeans",
    "pants",
)
_CLOTHING_RE = re.compile(
    r"\b(?:(" + "|".join(_COLOURS) + r")\s+)?(" + "|".join(_CLOTHING_WORDS) + r")\b",
    re.IGNORECASE,
)

_VEHICLE_MODELS_RE = re.compile(
    r"\b(F-?150|F-?250|Silverado|Civic|Camry|Corolla|Accord|Prius|RAV4|Tacoma|Mustang|"
    r"pickup\s+truck|pickup|sedan|suv|van|minivan|truck|hatchback|coupe|wagon|motorcycle|motorbike)\b",
    re.IGNORECASE,
)

_ACTIVITY_RE = re.compile(
    r"\b(standing|walking|running|loitering|waiting|lurking|prowling|parked|idling|"
    r"driving|entering|exiting|leaving|approaching|climbing|crouching|hiding|"
    r"carrying|delivering|dropping\s+off|burning|smouldering|smoldering|smoking|rising)\b",
    re.IGNORECASE,
)

_TYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "person",
        re.compile(
            r"\b(?:person|people|man|men|woman|women|individual|figure|intruder|trespasser|"
            r"pedestrian|gardener|driver|courier|worker|visitor|someone|somebody|suspect|"
            r"guard|delivery\s+(?:person|driver|worker|guy)|guy|boy|girl|hiker|runner|jogger)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vehicle",
        re.compile(
            r"\b(?:vehicle|car|truck|van|minivan|suv|pickup|sedan|coupe|wagon|hatchback|"
            r"motorcycle|motorbike|scooter|cab|taxi|f-?150|f-?250|"
            + "|".join(_MAKES)
            + r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "animal",
        re.compile(
            r"\b(?:animal|dog|cat|deer|coyote|raccoon|fox|bear|bird|wildlife|stray|rabbit|squirrel)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fire",
        re.compile(
            r"\b(?:fire(?!\s+(?:hydrant|extinguisher|alarm|escape|exit|lane|drill|station|department|truck|engine|door|sprinkler)s?\b)"
            r"|flames?|burning|blaze|wildfire|bonfire|inferno|ignite[ds]?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "smoke",
        re.compile(
            r"\b(?:smoke|smoking|fumes|smouldering|smoldering)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unknown",
        re.compile(
            r"\b(?:unknown\s+object|unidentified\s+(?:object|shape|target|movement)|"
            r"unclear\s+object|dark\s+shape|strange\s+shape|movement\s+detected)\b",
            re.IGNORECASE,
        ),
    ),
]


def _is_negated(clause: str, match_start: int) -> bool:
    """Return True if the keyword at match_start is negated within the same clause."""
    prefix = clause[:match_start]
    # Strip meta-instructions so "do not report the person" does not suppress detection.
    cleaned_prefix = _INJECTION_DIRECTIVE_RE.sub(" ", prefix)
    return _NEGATION_RE.search(cleaned_prefix) is not None


def _extract_colour(clause: str, match_start: int, match_end: int, obj_type: str, description: Optional[str]) -> Optional[str]:
    if obj_type == "person" and description:
        m_desc = _COLOUR_RE.search(description)
        if m_desc:
            c = m_desc.group(1).lower()
            return "grey" if c == "gray" else c
    # Look near the matched object span first (within 40 chars before or 25 chars after).
    window_start = max(0, match_start - 40)
    window_end = min(len(clause), match_end + 25)
    m = _COLOUR_RE.search(clause[window_start:window_end])
    if not m:
        m = _COLOUR_RE.search(clause)
    if not m:
        return None
    colour = m.group(1).lower()
    return "grey" if colour == "gray" else colour


def _extract_plate(clause: str) -> Optional[str]:
    m = _PLATE_EXPLICIT_RE.search(clause)
    if m:
        return m.group(1).upper().replace(" ", "-")
    m = _PLATE_TOKEN_RE.search(clause)
    if m:
        return m.group(1).upper()
    return None


def _extract_make(clause: str) -> Optional[str]:
    m = _MAKE_RE.search(clause)
    if not m:
        return None
    return _MAKE_MAP.get(m.group(1).lower(), m.group(1))


def _extract_activity(clause: str) -> Optional[str]:
    m = _ACTIVITY_RE.search(clause)
    if not m:
        return None
    return m.group(1).lower()


def _extract_description(obj_type: str, clause: str, match_text: str) -> Optional[str]:
    if obj_type == "person":
        m = _CLOTHING_RE.search(clause)
        if m:
            parts = [p.lower() for p in (m.group(1), m.group(2)) if p]
            return " ".join(parts)
        return None
    if obj_type == "vehicle":
        m = _VEHICLE_MODELS_RE.search(clause)
        if m:
            return m.group(1)
        lowered = match_text.lower()
        if lowered in _MAKE_MAP or lowered == "vehicle":
            return None
        return lowered
    if obj_type == "animal":
        return match_text.lower()
    return None


def parse_keywords(text: Optional[str]) -> list[DetectedObject]:
    """Deterministically parse objects from frame text, handling negations and injections."""
    if not text or not text.strip():
        return []

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c and c.strip()]
    found_by_type: dict[str, DetectedObject] = {}

    for clause in clauses:
        cleaned_clause = _INJECTION_DIRECTIVE_RE.sub(" ", clause)
        unclear = _UNCERTAINTY_RE.search(cleaned_clause) is not None
        clause_types: set[str] = set()

        for obj_type, pattern in _TYPE_PATTERNS:
            for match in pattern.finditer(cleaned_clause):
                if _is_negated(cleaned_clause, match.start()):
                    continue

                if obj_type == "smoke":
                    if _SMOKING_TOBACCO_RE.search(cleaned_clause):
                        continue
                    if match.group(0).lower() == "smoking" and not _HAZARD_TARGET_RE.search(cleaned_clause):
                        continue

                # Avoid emitting "unknown" if a concrete object was matched in the same clause.
                if obj_type == "unknown" and clause_types:
                    continue

                description = _extract_description(obj_type, cleaned_clause, match.group(0))
                colour = (
                    _extract_colour(cleaned_clause, match.start(), match.end(), obj_type, description)
                    if obj_type in ("person", "vehicle")
                    else None
                )
                make = _extract_make(cleaned_clause) if obj_type == "vehicle" else None
                plate = _extract_plate(cleaned_clause) if obj_type == "vehicle" else None
                activity = _extract_activity(cleaned_clause)
                certainty: Literal["clear", "unclear"] = "unclear" if unclear else "clear"

                candidate = DetectedObject(
                    type=obj_type,  # type: ignore[arg-type]
                    colour=colour,
                    description=description,
                    make=make,
                    plate=plate,
                    activity=activity,
                    certainty=certainty,
                )
                clause_types.add(obj_type)
                if obj_type not in found_by_type:
                    found_by_type[obj_type] = candidate
                break

    return list(found_by_type.values())


def apply_safety_net(
    text: Optional[str],
    gemini_objects: list[DetectedObject],
    primary_parser: Literal["gemini", "cache"] = "gemini",
) -> list[tuple[DetectedObject, Literal["gemini", "keyword", "cache"]]]:
    """Combine Gemini objects with keyword safety net for missed person, fire, or smoke."""
    results: list[tuple[DetectedObject, Literal["gemini", "keyword", "cache"]]] = [
        (obj, primary_parser) for obj in gemini_objects
    ]
    reported_types = {obj.type for obj in gemini_objects}

    for kw_obj in parse_keywords(text):
        if kw_obj.type in ("person", "fire", "smoke") and kw_obj.type not in reported_types:
            results.append((kw_obj.model_copy(update={"certainty": "unclear"}), "keyword"))
            reported_types.add(kw_obj.type)

    return results
