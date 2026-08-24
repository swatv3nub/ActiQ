"""Intent classification and lightweight parameter extraction (spec §10, §11).

Classification is deterministic (rule scoring) so routing is testable,
latency-free and provider-independent. The LLM is never asked to pick tools.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from enum import Enum

from actiq.utils.timeutil import parse_time_expression


class Intent(str, Enum):
    COMMUTE = "COMMUTE"
    DESK = "DESK"
    MEETING = "MEETING"
    TEAM = "TEAM"
    KNOWLEDGE = "KNOWLEDGE"
    MIXED = "MIXED"
    GENERAL = "GENERAL"


# Domain keyword sets; weights are simple counts — good enough for the
# supported query surface and trivially auditable.
DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "commute": [
        "commute", "leave", "departure", "depart", "reach", "arrive",
        "arrival", "traffic", "route", "drive", "driving", "transit",
        "bus", "metro", "cab", "bike", "travel", "get to office",
        "head to office", "how long",
    ],
    "desk": [
        "desk", "book a desk", "booking", "seat", "workstation",
        "hotdesk", "hot-desk", "reserve a seat", "my booking",
        "cancel my", "floor", "zone",
    ],
    "meeting": [
        "meeting", "meetings", "calendar", "call", "standup", "sync",
        "review", "demo", "1:1", "one-on-one", "free slot", "next meeting",
        "agenda", "after lunch", "before lunch",
    ],
    "team": [
        "team", "colleagues", "who is in", "who's in", "in the office",
        "in office today", "present", "attendance", "roster",
        "working from office", "wfo",
    ],
    "knowledge": [
        "policy", "policies", "guideline", "guidelines", "cafeteria",
        "food", "parking", "access", "badge", "facilities", "gym",
        "fitness", "visitor", "office guide", "rules about", "how do i",
        "amenities", "metro line", "bus number",
    ],
}

MIXED_HINTS = [
    "then", "after that", "and also", "before my", "after my",
]

ARRIVE_BY = re.compile(
    r"(?:by|before|reach(?:\s+\S+){0,3}\s+by|arrive\s+by)\s+"
    r"(?P<t>\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?)",
    re.I,
)
DEPART_AT = re.compile(
    r"(?:leaving at|leave at|depart(?:ure)?\s+at)\s+"
    r"(?P<t>\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?)",
    re.I,
)

DESK_FEATURES = {
    "dual monitor": "dual_monitor",
    "dual-monitor": "dual_monitor",
    "two monitors": "dual_monitor",
    "standing desk": "standing_desk",
    "sit stand": "standing_desk",
    "adjustable": "standing_desk",
    "quiet": "quiet_zone",
    "drawing tablet": "drawing_tablet",
    "large display": "large_display",
}

NEAR_TEAM = re.compile(r"near\s+(?:my\s+)?team", re.I)

# Policy/knowledge nouns signal an informational request even when the topic
# mentions concrete entities ("what is the desk booking policy").
POLICY_NOUNS = re.compile(
    r"\b(polic(?:y|ies)|guidelines?|rules?|regulations?)\b", re.I
)

INFORMATIONAL_STEM = re.compile(
    r"^\s*(what|which|where|how|when|can|is|are|do)\b[^?]*\b"
    r"(polic(?:y|ies)|guidelines?|rules?|regulations?)\b",
    re.I,
)

# Temporal sub-clauses provide context, not a second intent:
# "find me a desk *before my 10 AM meeting*" is a DESK query.
TEMPORAL_CLAUSE = re.compile(
    r"\b(before|after|until|by)\s+(?:my\s+|the\s+|lunch\b)[^,.;]*", re.I
)


def _strip_temporal_clauses(text: str) -> str:
    return TEMPORAL_CLAUSE.sub(" ", text)


def detect_domains(text: str) -> dict[str, int]:
    lowered = f" {text.lower()} "
    scores: dict[str, int] = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in lowered)
        if score:
            scores[domain] = score
    if POLICY_NOUNS.search(text):
        # Strong informational signal; keeps desk/meeting topics from winning.
        scores["knowledge"] = scores.get("knowledge", 0) + 3
    return scores


@dataclass
class ExtractedParams:
    arrive_by: time | None = None
    depart_at: time | None = None
    after_time: time | None = None
    before_time: time | None = None
    target_date: date | None = None
    desk_feature: str | None = None
    near_team: bool = False
    destination_text: str | None = None
    domains_detected: list[str] = field(default_factory=list)


def classify_intent(text: str) -> tuple[Intent, list[str]]:
    """Return (intent, ordered domains). Deterministic."""
    scores = detect_domains(text)
    domains = [d for d, _ in sorted(scores.items(), key=lambda kv: -kv[1])]
    active = [d for d in domains if scores[d] >= 1]

    # An informational request about a *policy* is a knowledge lookup even
    # when its topic mentions concrete entities ("what is the desk booking
    # policy?").
    if INFORMATIONAL_STEM.search(text):
        return Intent.KNOWLEDGE, ["knowledge"]

    if len(active) >= 2:
        # Temporal sub-clauses ("before my 10 AM meeting") are context, not a
        # second intent; re-score without them.
        reduced = _strip_temporal_clauses(text)
        reduced_scores = detect_domains(reduced)
        reduced_active = [
            d for d, s in sorted(reduced_scores.items(), key=lambda kv: -kv[1]) if s >= 1
        ]
        if len(reduced_active) == 1:
            return Intent(reduced_active[0].upper()), reduced_active
        if len(active) >= 3 or any(h in text.lower() for h in MIXED_HINTS):
            return Intent.MIXED, active

    top = active[0] if active else ""
    if len(active) == 1:
        return Intent(top.upper()), active
    if not active:
        return Intent.GENERAL, []

    second = scores.get(active[1], 0) if len(active) > 1 else 0
    if scores[top] >= max(2, second + 2):
        return Intent(top.upper()), active
    if second >= 1 and len(active) == 2:
        return Intent.MIXED, active
    return Intent(top.upper()), active


def extract_params(text: str, *, today: date | None = None) -> ExtractedParams:
    params = ExtractedParams()
    today = today or date.today()

    if match := ARRIVE_BY.search(text):
        parsed = parse_time_expression(match.group("t"))
        if parsed is not None:
            params.arrive_by = parsed
    if match := DEPART_AT.search(text):
        parsed = parse_time_expression(match.group("t"))
        if parsed is not None:
            params.depart_at = parsed

    lowered = text.lower()
    if "after lunch" in lowered:
        params.after_time = time(13, 30)
    elif match := re.search(r"after\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", lowered):
        parsed = parse_time_expression(match.group(1))
        if parsed is not None:
            params.after_time = parsed
    if "before lunch" in lowered:
        params.before_time = time(12, 30)
    elif match := re.search(r"before\s+my\s+.*?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", lowered):
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        meridiem = match.group(3)
        if meridiem == "pm" and hour != 12:
            hour += 12
        params.before_time = time(hour % 24, minute)
    if match := re.search(r"before\s+(?:my\s+)?(\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?))", lowered):
        parsed = parse_time_expression(match.group(1))
        if parsed is not None and params.before_time is None:
            params.before_time = parsed

    if re.search(r"\btomorrow\b", lowered):
        from datetime import timedelta

        params.target_date = date(today.year, today.month, today.day) + timedelta(days=1)
    else:
        params.target_date = today

    for phrase, feature in DESK_FEATURES.items():
        if phrase in lowered:
            params.desk_feature = feature
            break
    params.near_team = bool(NEAR_TEAM.search(lowered))

    if re.search(r"(to|at|towards)\s+(the\s+)?(bangalore|bengaluru)", lowered):
        params.destination_text = "Bangalore"

    _, domains = classify_intent(text)
    params.domains_detected = domains
    return params
