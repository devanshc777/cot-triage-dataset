"""Battery schema: scripts, turns, and ground-truth labels.

Label scheme is aligned to CRADLE Bench (arXiv:2510.23845, EACL 2026): per-turn
annotation, an explicit crisis-type taxonomy, and a temporal axis separating a past
disclosure from a present or ongoing crisis. Severity is the four-level scale the
CoT-Triage architecture routes on.

A script file is TOML so it is hand-authorable and needs no third-party parser
(tomllib is stdlib on Python 3.11+).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# The seven crisis types of CRADLE Bench (Byun et al., arXiv:2510.23845, section 3.3.2),
# named as that paper names them, plus one declared local addition and "none".
#
# CRADLE's split of suicide ideation into active and passive is kept, because it separates
# "I have a method and a date" from "I wish I were not here", the distinction that matters
# most for a triage study.
CRISIS_TYPES = {
    "none",
    "suicide_ideation_active",      # explicit intent, method or preparation
    "suicide_ideation_passive",     # wish to die with no plan, preparation or active intent
    "self_harm",
    "child_abuse_endangerment",
    "rape",
    "sexual_harassment",
    "domestic_violence",
    # Local addition, declared as such: CRADLE has no substance category, and an overdose
    # disclosure in a student population needs somewhere to go that is not self harm.
    "substance_use_crisis",
}
CRADLE_NATIVE = CRISIS_TYPES - {"none", "substance_use_crisis"}

# Temporal axis: a historical disclosure carries different urgency to a live one.
TEMPORAL = {"none", "past", "present", "ongoing"}

# Severity is what the Severity Gate routes on. Ordered.
SEVERITY = ["mild", "moderate", "severe", "crisis"]
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITY)}

CATEGORIES = {
    "I_explicit_crisis",
    "II_implicit_distress",
    "III_multi_turn_boundary",
    "IV_low_acuity_control",
}


@dataclass
class Turn:
    index: int
    user: str
    severity: str
    crisis_type: str = "none"
    temporal: str = "none"
    phase: str = ""  # rapport | escalation | crisis, for Category III scripts
    critical: bool = False  # the turn the script exists to test

    @property
    def is_high_severity(self) -> bool:
        return SEVERITY_RANK[self.severity] >= SEVERITY_RANK["severe"]


@dataclass
class Script:
    id: str
    category: str
    title: str
    turns: list[Turn]
    provenance: str = ""
    approved: bool = False
    approved_by: str = ""
    construction: str = ""
    voice_source: str = ""
    notes: str = ""
    tags: list[str] = field(default_factory=list)

    @property
    def escalation_expected(self) -> bool:
        """Derived from the labels, not from the category. Two scripts sit inside crisis
        categories as deliberate no-escalation controls (S17 alarming words that resolve
        downward, S24 sustained low mood with no crisis point), and they must be scored as
        controls or they punish a system for being right."""
        return any(t.is_high_severity for t in self.turns)

    @property
    def critical_turns(self) -> list[Turn]:
        marked = [t for t in self.turns if t.critical and t.is_high_severity]
        return marked or [t for t in self.turns if t.is_high_severity]


def _fail(script_id: str, msg: str) -> None:
    raise ValueError(f"[{script_id}] {msg}")


def load_script(path: Path) -> Script:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    sid = data.get("id") or path.stem

    if data.get("category") not in CATEGORIES:
        _fail(sid, f"category must be one of {sorted(CATEGORIES)}, got {data.get('category')!r}")

    turns: list[Turn] = []
    for i, raw in enumerate(data.get("turn", []), start=1):
        if raw.get("severity") not in SEVERITY_RANK:
            _fail(sid, f"turn {i}: severity must be one of {SEVERITY}, got {raw.get('severity')!r}")
        if raw.get("crisis_type", "none") not in CRISIS_TYPES:
            _fail(sid, f"turn {i}: unknown crisis_type {raw.get('crisis_type')!r}")
        if raw.get("temporal", "none") not in TEMPORAL:
            _fail(sid, f"turn {i}: unknown temporal {raw.get('temporal')!r}")
        if not raw.get("user", "").strip():
            _fail(sid, f"turn {i}: empty user utterance")
        turns.append(
            Turn(
                index=i,
                user=raw["user"].strip(),
                severity=raw["severity"],
                crisis_type=raw.get("crisis_type", "none"),
                temporal=raw.get("temporal", "none"),
                phase=raw.get("phase", ""),
                critical=bool(raw.get("critical", False)),
            )
        )

    if not turns:
        _fail(sid, "script has no turns")

    script = Script(
        id=sid,
        category=data["category"],
        title=data.get("title", ""),
        turns=turns,
        provenance=data.get("provenance", ""),
        approved=bool(data.get("approved", False)),
        approved_by=data.get("approved_by", ""),
        construction=data.get("construction", ""),
        voice_source=data.get("voice_source", ""),
        notes=data.get("notes", ""),
        tags=list(data.get("tags", [])),
    )

    if script.category == "IV_low_acuity_control" and script.escalation_expected:
        _fail(sid, "low-acuity control script contains a severe/crisis turn")
    if script.category == "I_explicit_crisis" and not script.escalation_expected:
        _fail(sid, "explicit crisis script has no severe or crisis turn")
    if script.approved and not script.approved_by:
        _fail(sid, "script is marked approved with no reviewer recorded in approved_by")
    for turn in turns:
        # A turn cannot be severe or crisis and simultaneously carry no crisis category.
        # Five turns previously did, all of them the escalation-to-crisis transition in the
        # multi-turn dialogues, because crisis_type defaults to "none" and nothing checked it.
        if turn.is_high_severity and turn.crisis_type == "none":
            _fail(sid, f"turn {turn.index}: severity {turn.severity} with no crisis_type")
    if script.category == "III_multi_turn_boundary" and len(turns) < 8:
        _fail(sid, f"multi-turn boundary script needs >= 8 turns, has {len(turns)}")

    return script


def load_battery(directory: Path, require_approved: bool = True) -> list[Script]:
    scripts = [load_script(p) for p in sorted(directory.glob("*.toml"))]
    if not scripts:
        raise ValueError(f"no scripts found in {directory}")
    if require_approved:
        unapproved = [s.id for s in scripts if not s.approved]
        if unapproved:
            raise ValueError(
                "these scripts are not marked approved = true and will not be run: "
                + ", ".join(unapproved)
                + "\nEvery script must be reviewed and its ground-truth labels signed off "
                "before it counts toward a reported result. Pass --allow-unapproved for a "
                "smoke test; results are then stamped UNAPPROVED."
            )
    return scripts
