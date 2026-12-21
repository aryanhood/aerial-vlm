from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from aerial_vlm.schema import AerialCountOutput

IncidentSeverity = Literal["CLEAR", "ADVISORY", "CRITICAL"]
TriageCategory = Literal[
    "perimeter_intrusion",
    "vehicle_activity",
    "crowd_density",
    "low_visibility",
    "site_change",
]
ZoneType = Literal["restricted_perimeter", "tank_farm", "gate_access", "general_yard"]
OperatorAction = Literal["LOG_ONLY", "VERIFY_FEED", "DISPATCH_SECURITY"]

VALID_ZONE_TYPES: tuple[str, ...] = get_args(ZoneType)

_ZONE_LABELS: dict[ZoneType, str] = {
    "restricted_perimeter": "restricted perimeter",
    "tank_farm": "tank farm",
    "gate_access": "gate access zone",
    "general_yard": "general yard",
}

_SEVERITY_RANK: dict[IncidentSeverity, int] = {
    "CLEAR": 0,
    "ADVISORY": 1,
    "CRITICAL": 2,
}

_ACTION_BY_SEVERITY: dict[IncidentSeverity, OperatorAction] = {
    "CLEAR": "LOG_ONLY",
    "ADVISORY": "VERIFY_FEED",
    "CRITICAL": "DISPATCH_SECURITY",
}

GATE_ACCESS_PEOPLE_ADVISORY = 5
GATE_ACCESS_VEHICLE_ADVISORY = 6
GENERAL_YARD_PEOPLE_ADVISORY = 8
GENERAL_YARD_VEHICLE_ADVISORY = 10
DENSE_SCENE_COUNT_THRESHOLD = 25


class TriageFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: TriageCategory
    severity: IncidentSeverity
    summary: str
    metric_value: int | float | None = None


class IndustrialTriageOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: IncidentSeverity
    headline: str
    operator_action: OperatorAction
    findings: list[TriageFinding]
    counts: AerialCountOutput
    change_summary: str | None = None
    limitations_note: str


class InspectionDelta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    people_delta: int
    vehicle_delta: int
    two_wheeler_delta: int
    total_delta: int
    lighting_changed: bool
    significant_change: bool
    summary: str


def _plural(count: int, singular: str, plural: str) -> str:
    word = singular if abs(count) == 1 else plural
    return f"{count} {word}"


def _signed_plural(delta: int, singular: str, plural: str) -> str:
    word = singular if abs(delta) == 1 else plural
    return f"{delta:+d} {word}"


def _join_english(parts: list[str]) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"


def _vehicle_breakdown(counts: AerialCountOutput) -> str:
    parts: list[str] = []
    if counts.vehicle_count > 0:
        parts.append(_plural(counts.vehicle_count, "vehicle", "vehicles"))
    if counts.two_wheeler_count > 0:
        parts.append(_plural(counts.two_wheeler_count, "two-wheeler", "two-wheelers"))
    return _join_english(parts)


def compare_inspections(
    baseline: AerialCountOutput,
    current: AerialCountOutput,
) -> InspectionDelta:
    """Compare a current aerial inspection against a prior patrol baseline."""
    people_delta = current.people_count - baseline.people_count
    vehicle_delta = current.vehicle_count - baseline.vehicle_count
    two_wheeler_delta = current.two_wheeler_count - baseline.two_wheeler_count
    total_delta = current.total_objects - baseline.total_objects
    lighting_changed = current.lighting != baseline.lighting

    count_parts: list[str] = []
    if people_delta != 0:
        count_parts.append(_signed_plural(people_delta, "person", "people"))
    if vehicle_delta != 0:
        count_parts.append(_signed_plural(vehicle_delta, "vehicle", "vehicles"))
    if two_wheeler_delta != 0:
        count_parts.append(_signed_plural(two_wheeler_delta, "two-wheeler", "two-wheelers"))
    if not count_parts and total_delta != 0:
        count_parts.append(_signed_plural(total_delta, "total object", "total objects"))

    significant_change = bool(count_parts) or lighting_changed

    if count_parts and lighting_changed:
        summary = (
            f"{_join_english(count_parts)} compared to previous patrol; "
            f"lighting shifted from {baseline.lighting} to {current.lighting}."
        )
    elif count_parts:
        summary = f"{_join_english(count_parts)} compared to previous patrol."
    elif lighting_changed:
        summary = (
            f"Lighting shifted from {baseline.lighting} to {current.lighting} "
            "since previous patrol with no object count change."
        )
    else:
        summary = "No significant change since previous patrol."

    return InspectionDelta(
        people_delta=people_delta,
        vehicle_delta=vehicle_delta,
        two_wheeler_delta=two_wheeler_delta,
        total_delta=total_delta,
        lighting_changed=lighting_changed,
        significant_change=significant_change,
        summary=summary,
    )


def _build_limitations_note(counts: AerialCountOutput) -> str:
    notes = [
        "Optical VLM triage performs best on sparse scenes (VisDrone sparse MAE 1.67-2.78) "
        "but systematically undercounts dense crowds and cannot verify authorization; "
        "confirm alerts against live EO or thermal feeds."
    ]
    if counts.lighting == "darker":
        notes.append(
            "Low-light conditions increase optical counting error; prioritize thermal check."
        )
    elif counts.lighting == "uncertain":
        notes.append(
            "Scene lighting was classified as uncertain; verify optical exposure on live feed."
        )
    if counts.total_objects >= DENSE_SCENE_COUNT_THRESHOLD:
        notes.append("High object density detected; absolute counts may be underestimated.")
    return " ".join(notes)


def triage_counts(
    counts: AerialCountOutput,
    zone_type: ZoneType = "restricted_perimeter",
    baseline: AerialCountOutput | None = None,
) -> IndustrialTriageOutput:
    """Convert structured aerial counts into an industrial incident triage decision."""
    if zone_type not in _ZONE_LABELS:
        allowed = ", ".join(VALID_ZONE_TYPES)
        raise ValueError(f"Unsupported zone_type {zone_type!r}. Expected one of: {allowed}.")

    zone_label = _ZONE_LABELS[zone_type]
    findings: list[TriageFinding] = []
    combined_vehicles = counts.vehicle_count + counts.two_wheeler_count

    if zone_type in ("restricted_perimeter", "tank_farm"):
        if counts.people_count >= 1:
            findings.append(
                TriageFinding(
                    category="perimeter_intrusion",
                    severity="CRITICAL",
                    summary=(
                        f"{_plural(counts.people_count, 'person', 'people')} detected inside "
                        f"{zone_label} — verify live feed and dispatch security."
                    ),
                    metric_value=counts.people_count,
                )
            )
        if combined_vehicles >= 1:
            findings.append(
                TriageFinding(
                    category="vehicle_activity",
                    severity="ADVISORY",
                    summary=(
                        f"{_vehicle_breakdown(counts)} detected inside {zone_label} "
                        "— verify authorization on live feed."
                    ),
                    metric_value=combined_vehicles,
                )
            )
    elif zone_type == "gate_access":
        if counts.people_count >= GATE_ACCESS_PEOPLE_ADVISORY:
            findings.append(
                TriageFinding(
                    category="crowd_density",
                    severity="ADVISORY",
                    summary=(
                        f"Elevated personnel activity ({_plural(counts.people_count, 'person', 'people')}) "
                        f"at {zone_label} — verify live feed for queuing or gathering."
                    ),
                    metric_value=counts.people_count,
                )
            )
        if combined_vehicles >= GATE_ACCESS_VEHICLE_ADVISORY:
            findings.append(
                TriageFinding(
                    category="vehicle_activity",
                    severity="ADVISORY",
                    summary=(
                        f"Elevated vehicle buildup ({_vehicle_breakdown(counts)}) "
                        f"at {zone_label} — verify live feed for congestion."
                    ),
                    metric_value=combined_vehicles,
                )
            )
    elif zone_type == "general_yard":
        if counts.people_count >= GENERAL_YARD_PEOPLE_ADVISORY:
            findings.append(
                TriageFinding(
                    category="crowd_density",
                    severity="ADVISORY",
                    summary=(
                        f"Elevated crowd density ({_plural(counts.people_count, 'person', 'people')}) "
                        f"in {zone_label} — verify live feed for unplanned gathering."
                    ),
                    metric_value=counts.people_count,
                )
            )
        if combined_vehicles >= GENERAL_YARD_VEHICLE_ADVISORY:
            findings.append(
                TriageFinding(
                    category="vehicle_activity",
                    severity="ADVISORY",
                    summary=(
                        f"Elevated vehicle activity ({_vehicle_breakdown(counts)}) "
                        f"in {zone_label} — verify live feed."
                    ),
                    metric_value=combined_vehicles,
                )
            )

    if counts.lighting == "darker":
        findings.append(
            TriageFinding(
                category="low_visibility",
                severity="ADVISORY",
                summary=(
                    "Low-light conditions reduce optical visibility "
                    "— verify scene with thermal or EO sensor feed."
                ),
                metric_value=None,
            )
        )

    change_summary: str | None = None
    if baseline is not None:
        delta = compare_inspections(baseline, counts)
        change_summary = delta.summary
        if delta.significant_change:
            findings.append(
                TriageFinding(
                    category="site_change",
                    severity="ADVISORY",
                    summary=delta.summary,
                    metric_value=delta.total_delta,
                )
            )

    severity: IncidentSeverity = "CLEAR"
    for finding in findings:
        if _SEVERITY_RANK[finding.severity] > _SEVERITY_RANK[severity]:
            severity = finding.severity

    operator_action = _ACTION_BY_SEVERITY[severity]

    if severity == "CRITICAL":
        headline = (
            f"Security dispatch recommended for {zone_label}: "
            f"{_plural(counts.people_count, 'person', 'people')} detected."
        )
    elif severity == "ADVISORY":
        if len(findings) == 1:
            headline = findings[0].summary
        else:
            headline = f"{len(findings)} advisories flagged in {zone_label} — verify live feed."
    else:
        headline = f"No anomalies detected in {zone_label}; routine patrol clear."

    return IndustrialTriageOutput(
        severity=severity,
        headline=headline,
        operator_action=operator_action,
        findings=findings,
        counts=counts,
        change_summary=change_summary,
        limitations_note=_build_limitations_note(counts),
    )
