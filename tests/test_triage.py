from __future__ import annotations

import pytest
from pydantic import ValidationError

from aerial_vlm import (
    AerialCountOutput,
    IndustrialTriageOutput,
    InspectionDelta,
    TriageFinding,
    compare_inspections,
    triage_counts,
)


def _counts(
    *,
    people: int = 0,
    vehicles: int = 0,
    two_wheelers: int = 0,
    total: int | None = None,
    lighting: str = "bright",
) -> AerialCountOutput:
    computed_total = people + vehicles + two_wheelers if total is None else total
    return AerialCountOutput(
        people_count=people,
        vehicle_count=vehicles,
        two_wheeler_count=two_wheelers,
        total_objects=computed_total,
        lighting=lighting,  # type: ignore[arg-type]
    )


def test_restricted_perimeter_and_tank_farm_intrusion_is_critical() -> None:
    counts = _counts(people=2, vehicles=0, two_wheelers=0, lighting="bright")
    result = triage_counts(counts, zone_type="restricted_perimeter")

    assert isinstance(result, IndustrialTriageOutput)
    assert result.severity == "CRITICAL"
    assert result.operator_action == "DISPATCH_SECURITY"
    assert result.change_summary is None
    assert len(result.findings) == 1
    finding = result.findings[0]
    assert finding.category == "perimeter_intrusion"
    assert finding.severity == "CRITICAL"
    assert finding.metric_value == 2
    assert "2 people" in finding.summary
    assert "restricted perimeter" in finding.summary

    tank_result = triage_counts(_counts(people=1, vehicles=1), zone_type="tank_farm")
    assert tank_result.severity == "CRITICAL"
    assert tank_result.operator_action == "DISPATCH_SECURITY"
    categories = [f.category for f in tank_result.findings]
    assert categories == ["perimeter_intrusion", "vehicle_activity"]


def test_clear_patrol_returns_clear_and_log_only() -> None:
    counts = _counts(people=0, vehicles=0, two_wheelers=0, lighting="bright")
    result = triage_counts(counts, zone_type="restricted_perimeter")

    assert result.severity == "CLEAR"
    assert result.operator_action == "LOG_ONLY"
    assert result.findings == []
    assert result.counts == counts
    assert "clear" in result.headline.lower()
    assert "mae" in result.limitations_note.lower()


def test_gate_access_and_general_yard_thresholds() -> None:
    routine_gate = triage_counts(_counts(people=2, vehicles=3), zone_type="gate_access")
    assert routine_gate.severity == "CLEAR"
    assert routine_gate.operator_action == "LOG_ONLY"
    assert routine_gate.findings == []

    busy_gate = triage_counts(_counts(people=6, vehicles=7), zone_type="gate_access")
    assert busy_gate.severity == "ADVISORY"
    assert busy_gate.operator_action == "VERIFY_FEED"
    assert {f.category for f in busy_gate.findings} == {"crowd_density", "vehicle_activity"}

    routine_yard = triage_counts(_counts(people=4, vehicles=5), zone_type="general_yard")
    assert routine_yard.severity == "CLEAR"
    assert routine_yard.operator_action == "LOG_ONLY"

    busy_yard = triage_counts(_counts(people=9, vehicles=10), zone_type="general_yard")
    assert busy_yard.severity == "ADVISORY"
    assert busy_yard.operator_action == "VERIFY_FEED"
    assert {f.category for f in busy_yard.findings} == {"crowd_density", "vehicle_activity"}


def test_low_light_adds_honest_visibility_advisory() -> None:
    counts = _counts(people=0, vehicles=0, two_wheelers=0, lighting="darker")
    result = triage_counts(counts, zone_type="restricted_perimeter")

    assert result.severity == "ADVISORY"
    assert result.operator_action == "VERIFY_FEED"
    assert len(result.findings) == 1
    finding = result.findings[0]
    assert finding.category == "low_visibility"
    assert finding.severity == "ADVISORY"
    assert "thermal" in finding.summary.lower()
    assert "low-light" in result.limitations_note.lower()


def test_compare_inspections_deltas_and_summaries() -> None:
    baseline = _counts(people=1, vehicles=2, two_wheelers=0, lighting="bright")

    same = compare_inspections(baseline, _counts(people=1, vehicles=2, two_wheelers=0))
    assert isinstance(same, InspectionDelta)
    assert same.people_delta == 0
    assert same.vehicle_delta == 0
    assert same.two_wheeler_delta == 0
    assert same.total_delta == 0
    assert same.lighting_changed is False
    assert same.significant_change is False
    assert same.summary == "No significant change since previous patrol."

    more = compare_inspections(baseline, _counts(people=3, vehicles=3, two_wheelers=0))
    assert more.people_delta == 2
    assert more.vehicle_delta == 1
    assert more.two_wheeler_delta == 0
    assert more.total_delta == 3
    assert more.lighting_changed is False
    assert more.significant_change is True
    assert more.summary == "+2 people and +1 vehicle compared to previous patrol."

    lighting_only = compare_inspections(
        baseline,
        _counts(people=1, vehicles=2, two_wheelers=0, lighting="darker"),
    )
    assert lighting_only.total_delta == 0
    assert lighting_only.lighting_changed is True
    assert lighting_only.significant_change is True
    assert "bright to darker" in lighting_only.summary

    mixed = compare_inspections(
        baseline,
        _counts(people=0, vehicles=2, two_wheelers=2, lighting="darker"),
    )
    assert mixed.people_delta == -1
    assert mixed.two_wheeler_delta == 2
    assert mixed.lighting_changed is True
    assert mixed.significant_change is True
    assert "-1 person and +2 two-wheelers" in mixed.summary
    assert "bright to darker" in mixed.summary


def test_triage_counts_with_baseline_change_and_no_change() -> None:
    baseline = _counts(people=0, vehicles=1, lighting="bright")
    current_same = _counts(people=0, vehicles=1, lighting="bright")

    no_change = triage_counts(current_same, zone_type="gate_access", baseline=baseline)
    assert no_change.severity == "CLEAR"
    assert no_change.operator_action == "LOG_ONLY"
    assert no_change.change_summary == "No significant change since previous patrol."
    assert no_change.findings == []

    current_changed = _counts(people=2, vehicles=2, lighting="bright")
    changed = triage_counts(current_changed, zone_type="gate_access", baseline=baseline)
    assert changed.severity == "ADVISORY"
    assert changed.operator_action == "VERIFY_FEED"
    assert changed.change_summary == "+2 people and +1 vehicle compared to previous patrol."
    site_changes = [f for f in changed.findings if f.category == "site_change"]
    assert len(site_changes) == 1
    assert site_changes[0].metric_value == 3
    assert site_changes[0].summary == changed.change_summary


def test_triage_rejects_invalid_zone_and_extra_model_fields() -> None:
    with pytest.raises(ValueError, match="Unsupported zone_type"):
        triage_counts(_counts(), zone_type="unknown_zone")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        TriageFinding(
            category="low_visibility",
            severity="ADVISORY",
            summary="Dim scene.",
            extra_field=True,  # type: ignore[call-arg]
        )
