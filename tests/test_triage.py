from __future__ import annotations

import pytest
from pydantic import ValidationError

from aerial_vlm import (
    AerialCountOutput,
    BatchTriageOutput,
    BatchTriageRequest,
    IndustrialTriageOutput,
    InspectionDelta,
    RefineryInspectionInput,
    SecurityFrameInput,
    SolarThermalTelemetry,
    SolarThermalTriageOutput,
    TriageFinding,
    WorkOrderSuggestion,
    aggregate_batch,
    aggregate_solar_batch,
    compare_inspections,
    triage_counts,
    triage_refinery,
    triage_solar_thermal,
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


def test_solar_irradiance_compliance_iec_62446_3() -> None:
    valid_frame = SolarThermalTelemetry(
        asset_id="BLOCK-A01-STR-01",
        max_cell_temp_c=52.0,
        baseline_module_temp_c=48.0,
        irradiance_wm2=600.0,
    )
    valid_res = triage_solar_thermal(valid_frame)
    assert isinstance(valid_res, SolarThermalTriageOutput)
    assert valid_res.standard == "IEC TS 62446-3"
    assert valid_res.compliance_valid is True
    assert "600" in valid_res.compliance_note
    assert valid_res.severity == "CLEAR"
    assert valid_res.fault_class == "NONE"
    assert valid_res.operator_action == "LOG_ONLY"
    assert valid_res.delta_t_c == 4.0
    assert valid_res.work_order is None

    low_irradiance_hot = SolarThermalTelemetry(
        asset_id="BLOCK-A01-STR-02",
        max_cell_temp_c=64.0,
        baseline_module_temp_c=50.0,
        irradiance_wm2=480.0,
    )
    invalid_res = triage_solar_thermal(low_irradiance_hot)
    assert invalid_res.compliance_valid is False
    assert "600 W/m²" in invalid_res.compliance_note
    assert invalid_res.fault_class == "HOT_CELL"
    assert invalid_res.severity == "ADVISORY"
    assert any(f.category == "irradiance_compliance" for f in invalid_res.findings)
    assert invalid_res.work_order is not None
    assert "600 W/m²" in invalid_res.work_order.summary


def test_solar_uniform_dust_soiling_vs_hot_cell_and_bypass_diode() -> None:
    soiled = SolarThermalTelemetry(
        asset_id="BLOCK-B04-STR-10",
        max_cell_temp_c=53.0,
        baseline_module_temp_c=48.0,
        irradiance_wm2=820.0,
        soiling_index=0.62,
    )
    soil_res = triage_solar_thermal(soiled)
    assert soil_res.compliance_valid is True
    assert soil_res.fault_class == "PANEL_SOILING"
    assert soil_res.severity == "ADVISORY"
    assert soil_res.operator_action == "SCHEDULE_CLEANING"
    assert soil_res.delta_t_c == 5.0
    assert soil_res.work_order is not None
    assert soil_res.work_order.defect_code == "PANEL_SOILING"
    assert soil_res.work_order.priority == "LOW"
    assert soil_res.work_order.iec_class is None

    hot_cell = SolarThermalTelemetry(
        asset_id="BLOCK-B04-STR-11",
        max_cell_temp_c=63.5,
        baseline_module_temp_c=49.0,
        irradiance_wm2=810.0,
        soiling_index=0.55,
    )
    hot_res = triage_solar_thermal(hot_cell, target_cmms="MAXIMO")
    assert hot_res.fault_class == "HOT_CELL"
    assert hot_res.severity == "ADVISORY"
    assert hot_res.operator_action == "CREATE_CMMS_WORK_ORDER"
    assert hot_res.delta_t_c == 14.5
    assert hot_res.work_order is not None
    assert hot_res.work_order.iec_class == "IEC-62446-3-Class-2"
    assert hot_res.work_order.priority == "MEDIUM"
    assert hot_res.work_order.target_cmms == "MAXIMO"

    bypass_diode = SolarThermalTelemetry(
        asset_id="BLOCK-B04-STR-12",
        max_cell_temp_c=74.0,
        baseline_module_temp_c=50.0,
        irradiance_wm2=850.0,
    )
    diode_res = triage_solar_thermal(bypass_diode)
    assert diode_res.fault_class == "BYPASS_DIODE_FAULT"
    assert diode_res.severity == "CRITICAL"
    assert diode_res.operator_action == "CREATE_CMMS_WORK_ORDER"
    assert diode_res.delta_t_c == 24.0
    assert diode_res.work_order is not None
    assert diode_res.work_order.iec_class == "IEC-62446-3-Class-3"
    assert diode_res.work_order.priority == "HIGH"
    assert diode_res.work_order.target_cmms == "SAP_PM"


def test_solar_electrical_and_fire_risk_fault_hierarchy() -> None:
    string_drop = triage_solar_thermal(
        SolarThermalTelemetry(
            asset_id="BLOCK-C02-STR-04",
            max_cell_temp_c=55.0,
            baseline_module_temp_c=50.0,
            string_voltage_drop_pct=28.5,
        )
    )
    assert string_drop.fault_class == "STRING_DROPOUT"
    assert string_drop.severity == "CRITICAL"
    assert string_drop.operator_action == "ISOLATE_AND_DISPATCH_CREW"
    assert string_drop.work_order is not None
    assert string_drop.work_order.priority == "HIGH"

    combiner_fire = triage_solar_thermal(
        SolarThermalTelemetry(
            asset_id="BLOCK-C02-CB-01",
            max_cell_temp_c=65.0,
            baseline_module_temp_c=50.0,
            combiner_box_temp_c=78.0,
            string_voltage_drop_pct=25.0,
        )
    )
    assert combiner_fire.fault_class == "COMBINER_BOX_OVERHEAT"
    assert combiner_fire.severity == "CRITICAL"
    assert combiner_fire.operator_action == "ISOLATE_AND_DISPATCH_CREW"
    assert combiner_fire.work_order is not None
    assert combiner_fire.work_order.priority == "URGENT"
    assert "fire" in combiner_fire.headline.lower()

    inverter_down = triage_solar_thermal(
        SolarThermalTelemetry(
            asset_id="INV-07",
            max_cell_temp_c=50.0,
            baseline_module_temp_c=48.0,
            combiner_box_temp_c=80.0,
            inverter_offline=True,
        )
    )
    assert inverter_down.fault_class == "INVERTER_OFFLINE"
    assert inverter_down.severity == "CRITICAL"
    assert inverter_down.operator_action == "ISOLATE_AND_DISPATCH_CREW"
    assert inverter_down.work_order is not None
    assert inverter_down.work_order.priority == "URGENT"
    assert inverter_down.work_order.defect_code == "INVERTER_OFFLINE"


def test_refinery_triage_flare_leak_intrusion_and_clear() -> None:
    clear_res = triage_refinery(
        RefineryInspectionInput(
            asset_id="FLARE-NORTH-01",
            flare_temp_c=395.0,
            flare_baseline_c=380.0,
        )
    )
    assert clear_res.severity == "CLEAR"
    assert clear_res.operator_action == "LOG_ONLY"
    assert clear_res.findings == []
    assert clear_res.work_order is None

    flare_crit = triage_refinery(
        RefineryInspectionInput(
            asset_id="FLARE-NORTH-01",
            flare_temp_c=510.0,
            flare_baseline_c=380.0,
        )
    )
    assert flare_crit.severity == "CRITICAL"
    assert flare_crit.operator_action == "ISOLATE_AND_DISPATCH_CREW"
    assert [f.category for f in flare_crit.findings] == ["flare_overheat"]
    assert flare_crit.work_order is not None
    assert flare_crit.work_order.defect_code == "FLARE_OVERHEAT"
    assert flare_crit.work_order.priority == "URGENT"
    assert flare_crit.work_order.target_cmms == "SERVICENOW"

    leak_and_intrusion = triage_refinery(
        RefineryInspectionInput(
            asset_id="TANK-FARM-04",
            containment_sheen_detected=True,
            perimeter_people_count=2,
        ),
        target_cmms="MAXIMO",
    )
    assert leak_and_intrusion.severity == "CRITICAL"
    assert leak_and_intrusion.operator_action == "ISOLATE_AND_DISPATCH_CREW"
    assert {f.category for f in leak_and_intrusion.findings} == {
        "containment_leak",
        "restricted_intrusion",
    }
    assert leak_and_intrusion.counts.people_count == 2
    assert leak_and_intrusion.work_order is not None
    assert leak_and_intrusion.work_order.defect_code == "CONTAINMENT_LEAK"
    assert leak_and_intrusion.work_order.priority == "URGENT"
    assert leak_and_intrusion.work_order.target_cmms == "MAXIMO"

    intrusion_only = triage_refinery(
        RefineryInspectionInput(
            asset_id="GATE-REFINERY-EAST",
            perimeter_people_count=1,
        )
    )
    assert intrusion_only.severity == "CRITICAL"
    assert intrusion_only.operator_action == "DISPATCH_SECURITY"
    assert intrusion_only.work_order is not None
    assert intrusion_only.work_order.defect_code == "RESTRICTED_INTRUSION"
    assert intrusion_only.work_order.priority == "HIGH"


def test_batch_solar_deduplication_across_50_frames() -> None:
    frames: list[SolarThermalTelemetry] = []
    # 30 clear compliant frames
    for idx in range(30):
        frames.append(
            SolarThermalTelemetry(
                asset_id=f"BLOCK-A-STR-{idx:02d}",
                max_cell_temp_c=49.0,
                baseline_module_temp_c=46.0,
                irradiance_wm2=780.0,
                frame_id=f"f-clear-{idx}",
            )
        )
    # 5 duplicate frames of the same hot cell asset
    for idx in range(5):
        frames.append(
            SolarThermalTelemetry(
                asset_id="BLOCK-B-STR-07",
                max_cell_temp_c=61.0,
                baseline_module_temp_c=48.0,
                irradiance_wm2=760.0,
                frame_id=f"f-hot-{idx}",
            )
        )
    # 5 duplicate frames of the same bypass diode fault (2 with low irradiance)
    for idx in range(5):
        frames.append(
            SolarThermalTelemetry(
                asset_id="BLOCK-B-STR-12",
                max_cell_temp_c=74.0,
                baseline_module_temp_c=50.0,
                irradiance_wm2=520.0 if idx < 2 else 800.0,
                frame_id=f"f-diode-{idx}",
            )
        )
    # 5 duplicate frames of combiner box fire risk
    for idx in range(5):
        frames.append(
            SolarThermalTelemetry(
                asset_id="BLOCK-C-CB-02",
                max_cell_temp_c=54.0,
                baseline_module_temp_c=48.0,
                combiner_box_temp_c=82.0,
                irradiance_wm2=810.0,
                frame_id=f"f-cb-{idx}",
            )
        )
    # 5 duplicate frames of uniform dust soiling
    for idx in range(5):
        frames.append(
            SolarThermalTelemetry(
                asset_id="BLOCK-D-STR-01",
                max_cell_temp_c=51.0,
                baseline_module_temp_c=47.0,
                soiling_index=0.58,
                irradiance_wm2=790.0,
                frame_id=f"f-soil-{idx}",
            )
        )

    assert len(frames) == 50
    report = aggregate_solar_batch(frames, target_cmms="SAP_PM")
    assert isinstance(report, BatchTriageOutput)
    assert report.total_frames == 50
    assert report.valid_compliance_frames == 48
    assert report.critical_count == 10
    assert report.advisory_count == 10
    assert report.clear_count == 30
    assert report.overall_severity == "CRITICAL"
    assert len(report.frame_results) == 50
    # 20 defective frames across 4 unique (asset_tag, defect_code) pairs -> 4 deduplicated work orders
    assert len(report.deduplicated_work_orders) == 4
    # Sorted by descending priority: URGENT -> HIGH -> MEDIUM -> LOW
    assert [wo.priority for wo in report.deduplicated_work_orders] == [
        "URGENT",
        "HIGH",
        "MEDIUM",
        "LOW",
    ]
    assert [wo.defect_code for wo in report.deduplicated_work_orders] == [
        "COMBINER_BOX_OVERHEAT",
        "BYPASS_DIODE_FAULT",
        "HOT_CELL",
        "PANEL_SOILING",
    ]


def test_batch_deduplication_keeps_highest_priority_for_same_asset_and_defect() -> None:
    req = BatchTriageRequest(
        refinery_frames=[
            RefineryInspectionInput(
                asset_id="FLARE-01",
                flare_temp_c=440.0,  # +60C -> MEDIUM advisory
                flare_baseline_c=380.0,
            ),
            RefineryInspectionInput(
                asset_id="FLARE-01",
                flare_temp_c=505.0,  # +125C -> URGENT critical
                flare_baseline_c=380.0,
            ),
        ],
        security_frames=[
            SecurityFrameInput(
                asset_id="NORTH-FENCE",
                zone_type="restricted_perimeter",
                counts=_counts(people=2),
            ),
            SecurityFrameInput(
                asset_id="NORTH-FENCE",
                zone_type="restricted_perimeter",
                counts=_counts(people=3),
            ),
        ],
    )
    report = aggregate_batch(req)
    assert report.total_frames == 4
    assert report.critical_count == 3
    assert report.advisory_count == 1
    assert len(report.deduplicated_work_orders) == 2

    flare_wo = next(wo for wo in report.deduplicated_work_orders if wo.asset_tag == "FLARE-01")
    assert flare_wo.defect_code == "FLARE_OVERHEAT"
    assert flare_wo.priority == "URGENT"
    assert flare_wo.target_cmms == "SERVICENOW"

    sec_wo = next(wo for wo in report.deduplicated_work_orders if wo.asset_tag == "NORTH-FENCE")
    assert sec_wo.defect_code == "PERIMETER_INTRUSION"
    assert sec_wo.priority == "URGENT"
    assert sec_wo.target_cmms == "SECURITY_VMS"


def test_v2_models_strict_validation() -> None:
    with pytest.raises(ValidationError):
        SolarThermalTelemetry(
            asset_id="A1",
            max_cell_temp_c=60.0,
            baseline_module_temp_c=50.0,
            soiling_index=1.5,
        )

    with pytest.raises(ValidationError):
        WorkOrderSuggestion(
            asset_tag="A1",
            defect_code="HOT_CELL",
            priority="MEDIUM",
            target_cmms="SAP_PM",
            summary="Check cell",
            recommended_crew="Crew A",
            unknown_field="nope",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        BatchTriageRequest()


def test_solar_low_irradiance_clear_frame_and_empty_batch_edge_cases() -> None:
    clear_low_irr = triage_solar_thermal(
        SolarThermalTelemetry(
            asset_id="BLOCK-E01-STR-01",
            max_cell_temp_c=48.0,
            baseline_module_temp_c=45.0,
            irradiance_wm2=450.0,
        )
    )
    assert clear_low_irr.compliance_valid is False
    assert "600 W/m²" in clear_low_irr.compliance_note
    assert clear_low_irr.fault_class == "NONE"
    assert clear_low_irr.severity == "CLEAR"
    assert clear_low_irr.operator_action == "LOG_ONLY"
    assert clear_low_irr.findings == []
    assert clear_low_irr.work_order is None

    empty_report = aggregate_solar_batch([])
    assert empty_report.total_frames == 0
    assert empty_report.valid_compliance_frames == 0
    assert empty_report.overall_severity == "CLEAR"
    assert empty_report.deduplicated_work_orders == []

    noncompliant_clear_batch = aggregate_solar_batch(
        [
            SolarThermalTelemetry(
                asset_id="BLOCK-E01-STR-01",
                max_cell_temp_c=48.0,
                baseline_module_temp_c=45.0,
                irradiance_wm2=450.0,
            )
        ]
    )
    assert noncompliant_clear_batch.overall_severity == "CLEAR"
    assert noncompliant_clear_batch.valid_compliance_frames == 0
    assert "600 W/m²" in noncompliant_clear_batch.top_headline


def test_triage_counts_populates_work_order_on_critical_and_leaves_none_otherwise() -> None:
    crit = triage_counts(
        _counts(people=2, vehicles=1),
        zone_type="restricted_perimeter",
        asset_id="NORTH-FENCE-03",
        target_cmms="SERVICENOW",
        frame_id="sec-003",
    )
    assert crit.severity == "CRITICAL"
    assert crit.work_order is not None
    assert crit.work_order.asset_tag == "NORTH-FENCE-03"
    assert crit.work_order.defect_code == "PERIMETER_INTRUSION"
    assert crit.work_order.priority == "URGENT"
    assert crit.work_order.target_cmms == "SERVICENOW"
    assert crit.work_order.frame_id == "sec-003"
    assert crit.work_orders == [crit.work_order]

    # Default asset_tag falls back to uppercase zone_type when asset_id is omitted.
    default_crit = triage_counts(_counts(people=1), zone_type="tank_farm")
    assert default_crit.work_order is not None
    assert default_crit.work_order.asset_tag == "TANK_FARM"
    assert default_crit.work_order.target_cmms == "SECURITY_VMS"
    assert default_crit.work_orders == [default_crit.work_order]

    advisory = triage_counts(_counts(people=0, vehicles=2), zone_type="restricted_perimeter")
    assert advisory.severity == "ADVISORY"
    assert advisory.work_order is None
    assert advisory.work_orders == []

    clear = triage_counts(_counts(), zone_type="restricted_perimeter")
    assert clear.severity == "CLEAR"
    assert clear.work_order is None
    assert clear.work_orders == []


def test_maritime_port_zones_berth_quay_and_container_yard() -> None:
    # Berth/quay: strict ISPS restricted waterside apron.
    berth_clear = triage_counts(_counts(), zone_type="berth_quay")
    assert berth_clear.severity == "CLEAR"
    assert berth_clear.operator_action == "LOG_ONLY"
    assert berth_clear.work_order is None

    berth_vehicle = triage_counts(_counts(vehicles=1), zone_type="berth_quay")
    assert berth_vehicle.severity == "ADVISORY"
    assert berth_vehicle.operator_action == "VERIFY_FEED"
    assert [f.category for f in berth_vehicle.findings] == ["vehicle_activity"]
    assert berth_vehicle.work_order is None

    berth_intrusion = triage_counts(
        _counts(people=1, vehicles=1),
        zone_type="berth_quay",
        asset_id="BERTH-04-APRON",
    )
    assert berth_intrusion.severity == "CRITICAL"
    assert berth_intrusion.operator_action == "DISPATCH_SECURITY"
    assert [f.category for f in berth_intrusion.findings] == [
        "perimeter_intrusion",
        "vehicle_activity",
    ]
    assert berth_intrusion.work_order is not None
    assert berth_intrusion.work_order.asset_tag == "BERTH-04-APRON"
    assert berth_intrusion.work_order.priority == "URGENT"
    assert berth_intrusion.work_order.recommended_crew == "Port Security Rapid Response"
    assert berth_intrusion.work_orders == [berth_intrusion.work_order]

    # Container yard: operational terminal with drayage traffic.
    yard_clear = triage_counts(_counts(people=0, vehicles=5), zone_type="container_yard")
    assert yard_clear.severity == "CLEAR"
    assert yard_clear.operator_action == "LOG_ONLY"
    assert yard_clear.work_order is None

    yard_congestion = triage_counts(_counts(people=0, vehicles=8), zone_type="container_yard")
    assert yard_congestion.severity == "ADVISORY"
    assert [f.category for f in yard_congestion.findings] == ["vehicle_activity"]
    assert yard_congestion.work_order is None

    yard_day_ped = triage_counts(
        _counts(people=2, vehicles=2, lighting="bright"),
        zone_type="container_yard",
    )
    assert yard_day_ped.severity == "ADVISORY"
    assert yard_day_ped.operator_action == "VERIFY_FEED"
    assert [f.category for f in yard_day_ped.findings] == ["perimeter_intrusion"]
    assert yard_day_ped.work_order is None

    yard_crowd_ped = triage_counts(
        _counts(people=3, vehicles=1, lighting="bright"),
        zone_type="container_yard",
    )
    assert yard_crowd_ped.severity == "CRITICAL"
    assert yard_crowd_ped.operator_action == "DISPATCH_SECURITY"
    assert yard_crowd_ped.work_order is not None
    assert yard_crowd_ped.work_order.asset_tag == "CONTAINER_YARD"
    assert yard_crowd_ped.work_order.recommended_crew == "Port Security Rapid Response"

    yard_night_ped = triage_counts(
        _counts(people=1, vehicles=0, lighting="darker"),
        zone_type="container_yard",
    )
    assert yard_night_ped.severity == "CRITICAL"
    assert yard_night_ped.operator_action == "DISPATCH_SECURITY"
    assert {f.category for f in yard_night_ped.findings} == {
        "perimeter_intrusion",
        "low_visibility",
    }
    assert yard_night_ped.work_order is not None
    assert len(yard_night_ped.work_orders) == 1


def test_cooccurring_hazards_preserved_in_work_orders_and_batches() -> None:
    # Solar: combiner box overheat + string dropout + hot cell + soiling under low irradiance.
    solar_multi = triage_solar_thermal(
        SolarThermalTelemetry(
            asset_id="BLOCK-C05-CB-01",
            max_cell_temp_c=64.0,
            baseline_module_temp_c=50.0,
            combiner_box_temp_c=81.0,
            string_voltage_drop_pct=30.0,
            soiling_index=0.60,
            irradiance_wm2=510.0,
            frame_id="wp-solar-99",
            lat=25.1972,
            lon=55.2744,
        ),
        target_cmms="MAXIMO",
    )
    assert solar_multi.compliance_valid is False
    assert solar_multi.fault_class == "COMBINER_BOX_OVERHEAT"
    assert solar_multi.work_order is not None
    assert solar_multi.work_order.defect_code == "COMBINER_BOX_OVERHEAT"
    assert [wo.defect_code for wo in solar_multi.work_orders] == [
        "COMBINER_BOX_OVERHEAT",
        "STRING_DROPOUT",
        "HOT_CELL",
        "PANEL_SOILING",
    ]
    assert [wo.priority for wo in solar_multi.work_orders] == [
        "URGENT",
        "HIGH",
        "MEDIUM",
        "LOW",
    ]
    assert solar_multi.frame_id == "wp-solar-99"
    assert solar_multi.lat == 25.1972
    assert solar_multi.lon == 55.2744
    for wo in solar_multi.work_orders:
        assert wo.target_cmms == "MAXIMO"
        assert wo.frame_id == "wp-solar-99"
        assert wo.lat == 25.1972
        assert wo.lon == 55.2744
        assert "600 W/m²" in wo.summary

    # Refinery: flare advisory (MEDIUM) + containment leak (URGENT) + intrusion (HIGH).
    ref_multi = triage_refinery(
        RefineryInspectionInput(
            asset_id="UNIT-07",
            flare_temp_c=445.0,
            flare_baseline_c=380.0,
            containment_sheen_detected=True,
            perimeter_people_count=2,
            frame_id="ref-77",
        )
    )
    assert ref_multi.work_order is not None
    assert ref_multi.work_order.defect_code == "CONTAINMENT_LEAK"
    assert [wo.defect_code for wo in ref_multi.work_orders] == [
        "CONTAINMENT_LEAK",
        "RESTRICTED_INTRUSION",
        "FLARE_OVERHEAT",
    ]
    assert [wo.priority for wo in ref_multi.work_orders] == ["URGENT", "HIGH", "MEDIUM"]
    assert all(wo.frame_id == "ref-77" for wo in ref_multi.work_orders)

    # Batch aggregation must preserve secondary co-occurring hazards instead of dropping them.
    batch = aggregate_batch(
        BatchTriageRequest(
            solar_frames=[
                SolarThermalTelemetry(
                    asset_id="BLOCK-C05-CB-01",
                    max_cell_temp_c=52.0,
                    baseline_module_temp_c=48.0,
                    combiner_box_temp_c=80.0,
                    string_voltage_drop_pct=25.0,
                    frame_id="wp-1",
                    lat=25.1,
                    lon=55.2,
                )
            ],
            refinery_frames=[
                RefineryInspectionInput(
                    asset_id="TANK-04",
                    containment_sheen_detected=True,
                    perimeter_people_count=1,
                    frame_id="ref-1",
                )
            ],
            security_frames=[
                SecurityFrameInput(
                    asset_id="BERTH-02",
                    zone_type="berth_quay",
                    counts=_counts(people=1),
                    frame_id="sec-1",
                )
            ],
        )
    )
    defect_pairs = {(wo.asset_tag, wo.defect_code) for wo in batch.deduplicated_work_orders}
    assert defect_pairs == {
        ("BLOCK-C05-CB-01", "COMBINER_BOX_OVERHEAT"),
        ("BLOCK-C05-CB-01", "STRING_DROPOUT"),
        ("TANK-04", "CONTAINMENT_LEAK"),
        ("TANK-04", "RESTRICTED_INTRUSION"),
        ("BERTH-02", "PERIMETER_INTRUSION"),
    }


def test_solar_provenance_none_when_omitted() -> None:
    res = triage_solar_thermal(
        SolarThermalTelemetry(
            asset_id="BLOCK-Z01",
            max_cell_temp_c=72.0,
            baseline_module_temp_c=50.0,
        )
    )
    assert res.frame_id is None
    assert res.lat is None
    assert res.lon is None
    assert res.work_order is not None
    assert res.work_order.frame_id is None
    assert res.work_order.lat is None
    assert res.work_order.lon is None
