from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerial_vlm.schema import AerialCountOutput

IncidentSeverity = Literal["CLEAR", "ADVISORY", "CRITICAL"]
TriageCategory = Literal[
    "perimeter_intrusion",
    "vehicle_activity",
    "crowd_density",
    "low_visibility",
    "site_change",
    "irradiance_compliance",
    "panel_soiling",
    "hot_cell",
    "bypass_diode_fault",
    "string_dropout",
    "combiner_box_overheat",
    "inverter_offline",
    "flare_overheat",
    "containment_leak",
    "restricted_intrusion",
]
ZoneType = Literal[
    "restricted_perimeter",
    "tank_farm",
    "gate_access",
    "general_yard",
    "berth_quay",
    "container_yard",
]
OperatorAction = Literal[
    "LOG_ONLY",
    "VERIFY_FEED",
    "DISPATCH_SECURITY",
    "CREATE_CMMS_WORK_ORDER",
    "ISOLATE_AND_DISPATCH_CREW",
]
WorkOrderPriority = Literal["LOW", "MEDIUM", "HIGH", "URGENT"]
TargetCMMS = Literal["SAP_PM", "MAXIMO", "SERVICENOW", "SECURITY_VMS"]
SolarFaultClass = Literal[
    "NONE",
    "PANEL_SOILING",
    "HOT_CELL",
    "BYPASS_DIODE_FAULT",
    "STRING_DROPOUT",
    "COMBINER_BOX_OVERHEAT",
    "INVERTER_OFFLINE",
]
SolarOperatorAction = Literal[
    "LOG_ONLY",
    "SCHEDULE_CLEANING",
    "CREATE_CMMS_WORK_ORDER",
    "ISOLATE_AND_DISPATCH_CREW",
]

VALID_ZONE_TYPES: tuple[str, ...] = get_args(ZoneType)

_ZONE_LABELS: dict[ZoneType, str] = {
    "restricted_perimeter": "restricted perimeter",
    "tank_farm": "tank farm",
    "gate_access": "gate access zone",
    "general_yard": "general yard",
    "berth_quay": "berth/quay zone",
    "container_yard": "container yard",
}

_SEVERITY_RANK: dict[IncidentSeverity, int] = {
    "CLEAR": 0,
    "ADVISORY": 1,
    "CRITICAL": 2,
}

_PRIORITY_RANK: dict[WorkOrderPriority, int] = {
    "LOW": 0,
    "MEDIUM": 1,
    "HIGH": 2,
    "URGENT": 3,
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
CONTAINER_YARD_PEOPLE_CRITICAL = 3
CONTAINER_YARD_VEHICLE_ADVISORY = 8
DENSE_SCENE_COUNT_THRESHOLD = 25

IEC_MIN_IRRADIANCE_WM2 = 600.0
SOLAR_SOILING_THRESHOLD = 0.45
SOLAR_HOT_CELL_DELTA_C = 10.0
SOLAR_BYPASS_DIODE_DELTA_C = 20.0
SOLAR_COMBINER_OVERHEAT_DELTA_C = 25.0
SOLAR_STRING_VOLTAGE_DROP_PCT = 20.0

REFINERY_FLARE_ADVISORY_DELTA_C = 50.0
REFINERY_FLARE_CRITICAL_DELTA_C = 100.0


class WorkOrderSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_tag: str = Field(min_length=1)
    defect_code: str = Field(min_length=1)
    iec_class: str | None = None
    priority: WorkOrderPriority
    target_cmms: TargetCMMS
    summary: str
    recommended_crew: str
    frame_id: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)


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
    work_order: WorkOrderSuggestion | None = None
    work_orders: list[WorkOrderSuggestion] = Field(default_factory=list)


class InspectionDelta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    people_delta: int
    vehicle_delta: int
    two_wheeler_delta: int
    total_delta: int
    lighting_changed: bool
    significant_change: bool
    summary: str


class SolarThermalTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(min_length=1)
    max_cell_temp_c: float
    baseline_module_temp_c: float
    ambient_temp_c: float = 42.0
    irradiance_wm2: float = Field(default=780.0, ge=0.0)
    soiling_index: float = Field(default=0.0, ge=0.0, le=1.0)
    string_voltage_drop_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    combiner_box_temp_c: float | None = None
    inverter_offline: bool = False
    frame_id: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)


class RefineryInspectionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(min_length=1)
    flare_temp_c: float | None = None
    flare_baseline_c: float = 380.0
    containment_sheen_detected: bool = False
    perimeter_people_count: int = Field(default=0, ge=0)
    frame_id: str | None = None


class SolarThermalTriageOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    standard: str = "IEC TS 62446-3"
    compliance_valid: bool
    compliance_note: str
    severity: IncidentSeverity
    fault_class: SolarFaultClass
    delta_t_c: float
    headline: str
    operator_action: SolarOperatorAction
    findings: list[TriageFinding]
    work_order: WorkOrderSuggestion | None = None
    work_orders: list[WorkOrderSuggestion] = Field(default_factory=list)
    frame_id: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)


class SecurityFrameInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    counts: AerialCountOutput
    zone_type: ZoneType = "restricted_perimeter"
    baseline: AerialCountOutput | None = None
    asset_id: str | None = None
    frame_id: str | None = None


class BatchTriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    solar_frames: list[SolarThermalTelemetry] = Field(default_factory=list)
    security_frames: list[SecurityFrameInput] = Field(default_factory=list)
    refinery_frames: list[RefineryInspectionInput] = Field(default_factory=list)
    target_cmms: TargetCMMS | None = None

    @model_validator(mode="after")
    def _require_at_least_one_frame(self) -> BatchTriageRequest:
        if not (self.solar_frames or self.security_frames or self.refinery_frames):
            raise ValueError(
                "At least one frame must be provided in solar_frames, security_frames, or refinery_frames."
            )
        return self


class BatchTriageOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_frames: int
    valid_compliance_frames: int
    critical_count: int
    advisory_count: int
    clear_count: int
    overall_severity: IncidentSeverity
    top_headline: str
    deduplicated_work_orders: list[WorkOrderSuggestion]
    frame_results: list[SolarThermalTriageOutput | IndustrialTriageOutput]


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
    *,
    asset_id: str | None = None,
    target_cmms: TargetCMMS = "SECURITY_VMS",
    frame_id: str | None = None,
) -> IndustrialTriageOutput:
    """Convert structured aerial counts into an industrial incident triage decision."""
    if zone_type not in _ZONE_LABELS:
        allowed = ", ".join(VALID_ZONE_TYPES)
        raise ValueError(f"Unsupported zone_type {zone_type!r}. Expected one of: {allowed}.")

    zone_label = _ZONE_LABELS[zone_type]
    findings: list[TriageFinding] = []
    combined_vehicles = counts.vehicle_count + counts.two_wheeler_count

    if zone_type in ("restricted_perimeter", "tank_farm", "berth_quay"):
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
    elif zone_type == "container_yard":
        if counts.people_count >= 1:
            is_critical_pedestrian = (
                counts.people_count >= CONTAINER_YARD_PEOPLE_CRITICAL or counts.lighting == "darker"
            )
            if is_critical_pedestrian:
                findings.append(
                    TriageFinding(
                        category="perimeter_intrusion",
                        severity="CRITICAL",
                        summary=(
                            f"{_plural(counts.people_count, 'person', 'people')} on foot detected "
                            f"in active {zone_label} — verify authorization and dispatch port "
                            "security."
                        ),
                        metric_value=counts.people_count,
                    )
                )
            else:
                findings.append(
                    TriageFinding(
                        category="perimeter_intrusion",
                        severity="ADVISORY",
                        summary=(
                            f"{_plural(counts.people_count, 'person', 'people')} on foot detected "
                            f"in active {zone_label} — verify safety vest and terminal access on "
                            "live feed."
                        ),
                        metric_value=counts.people_count,
                    )
                )
        if combined_vehicles >= CONTAINER_YARD_VEHICLE_ADVISORY:
            findings.append(
                TriageFinding(
                    category="vehicle_activity",
                    severity="ADVISORY",
                    summary=(
                        f"Elevated drayage/vehicle buildup ({_vehicle_breakdown(counts)}) "
                        f"in {zone_label} — verify yard traffic flow on live feed."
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

    work_orders: list[WorkOrderSuggestion] = []
    if severity == "CRITICAL":
        crew = (
            "Port Security Rapid Response"
            if zone_type in ("berth_quay", "container_yard")
            else "Site Security Rapid Response"
        )
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=asset_id or zone_type.upper(),
                defect_code="PERIMETER_INTRUSION",
                iec_class=None,
                priority="URGENT",
                target_cmms=target_cmms,
                summary=headline,
                recommended_crew=crew,
                frame_id=frame_id,
            )
        )

    return IndustrialTriageOutput(
        severity=severity,
        headline=headline,
        operator_action=operator_action,
        findings=findings,
        counts=counts,
        change_summary=change_summary,
        limitations_note=_build_limitations_note(counts),
        work_order=_select_highest_priority_work_order(work_orders),
        work_orders=work_orders,
    )


def _select_highest_priority_work_order(
    candidates: list[WorkOrderSuggestion],
) -> WorkOrderSuggestion | None:
    if not candidates:
        return None
    best = candidates[0]
    for candidate in candidates[1:]:
        if _PRIORITY_RANK[candidate.priority] > _PRIORITY_RANK[best.priority]:
            best = candidate
    return best


def _deduplicate_work_orders(
    work_orders: list[WorkOrderSuggestion],
) -> list[WorkOrderSuggestion]:
    best_by_key: dict[tuple[str, str], WorkOrderSuggestion] = {}
    for wo in work_orders:
        key = (wo.asset_tag, wo.defect_code)
        existing = best_by_key.get(key)
        if existing is None or _PRIORITY_RANK[wo.priority] > _PRIORITY_RANK[existing.priority]:
            best_by_key[key] = wo
    return sorted(
        best_by_key.values(),
        key=lambda wo: (-_PRIORITY_RANK[wo.priority], wo.asset_tag, wo.defect_code),
    )


def triage_solar_thermal(
    data: SolarThermalTelemetry,
    target_cmms: TargetCMMS = "SAP_PM",
) -> SolarThermalTriageOutput:
    """Evaluate utility-scale solar PV thermography under IEC TS 62446-3."""
    delta_t_c = round(data.max_cell_temp_c - data.baseline_module_temp_c, 2)
    compliance_valid = data.irradiance_wm2 >= IEC_MIN_IRRADIANCE_WM2
    if compliance_valid:
        compliance_note = (
            f"IEC TS 62446-3 compliant: steady POA irradiance {data.irradiance_wm2:.1f} W/m² "
            f"(>= {IEC_MIN_IRRADIANCE_WM2:.0f} W/m² minimum)."
        )
    else:
        compliance_note = (
            f"Non-compliant under IEC TS 62446-3: POA irradiance {data.irradiance_wm2:.1f} W/m² "
            f"is below {IEC_MIN_IRRADIANCE_WM2:.0f} W/m²; thermal warranty and severity "
            "classification require >= 600 W/m² steady POA irradiance."
        )

    findings: list[TriageFinding] = []
    combiner_overheat = (
        data.combiner_box_temp_c is not None
        and data.combiner_box_temp_c
        >= data.baseline_module_temp_c + SOLAR_COMBINER_OVERHEAT_DELTA_C
    )
    string_dropout = data.string_voltage_drop_pct >= SOLAR_STRING_VOLTAGE_DROP_PCT
    bypass_diode_fault = delta_t_c >= SOLAR_BYPASS_DIODE_DELTA_C
    hot_cell = SOLAR_HOT_CELL_DELTA_C <= delta_t_c < SOLAR_BYPASS_DIODE_DELTA_C
    panel_soiling = data.soiling_index >= SOLAR_SOILING_THRESHOLD

    if data.inverter_offline:
        findings.append(
            TriageFinding(
                category="inverter_offline",
                severity="CRITICAL",
                summary=(
                    f"Inverter offline at {data.asset_id} — isolate circuit and dispatch "
                    "electrical crew immediately."
                ),
                metric_value=1,
            )
        )

    if combiner_overheat and data.combiner_box_temp_c is not None:
        combiner_delta = round(data.combiner_box_temp_c - data.baseline_module_temp_c, 2)
        findings.append(
            TriageFinding(
                category="combiner_box_overheat",
                severity="CRITICAL",
                summary=(
                    f"Combiner box overheat fire risk at {data.asset_id}: "
                    f"{data.combiner_box_temp_c:.1f}°C (+{combiner_delta:.1f}°C above module "
                    "baseline) — de-energize and dispatch crew."
                ),
                metric_value=data.combiner_box_temp_c,
            )
        )

    if string_dropout:
        findings.append(
            TriageFinding(
                category="string_dropout",
                severity="CRITICAL",
                summary=(
                    f"String dropout at {data.asset_id}: {data.string_voltage_drop_pct:.1f}% "
                    "voltage drop detected — inspect DC fuses, connectors, and homerun cabling."
                ),
                metric_value=data.string_voltage_drop_pct,
            )
        )

    if bypass_diode_fault:
        findings.append(
            TriageFinding(
                category="bypass_diode_fault",
                severity="CRITICAL",
                summary=(
                    f"IEC TS 62446-3 Class 3 thermal anomaly at {data.asset_id}: "
                    f"localized delta-T {delta_t_c:.1f}°C ({data.max_cell_temp_c:.1f}°C vs "
                    f"{data.baseline_module_temp_c:.1f}°C baseline) indicates bypass diode or "
                    "severe hotspot fault."
                ),
                metric_value=delta_t_c,
            )
        )
    elif hot_cell:
        findings.append(
            TriageFinding(
                category="hot_cell",
                severity="ADVISORY",
                summary=(
                    f"IEC TS 62446-3 Class 2 hot cell at {data.asset_id}: "
                    f"localized delta-T {delta_t_c:.1f}°C ({data.max_cell_temp_c:.1f}°C vs "
                    f"{data.baseline_module_temp_c:.1f}°C baseline) requires maintenance inspection."
                ),
                metric_value=delta_t_c,
            )
        )

    if panel_soiling:
        findings.append(
            TriageFinding(
                category="panel_soiling",
                severity="ADVISORY",
                summary=(
                    f"Uniform desert dust soiling at {data.asset_id} "
                    f"(soiling index {data.soiling_index:.2f}, localized delta-T {delta_t_c:.1f}°C) "
                    "— schedule module cleaning."
                ),
                metric_value=data.soiling_index,
            )
        )

    work_orders: list[WorkOrderSuggestion] = []

    if data.inverter_offline:
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="INVERTER_OFFLINE",
                iec_class=None,
                priority="URGENT",
                target_cmms=target_cmms,
                summary=(
                    f"Inverter offline on {data.asset_id}; verify AC/DC breakers, inverter fault "
                    "logs, and restore generation."
                ),
                recommended_crew="HV Electrical & Inverter Technician",
                frame_id=data.frame_id,
                lat=data.lat,
                lon=data.lon,
            )
        )

    if combiner_overheat and data.combiner_box_temp_c is not None:
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="COMBINER_BOX_OVERHEAT",
                iec_class="IEC-62446-3-Class-3",
                priority="URGENT",
                target_cmms=target_cmms,
                summary=(
                    f"Fire-risk combiner box overheat on {data.asset_id} at "
                    f"{data.combiner_box_temp_c:.1f}°C (baseline {data.baseline_module_temp_c:.1f}°C); "
                    "de-energize and inspect DC terminations and fuses."
                ),
                recommended_crew="DC Electrical & Fire Safety Crew",
                frame_id=data.frame_id,
                lat=data.lat,
                lon=data.lon,
            )
        )

    if string_dropout:
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="STRING_DROPOUT",
                iec_class=None,
                priority="HIGH",
                target_cmms=target_cmms,
                summary=(
                    f"String voltage drop of {data.string_voltage_drop_pct:.1f}% on {data.asset_id}; "
                    "inspect blown string fuses, open connectors, and module continuity."
                ),
                recommended_crew="PV String Electrical Crew",
                frame_id=data.frame_id,
                lat=data.lat,
                lon=data.lon,
            )
        )

    if bypass_diode_fault:
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="BYPASS_DIODE_FAULT",
                iec_class="IEC-62446-3-Class-3",
                priority="HIGH",
                target_cmms=target_cmms,
                summary=(
                    f"IEC TS 62446-3 Class 3 thermal defect on {data.asset_id} "
                    f"(delta-T {delta_t_c:.1f}°C, max cell {data.max_cell_temp_c:.1f}°C); "
                    "inspect junction box bypass diodes and replace affected module."
                ),
                recommended_crew="PV Module Maintenance Crew",
                frame_id=data.frame_id,
                lat=data.lat,
                lon=data.lon,
            )
        )
    elif hot_cell:
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="HOT_CELL",
                iec_class="IEC-62446-3-Class-2",
                priority="MEDIUM",
                target_cmms=target_cmms,
                summary=(
                    f"IEC TS 62446-3 Class 2 hot cell on {data.asset_id} "
                    f"(delta-T {delta_t_c:.1f}°C, max cell {data.max_cell_temp_c:.1f}°C); "
                    "inspect for micro-cracks, localized shading, or cell mismatch."
                ),
                recommended_crew="PV Thermography & O&M Crew",
                frame_id=data.frame_id,
                lat=data.lat,
                lon=data.lon,
            )
        )

    if panel_soiling:
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="PANEL_SOILING",
                iec_class=None,
                priority="LOW",
                target_cmms=target_cmms,
                summary=(
                    f"Uniform soiling detected on {data.asset_id} (index {data.soiling_index:.2f}) "
                    f"without localized hotspot (delta-T {delta_t_c:.1f}°C); schedule robotic or "
                    "manual dry-brush wash."
                ),
                recommended_crew="Solar Array Cleaning Crew",
                frame_id=data.frame_id,
                lat=data.lat,
                lon=data.lon,
            )
        )

    fault_class: SolarFaultClass
    severity: IncidentSeverity
    operator_action: SolarOperatorAction
    headline: str

    if data.inverter_offline:
        fault_class = "INVERTER_OFFLINE"
        severity = "CRITICAL"
        operator_action = "ISOLATE_AND_DISPATCH_CREW"
        headline = f"CRITICAL inverter offline at {data.asset_id} — isolate and dispatch crew."
    elif combiner_overheat and data.combiner_box_temp_c is not None:
        fault_class = "COMBINER_BOX_OVERHEAT"
        severity = "CRITICAL"
        operator_action = "ISOLATE_AND_DISPATCH_CREW"
        headline = (
            f"CRITICAL combiner box fire risk at {data.asset_id} "
            f"({data.combiner_box_temp_c:.1f}°C) — isolate and dispatch crew."
        )
    elif string_dropout:
        fault_class = "STRING_DROPOUT"
        severity = "CRITICAL"
        operator_action = "ISOLATE_AND_DISPATCH_CREW"
        headline = (
            f"CRITICAL string dropout at {data.asset_id} "
            f"({data.string_voltage_drop_pct:.1f}% voltage drop) — dispatch electrical crew."
        )
    elif bypass_diode_fault:
        fault_class = "BYPASS_DIODE_FAULT"
        severity = "CRITICAL"
        operator_action = "CREATE_CMMS_WORK_ORDER"
        headline = (
            f"CRITICAL IEC-62446-3-Class-3 bypass diode fault at {data.asset_id} "
            f"(delta-T {delta_t_c:.1f}°C)."
        )
    elif hot_cell:
        fault_class = "HOT_CELL"
        severity = "ADVISORY"
        operator_action = "CREATE_CMMS_WORK_ORDER"
        headline = (
            f"ADVISORY IEC-62446-3-Class-2 hot cell at {data.asset_id} (delta-T {delta_t_c:.1f}°C)."
        )
    elif panel_soiling:
        fault_class = "PANEL_SOILING"
        severity = "ADVISORY"
        operator_action = "SCHEDULE_CLEANING"
        headline = (
            f"Uniform dust soiling at {data.asset_id} "
            f"(index {data.soiling_index:.2f}, delta-T {delta_t_c:.1f}°C) — schedule cleaning."
        )
    else:
        fault_class = "NONE"
        severity = "CLEAR"
        operator_action = "LOG_ONLY"
        if compliance_valid:
            headline = (
                f"Solar thermal inspection clear at {data.asset_id} (delta-T {delta_t_c:.1f}°C)."
            )
        else:
            headline = (
                f"No thermal anomaly at {data.asset_id} (delta-T {delta_t_c:.1f}°C), "
                f"but irradiance {data.irradiance_wm2:.0f} W/m² is below IEC TS 62446-3 600 W/m²."
            )

    if not compliance_valid and fault_class != "NONE":
        findings.append(
            TriageFinding(
                category="irradiance_compliance",
                severity="ADVISORY",
                summary=compliance_note,
                metric_value=data.irradiance_wm2,
            )
        )
        work_orders = [
            wo.model_copy(
                update={
                    "summary": (
                        f"{wo.summary} Re-verify under >= 600 W/m² POA irradiance "
                        "for IEC TS 62446-3 warranty compliance."
                    )
                }
            )
            for wo in work_orders
        ]

    return SolarThermalTriageOutput(
        standard="IEC TS 62446-3",
        compliance_valid=compliance_valid,
        compliance_note=compliance_note,
        severity=severity,
        fault_class=fault_class,
        delta_t_c=delta_t_c,
        headline=headline,
        operator_action=operator_action,
        findings=findings,
        work_order=_select_highest_priority_work_order(work_orders),
        work_orders=work_orders,
        frame_id=data.frame_id,
        lat=data.lat,
        lon=data.lon,
    )


def triage_refinery(
    data: RefineryInspectionInput,
    target_cmms: TargetCMMS = "SERVICENOW",
) -> IndustrialTriageOutput:
    """Evaluate refinery drone inspection telemetry for flare, containment, and intrusion hazards."""
    findings: list[TriageFinding] = []
    work_orders: list[WorkOrderSuggestion] = []
    has_process_hazard = False

    if data.flare_temp_c is not None:
        flare_delta = round(data.flare_temp_c - data.flare_baseline_c, 2)
        if flare_delta >= REFINERY_FLARE_CRITICAL_DELTA_C:
            has_process_hazard = True
            findings.append(
                TriageFinding(
                    category="flare_overheat",
                    severity="CRITICAL",
                    summary=(
                        f"Critical flare stack overheat at {data.asset_id}: "
                        f"{data.flare_temp_c:.1f}°C (+{flare_delta:.1f}°C above "
                        f"{data.flare_baseline_c:.1f}°C baseline) — isolate feed and dispatch "
                        "process safety crew."
                    ),
                    metric_value=data.flare_temp_c,
                )
            )
            work_orders.append(
                WorkOrderSuggestion(
                    asset_tag=data.asset_id,
                    defect_code="FLARE_OVERHEAT",
                    iec_class=None,
                    priority="URGENT",
                    target_cmms=target_cmms,
                    summary=(
                        f"Critical flare tip overheat on {data.asset_id} at "
                        f"{data.flare_temp_c:.1f}°C (+{flare_delta:.1f}°C vs baseline); "
                        "verify relief valves, steam assist, and thermal shielding."
                    ),
                    recommended_crew="Refinery Process Safety & Flare Crew",
                    frame_id=data.frame_id,
                )
            )
        elif flare_delta >= REFINERY_FLARE_ADVISORY_DELTA_C:
            findings.append(
                TriageFinding(
                    category="flare_overheat",
                    severity="ADVISORY",
                    summary=(
                        f"Elevated flare stack temperature at {data.asset_id}: "
                        f"{data.flare_temp_c:.1f}°C (+{flare_delta:.1f}°C above baseline) "
                        "— schedule combustion and relief valve check."
                    ),
                    metric_value=data.flare_temp_c,
                )
            )
            work_orders.append(
                WorkOrderSuggestion(
                    asset_tag=data.asset_id,
                    defect_code="FLARE_OVERHEAT",
                    iec_class=None,
                    priority="MEDIUM",
                    target_cmms=target_cmms,
                    summary=(
                        f"Elevated flare temperature on {data.asset_id} at "
                        f"{data.flare_temp_c:.1f}°C (+{flare_delta:.1f}°C vs baseline); "
                        "inspect flare combustion stability."
                    ),
                    recommended_crew="Refinery Process Operations Crew",
                    frame_id=data.frame_id,
                )
            )

    if data.containment_sheen_detected:
        has_process_hazard = True
        findings.append(
            TriageFinding(
                category="containment_leak",
                severity="CRITICAL",
                summary=(
                    f"Hydrocarbon containment sheen detected at {data.asset_id} — "
                    "isolate transfer lines and dispatch hazmat containment crew."
                ),
                metric_value=1,
            )
        )
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="CONTAINMENT_LEAK",
                iec_class=None,
                priority="URGENT",
                target_cmms=target_cmms,
                summary=(
                    f"Containment leak/sheen detected at {data.asset_id}; isolate nearby "
                    "manifolds, verify LEL gas levels, and deploy spill containment."
                ),
                recommended_crew="Hazmat & Environmental Containment Crew",
                frame_id=data.frame_id,
            )
        )

    if data.perimeter_people_count >= 1:
        findings.append(
            TriageFinding(
                category="restricted_intrusion",
                severity="CRITICAL",
                summary=(
                    f"{_plural(data.perimeter_people_count, 'person', 'people')} detected in "
                    f"restricted refinery zone at {data.asset_id} — verify permit and dispatch security."
                ),
                metric_value=data.perimeter_people_count,
            )
        )
        work_orders.append(
            WorkOrderSuggestion(
                asset_tag=data.asset_id,
                defect_code="RESTRICTED_INTRUSION",
                iec_class=None,
                priority="HIGH",
                target_cmms=target_cmms,
                summary=(
                    f"{_plural(data.perimeter_people_count, 'person', 'people')} detected in "
                    f"restricted refinery area {data.asset_id}; confirm hot-work permit or "
                    "dispatch security."
                ),
                recommended_crew="Refinery Site Security Team",
                frame_id=data.frame_id,
            )
        )

    severity: IncidentSeverity = "CLEAR"
    for finding in findings:
        if _SEVERITY_RANK[finding.severity] > _SEVERITY_RANK[severity]:
            severity = finding.severity

    operator_action: OperatorAction
    if severity == "CLEAR":
        operator_action = "LOG_ONLY"
        headline = f"Refinery inspection clear at {data.asset_id}; all telemetry nominal."
    elif has_process_hazard:
        operator_action = "ISOLATE_AND_DISPATCH_CREW"
        headline = findings[0].summary
    elif data.perimeter_people_count >= 1:
        operator_action = "DISPATCH_SECURITY"
        headline = findings[0].summary
    else:
        operator_action = "CREATE_CMMS_WORK_ORDER"
        headline = findings[0].summary

    counts = AerialCountOutput(
        people_count=data.perimeter_people_count,
        vehicle_count=0,
        two_wheeler_count=0,
        total_objects=data.perimeter_people_count,
        lighting="bright",
    )

    ordered_work_orders = sorted(
        work_orders,
        key=lambda wo: -_PRIORITY_RANK[wo.priority],
    )

    return IndustrialTriageOutput(
        severity=severity,
        headline=headline,
        operator_action=operator_action,
        findings=findings,
        counts=counts,
        change_summary=None,
        limitations_note=(
            "Refinery thermal and optical anomaly triage requires confirmation against "
            "calibrated flare pyrometers, fixed LEL gas sensors, and live EO/IR security feeds."
        ),
        work_order=_select_highest_priority_work_order(ordered_work_orders),
        work_orders=ordered_work_orders,
    )


def _build_batch_output(
    frame_results: list[SolarThermalTriageOutput | IndustrialTriageOutput],
) -> BatchTriageOutput:
    total_frames = len(frame_results)
    valid_compliance_frames = sum(
        1
        for res in frame_results
        if (res.compliance_valid if isinstance(res, SolarThermalTriageOutput) else True)
    )
    critical_count = sum(1 for res in frame_results if res.severity == "CRITICAL")
    advisory_count = sum(1 for res in frame_results if res.severity == "ADVISORY")
    clear_count = sum(1 for res in frame_results if res.severity == "CLEAR")

    overall_severity: IncidentSeverity = "CLEAR"
    for res in frame_results:
        if _SEVERITY_RANK[res.severity] > _SEVERITY_RANK[overall_severity]:
            overall_severity = res.severity

    raw_work_orders: list[WorkOrderSuggestion] = []
    for res in frame_results:
        if res.work_orders:
            raw_work_orders.extend(res.work_orders)
        elif res.work_order is not None:
            raw_work_orders.append(res.work_order)
    deduplicated_work_orders = _deduplicate_work_orders(raw_work_orders)

    if total_frames == 0:
        top_headline = "No inspection frames provided."
    elif critical_count > 0:
        critical_frames = [res for res in frame_results if res.severity == "CRITICAL"]
        top_frame = max(
            critical_frames,
            key=lambda res: _PRIORITY_RANK[res.work_order.priority] if res.work_order else -1,
        )
        top_headline = (
            f"Mission inspection CRITICAL: {critical_count} critical, {advisory_count} advisory "
            f"across {total_frames} frames ({len(deduplicated_work_orders)} deduplicated work "
            f"orders) — {top_frame.headline}"
        )
    elif advisory_count > 0:
        advisory_frame = next(res for res in frame_results if res.severity == "ADVISORY")
        top_headline = (
            f"Mission inspection ADVISORY: {advisory_count} advisory across {total_frames} frames "
            f"({len(deduplicated_work_orders)} deduplicated work orders) — "
            f"{advisory_frame.headline}"
        )
    elif valid_compliance_frames < total_frames:
        top_headline = (
            f"Mission inspection CLEAR across {total_frames} frames "
            f"({valid_compliance_frames}/{total_frames} IEC TS 62446-3 compliant — "
            "re-fly non-compliant frames at >= 600 W/m²)."
        )
    else:
        top_headline = (
            f"Mission inspection CLEAR: all {total_frames} frames nominal with zero work orders."
        )

    return BatchTriageOutput(
        total_frames=total_frames,
        valid_compliance_frames=valid_compliance_frames,
        critical_count=critical_count,
        advisory_count=advisory_count,
        clear_count=clear_count,
        overall_severity=overall_severity,
        top_headline=top_headline,
        deduplicated_work_orders=deduplicated_work_orders,
        frame_results=frame_results,
    )


def aggregate_solar_batch(
    frames: list[SolarThermalTelemetry],
    target_cmms: TargetCMMS = "SAP_PM",
) -> BatchTriageOutput:
    """Aggregate multi-waypoint solar thermal frames into a deduplicated mission report."""
    frame_results: list[SolarThermalTriageOutput | IndustrialTriageOutput] = [
        triage_solar_thermal(frame, target_cmms=target_cmms) for frame in frames
    ]
    return _build_batch_output(frame_results)


def aggregate_batch(request: BatchTriageRequest) -> BatchTriageOutput:
    """Aggregate solar, security, and/or refinery survey frames into a mission report."""
    frame_results: list[SolarThermalTriageOutput | IndustrialTriageOutput] = []

    solar_cmms: TargetCMMS = request.target_cmms or "SAP_PM"
    security_cmms: TargetCMMS = request.target_cmms or "SECURITY_VMS"
    refinery_cmms: TargetCMMS = request.target_cmms or "SERVICENOW"

    for solar_frame in request.solar_frames:
        frame_results.append(triage_solar_thermal(solar_frame, target_cmms=solar_cmms))

    for sec_frame in request.security_frames:
        sec_result = triage_counts(
            sec_frame.counts,
            zone_type=sec_frame.zone_type,
            baseline=sec_frame.baseline,
            asset_id=sec_frame.asset_id,
            target_cmms=security_cmms,
            frame_id=sec_frame.frame_id,
        )
        frame_results.append(sec_result)

    for ref_frame in request.refinery_frames:
        frame_results.append(triage_refinery(ref_frame, target_cmms=refinery_cmms))

    return _build_batch_output(frame_results)
