from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Lighting = Literal["bright", "darker", "uncertain"]

SYSTEM_PROMPT = (
    "You inspect aerial drone images and return ONLY a single valid JSON object "
    "with no markdown fences and no extra text."
)

USER_PROMPT = (
    "Inspect this aerial drone image and return ONLY a JSON object with these exact keys:\n"
    "- people_count: integer >= 0 (pedestrians and standing/walking people)\n"
    "- vehicle_count: integer >= 0 (cars, vans, trucks, buses)\n"
    "- two_wheeler_count: integer >= 0 (bicycles, motorcycles, tricycles, awning-tricycles)\n"
    "- total_objects: integer >= 0 (people_count + vehicle_count + two_wheeler_count)\n"
    '- lighting: "bright" for well-lit daytime, '
    '"darker" for dusk/night/dim/shadowed, or "uncertain"'
)


class AerialCountOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    people_count: int = Field(..., ge=0)
    vehicle_count: int = Field(..., ge=0)
    two_wheeler_count: int = Field(..., ge=0)
    total_objects: int = Field(..., ge=0)
    lighting: Lighting


class ParseError(ValueError):
    def __init__(self, message: str, raw_text: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text


def parse_output(raw_text: str) -> AerialCountOutput:
    """Strict single-pass JSON validation with zero silent repair or retries."""
    text = raw_text.strip()
    try:
        return AerialCountOutput.model_validate_json(text)
    except (ValidationError, ValueError) as exc:
        raise ParseError(str(exc), raw_text) from exc
