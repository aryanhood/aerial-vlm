import json

import pytest

from aerial_vlm.schema import AerialCountOutput, ParseError, parse_output


def _valid_payload(**overrides) -> dict:
    base = {
        "people_count": 3,
        "vehicle_count": 7,
        "two_wheeler_count": 2,
        "total_objects": 12,
        "lighting": "bright",
    }
    base.update(overrides)
    return base


def test_parse_valid_json():
    out = parse_output(json.dumps(_valid_payload()))
    assert isinstance(out, AerialCountOutput)
    assert out.total_objects == 12
    assert out.lighting == "bright"


def test_rejects_markdown_fences_prose_and_extra_fields():
    raw = json.dumps(_valid_payload())
    with pytest.raises(ParseError):
        parse_output(f"```json\n{raw}\n```")

    with pytest.raises(ParseError):
        parse_output(f"Result: {raw}")

    with pytest.raises(ParseError):
        parse_output(json.dumps(_valid_payload(extra_field=1)))


def test_rejects_negative_counts_and_bad_json():
    with pytest.raises(ParseError):
        parse_output(json.dumps(_valid_payload(people_count=-1)))

    bad = '{"people_count": 1'
    with pytest.raises(ParseError) as exc_info:
        parse_output(bad)
    assert exc_info.value.raw_text == bad
