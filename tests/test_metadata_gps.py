import base64
import io

import pytest
from PIL import Image
from pydantic import ValidationError

from app.main import app
from app.schemas import ImageCheckRequest
from app.services.evidence_service import _extract_basic_exif, check_exif_metadata
from app.services.metadata_gps import _degrees


def picture(gps=True, timestamp=True, south=False, invalid=False):
    exif = Image.Exif()
    if gps:
        exif[0x8825] = {
            1: "S" if south else "N", 2: (29.0, 30.0, 0.0),
            3: "W" if south else "E", 4: (106.0, 30.0, 0.0),
            18: "WGS-84",
        }
        if invalid:
            exif[0x8825][2] = (100.0, 0.0, 0.0)
    if timestamp:
        exif[0x8769] = {0x9003: "2024:08:07 10:22:32", 0x9011: "+08:00"}
    out = io.BytesIO()
    Image.new("RGB", (8, 8)).save(out, format="JPEG", exif=exif)
    return base64.b64encode(out.getvalue()).decode()


def request(**changes):
    data = dict(claim_id="gps-test", image_base64=picture(),
                accident_time="2024-08-07T10:20:00+08:00",
                accident_latitude=29.5, accident_longitude=106.5,
                accident_coordinate_system="WGS84")
    data.update(changes)
    return ImageCheckRequest(**data)


def test_actual_exif_roundtrip_and_same_location():
    req = request()
    assert _extract_basic_exif(None, req.image_base64)["GPS"]["latitude"] == 29.5
    result = check_exif_metadata(req)
    assert result.details["location_check"]["distance_m"] == 0
    assert result.details["time_diff_minutes"] == 2.53
    assert result.verdict == "normal"


def test_far_location():
    result = check_exif_metadata(request(accident_latitude=30.5))
    location = result.details["location_check"]
    assert 111000 < location["distance_m"] < 112000
    assert result.verdict == "suspicious"
    assert result.risk_direction == "fraud_risk"


def test_far_location_without_time_still_detected():
    result = check_exif_metadata(request(image_base64=picture(timestamp=False)))
    assert result.details["time_check"]["verdict"] == "unverifiable"
    assert result.details["location_check"]["status"] == "normal"
    result = check_exif_metadata(request(image_base64=picture(timestamp=False), accident_latitude=30.5))
    assert result.verdict == "suspicious"


@pytest.mark.parametrize("changes", [
    {"image_base64": picture(gps=False)},
    {"accident_latitude": None},
    {"accident_longitude": None},
    {"accident_coordinate_system": None},
    {"accident_coordinate_system": "GCJ02"},
    {"accident_coordinate_system": "BD09"},
    {"image_base64": picture(invalid=True)},
])
def test_unavailable_location_does_not_discard_time(changes):
    result = check_exif_metadata(request(**changes))
    assert result.details["location_check"]["status"] == "unverifiable"
    assert result.details["time_diff_minutes"] == 2.53
    assert result.verdict == "normal"


def test_time_risk_not_overridden_by_nearby_gps():
    result = check_exif_metadata(request(accident_time="2024-08-28T10:20:00+08:00"))
    assert result.details["location_check"]["status"] == "normal"
    assert result.verdict == "suspicious"


def test_south_west_and_zero_coordinates():
    exif = _extract_basic_exif(None, picture(south=True))
    assert exif["GPS"]["latitude"] == -29.5
    assert exif["GPS"]["longitude"] == -106.5
    assert _degrees((0, 0, 0), b"N", "N", "S", 90) == 0


@pytest.mark.parametrize("changes", [
    {"accident_latitude": 91}, {"accident_longitude": -181},
    {"accident_latitude": float("nan")}, {"location_tolerance_m": 0},
])
def test_invalid_request_coordinates(changes):
    with pytest.raises(ValidationError):
        request(**changes)


def test_interface_contract():
    from app.routers.evidence import api_check_exif
    result = api_check_exif(request(accident_latitude=30.5))
    assert result.model_dump()["details"]["location_check"]["status"] == "suspicious"
    schema = app.openapi()
    fields = schema["components"]["schemas"]["ImageCheckRequest"]["properties"]
    assert "accident_latitude" in fields
    assert "accident_coordinate_system" in fields
