from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.garment_config.measurement_landmark_schema import (
    SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA,
    get_measurement_landmark_schema,
)


def test_short_sleeve_shirt_measurement_schema_matches_profile_landmarks():
    profile = get_garment_profile("short_sleeve_shirt")
    errors = SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA.validate_against_profile(profile)

    assert errors == ()


def test_schema_maps_flat_chest_shoulder_and_both_sleeves():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")

    chest = schema.for_measurement("flat_chest_width", group="finished_garment")
    shoulders = schema.for_measurement("shoulder_width", group="finished_garment")
    sleeves = schema.for_measurement("sleeve_length", group="finished_garment")

    assert {mapping.view for mapping in chest} == {"front", "back"}
    assert {mapping.view for mapping in shoulders} == {"front", "back"}
    assert len(sleeves) == 2
    assert {mapping.start.landmarks[0] for mapping in sleeves} == {
        "shoulder_l",
        "shoulder_r",
    }


def test_body_length_is_explicitly_unsupported_until_hps_landmark_is_verified():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")
    mappings = schema.for_measurement("body_length", group="finished_garment")

    assert len(mappings) == 1
    assert mappings[0].status == "unsupported"
    assert "high_point_shoulder_center" in mappings[0].reason


def test_circumference_is_not_duplicated_as_a_flat_width_constraint():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")

    finished_chest = schema.for_measurement(
        "chest_circumference",
        group="finished_garment",
    )
    body_chest = schema.for_measurement("chest_circumference", group="body")
    body_waist = schema.for_measurement("waist_circumference", group="body")

    assert finished_chest[0].status == "derived"
    assert finished_chest[0].derived_from == "flat_chest_width"
    assert finished_chest[0].multiplier == 2.0
    assert body_chest[0].status == "reference_only"
    assert body_waist[0].status == "reference_only"


def test_unknown_profile_does_not_silently_fall_back():
    try:
        get_measurement_landmark_schema("unknown_profile")
    except ValueError as exc:
        assert "No measurement-landmark schema" in str(exc)
    else:
        raise AssertionError("Unknown profiles must be rejected.")
