from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.garment_config.measurement_landmark_schema import (
    SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA,
    get_measurement_landmark_schema,
)


def test_short_sleeve_shirt_measurement_schema_matches_profile_landmarks():
    profile = get_garment_profile("short_sleeve_shirt")
    errors = SHORT_SLEEVE_SHIRT_MEASUREMENT_SCHEMA.validate_against_profile(profile)

    assert errors == ()


def test_schema_maps_flat_chest_and_shoulder_but_defers_sleeve_length():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")

    chest = schema.for_measurement("flat_chest_width", group="finished_garment")
    shoulders = schema.for_measurement("shoulder_width", group="finished_garment")
    sleeves = schema.for_measurement("sleeve_length", group="finished_garment")

    assert {mapping.view for mapping in chest} == {"front", "back"}
    assert {mapping.view for mapping in shoulders} == {"front", "back"}
    assert len(sleeves) == 4
    assert all(mapping.status == "mapped" for mapping in sleeves)
    assert {mapping.view for mapping in sleeves} == {"front", "back"}
    assert any(mapping.end.landmarks == ("cuff_l_center",) for mapping in sleeves)
    assert any(mapping.end.landmarks == ("cuff_r_center",) for mapping in sleeves)


def test_optional_upper_chest_width_uses_explicit_transition_anchors():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")
    mappings = schema.for_measurement(
        "upper_chest_width",
        group="finished_garment",
    )

    assert {mapping.view for mapping in mappings} == {"front", "back"}
    assert all(mapping.status == "mapped" for mapping in mappings)
    assert all(not mapping.required for mapping in mappings)
    assert all(mapping.start.kind == "midpoint" for mapping in mappings)
    assert all(mapping.end.kind == "midpoint" for mapping in mappings)
    assert all(mapping.start.landmarks == ("shoulder_l", "armpit_l") for mapping in mappings)
    assert all(mapping.end.landmarks == ("shoulder_r", "armpit_r") for mapping in mappings)


def test_body_length_uses_high_shoulder_centre_and_hem_centre():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")
    mappings = schema.for_measurement("body_length", group="finished_garment")

    assert {mapping.view for mapping in mappings} == {"front", "back"}
    assert all(mapping.status == "mapped" for mapping in mappings)
    assert all(mapping.start.landmarks == ("high_point_shoulder_center",) for mapping in mappings)
    assert all(mapping.end.landmarks == ("hem_center",) for mapping in mappings)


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
