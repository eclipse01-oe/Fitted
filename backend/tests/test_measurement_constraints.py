from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.garment_config.measurement_landmark_schema import (
    get_measurement_landmark_schema,
)
from app.garment.utils.measurement_constraints import (
    MeasurementConstraintError,
    build_measurement_constraints,
)


def _measurements():
    return {
        "body": [
            {"name": "chest_circumference", "value": 100, "unit": "cm"},
            {"name": "waist_circumference", "value": 84, "unit": "cm"},
        ],
        "finished_garment": [
            {"name": "flat_chest_width", "value": 59, "unit": "cm"},
            {"name": "body_length", "value": 72, "unit": "cm"},
            {"name": "shoulder_width", "value": 48, "unit": "cm"},
            {"name": "sleeve_length", "value": 22, "unit": "cm"},
            {"name": "chest_circumference", "value": 118, "unit": "cm"},
        ],
        "pattern": [],
        "back_view": [],
    }


def _front_landmarks():
    return {
        "collar_l": (240.0, 20.0),
        "collar_r": (280.0, 20.0),
        "high_point_shoulder_center": (260.0, 20.0),
        "hem_center": (260.0, 700.0),
        "armpit_l": (10.0, 300.0),
        "armpit_r": (610.0, 300.0),
        "shoulder_l": (60.0, 100.0),
        "shoulder_r": (560.0, 100.0),
        "cuff_r": (600.0, 250.0),
        "cuff_l_center": (40.0, 250.0),
        "cuff_r_center": (600.0, 250.0),
    }


def test_builds_constraints_from_group_qualified_measurements():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")
    profile = get_garment_profile("short_sleeve_shirt")
    assert schema.validate_against_profile(profile) == ()

    report = build_measurement_constraints(
        measurement_data=_measurements(),
        schema=schema,
        landmarks_by_view={"front": _front_landmarks()},
        target_pixels_per_mm=2.0,
        synthetic_views=("back",),
    )

    assert len(report.constraints) == 6
    assert {item.measurement_name for item in report.constraints} == {
        "flat_chest_width",
        "shoulder_width",
        "body_length",
        "sleeve_length",
        "upper_chest_width",
    }

    chest = next(item for item in report.constraints if item.measurement_name == "flat_chest_width")
    assert chest.target_mm == 590.0
    assert chest.target_pixels == 1180.0
    assert chest.source_pixels == 600.0

    upper_chest = next(
        item for item in report.constraints if item.measurement_name == "upper_chest_width"
    )
    assert upper_chest.target_mm == 535.0
    assert upper_chest.start == (35.0, 200.0)
    assert upper_chest.end == (585.0, 200.0)
    assert upper_chest.scale_reference is False
    assert report.derived_measurements["finished_garment.upper_chest_width"] == 53.5
    assert any("interpolated between" in warning for warning in report.warnings)

    assert report.derived_measurements["finished_garment.chest_circumference"] == 118.0
    body_length = next(item for item in report.constraints if item.measurement_name == "body_length")
    assert body_length.view == "front"
    assert body_length.target_mm == 720.0
    assert body_length.start == (260.0, 20.0)
    assert body_length.end == (260.0, 700.0)
    sleeve_lengths = [item for item in report.constraints if item.measurement_name == "sleeve_length"]
    assert len(sleeve_lengths) == 2
    assert all(item.target_mm == 220.0 for item in sleeve_lengths)
    assert not any("body_length" in warning for warning in report.warnings)
    assert any("body.chest_circumference" in item for item in report.ignored)
    assert any("synthetic view" in item for item in report.ignored)


def test_real_back_gets_its_own_neckline_to_hem_constraint():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")
    front = _front_landmarks()
    back = {
        name: (point[0] + 5.0, point[1] + 10.0)
        for name, point in front.items()
    }
    report = build_measurement_constraints(
        measurement_data=_measurements(),
        schema=schema,
        landmarks_by_view={"front": front, "back": back},
    )

    body_lengths = [
        item for item in report.constraints
        if item.measurement_name == "body_length"
    ]
    assert {item.view for item in body_lengths} == {"front", "back"}
    assert all(item.target_mm == 720.0 for item in body_lengths)
    assert body_lengths[0].start != body_lengths[1].start


def test_body_and_finished_garment_values_with_same_name_do_not_overwrite():
    schema = get_measurement_landmark_schema("short_sleeve_shirt")
    report = build_measurement_constraints(
        measurement_data=_measurements(),
        schema=schema,
        landmarks_by_view={"front": _front_landmarks()},
        synthetic_views=("back",),
    )
    assert report.derived_measurements["finished_garment.chest_circumference"] == 118.0


def test_required_measurement_missing_fails_fast():
    measurements = _measurements()
    measurements["finished_garment"] = [
        item for item in measurements["finished_garment"]
        if item["name"] != "flat_chest_width"
    ]
    with __import__("pytest").raises(MeasurementConstraintError, match="Required measurement"):
        build_measurement_constraints(
            measurement_data=measurements,
            schema=get_measurement_landmark_schema("short_sleeve_shirt"),
            landmarks_by_view={"front": _front_landmarks()},
            synthetic_views=("back",),
        )


def test_missing_required_landmark_fails_instead_of_silently_skipping():
    landmarks = _front_landmarks()
    del landmarks["shoulder_r"]
    with __import__("pytest").raises(MeasurementConstraintError, match="shoulder_r"):
        build_measurement_constraints(
            measurement_data=_measurements(),
            schema=get_measurement_landmark_schema("short_sleeve_shirt"),
            landmarks_by_view={"front": landmarks},
            synthetic_views=("back",),
        )


def test_duplicate_measurement_in_same_group_is_rejected():
    measurements = _measurements()
    measurements["finished_garment"].append(
        {"name": "flat_chest_width", "value": 58, "unit": "cm"}
    )
    with __import__("pytest").raises(MeasurementConstraintError, match="Duplicate"):
        build_measurement_constraints(
            measurement_data=measurements,
            schema=get_measurement_landmark_schema("short_sleeve_shirt"),
            landmarks_by_view={"front": _front_landmarks()},
            synthetic_views=("back",),
        )


def test_explicit_upper_chest_measurement_overrides_interpolated_transition():
    measurements = _measurements()
    measurements["finished_garment"].append(
        {"name": "upper_chest_width", "value": 52, "unit": "cm"}
    )
    report = build_measurement_constraints(
        measurement_data=measurements,
        schema=get_measurement_landmark_schema("short_sleeve_shirt"),
        landmarks_by_view={"front": _front_landmarks()},
        synthetic_views=("back",),
    )

    upper_chest = next(
        item for item in report.constraints if item.measurement_name == "upper_chest_width"
    )
    assert upper_chest.target_mm == 520.0
    assert upper_chest.scale_reference is True
    assert "finished_garment.upper_chest_width" not in report.derived_measurements
    assert not any("interpolated between" in warning for warning in report.warnings)
