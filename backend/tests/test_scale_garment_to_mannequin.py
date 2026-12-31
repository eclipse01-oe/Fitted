import pytest

from app.garment.utils.scale_garment_to_mannequin import (
    MannequinScale,
    build_mannequin_scaled_measurements,
    scale_measurement_groups,
)


def test_equal_height_keeps_measurements_unchanged():
    measurements = {
        "body": [{"name": "chest", "value": 100, "unit": "cm"}],
        "finished_garment": [{"name": "length", "value": 720, "unit": "mm"}],
        "pattern": [],
    }
    result = build_mannequin_scaled_measurements(measurements, 160, 160)
    assert result["mannequin_scaled"] == measurements
    assert result["original"] == measurements
    assert result["scaling"]["scale_factor"] == 1.0


def test_scales_all_measurement_groups_uniformly_and_preserves_original():
    measurements = {
        "body": [{"name": "chest", "value": 100, "unit": "cm"}],
        "finished_garment": [
            {"name": "flat_chest_width", "value": 590, "unit": "mm"},
            {"name": "body_length", "value": 72, "unit": "cm"},
        ],
        "pattern": [],
    }
    result = build_mannequin_scaled_measurements(measurements, 180, 160)
    assert result["scaling"]["scale_factor"] == pytest.approx(160 / 180)
    assert result["mannequin_scaled"]["body"][0]["value"] == pytest.approx(88.8888889)
    assert result["mannequin_scaled"]["finished_garment"][0]["value"] == pytest.approx(524.4444444)
    assert result["mannequin_scaled"]["finished_garment"][1]["value"] == pytest.approx(64)
    assert result["original"] == measurements
    assert measurements["finished_garment"][1]["value"] == 72


@pytest.mark.parametrize(
    "human_height, mannequin_height",
    [(0, 160), (-1, 160), (160, 0), (float("inf"), 160)],
)
def test_rejects_invalid_reference_heights(human_height, mannequin_height):
    with pytest.raises(ValueError):
        MannequinScale.from_heights(human_height, mannequin_height)


def test_rejects_unsupported_measurement_unit():
    scale = MannequinScale.from_heights(160, 150)
    with pytest.raises(ValueError, match="Unsupported measurement unit"):
        scale_measurement_groups(
            {"body": [{"name": "chest", "value": 100, "unit": "yards"}]},
            scale,
        )
