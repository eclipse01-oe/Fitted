"""Static GarmentIQ HRNet landmark schemas derived from FITTED batch tests.

This module stores class-level detector definitions only. It deliberately
does not store image-specific coordinates or confidence scores.
The same class definitions were present in both front and back test records;
coordinates remain specific to each uploaded image/view.
"""

from .garment_types import (
    DerivedLandmark,
    GarmentIQClassSchema,
    GarmentIQKeypoint,
    MeasurementDefinition,
)


SCHEMA_VERSION = "1.0.0"
SCHEMA_SOURCE = "GarmentIQ 0.0.4.11 HRNet batch test; 9 garment classes; front/back records"
SCHEMA_VIEWS_CHECKED = ("front", "back")


GARMENTIQ_SCHEMAS: dict[str, GarmentIQClassSchema] = {
    'short sleeve top': GarmentIQClassSchema(
        name='short sleeve top',
        keypoints=(
            GarmentIQKeypoint(id=1, name=None),
            GarmentIQKeypoint(id=2, name='neck_left_outer'),
            GarmentIQKeypoint(id=3, name=None),
            GarmentIQKeypoint(id=4, name=None),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name=None),
            GarmentIQKeypoint(id=7, name='shoulder_left_top'),
            GarmentIQKeypoint(id=8, name=None),
            GarmentIQKeypoint(id=9, name=None),
            GarmentIQKeypoint(id=10, name=None),
            GarmentIQKeypoint(id=11, name=None),
            GarmentIQKeypoint(id=12, name='armpit_left'),
            GarmentIQKeypoint(id=13, name=None),
            GarmentIQKeypoint(id=14, name=None),
            GarmentIQKeypoint(id=15, name=None),
            GarmentIQKeypoint(id=16, name=None),
            GarmentIQKeypoint(id=17, name=None),
            GarmentIQKeypoint(id=18, name=None),
            GarmentIQKeypoint(id=19, name=None),
            GarmentIQKeypoint(id=20, name='armpit_right'),
            GarmentIQKeypoint(id=21, name=None),
            GarmentIQKeypoint(id=22, name=None),
            GarmentIQKeypoint(id=23, name='cuff_right_outer'),
            GarmentIQKeypoint(id=24, name=None),
            GarmentIQKeypoint(id=25, name='shoulder_right_top'),
        ),
        derived_landmarks=(
            DerivedLandmark(
                id=26,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '2'), ('p2_id', '4'), ('p3_id', '16'), ('p4_id', '15'), ('p5_id', '17'), ('direction', 'parallel')),
                neighbor_landmark_ids=(15, 16),
            ),
            DerivedLandmark(
                id=27,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '12'), ('p2_id', '7'), ('p3_id', '9'), ('p4_id', '7'), ('p5_id', '9'), ('direction', 'perpendicular')),
                neighbor_landmark_ids=(7, 8),
            ),
        ),
        measurements=(
            MeasurementDefinition(name='front length', start_landmark_id=2, end_landmark_id=26, description='26: intersection of vertical line from 2 to bottom contour'),
            MeasurementDefinition(name='back width', start_landmark_id=7, end_landmark_id=25, description='/'),
            MeasurementDefinition(name='chest', start_landmark_id=12, end_landmark_id=20, description='/'),
            MeasurementDefinition(name='sleeve width', start_landmark_id=12, end_landmark_id=27, description='27: intersection of perpendicular line from 12 to sleeve contour'),
            MeasurementDefinition(name='sleeve length', start_landmark_id=23, end_landmark_id=25, description='/'),
        ),
    ),

    'long sleeve top': GarmentIQClassSchema(
        name='long sleeve top',
        keypoints=(
            GarmentIQKeypoint(id=1, name=None),
            GarmentIQKeypoint(id=2, name='neck_left_outer'),
            GarmentIQKeypoint(id=3, name=None),
            GarmentIQKeypoint(id=4, name=None),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name=None),
            GarmentIQKeypoint(id=7, name='shoulder_left_top'),
            GarmentIQKeypoint(id=8, name=None),
            GarmentIQKeypoint(id=9, name=None),
            GarmentIQKeypoint(id=10, name=None),
            GarmentIQKeypoint(id=11, name=None),
            GarmentIQKeypoint(id=12, name=None),
            GarmentIQKeypoint(id=13, name=None),
            GarmentIQKeypoint(id=14, name=None),
            GarmentIQKeypoint(id=15, name=None),
            GarmentIQKeypoint(id=16, name='armpit_left'),
            GarmentIQKeypoint(id=17, name=None),
            GarmentIQKeypoint(id=18, name=None),
            GarmentIQKeypoint(id=19, name=None),
            GarmentIQKeypoint(id=20, name=None),
            GarmentIQKeypoint(id=21, name=None),
            GarmentIQKeypoint(id=22, name=None),
            GarmentIQKeypoint(id=23, name=None),
            GarmentIQKeypoint(id=24, name='armpit_right'),
            GarmentIQKeypoint(id=25, name=None),
            GarmentIQKeypoint(id=26, name=None),
            GarmentIQKeypoint(id=27, name=None),
            GarmentIQKeypoint(id=28, name=None),
            GarmentIQKeypoint(id=29, name='cuff_right_outer'),
            GarmentIQKeypoint(id=30, name=None),
            GarmentIQKeypoint(id=31, name=None),
            GarmentIQKeypoint(id=32, name=None),
            GarmentIQKeypoint(id=33, name='shoulder_right_top'),
        ),
        derived_landmarks=(
            DerivedLandmark(
                id=34,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '2'), ('p2_id', '4'), ('p3_id', '20'), ('p4_id', '19'), ('p5_id', '21'), ('direction', 'parallel')),
                neighbor_landmark_ids=(19, 20),
            ),
            DerivedLandmark(
                id=35,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '16'), ('p2_id', '7'), ('p3_id', '9'), ('p4_id', '7'), ('p5_id', '9'), ('direction', 'perpendicular')),
                neighbor_landmark_ids=(8, 16),
            ),
        ),
        measurements=(
            MeasurementDefinition(name='front length', start_landmark_id=2, end_landmark_id=34, description='34: intersection of vertical line from 2 to bottom contour'),
            MeasurementDefinition(name='back width', start_landmark_id=7, end_landmark_id=33, description='/'),
            MeasurementDefinition(name='chest', start_landmark_id=16, end_landmark_id=24, description='/'),
            MeasurementDefinition(name='sleeve width', start_landmark_id=16, end_landmark_id=35, description='35: intersection of perpendicular line from 16 to sleeve contour'),
            MeasurementDefinition(name='sleeve length', start_landmark_id=29, end_landmark_id=33, description='/'),
        ),
    ),

    'vest': GarmentIQClassSchema(
        name='vest',
        keypoints=(
            GarmentIQKeypoint(id=1, name=None),
            GarmentIQKeypoint(id=2, name='neck_left_outer'),
            GarmentIQKeypoint(id=3, name=None),
            GarmentIQKeypoint(id=4, name=None),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name=None),
            GarmentIQKeypoint(id=7, name='shoulder_left_top'),
            GarmentIQKeypoint(id=8, name='side_seam_left_upper'),
            GarmentIQKeypoint(id=9, name=None),
            GarmentIQKeypoint(id=10, name=None),
            GarmentIQKeypoint(id=11, name=None),
            GarmentIQKeypoint(id=12, name=None),
            GarmentIQKeypoint(id=13, name=None),
            GarmentIQKeypoint(id=14, name='side_seam_right_upper'),
            GarmentIQKeypoint(id=15, name='shoulder_right'),
        ),
        derived_landmarks=(
            DerivedLandmark(
                id=16,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '2'), ('p2_id', '4'), ('p3_id', '11'), ('p4_id', '10'), ('p5_id', '12'), ('direction', 'parallel')),
                neighbor_landmark_ids=(10, 11),
            ),
        ),
        measurements=(
            MeasurementDefinition(name='front length', start_landmark_id=2, end_landmark_id=16, description='16: intersection of vertical line from 2 to bottom contour'),
            MeasurementDefinition(name='back width', start_landmark_id=7, end_landmark_id=15, description='/'),
            MeasurementDefinition(name='chest', start_landmark_id=8, end_landmark_id=14, description='/'),
        ),
    ),

    'short sleeve dress': GarmentIQClassSchema(
        name='short sleeve dress',
        keypoints=(
            GarmentIQKeypoint(id=1, name=None),
            GarmentIQKeypoint(id=2, name='neck_left_outer'),
            GarmentIQKeypoint(id=3, name=None),
            GarmentIQKeypoint(id=4, name=None),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name=None),
            GarmentIQKeypoint(id=7, name=None),
            GarmentIQKeypoint(id=8, name=None),
            GarmentIQKeypoint(id=9, name=None),
            GarmentIQKeypoint(id=10, name=None),
            GarmentIQKeypoint(id=11, name=None),
            GarmentIQKeypoint(id=12, name='armpit_left'),
            GarmentIQKeypoint(id=13, name=None),
            GarmentIQKeypoint(id=14, name='side_seam_left_upper_mid'),
            GarmentIQKeypoint(id=15, name='waist_left'),
            GarmentIQKeypoint(id=16, name=None),
            GarmentIQKeypoint(id=17, name=None),
            GarmentIQKeypoint(id=18, name=None),
            GarmentIQKeypoint(id=19, name=None),
            GarmentIQKeypoint(id=20, name=None),
            GarmentIQKeypoint(id=21, name='waist_right'),
            GarmentIQKeypoint(id=22, name='side_seam_right_upper_mid'),
            GarmentIQKeypoint(id=23, name=None),
            GarmentIQKeypoint(id=24, name='armpit_right'),
            GarmentIQKeypoint(id=25, name=None),
            GarmentIQKeypoint(id=26, name=None),
            GarmentIQKeypoint(id=27, name='cuff_right_outer'),
            GarmentIQKeypoint(id=28, name=None),
            GarmentIQKeypoint(id=29, name='shoulder_right_top'),
        ),
        derived_landmarks=(
            DerivedLandmark(
                id=30,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '2'), ('p2_id', '4'), ('p3_id', '18'), ('p4_id', '17'), ('p5_id', '19'), ('direction', 'parallel')),
                neighbor_landmark_ids=(17, 18),
            ),
            DerivedLandmark(
                id=31,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '12'), ('p2_id', '7'), ('p3_id', '9'), ('p4_id', '7'), ('p5_id', '9'), ('direction', 'perpendicular')),
                neighbor_landmark_ids=(7, 8),
            ),
        ),
        measurements=(
            MeasurementDefinition(name='full length', start_landmark_id=2, end_landmark_id=30, description='30: intersection of vertical line from 2 to bottom contour'),
            MeasurementDefinition(name='chest', start_landmark_id=12, end_landmark_id=24, description='/'),
            MeasurementDefinition(name='sleeve width', start_landmark_id=12, end_landmark_id=31, description='31: intersection of perpendicular line from 12 to sleeve contour'),
            MeasurementDefinition(name='waist', start_landmark_id=14, end_landmark_id=22, description='/'),
            MeasurementDefinition(name='hips', start_landmark_id=15, end_landmark_id=21, description='/'),
            MeasurementDefinition(name='sleeve length', start_landmark_id=27, end_landmark_id=29, description='/'),
        ),
    ),

    'long sleeve dress': GarmentIQClassSchema(
        name='long sleeve dress',
        keypoints=(
            GarmentIQKeypoint(id=1, name=None),
            GarmentIQKeypoint(id=2, name='neck_left_outer'),
            GarmentIQKeypoint(id=3, name=None),
            GarmentIQKeypoint(id=4, name=None),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name=None),
            GarmentIQKeypoint(id=7, name=None),
            GarmentIQKeypoint(id=8, name=None),
            GarmentIQKeypoint(id=9, name=None),
            GarmentIQKeypoint(id=10, name=None),
            GarmentIQKeypoint(id=11, name=None),
            GarmentIQKeypoint(id=12, name=None),
            GarmentIQKeypoint(id=13, name=None),
            GarmentIQKeypoint(id=14, name=None),
            GarmentIQKeypoint(id=15, name=None),
            GarmentIQKeypoint(id=16, name='armpit_left'),
            GarmentIQKeypoint(id=17, name=None),
            GarmentIQKeypoint(id=18, name='side_seam_left_upper_mid'),
            GarmentIQKeypoint(id=19, name='waist_left'),
            GarmentIQKeypoint(id=20, name=None),
            GarmentIQKeypoint(id=21, name=None),
            GarmentIQKeypoint(id=22, name=None),
            GarmentIQKeypoint(id=23, name=None),
            GarmentIQKeypoint(id=24, name=None),
            GarmentIQKeypoint(id=25, name='waist_right'),
            GarmentIQKeypoint(id=26, name='side_seam_right_upper_mid'),
            GarmentIQKeypoint(id=27, name=None),
            GarmentIQKeypoint(id=28, name='armpit_right'),
            GarmentIQKeypoint(id=29, name=None),
            GarmentIQKeypoint(id=30, name=None),
            GarmentIQKeypoint(id=31, name=None),
            GarmentIQKeypoint(id=32, name=None),
            GarmentIQKeypoint(id=33, name='cuff_right_outer'),
            GarmentIQKeypoint(id=34, name=None),
            GarmentIQKeypoint(id=35, name=None),
            GarmentIQKeypoint(id=36, name=None),
            GarmentIQKeypoint(id=37, name='shoulder_right_top'),
        ),
        derived_landmarks=(
            DerivedLandmark(
                id=38,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '16'), ('p2_id', '7'), ('p3_id', '9'), ('p4_id', '7'), ('p5_id', '9'), ('direction', 'perpendicular')),
                neighbor_landmark_ids=(8, 16),
            ),
            DerivedLandmark(
                id=39,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '2'), ('p2_id', '4'), ('p3_id', '22'), ('p4_id', '21'), ('p5_id', '23'), ('direction', 'parallel')),
                neighbor_landmark_ids=(21, 22),
            ),
        ),
        measurements=(
            MeasurementDefinition(name='full length', start_landmark_id=2, end_landmark_id=39, description='39: intersection of vertical line from 2 to bottom contour'),
            MeasurementDefinition(name='chest', start_landmark_id=16, end_landmark_id=28, description='/'),
            MeasurementDefinition(name='sleeve width', start_landmark_id=16, end_landmark_id=38, description='38: intersection of perpendicular line from 16 to sleeve contour'),
            MeasurementDefinition(name='waist', start_landmark_id=18, end_landmark_id=26, description='/'),
            MeasurementDefinition(name='hips', start_landmark_id=19, end_landmark_id=25, description='/'),
            MeasurementDefinition(name='sleeve length', start_landmark_id=33, end_landmark_id=37, description='/'),
        ),
    ),

    'vest dress': GarmentIQClassSchema(
        name='vest dress',
        keypoints=(
            GarmentIQKeypoint(id=1, name=None),
            GarmentIQKeypoint(id=2, name='neck_left_outer'),
            GarmentIQKeypoint(id=3, name=None),
            GarmentIQKeypoint(id=4, name=None),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name=None),
            GarmentIQKeypoint(id=7, name=None),
            GarmentIQKeypoint(id=8, name='side_seam_left_upper'),
            GarmentIQKeypoint(id=9, name='waist_left'),
            GarmentIQKeypoint(id=10, name='hip_left'),
            GarmentIQKeypoint(id=11, name=None),
            GarmentIQKeypoint(id=12, name=None),
            GarmentIQKeypoint(id=13, name=None),
            GarmentIQKeypoint(id=14, name=None),
            GarmentIQKeypoint(id=15, name=None),
            GarmentIQKeypoint(id=16, name='hip_right'),
            GarmentIQKeypoint(id=17, name='wast_right'),
            GarmentIQKeypoint(id=18, name='side_seam_right_upper'),
            GarmentIQKeypoint(id=19, name=None),
        ),
        derived_landmarks=(
            DerivedLandmark(
                id=20,
                name='custom_landmark',
                function='derive_keypoint_coord',
                parameters=(('p1_id', '2'), ('p2_id', '4'), ('p3_id', '13'), ('p4_id', '12'), ('p5_id', '14'), ('direction', 'parallel')),
                neighbor_landmark_ids=(12, 13),
            ),
        ),
        measurements=(
            MeasurementDefinition(name='full length', start_landmark_id=2, end_landmark_id=20, description='20: intersection of vertical line from 2 to bottom contour'),
            MeasurementDefinition(name='chest', start_landmark_id=8, end_landmark_id=18, description='/'),
            MeasurementDefinition(name='waist', start_landmark_id=9, end_landmark_id=17, description='/'),
            MeasurementDefinition(name='hips', start_landmark_id=10, end_landmark_id=16, description='/'),
        ),
    ),

    'trousers': GarmentIQClassSchema(
        name='trousers',
        keypoints=(
            GarmentIQKeypoint(id=1, name='waist_left'),
            GarmentIQKeypoint(id=2, name='waist_center'),
            GarmentIQKeypoint(id=3, name='waist_right'),
            GarmentIQKeypoint(id=4, name='side_seam_left_upper'),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name='hem_left_outer'),
            GarmentIQKeypoint(id=7, name=None),
            GarmentIQKeypoint(id=8, name=None),
            GarmentIQKeypoint(id=9, name='crotch_apex'),
            GarmentIQKeypoint(id=10, name=None),
            GarmentIQKeypoint(id=11, name=None),
            GarmentIQKeypoint(id=12, name=None),
            GarmentIQKeypoint(id=13, name=None),
            GarmentIQKeypoint(id=14, name='outer_right_seam_upper'),
        ),
        derived_landmarks=(
        ),
        measurements=(
            MeasurementDefinition(name='waist', start_landmark_id=1, end_landmark_id=3, description='/'),
            MeasurementDefinition(name='full length', start_landmark_id=1, end_landmark_id=6, description='/'),
            MeasurementDefinition(name='front rise', start_landmark_id=2, end_landmark_id=9, description='/'),
            MeasurementDefinition(name='hips', start_landmark_id=4, end_landmark_id=14, description='/'),
        ),
    ),

    'shorts': GarmentIQClassSchema(
        name='shorts',
        keypoints=(
            GarmentIQKeypoint(id=1, name='waist_left'),
            GarmentIQKeypoint(id=2, name='waist_center'),
            GarmentIQKeypoint(id=3, name='waist_right'),
            GarmentIQKeypoint(id=4, name='side_seam_left_mid'),
            GarmentIQKeypoint(id=5, name='hem_left_outer'),
            GarmentIQKeypoint(id=6, name=None),
            GarmentIQKeypoint(id=7, name='crotch_apex'),
            GarmentIQKeypoint(id=8, name=None),
            GarmentIQKeypoint(id=9, name=None),
            GarmentIQKeypoint(id=10, name='side_seam_right_mid'),
        ),
        derived_landmarks=(
        ),
        measurements=(
            MeasurementDefinition(name='waist', start_landmark_id=1, end_landmark_id=3, description='/'),
            MeasurementDefinition(name='full length', start_landmark_id=1, end_landmark_id=5, description='/'),
            MeasurementDefinition(name='front rise', start_landmark_id=2, end_landmark_id=7, description='/'),
            MeasurementDefinition(name='hips', start_landmark_id=4, end_landmark_id=10, description='/'),
        ),
    ),

    'skirt': GarmentIQClassSchema(
        name='skirt',
        keypoints=(
            GarmentIQKeypoint(id=1, name='waist_left'),
            GarmentIQKeypoint(id=2, name='waist_center'),
            GarmentIQKeypoint(id=3, name='waist_right'),
            GarmentIQKeypoint(id=4, name='side_seam_left'),
            GarmentIQKeypoint(id=5, name=None),
            GarmentIQKeypoint(id=6, name='hem_center'),
            GarmentIQKeypoint(id=7, name=None),
            GarmentIQKeypoint(id=8, name='side_seam_right'),
        ),
        derived_landmarks=(
        ),
        measurements=(
            MeasurementDefinition(name='waist', start_landmark_id=1, end_landmark_id=3, description='/'),
            MeasurementDefinition(name='full length', start_landmark_id=2, end_landmark_id=6, description='/'),
            MeasurementDefinition(name='hips', start_landmark_id=4, end_landmark_id=8, description='/'),
        ),
    ),

}


def validate_garmentiq_schemas() -> None:
    """Raise ValueError if a detector schema has inconsistent IDs/references."""
    for class_name, schema in GARMENTIQ_SCHEMAS.items():
        direct_ids = [point.id for point in schema.keypoints]
        expected_ids = list(range(1, len(schema.keypoints) + 1))
        if direct_ids != expected_ids:
            raise ValueError(f"{class_name}: direct keypoint IDs must be contiguous and one-based")

        derived_ids = [point.id for point in schema.derived_landmarks]
        if len(derived_ids) != len(set(derived_ids)):
            raise ValueError(f"{class_name}: duplicate derived landmark IDs")
        if set(direct_ids) & set(derived_ids):
            raise ValueError(f"{class_name}: derived IDs overlap direct model IDs")

        available_ids = set(direct_ids) | set(derived_ids)
        for measurement in schema.measurements:
            for landmark_id in (measurement.start_landmark_id, measurement.end_landmark_id):
                if landmark_id not in available_ids:
                    raise ValueError(
                        f"{class_name}: measurement {measurement.name!r} references "
                        f"unknown landmark ID {landmark_id}"
                    )

        for derived in schema.derived_landmarks:
            if not derived.function:
                raise ValueError(f"{class_name}: derived landmark {derived.id} has no function")
            for neighbor_id in derived.neighbor_landmark_ids:
                if neighbor_id not in direct_ids:
                    raise ValueError(
                        f"{class_name}: derived landmark {derived.id} references "
                        f"unknown neighbor ID {neighbor_id}"
                    )


validate_garmentiq_schemas()
