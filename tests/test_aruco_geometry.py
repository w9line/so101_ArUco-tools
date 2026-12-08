"""Hardware-independent tests for ArUco coordinate geometry."""

import pytest

from robovlm.aruco_geometry import (
    compose_transforms,
    invert_transform,
    pixel_ray_plane_intersection,
    transform_point,
    validate_transform,
)


def test_identity_transform_is_accepted_and_canonicalized() -> None:
    identity = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))

    assert validate_transform(identity) == (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def test_transform_validation_rejects_non_rigid_matrices() -> None:
    invalid = (
        ((2, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)),
        ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 1, 1)),
    )

    for matrix in invalid:
        with pytest.raises(ValueError):
            validate_transform(matrix)


def test_invert_transform_swaps_frame_direction_and_translation() -> None:
    target_from_source = (
        (0, -1, 0, 2),
        (1, 0, 0, 3),
        (0, 0, 1, 4),
        (0, 0, 0, 1),
    )

    assert invert_transform(target_from_source) == (
        (0.0, 1.0, 0.0, -3.0),
        (-1.0, 0.0, 0.0, 2.0),
        (0.0, 0.0, 1.0, -4.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def test_transform_point_maps_source_coordinates_into_target() -> None:
    target_from_source = (
        (0, -1, 0, 2),
        (1, 0, 0, 3),
        (0, 0, 1, 4),
        (0, 0, 0, 1),
    )

    assert transform_point(target_from_source, (1, 0, 0)) == (2.0, 4.0, 4.0)


def test_compose_transforms_applies_source_to_mid_then_mid_to_target() -> None:
    target_from_mid = (
        (0, -1, 0, 2),
        (1, 0, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    )
    mid_from_source = (
        (1, 0, 0, 1),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    )

    assert compose_transforms(target_from_mid, mid_from_source) == (
        (0.0, -1.0, 0.0, 2.0),
        (1.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def test_pixel_ray_intersects_plane_in_front_of_camera() -> None:
    camera_matrix = ((100, 0, 50), (0, 100, 40), (0, 0, 1))
    camera_to_world = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))

    center_hit = pixel_ray_plane_intersection(
        (50, 40), camera_matrix, camera_to_world, (0, 0, 5), (0, 0, 1)
    )
    off_center_hit = pixel_ray_plane_intersection(
        (70, 60), camera_matrix, camera_to_world, (0, 0, 5), (0, 0, 1)
    )

    assert center_hit == (0.0, 0.0, 5.0)
    assert off_center_hit == (1.0, 1.0, 5.0)


def test_ray_plane_intersection_applies_camera_pose_and_skew() -> None:
    camera_matrix = ((100, 10, 50), (0, 200, 40), (0, 0, 1))
    camera_to_target = (
        (0, 0, 1, 1),
        (0, 1, 0, 2),
        (-1, 0, 0, 3),
        (0, 0, 0, 1),
    )

    hit = pixel_ray_plane_intersection(
        (50, 40), camera_matrix, camera_to_target, (6, 2, 3), (1, 0, 0)
    )

    assert hit == (6.0, 2.0, 3.0)


def test_ray_plane_intersection_returns_none_for_parallel_or_behind_plane() -> None:
    camera_matrix = ((100, 0, 50), (0, 100, 40), (0, 0, 1))
    camera_to_world = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))

    parallel = pixel_ray_plane_intersection(
        (50, 40), camera_matrix, camera_to_world, (1, 0, 0), (1, 0, 0)
    )
    behind = pixel_ray_plane_intersection(
        (50, 40), camera_matrix, camera_to_world, (0, 0, -1), (0, 0, 1)
    )

    assert parallel is None
    assert behind is None


def test_geometry_functions_reject_malformed_or_non_finite_inputs() -> None:
    with pytest.raises(ValueError):
        validate_transform(((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    with pytest.raises(ValueError):
        validate_transform(((True, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    with pytest.raises(ValueError):
        validate_transform(((float("nan"), 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))

    with pytest.raises(ValueError):
        pixel_ray_plane_intersection(
            (50, 40), ((0, 0, 50), (0, 100, 40), (0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            (0, 0, 5), (0, 0, 1),
        )
    with pytest.raises(ValueError):
        pixel_ray_plane_intersection(
            (50, 40), ((100, 0, 50), (0, 100, 40), (0, 0, 1)),
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            (0, 0, 5), (0, 0, 0),
        )
