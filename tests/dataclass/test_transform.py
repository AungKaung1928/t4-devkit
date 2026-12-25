from __future__ import annotations

import numpy as np
from pyquaternion import Quaternion

from t4_devkit.dataclass.transform import HomogeneousMatrix, TransformBuffer


def test_tf_buffer(dummy_tf_buffer) -> None:
    # (position)
    pos1 = dummy_tf_buffer.do_transform(src="base_link", dst="base_link", position=(1, 0, 0))
    assert isinstance(pos1, np.ndarray)
    assert np.allclose(pos1, (1, 0, 0))

    # (rotation)
    rot1 = dummy_tf_buffer.do_transform(
        src="base_link",
        dst="base_link",
        rotation=(1, 0, 0, 0),
    )
    assert isinstance(rot1, Quaternion)
    assert np.allclose(rot1.rotation_matrix, np.eye(3))

    # (position, rotation)
    pos2, rot2 = dummy_tf_buffer.do_transform(
        src="base_link",
        dst="base_link",
        position=(1, 0, 0),
        rotation=(1, 0, 0, 0),
    )
    assert isinstance(pos2, np.ndarray)
    assert np.allclose(pos2, (1, 0, 0))
    assert isinstance(rot2, Quaternion)
    assert np.allclose(rot2.rotation_matrix, np.eye(3))

    # matrix
    cam2ego = HomogeneousMatrix((2, 2, 2), (1, 0, 0, 0), src="camera", dst="base_link")
    mat = dummy_tf_buffer.do_transform(src="base_link", dst="camera", matrix=cam2ego)
    assert np.allclose(
        mat.matrix,
        np.array(
            [
                [1, 0, 0, 3],
                [0, 1, 0, 3],
                [0, 0, 1, 3],
                [0, 0, 0, 1],
            ],
        ),
    )


def test_homogeneous_matrix_transform() -> None:
    ego2map = HomogeneousMatrix((1, 0, 0), (1, 0, 0, 0), src="base_link", dst="map")
    # transform(position)
    pos1_1 = ego2map.transform((1, 0, 0))
    assert np.allclose(pos1_1, np.array((2, 0, 0)))

    # transform(position=)
    pos1_2 = ego2map.transform(position=(1, 0, 0))
    assert np.allclose(pos1_2, np.array((2, 0, 0)))

    # transform(rotation)
    rot1_1 = ego2map.transform((1, 0, 0, 0))
    assert np.allclose(rot1_1.rotation_matrix, np.eye(3))

    # transform(rotation)
    rot1_2 = ego2map.transform(rotation=(1, 0, 0, 0))
    assert np.allclose(rot1_2.rotation_matrix, np.eye(3))

    # transform(position, rotation)
    pos2_1, rot2_1 = ego2map.transform((1, 0, 0), (1, 0, 0, 0))
    assert np.allclose(pos2_1, np.array((2, 0, 0)))
    assert np.allclose(rot2_1.rotation_matrix, np.eye(3))

    # transform(position=, rotation=)
    pos2_2, rot2_2 = ego2map.transform(position=(1, 0, 0), rotation=(1, 0, 0, 0))
    assert np.allclose(pos2_2, np.array((2, 0, 0)))
    assert np.allclose(rot2_2.rotation_matrix, np.eye(3))

    # transform(position, rotation=)
    pos2_3, rot2_3 = ego2map.transform((1, 0, 0), rotation=(1, 0, 0, 0))
    assert np.allclose(pos2_3, np.array((2, 0, 0)))
    assert np.allclose(rot2_3.rotation_matrix, np.eye(3))

    # transform(matrix)
    map2ego = HomogeneousMatrix((-1, 0, 0), (1, 0, 0, 0), src="map", dst="base_link")
    mat1 = ego2map.transform(map2ego)
    assert np.allclose(mat1.matrix, np.eye(4))
    assert np.allclose(mat1.position, np.zeros(3))
    assert np.allclose(mat1.rotation_matrix, np.eye(3))

    # transform(matrix=)
    mat2 = ego2map.transform(matrix=map2ego)
    assert np.allclose(mat2.matrix, np.eye(4))
    assert np.allclose(mat2.position, np.zeros(3))
    assert np.allclose(mat2.rotation_matrix, np.eye(3))


def test_homogenous_matrix_dot():
    ego2map = HomogeneousMatrix((1, 1, 1), (1, 0, 0, 0), src="base_link", dst="map")
    cam2ego = HomogeneousMatrix((2, 2, 2), (1, 0, 0, 0), src="camera", dst="base_link")
    cam2map = ego2map.dot(cam2ego)
    assert np.allclose(
        cam2map.matrix,
        np.array(
            [
                [1, 0, 0, 3],
                [0, 1, 0, 3],
                [0, 0, 1, 3],
                [0, 0, 0, 1],
            ],
        ),
    )
    assert np.allclose(cam2map.position, np.array([3, 3, 3]))  # cam position in map coords
    assert np.allclose(cam2map.rotation_matrix, np.eye(3))  # cam rotation matrix in map coords
    assert cam2map.src == "camera"
    assert cam2map.dst == "map"


def test_homogenous_matrix_inv():
    matrix = np.array(
        [
            [0.70710678, -0.70710678, 0.0, 1.0],
            [0.70710678, 0.70710678, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    ego2map = HomogeneousMatrix.from_matrix(matrix, src="base_link", dst="map")
    inv = ego2map.inv()
    assert np.allclose(
        inv.matrix,
        np.array(
            [
                [0.70710678, 0.70710678, 0.0, -2.12132034],
                [-0.70710678, 0.70710678, 0.0, -0.70710678],
                [0.0, 0.0, 1.0, -3.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    assert np.allclose(inv.position, np.array([-2.12132034, -0.70710678, -3.0]))
    assert np.allclose(
        inv.rotation_matrix,
        np.array(
            [
                [0.70710678, 0.70710678, 0.0],
                [-0.70710678, 0.70710678, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
    )


def test_homogenous_matrix_inv_swaps_frames():
    ego2map = HomogeneousMatrix(
        (10, 0, 0), (0.7071067811865476, 0, 0, 0.7071067811865476), src="base_link", dst="map"
    )
    map2ego = ego2map.inv()
    assert map2ego.src == "map"
    assert map2ego.dst == "base_link"

    # a transform followed by its inverse is the identity of the source frame
    identity = map2ego.dot(ego2map)
    assert np.allclose(identity.matrix, np.eye(4))
    assert identity.src == "base_link"
    assert identity.dst == "base_link"


def test_tf_buffer_inverse_lookup_chain():
    tf_buffer = TransformBuffer()
    tf_buffer.set_transform(
        HomogeneousMatrix(
            (10, 0, 0), (0.7071067811865476, 0, 0, 0.7071067811865476), src="base_link", dst="map"
        )
    )
    tf_buffer.set_transform(
        HomogeneousMatrix((1, 0, 2), (1, 0, 0, 0), src="lidar", dst="base_link")
    )

    map2ego = tf_buffer.lookup_transform("map", "base_link")
    ego2lidar = tf_buffer.lookup_transform("base_link", "lidar")
    assert (map2ego.src, map2ego.dst) == ("map", "base_link")
    assert (ego2lidar.src, ego2lidar.dst) == ("base_link", "lidar")

    # map -> base_link -> lidar, built from the two inverses stored by the buffer
    map2lidar = ego2lidar.dot(map2ego)
    assert (map2lidar.src, map2lidar.dst) == ("map", "lidar")

    # a point 5 m in front of the lidar goes to the map and comes back
    point_in_map = tf_buffer.lookup_transform("base_link", "map").transform(
        tf_buffer.do_transform("lidar", "base_link", position=(5, 0, 0))
    )
    assert np.allclose(point_in_map, (10, 6, 2))
    assert np.allclose(map2lidar.transform(point_in_map), (5, 0, 0))
