import numpy as np
import pytest

from motion.transforms import (
    apply_transform,
    compose,
    from_homogeneous,
    identity,
    invert,
    matrix_to_similarity,
    similarity_to_matrix,
    to_homogeneous,
)


def test_identity():
    I = identity()
    assert np.allclose(I, np.eye(3))


def test_compose_invert_roundtrip():
    A = np.array([[1, 0, 5], [0, 1, 3], [0, 0, 1]], dtype=float)
    B = np.array([[0, -1, 2], [1, 0, -1], [0, 0, 1]], dtype=float)
    C = compose(A, B)
    assert np.allclose(compose(C, invert(C)), identity(), atol=1e-9)


def test_from_to_homogeneous():
    M = np.array([[2, 0, 10], [0, 2, 20]], dtype=float)
    H = to_homogeneous(M)
    assert H.shape == (3, 3)
    assert np.allclose(from_homogeneous(H), M)


def test_compose_applies_first_arg_then_second_to_points():
    shift = np.array([[1, 0, 5], [0, 1, 3], [0, 0, 1]], dtype=float)
    rot180 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
    point = np.array([[1.0, 1.0]])  # shift -> (6,4), rotate -> (-6,-4)
    assert np.allclose(apply_transform(compose(shift, rot180), point), [[-6, -4]])


def test_similarity_roundtrip():
    params = np.array([12.0, -7.0, 0.3, np.log(1.2)])
    recovered = matrix_to_similarity(similarity_to_matrix(params))
    assert np.allclose(recovered, params, atol=1e-9)


def test_matrix_to_similarity_reads_tx_ty_theta_scale():
    params = matrix_to_similarity(similarity_to_matrix([0, 0, -0.5, np.log(2.0)]))
    assert params[2] == pytest.approx(-0.5)
    assert params[3] == pytest.approx(np.log(2.0))


def test_degenerate_transform_raises():
    with pytest.raises(ValueError):
        matrix_to_similarity(np.zeros((3, 3)))
    with pytest.raises(np.linalg.LinAlgError):
        invert(np.zeros((2, 3)))
