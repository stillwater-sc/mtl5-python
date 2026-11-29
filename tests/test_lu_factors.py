"""The factors of the dense LU: L, U, pivots and perm (#188).

``mtl5.lu(A)`` factors with partial pivoting, P A = L U, and keeps the packed
factor and LAPACK's interchange record. These tests pin the convention for
every element type ``lu`` supports: ``A[perm] == L @ U``, L unit lower
triangular with |lᵢⱼ| ≤ 1, U upper triangular, and ``perm`` the interchanges
of ``pivots`` applied in order.
"""

import numpy as np
import pytest

import mtl5

N = 6

# A matrix whose first column forces an interchange at the first step.
SWAP = np.array([[1.0, 2.0], [3.0, 4.0]])


def _matrix(seed=0, n=N):
    return np.random.default_rng(seed).standard_normal((n, n))


def _perm_from_pivots(pivots):
    p = np.arange(len(pivots))
    for k, r in enumerate(pivots):
        p[[k, r]] = p[[r, k]]
    return p


def _check_factors(f, A, tol):
    L, U = np.asarray(f.L.to_numpy()), np.asarray(f.U.to_numpy())
    perm, pivots = np.asarray(f.perm), np.asarray(f.pivots)
    n = A.shape[0]
    assert perm.dtype == np.int64 and pivots.dtype == np.int64
    assert np.array_equal(np.sort(perm), np.arange(n))
    assert np.array_equal(perm, _perm_from_pivots(pivots))
    assert (pivots >= np.arange(n)).all() and (pivots < n).all()
    assert np.array_equal(np.triu(L, 1), np.zeros((n, n)))
    assert np.array_equal(np.diag(L), np.ones(n))
    assert np.array_equal(np.tril(U, -1), np.zeros((n, n)))
    assert np.abs(L).max() <= 1.0  # partial pivoting
    err = np.abs(A[perm] - L @ U).max() / np.abs(A).max()
    assert err < tol


@pytest.mark.parametrize("np_dtype, tol", [(np.float64, 1e-14), (np.float32, 1e-5)])
def test_native_factors(np_dtype, tol):
    A = _matrix(1).astype(np_dtype)
    f = mtl5.lu(mtl5.matrix(A))
    _check_factors(f, A.astype(np.float64), tol)
    assert f.L.dtype == f.U.dtype == ("f64" if np_dtype is np.float64 else "f32")


@pytest.mark.parametrize("np_dtype, tol", [(np.complex128, 1e-14), (np.complex64, 1e-5)])
def test_complex_factors(np_dtype, tol):
    rng = np.random.default_rng(2)
    A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))).astype(np_dtype)
    f = mtl5.lu(mtl5.matrix(A))
    L, U = f.L.to_numpy(), f.U.to_numpy()
    perm = np.asarray(f.perm)
    assert np.array_equal(perm, _perm_from_pivots(np.asarray(f.pivots)))
    assert np.array_equal(np.diag(L), np.ones(N))
    assert np.array_equal(np.tril(U, -1), np.zeros((N, N)))
    assert np.abs(L).max() <= 1.0 + 1e-6
    assert np.abs(A[perm] - L @ U).max() / np.abs(A).max() < tol


@pytest.mark.parametrize(
    "dtype, tol",
    [("posit32", 1e-6), ("cfloat32", 1e-6), ("dd_cascade", 1e-14), ("posit16", 1e-2)],
)
def test_universal_factors(dtype, tol):
    A = _matrix(3)
    f = mtl5.lu(mtl5.convert(A, dtype))
    assert f.L.dtype == f.U.dtype == dtype
    _check_factors(f, A, tol)


def test_a_known_interchange():
    f = mtl5.lu(mtl5.matrix(SWAP))
    assert np.asarray(f.pivots).tolist() == [1, 1]  # step 0 swaps rows 0 and 1
    assert np.asarray(f.perm).tolist() == [1, 0]
    np.testing.assert_array_equal(f.L.to_numpy(), [[1.0, 0.0], [1.0 / 3.0, 1.0]])
    np.testing.assert_allclose(f.U.to_numpy(), [[3.0, 4.0], [0.0, 2.0 - 4.0 / 3.0]])


def test_the_factors_are_copies():
    f = mtl5.lu(mtl5.matrix(_matrix(4)))
    U = f.U.to_numpy()
    U[0, 0] = 1e300  # changes this copy, not the factorization
    assert f.U.to_numpy()[0, 0] != 1e300
    assert not f.L.is_view


def test_perm_composes_several_interchanges():
    # Pivoting that moves a row twice: perm is not the pivot record itself.
    A = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [4.0, 3.0, 1.0]])
    f = mtl5.lu(mtl5.matrix(A))
    pivots, perm = np.asarray(f.pivots), np.asarray(f.perm)
    assert not np.array_equal(pivots, perm)
    np.testing.assert_allclose(A[perm], f.L.to_numpy() @ f.U.to_numpy(), atol=1e-15)
