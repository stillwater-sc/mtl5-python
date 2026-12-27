"""Tests for dense matrix operations and linear solve across precisions."""

import numpy as np
import numpy.testing as npt
import pytest

import mtl5


class TestZeroCopyMatrixF64:
    def test_zero_copy_from_numpy(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        M = mtl5.matrix(a)
        assert isinstance(M, mtl5.DenseMatrix_f64)
        assert M.is_view
        assert M.shape == (2, 2)

    def test_shares_memory(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        M = mtl5.matrix(a)
        M[0, 1] = 99.0
        assert a[0, 1] == 99.0

    def test_numpy_to_mtl5_to_numpy_shares_memory(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        M = mtl5.matrix(a)
        b = M.to_numpy()
        b[1, 0] = 42.0
        assert a[1, 0] == 42.0

    def test_copy_is_independent(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        M = mtl5.matrix_copy(a)
        assert not M.is_view
        M[0, 0] = 99.0
        assert a[0, 0] == 1.0

    def test_device(self):
        M = mtl5.matrix(np.eye(2))
        assert M.device == "cpu"

    def test_repr(self):
        M = mtl5.matrix(np.eye(3))
        r = repr(M)
        assert "DenseMatrix_f64" in r
        assert "view" in r


class TestZeroCopyMatrixF32:
    def test_zero_copy_f32(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        M = mtl5.matrix(a)
        assert isinstance(M, mtl5.DenseMatrix_f32)
        assert M.dtype == "f32"

    def test_to_numpy_preserves_dtype(self):
        a = np.eye(3, dtype=np.float32)
        M = mtl5.matrix(a)
        result = M.to_numpy()
        assert result.dtype == np.float32


class TestMatrixInt:
    def test_i32(self):
        a = np.array([[1, 2], [3, 4]], dtype=np.int32)
        M = mtl5.matrix(a)
        assert isinstance(M, mtl5.DenseMatrix_i32)

    def test_i64(self):
        a = np.array([[1, 2], [3, 4]], dtype=np.int64)
        M = mtl5.matrix(a)
        assert isinstance(M, mtl5.DenseMatrix_i64)


class TestSolveF64:
    def test_simple_system_ndarray(self):
        A = np.array([[2.0, 1.0], [1.0, 3.0]])
        b = np.array([5.0, 7.0])
        x = mtl5.solve(A, b)
        assert x.dtype == np.float64
        npt.assert_allclose(A @ x, b, atol=1e-14)

    def test_simple_system_views(self):
        A_np = np.array([[2.0, 1.0], [1.0, 3.0]])
        b_np = np.array([5.0, 7.0])
        A = mtl5.matrix(A_np)
        b = mtl5.vector(b_np)
        x = mtl5.solve(A, b)
        assert isinstance(x, mtl5.DenseVector_f64)

    def test_identity(self):
        n = 5
        A = np.eye(n)
        b = np.arange(1.0, n + 1.0)
        x = mtl5.solve(A, b)
        npt.assert_allclose(x, b, atol=1e-14)

    def test_matches_numpy(self, rng):
        n = 50
        A = rng.standard_normal((n, n))
        A += n * np.eye(n)
        b = rng.standard_normal(n)
        x_mtl5 = mtl5.solve(A, b)
        x_numpy = np.linalg.solve(A, b)
        npt.assert_allclose(x_mtl5, x_numpy, rtol=1e-10)


class TestSolveF32:
    def test_simple_system(self):
        A = np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.float32)
        b = np.array([5.0, 7.0], dtype=np.float32)
        x = mtl5.solve(A, b)
        assert x.dtype == np.float32
        npt.assert_allclose(A @ x, b, atol=1e-5)


class TestSolveErrors:
    def test_non_square_raises(self):
        with pytest.raises(ValueError):
            mtl5.solve(np.ones((2, 3)), np.ones(2))

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError):
            mtl5.solve(np.eye(3), np.ones(4))


class TestRealMatrixNorms:
    """frobenius_norm and the matrix norm() take real f32/f64 matrices, with the
    complex overloads' semantics (#151). A non-square, non-symmetric matrix, so
    the column-sum and row-sum norms differ."""

    A = np.array([[1.0, -7.0, 2.0], [-3.0, 4.0, 0.5]])

    @pytest.fixture(params=[(np.float64, 1e-15), (np.float32, 1e-6)], ids=["f64", "f32"])
    def real(self, request):
        return request.param

    def test_frobenius_norm(self, real):
        dt, tol = real
        a = self.A.astype(dt)
        got = mtl5.frobenius_norm(mtl5.matrix(a))
        assert isinstance(got, float)
        assert got == pytest.approx(np.linalg.norm(a.astype(np.float64), "fro"), rel=tol)

    @pytest.mark.parametrize("ord,np_ord", [(1, 1), (-1, np.inf), (2, "fro")])
    def test_norm(self, real, ord, np_ord):
        dt, tol = real
        a = self.A.astype(dt)
        got = mtl5.norm(mtl5.matrix(a), ord)
        assert isinstance(got, float)
        assert got == pytest.approx(np.linalg.norm(a.astype(np.float64), np_ord), rel=tol)

    def test_default_ord_is_frobenius(self, real):
        dt, tol = real
        a = self.A.astype(dt)
        assert mtl5.norm(mtl5.matrix(a)) == pytest.approx(np.linalg.norm(a, "fro"), rel=tol)

    def test_owned_and_view_agree(self):
        view = mtl5.matrix(self.A)
        owned = mtl5.matrix_copy(self.A)
        assert view.is_view and not owned.is_view
        assert mtl5.frobenius_norm(view) == mtl5.frobenius_norm(owned)
        assert mtl5.norm(view, 1) == mtl5.norm(owned, 1)

    def test_ord_2_is_not_the_spectral_norm(self):
        """The difference from np.linalg.norm(A, 2) is documented; the spectral
        norm is mtl5.svdvals(A)[0]."""
        M = mtl5.matrix(self.A)
        spectral = np.linalg.norm(self.A, 2)
        assert mtl5.norm(M, 2) > spectral * (1 + 1e-3)
        assert mtl5.svdvals(M)[0] == pytest.approx(spectral, rel=1e-12)
        assert "spectral" in mtl5.norm.__doc__

    def test_bad_ord_raises(self):
        with pytest.raises(ValueError, match="ord must be"):
            mtl5.norm(mtl5.matrix(self.A), 3)

    def test_vector_norms_are_unchanged(self):
        x = np.array([3.0, -4.0])
        assert mtl5.norm(mtl5.vector(x)) == 5.0
        assert mtl5.norm(x, 1) == 7.0


# --- #302 --------------------------------------------------------------------


class TestNativeContainerMethods302:
    def test_matrix_to(self):
        A = mtl5.matrix(np.arange(6.0).reshape(2, 3))
        B = A.to("cpu")
        np.testing.assert_array_equal(B.to_numpy(), A.to_numpy())
        with pytest.raises(RuntimeError, match="not available"):
            A.to("cuda")

    @pytest.mark.parametrize("dt", [np.float32, np.float64, np.complex128, np.int8, np.int64])
    def test_matrix_T_is_the_transpose(self, dt):
        X = np.arange(6).reshape(2, 3).astype(dt)
        T = mtl5.matrix(X).T
        assert T.shape == (3, 2)
        np.testing.assert_array_equal(T.to_numpy(), X.T)

    @pytest.mark.parametrize("dt", [np.float64, np.int8, np.int16, np.uint8, np.uint32])
    def test_vector_copy_and_to(self, dt):
        x = np.arange(4).astype(dt)
        v = mtl5.vector(x)
        c = v.copy()
        c[0] = 3
        assert x[0] == 0
        np.testing.assert_array_equal(v.to("cpu").to_numpy(), x)
        assert v.to("cpu").dtype == v.dtype


class TestEmptyRealInput302:
    """The reviewer probed these and they behave; pinned."""

    @pytest.mark.parametrize("dt", [np.float32, np.float64])
    def test_empty(self, dt):
        e = np.zeros(0, dt)
        assert mtl5.norm(e) == 0.0
        assert mtl5.dot(e, e) == 0.0
        C = mtl5.matmul(np.zeros((2, 0), dt), np.zeros((0, 3), dt))
        assert C.shape == (2, 3)
        np.testing.assert_array_equal(C.to_numpy(), np.zeros((2, 3)))
        assert mtl5.solve(np.zeros((0, 0), dt), e).shape == (0,)
        assert mtl5.det(np.zeros((0, 0), dt)) == 1.0
        assert len(mtl5.vector(e)) == 0
        assert mtl5.matrix(np.zeros((0, 3), dt)).shape == (0, 3)
        assert mtl5.matrix(np.zeros((3, 0), dt)).shape == (3, 0)
