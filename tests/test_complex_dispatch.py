"""Complex NumPy input and mixed element types in the dense dispatch (#302).

The complex overloads of solve, matmul, inv and lu take MTL5 containers only,
so a complex ndarray got nanobind's overload dump; det had no complex form.
Two operands of different element types matched no overload, and the dump did
not say which was which.
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5

RNG = np.random.default_rng(302)
A = RNG.standard_normal((4, 4)) + 1j * RNG.standard_normal((4, 4)) + 4 * np.eye(4)
B = RNG.standard_normal(4) + 1j * RNG.standard_normal(4)
CDT = [np.complex64, np.complex128]


def tol(dt):
    return 1e-4 if dt == np.complex64 else 1e-12


class TestComplexNdarray:
    @pytest.mark.parametrize("dt", CDT)
    def test_solve_returns_an_ndarray(self, dt):
        x = mtl5.solve(A.astype(dt), B.astype(dt))
        assert isinstance(x, np.ndarray) and x.dtype == dt
        np.testing.assert_allclose(x, np.linalg.solve(A, B), rtol=tol(dt))
        assert isinstance(mtl5.solve(np.eye(2), np.ones(2)), np.ndarray)  # as the real one

    @pytest.mark.parametrize("dt", CDT)
    def test_matmul_inv_lu(self, dt):
        a = A.astype(dt)
        np.testing.assert_allclose(mtl5.matmul(a, a).to_numpy(), a @ a, rtol=tol(dt))
        np.testing.assert_allclose(mtl5.inv(a).to_numpy(), np.linalg.inv(a), rtol=tol(dt) * 10)
        f = mtl5.lu(a)
        np.testing.assert_allclose(f.L.to_numpy() @ f.U.to_numpy(), a[f.perm], rtol=tol(dt) * 10)

    def test_layouts_and_read_only(self):
        a = np.asfortranarray(A)
        np.testing.assert_allclose(mtl5.solve(a, B[::1]), np.linalg.solve(A, B), rtol=1e-12)
        r = A.copy()
        r.flags.writeable = False
        np.testing.assert_allclose(mtl5.inv(r).to_numpy(), np.linalg.inv(A), rtol=1e-12)
        np.testing.assert_allclose(mtl5.solve(r, B), np.linalg.solve(A, B), rtol=1e-12)

    @pytest.mark.parametrize("dt", CDT)
    def test_det(self, dt):
        d = mtl5.det(A.astype(dt))
        assert isinstance(d, complex)
        np.testing.assert_allclose(d, np.linalg.det(A), rtol=tol(dt) * 10)
        np.testing.assert_allclose(mtl5.det(mtl5.matrix(A.astype(dt))), d)

    @pytest.mark.parametrize(
        ("diag", "dt"),
        [
            ([2.0**-80, 2.0**-80, 2.0**80, 2.0**80], np.complex64),
            ([2.0**600, 2.0**600, 2.0**-600, 2.0**-600], np.complex128),
            ([2.0**-600, 2.0**-600, 2.0**600, 2.0**600], np.complex128),
        ],
        ids=["c64-underflow", "c128-overflow", "c128-underflow"],
    )
    def test_det_partial_products_stay_in_range(self, diag, dt):
        """The determinant is exactly 1; a partial product left the type's
        range (local CodeRabbit review)."""
        assert mtl5.det(np.diag(np.array(diag)).astype(dt)) == 1

    @pytest.mark.parametrize(
        "z", [complex(1.3e308, 1.3e308), complex(1.3, 1.3)], ids=["huge", "control"]
    )
    def test_det_of_a_value_whose_magnitude_overflows(self, z):
        """abs(z) is above the float64 range, and raised OverflowError, though
        both components are finite (CodeRabbit on #305)."""
        assert mtl5.det(np.array([[z]])) == z
        assert mtl5.det(np.array([[z, 0], [0, 1]])) == z

    def test_det_with_a_subnormal_factor(self):
        """0.5 * 2**-1074 rounded to 0 before the rescaling (local CodeRabbit
        review); the determinant 2**-474 is representable."""
        d = np.diag(np.array([2.0**600, 2.0**-1074])).astype(complex)
        assert mtl5.det(d) == 2.0**-474

    def test_det_that_truly_overflows_is_inf(self):
        assert np.isinf(mtl5.det(np.diag([2.0**600, 2.0**600]).astype(complex)))

    def test_det_edges(self):
        swap = np.array([[0, 1], [1, 0]], complex)
        assert mtl5.det(swap) == -1
        assert mtl5.det(np.zeros((3, 3), complex)) == 0
        assert mtl5.det(np.zeros((0, 0), complex)) == 1
        assert np.isnan(mtl5.det(np.array([[1, np.nan], [0, 1]], complex)))
        with pytest.raises(ValueError, match="square"):
            mtl5.det(np.ones((2, 3), complex))

    @pytest.mark.parametrize("dt", [np.complex64, np.complex128])
    def test_det_of_an_inf_is_nan(self, dt):
        """inf - inf in the elimination is a NaN pivot; the input had no NaN,
        so this gave 0j, where real det and NumPy give NaN (#312)."""
        a = np.array([[np.inf, 1], [np.inf, 1]], dt)
        d = mtl5.det(a)
        assert np.isnan(d.real) and np.isnan(d.imag)
        assert np.isnan(mtl5.det(a.real.astype(np.float64)))

    def test_det_of_a_1d_array(self):
        """It wrapped to a DenseVector_c128 and raised AttributeError on
        .shape; the real case raises TypeError (#312)."""
        with pytest.raises(TypeError):
            mtl5.det(np.ones(3))
        with pytest.raises(TypeError, match="2-D"):
            mtl5.det(np.ones(3, complex))


class TestMixedTypes:
    @pytest.mark.parametrize(
        ("ta", "tb", "out"),
        [
            (np.complex64, np.complex128, np.complex128),
            (np.float64, np.complex128, np.complex128),
            (np.float32, np.complex64, np.complex64),
            (np.float64, np.complex64, np.complex128),
        ],
    )
    def test_ndarrays_widen_to_the_common_type(self, ta, tb, out):
        a = A.real.astype(ta) if np.dtype(ta).kind == "f" else A.astype(ta)
        b = B.astype(tb)
        x = mtl5.solve(a, b)
        assert x.dtype == out
        np.testing.assert_allclose(x, np.linalg.solve(a.astype(out), b.astype(out)), rtol=1e-4)
        C = mtl5.matmul(a, np.diag(b))
        assert C.dtype == mtl5.vector(np.zeros(1, out)).dtype
        assert np.asarray(mtl5.dot(b, b)).dtype.kind == "c"
        # dot conjugates its first operand, as np.vdot does
        np.testing.assert_allclose(
            mtl5.dot(a[0], b), np.vdot(a[0].astype(out), b.astype(out)), rtol=1e-4
        )

    @pytest.mark.parametrize(
        ("ma", "vb"),
        [
            (np.complex64, np.complex128),
            (np.float64, np.complex128),
            (np.complex128, np.float64),
        ],
    )
    def test_mtl5_operands_of_two_types_say_which(self, ma, vb):
        Am = mtl5.matrix(np.eye(2).astype(ma))
        bv = mtl5.vector(np.ones(2).astype(vb))
        with pytest.raises(TypeError, match="different element types"):
            mtl5.solve(Am, bv)
        with pytest.raises(TypeError, match="different element types"):
            mtl5.matmul(Am, mtl5.matrix(np.eye(2).astype(vb)))

    def test_one_bad_operand_keeps_nanobinds_error(self):
        with pytest.raises(TypeError, match="incompatible function arguments"):
            mtl5.solve(mtl5.matrix(np.eye(2)), "b")


def test_reject_complex_names_what_has_a_complex_form():
    with pytest.raises(TypeError, match="cholesky"):
        mtl5.ldlt(np.eye(2, dtype=complex))
    assert "every Universal dtype" in mtl5.ldlt.__doc__
    assert "all ten" not in mtl5.ldlt.__doc__


class TestAnMTL5OperandWithAnNdarray:
    """An MTL5 container beside a NumPy array (#312)."""

    def test_a_complex_ndarray_with_another_type_names_both(self):
        """The complex ndarray is wrapped to c128 first; the mismatch then
        names both element types, not nanobind's overload dump."""
        A = mtl5.matrix(np.eye(2) * 2)
        with pytest.raises(TypeError, match="f64 and c128"):
            mtl5.solve(A, np.ones(2, complex))
        with pytest.raises(TypeError, match="c128 and f32"):
            mtl5.matmul(np.ones((2, 2), complex), mtl5.matrix(np.eye(2, dtype=np.float32)))

    @pytest.mark.parametrize("dt", [np.float64, np.float32])
    def test_a_real_matrix_with_an_ndarray_b(self, dt):
        """This gave the overload dump even when both were float64."""
        A = mtl5.matrix(np.eye(2) * 2)
        x = mtl5.solve(A, np.ones(2, dt))
        assert isinstance(x, np.ndarray) and x.dtype == np.float64
        np.testing.assert_array_equal(x, [0.5, 0.5])

    def test_a_real_matrix_with_an_ndarray_operand_of_matmul(self):
        A = mtl5.matrix(np.eye(2) * 2)
        np.testing.assert_array_equal(
            np.asarray(mtl5.matmul(A, np.ones((2, 2)))), np.full((2, 2), 2.0)
        )
