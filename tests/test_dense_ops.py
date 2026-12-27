"""Eigenvalues, BLAS levels 2/3, and the property predicates.

Every eigen result is checked against numpy.linalg, and every BLAS routine
against the equivalent NumPy expression, because these are exactly the places
where an off-by-a-transpose or a wrong triangle produces plausible-looking
numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5


def M(a):
    return mtl5.matrix(np.ascontiguousarray(a, dtype=np.float64))


def V(a):
    return mtl5.vector(np.ascontiguousarray(a, dtype=np.float64))


def sym(n, seed=0):
    A = np.random.default_rng(seed).standard_normal((n, n))
    return (A + A.T) / 2


def spd(n, seed=0):
    A = np.random.default_rng(seed).standard_normal((n, n))
    return A @ A.T + n * np.eye(n)


class TestEigen:
    @pytest.mark.parametrize("n", [3, 6, 12])
    def test_eigvalsh_matches_numpy(self, n):
        S = sym(n, seed=n)
        got = np.sort(mtl5.eigvalsh(M(S)))
        ref = np.sort(np.linalg.eigvalsh(S))
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("n", [3, 6, 12])
    def test_eigvals_matches_numpy(self, n):
        A = np.random.default_rng(n).standard_normal((n, n))
        got = np.sort_complex(mtl5.eigvals(M(A)))
        ref = np.sort_complex(np.linalg.eigvals(A))
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8)

    def test_eigvals_returns_complex(self):
        """A rotation has a genuinely complex spectrum — the result must carry it."""
        R = np.array([[0.0, -1.0], [1.0, 0.0]])
        w = mtl5.eigvals(M(R))
        assert np.iscomplexobj(w)
        assert np.abs(np.abs(w.imag) - 1.0).max() < 1e-10

    def test_eigh_reconstructs(self):
        S = sym(10, seed=5)
        w, Q = mtl5.eigh(M(S))
        assert not np.iscomplexobj(w)
        assert np.linalg.norm(Q @ np.diag(w) @ Q.T - S) / np.linalg.norm(S) < 1e-10

    def test_eigh_eigenvectors_are_orthonormal(self):
        _, Q = mtl5.eigh(M(sym(10, seed=6)))
        assert np.linalg.norm(Q.T @ Q - np.eye(10)) < 1e-9

    def test_eig_satisfies_the_eigen_equation(self):
        A = np.random.default_rng(7).standard_normal((8, 8))
        w, Vv = mtl5.eig(M(A))
        assert np.iscomplexobj(Vv)
        assert np.linalg.norm(A @ Vv - Vv @ np.diag(w)) / np.linalg.norm(A) < 1e-8

    def test_spectral_radius(self):
        S = sym(8, seed=8)
        got = mtl5.spectral_radius(M(S))
        assert got == pytest.approx(np.abs(np.linalg.eigvals(S)).max(), rel=1e-9)

    def test_inertia_matches_eigenvalue_signs(self):
        S = sym(14, seed=9)
        eig = np.linalg.eigvalsh(S)
        got = mtl5.inertia(M(S))
        assert got["positive"] == int((eig > 0).sum())
        assert got["negative"] == int((eig < 0).sum())

    def test_is_indefinite(self):
        assert mtl5.is_indefinite(M(sym(10, seed=11)))
        assert not mtl5.is_indefinite(M(spd(10, seed=12)))

    def test_rejects_non_square(self):
        for fn in (mtl5.eigvals, mtl5.eigvalsh, mtl5.eig, mtl5.eigh):
            with pytest.raises(ValueError, match="must be square"):
                fn(M(np.ones((3, 5))))


class TestSVD:
    """Bound once stillwater-sc/mtl5#337 was fixed. These are the checks that
    caught the original defect, kept as regressions: NaN-freedom, agreement
    with LAPACK, and the sigma_max == spectral_radius identity."""

    @pytest.mark.parametrize("shape", [(4, 4), (8, 8), (10, 6), (6, 10), (20, 5)])
    def test_svdvals_matches_numpy(self, shape):
        A = np.random.default_rng(sum(shape)).standard_normal(shape)
        got = np.sort(mtl5.svdvals(M(A)))[::-1]
        ref = np.linalg.svd(A, compute_uv=False)
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)

    def test_no_nan_across_many_symmetric_inputs(self):
        """The original failure was all-NaN for ~30% of symmetric matrices."""
        rng = np.random.default_rng(0)
        for trial in range(60):
            n = 3 + trial % 18
            G = rng.standard_normal((n, n))
            sv = mtl5.svdvals(M((G + G.T) / 2))
            assert np.isfinite(sv).all(), f"NaN singular values at n={n}"

    def test_sigma_max_equals_spectral_radius_for_symmetric(self):
        """The identity that needs no reference implementation."""
        rng = np.random.default_rng(1)
        for trial in range(30):
            n = 3 + trial % 15
            G = rng.standard_normal((n, n))
            S = (G + G.T) / 2
            smax = mtl5.svdvals(M(S)).max()
            assert smax == pytest.approx(mtl5.spectral_radius(M(S)), rel=1e-9)

    def test_svd_reconstructs(self):
        A = np.random.default_rng(2).standard_normal((9, 5))
        U, s_, Vm = mtl5.svd(M(A))
        assert U.shape == (9, 9) and Vm.shape == (5, 5) and s_.shape == (5,)
        Sigma = np.zeros((9, 5))
        Sigma[:5, :5] = np.diag(s_)
        assert np.linalg.norm(U @ Sigma @ Vm.T - A) / np.linalg.norm(A) < 1e-10

    @pytest.mark.parametrize("tol", [1e-8, 1e-10, 1e-12, 1e-14])
    def test_u_orthogonality_tracks_the_requested_tolerance(self, tol):
        """U is built by the iteration, so its orthogonality is bounded by tol
        rather than by machine precision — asking for more gets more.

        Measured over 160 matrices (n = 3..20, four tolerances): median ~1.4x
        tol, worst 4.5x. The 20x bound here is deliberate headroom, so treat
        the multiple as untested slack rather than a contract.
        """
        A = np.random.default_rng(3).standard_normal((8, 8))
        U, _, _ = mtl5.svd(M(A), tol)
        assert np.linalg.norm(U.T @ U - np.eye(8)) < 20 * tol

    def test_v_is_orthogonal_to_machine_precision(self):
        A = np.random.default_rng(3).standard_normal((8, 8))
        _, _, Vm = mtl5.svd(M(A))
        assert np.linalg.norm(Vm.T @ Vm - np.eye(8)) < 1e-13

    def test_condition_number_matches_numpy(self):
        for seed in (4, 5, 6):
            S = sym(8, seed=seed)
            assert mtl5.condition_number(M(S)) == pytest.approx(np.linalg.cond(S), rel=1e-8)

    def test_rcond_is_the_reciprocal(self):
        S = sym(8, seed=7)
        assert mtl5.rcond(M(S)) == pytest.approx(1.0 / mtl5.condition_number(M(S)), rel=1e-10)

    def test_numerical_rank_and_nullity(self):
        full = np.random.default_rng(8).standard_normal((6, 6))
        assert mtl5.numerical_rank(M(full)) == 6
        assert mtl5.nullity(M(full)) == 0
        deficient = np.array(full)
        deficient[:, 3] = deficient[:, 0] + deficient[:, 1]
        assert mtl5.numerical_rank(M(deficient)) == 5
        assert mtl5.nullity(M(deficient)) == 1

    def test_singular_matrix_has_infinite_condition_number(self):
        S = np.eye(4)
        S[2, 2] = 0.0
        assert not np.isfinite(mtl5.condition_number(M(S)))
        assert mtl5.rcond(M(S)) == pytest.approx(0.0)


class TestBlasLevel2:
    def test_ger(self):
        rng = np.random.default_rng(0)
        A0 = rng.standard_normal((5, 7))
        x, y = rng.standard_normal(5), rng.standard_normal(7)
        A = np.array(A0)
        mtl5.ger(2.5, V(x), V(y), M(A))
        np.testing.assert_allclose(A, A0 + 2.5 * np.outer(x, y), rtol=1e-12)

    def test_symv(self):
        rng = np.random.default_rng(1)
        S = sym(6, seed=1)
        x, y0 = rng.standard_normal(6), rng.standard_normal(6)
        y = np.array(y0)
        mtl5.symv(1.5, M(S), V(x), 0.5, V(y))
        np.testing.assert_allclose(y, 1.5 * (S @ x) + 0.5 * y0, rtol=1e-11)

    @pytest.mark.parametrize("upper", [True, False])
    def test_trmv(self, upper):
        rng = np.random.default_rng(2)
        A = rng.standard_normal((6, 6))
        Tri = np.triu(A) if upper else np.tril(A)
        x0 = rng.standard_normal(6)
        x = np.array(x0)
        mtl5.trmv(M(A), V(x), upper=upper)
        np.testing.assert_allclose(x, Tri @ x0, rtol=1e-11)

    @pytest.mark.parametrize("upper", [True, False])
    def test_trsv_inverts_trmv(self, upper):
        rng = np.random.default_rng(3)
        A = rng.standard_normal((6, 6)) + 6 * np.eye(6)
        Tri = np.triu(A) if upper else np.tril(A)
        b = rng.standard_normal(6)
        x = np.array(b)
        mtl5.trsv(M(A), V(x), upper=upper)
        np.testing.assert_allclose(x, np.linalg.solve(Tri, b), rtol=1e-10)

    def test_trsv_unit_diagonal(self):
        rng = np.random.default_rng(4)
        A = rng.standard_normal((5, 5))
        Tri = np.tril(A, -1) + np.eye(5)
        b = rng.standard_normal(5)
        x = np.array(b)
        mtl5.trsv(M(A), V(x), upper=False, unit_diag=True)
        np.testing.assert_allclose(x, np.linalg.solve(Tri, b), rtol=1e-10)


class TestBlasLevel3:
    def test_trmm(self):
        rng = np.random.default_rng(5)
        A = rng.standard_normal((5, 5))
        B0 = rng.standard_normal((5, 4))
        B = np.array(B0)
        mtl5.trmm(2.0, M(A), M(B), upper=True)
        np.testing.assert_allclose(B, 2.0 * (np.triu(A) @ B0), rtol=1e-11)

    def test_trsm_inverts_trmm(self):
        rng = np.random.default_rng(6)
        A = rng.standard_normal((5, 5)) + 5 * np.eye(5)
        B0 = rng.standard_normal((5, 3))
        B = np.array(B0)
        mtl5.trsm(1.0, M(A), M(B), upper=True)
        np.testing.assert_allclose(B, np.linalg.solve(np.triu(A), B0), rtol=1e-10)

    def test_symm(self):
        rng = np.random.default_rng(7)
        S = sym(5, seed=7)
        B = rng.standard_normal((5, 4))
        C0 = rng.standard_normal((5, 4))
        C = np.array(C0)
        mtl5.symm(1.5, M(S), M(B), 0.5, M(C))
        np.testing.assert_allclose(C, 1.5 * (S @ B) + 0.5 * C0, rtol=1e-11)

    def test_syrk_writes_both_triangles(self):
        rng = np.random.default_rng(8)
        A = rng.standard_normal((5, 3))
        C0 = sym(5, seed=8)
        C = np.array(C0)
        mtl5.syrk(2.0, M(A), 0.5, M(C))
        expected = 2.0 * (A @ A.T) + 0.5 * C0
        np.testing.assert_allclose(C, expected, rtol=1e-11)
        np.testing.assert_allclose(C, C.T, rtol=1e-12)

    def test_syr2k(self):
        rng = np.random.default_rng(9)
        A = rng.standard_normal((5, 3))
        B = rng.standard_normal((5, 3))
        C0 = sym(5, seed=9)
        C = np.array(C0)
        mtl5.syr2k(1.5, M(A), M(B), 0.5, M(C))
        expected = 1.5 * (A @ B.T + B @ A.T) + 0.5 * C0
        np.testing.assert_allclose(C, expected, rtol=1e-11)

    def test_shape_checks(self):
        with pytest.raises(ValueError, match="dimension mismatch|must be square"):
            mtl5.symv(1.0, M(np.ones((3, 4))), V(np.ones(4)), 0.0, V(np.ones(3)))
        with pytest.raises(ValueError, match="same shape"):
            mtl5.syr2k(1.0, M(np.ones((4, 3))), M(np.ones((4, 2))), 0.0, M(np.ones((4, 4))))


class TestStructuralPredicates:
    def test_square_and_empty(self):
        assert mtl5.is_square(M(np.eye(4)))
        assert not mtl5.is_square(M(np.ones((3, 4))))

    def test_symmetry(self):
        assert mtl5.is_symmetric(M(sym(6, seed=1)))
        assert not mtl5.is_symmetric(M(np.random.default_rng(0).standard_normal((6, 6))))

    def test_triangular_family(self):
        A = np.random.default_rng(2).standard_normal((6, 6))
        assert mtl5.is_upper_triangular(M(np.triu(A)))
        assert mtl5.is_lower_triangular(M(np.tril(A)))
        assert mtl5.is_triangular(M(np.triu(A)))
        assert not mtl5.is_triangular(M(A))
        assert mtl5.is_diagonal(M(np.diag(np.diag(A))))

    def test_banded(self):
        B = np.diag(np.ones(6)) + np.diag(np.ones(5), 1) + np.diag(np.ones(5), -1)
        assert mtl5.is_banded(M(B), 1, 1)
        assert not mtl5.is_banded(M(B), 0, 0)

    def test_diagonally_dominant(self):
        D = np.array([[5.0, 1.0], [1.0, 4.0]])
        assert mtl5.is_diagonally_dominant(M(D))
        assert not mtl5.is_diagonally_dominant(M(np.array([[1.0, 3.0], [3.0, 1.0]])))

    def test_orthogonal(self):
        Q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((6, 6)))
        assert mtl5.is_orthogonal(M(Q))
        assert not mtl5.is_orthogonal(M(2.0 * Q))
        assert mtl5.is_normal(M(Q))


class TestFactorizationPredicates:
    def test_spd(self):
        assert mtl5.is_spd(M(spd(8, seed=1)))
        assert not mtl5.is_spd(M(sym(8, seed=1)))

    def test_singularity(self):
        A = np.eye(5)
        assert mtl5.is_nonsingular(M(A))
        assert mtl5.is_invertible(M(A))
        S = np.eye(5)
        S[2, 2] = 0.0
        assert mtl5.is_singular(M(S))


class TestVectorPredicates:
    def test_zero_and_finite(self):
        assert mtl5.is_zero(V(np.zeros(5)))
        assert not mtl5.is_zero(V(np.array([0.0, 1e-9, 0.0, 0.0, 0.0])))
        assert mtl5.is_finite(V(np.ones(4)))
        assert mtl5.has_nan(V(np.array([1.0, np.nan])))
        assert mtl5.has_inf(V(np.array([1.0, np.inf])))
        assert not mtl5.is_finite(V(np.array([1.0, np.inf])))

    def test_normalized(self):
        v = np.array([3.0, 4.0])
        assert not mtl5.is_normalized(V(v))
        assert mtl5.is_normalized(V(v / np.linalg.norm(v)))
        assert mtl5.is_unit(V(v / np.linalg.norm(v)))

    def test_orthogonal_to(self):
        assert mtl5.is_orthogonal_to(V(np.array([1.0, 0.0])), V(np.array([0.0, 2.0])))
        assert not mtl5.is_orthogonal_to(V(np.array([1.0, 1.0])), V(np.array([1.0, 0.0])))

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="same length"):
            mtl5.is_orthogonal_to(V(np.ones(3)), V(np.ones(4)))


# ---------------------------------------------------------------------------
# #269: aliasing, zero diagonals, reduced factors, float32
# ---------------------------------------------------------------------------
N_ALIAS = 200


def rel_err(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)


class TestAliasedOperands:
    """An input that shares memory with the output it is read alongside.
    syrk(1, C, 1, C) read entries of C it had already updated, and was off by
    5.68 at n = 200 (#269). The binding now reads such an input from a copy.
    The other routines measured correct aliased, and these pin them."""

    @pytest.fixture
    def rng(self):
        return np.random.default_rng(0)

    @pytest.mark.parametrize("beta", [0.0, 1.0])
    @pytest.mark.parametrize("same_wrapper", [True, False], ids=["one-wrapper", "two-views"])
    def test_syrk_with_c_as_a(self, rng, beta, same_wrapper):
        C0 = sym(N_ALIAS, seed=1)
        C = np.array(C0)
        Cm = M(C)
        mtl5.syrk(1.0, Cm if same_wrapper else M(C), beta, Cm)
        assert rel_err(C, C0 @ C0.T + beta * C0) < 1e-13

    @pytest.mark.parametrize("beta", [0.0, 1.0])
    @pytest.mark.parametrize("which", ["A", "B"])
    def test_syr2k_with_c_as_an_input(self, rng, beta, which):
        C0 = sym(N_ALIAS, seed=2)
        X = rng.standard_normal((N_ALIAS, N_ALIAS))
        C = np.array(C0)
        Cm = M(C)
        A, B = (Cm, M(X)) if which == "A" else (M(X), Cm)
        mtl5.syr2k(1.0, A, B, beta, Cm)
        A0, B0 = (C0, X) if which == "A" else (X, C0)
        assert rel_err(C, A0 @ B0.T + B0 @ A0.T + beta * C0) < 1e-13

    @pytest.mark.parametrize("beta", [0.0, 1.0])
    def test_symv_with_y_as_x(self, rng, beta):
        S = sym(N_ALIAS, seed=3)
        y0 = rng.standard_normal(N_ALIAS)
        y = np.array(y0)
        ym = V(y)
        mtl5.symv(1.0, M(S), ym, beta, ym)
        assert rel_err(y, S @ y0 + beta * y0) < 1e-13

    @pytest.mark.parametrize("beta", [0.0, 1.0])
    @pytest.mark.parametrize("which", ["A", "B"])
    def test_symm_with_c_as_an_input(self, rng, beta, which):
        S = sym(N_ALIAS, seed=4)
        C0 = sym(N_ALIAS, seed=5) if which == "A" else rng.standard_normal((N_ALIAS, N_ALIAS))
        C = np.array(C0)
        Cm = M(C)
        if which == "A":
            B = rng.standard_normal((N_ALIAS, N_ALIAS))
            mtl5.symm(1.0, Cm, M(B), beta, Cm)
            want = C0 @ B + beta * C0
        else:
            mtl5.symm(1.0, M(S), Cm, beta, Cm)
            want = S @ C0 + beta * C0
        assert rel_err(C, want) < 1e-13

    @pytest.mark.parametrize("upper", [True, False])
    def test_trmm_with_b_as_a(self, rng, upper):
        B0 = rng.standard_normal((N_ALIAS, N_ALIAS))
        B = np.array(B0)
        Bm = M(B)
        mtl5.trmm(1.0, Bm, Bm, upper=upper)
        tri = np.triu(B0) if upper else np.tril(B0)
        assert rel_err(B, tri @ B0) < 1e-13

    @pytest.mark.parametrize("upper", [True, False])
    def test_trsm_with_b_as_a(self, rng, upper):
        B0 = rng.standard_normal((N_ALIAS, N_ALIAS)) + N_ALIAS * np.eye(N_ALIAS)
        B = np.array(B0)
        Bm = M(B)
        mtl5.trsm(1.0, Bm, Bm, upper=upper)
        tri = np.triu(B0) if upper else np.tril(B0)
        assert rel_err(B, np.linalg.solve(tri, B0)) < 1e-12

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("which", ["x", "y", "both", "span"])
    def test_ger_with_x_or_y_viewing_a(self, rng, dtype, which):
        """ger wrote A(i, j) while still reading x and y, so a vector viewing
        A read updated entries: row 0 of arange(1, 10).reshape(3, 3) came out
        [2, 6, 9], not [2, 4, 6] (#275). "span" is a vector across two rows."""
        n = 12
        A0 = rng.standard_normal((n, n)).astype(dtype)
        A = np.array(A0)
        flat = A.reshape(-1)  # a view: the vectors below share A's buffer
        x = mtl5.vector(A[0]) if which in ("x", "both") else mtl5.vector(A0[:, 1].copy())
        y = mtl5.vector(A[1]) if which in ("y", "both") else mtl5.vector(A0[:, 2].copy())
        if which == "span":
            x = mtl5.vector(flat[n - 4 : 2 * n - 4])
        x0 = {"x": A0[0], "both": A0[0], "y": A0[:, 1], "span": A0.reshape(-1)[n - 4 : 2 * n - 4]}[
            which
        ]
        y0 = A0[1] if which in ("y", "both") else A0[:, 2]
        mtl5.ger(1.5, x, y, mtl5.matrix(A))
        want = A0.astype(np.float64) + 1.5 * np.outer(x0, y0)
        assert rel_err(A, want) < (1e-6 if dtype == np.float32 else 1e-14)

    def test_ger_the_issue_example(self):
        M3 = np.arange(1.0, 10.0).reshape(3, 3)
        x = mtl5.vector(M3[0])
        mtl5.ger(1.0, x, x, mtl5.matrix(M3))
        np.testing.assert_array_equal(M3[0], [2.0, 4.0, 6.0])

    @pytest.mark.parametrize("beta", [0.0, 1.0])
    def test_syrk_with_c_as_a_float32(self, beta):
        C0 = sym(N_ALIAS, seed=1).astype(np.float32)
        C = np.array(C0)
        Cm = mtl5.matrix(C)
        mtl5.syrk(1.0, Cm, beta, Cm)
        C64 = C0.astype(np.float64)
        assert rel_err(C, C64 @ C64.T + beta * C64) < 1e-5

    @pytest.mark.parametrize("upper", [True, False])
    def test_trsm_with_b_as_a_float32(self, rng, upper):
        B0 = (rng.standard_normal((N_ALIAS, N_ALIAS)) + N_ALIAS * np.eye(N_ALIAS)).astype(
            np.float32
        )
        B = np.array(B0)
        Bm = mtl5.matrix(B)
        mtl5.trsm(1.0, Bm, Bm, upper=upper)
        B64 = B0.astype(np.float64)
        tri = np.triu(B64) if upper else np.tril(B64)
        assert rel_err(B, np.linalg.solve(tri, B64)) < 1e-5

    def test_disjoint_operands_are_not_copied_wrongly(self, rng):
        """Two halves of one buffer do not overlap: the result is unchanged."""
        buf = rng.standard_normal((2 * 6, 6))
        A0, C0 = buf[:6].copy(), sym(6, seed=6)
        buf[6:] = C0
        mtl5.syrk(1.0, M(buf[:6]), 1.0, M(buf[6:]))
        np.testing.assert_allclose(buf[6:], A0 @ A0.T + C0, rtol=1e-12)


SINGULAR_UPPER = np.array([[1.0, 2.0], [0.0, 0.0]])


class TestZeroDiagonal:
    """A triangular solve divides by the diagonal. trsv, trsm and
    QRFactor.solve returned inf or NaN for an exact zero there; they now raise
    ValueError naming the row, as LAPACK's trtrs and SciPy's solve_triangular
    refuse it (#269)."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_trsv(self, dtype):
        x = mtl5.vector(np.ones(2, dtype=dtype))
        with pytest.raises(
            ValueError, match="trsv: singular matrix: the diagonal is zero at row 1"
        ):
            mtl5.trsv(mtl5.matrix(SINGULAR_UPPER.astype(dtype)), x)
        np.testing.assert_array_equal(x.to_numpy(), [1.0, 1.0])  # untouched

    def test_trsv_lower(self):
        L = np.array([[0.0, 0.0], [2.0, 1.0]])
        with pytest.raises(ValueError, match="zero at row 0"):
            mtl5.trsv(M(L), V(np.ones(2)), upper=False)

    def test_a_unit_diagonal_is_not_read(self):
        x = np.ones(2)
        mtl5.trsv(M(SINGULAR_UPPER), V(x), unit_diag=True)
        np.testing.assert_allclose(x, [-1.0, 1.0])

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_trsm(self, dtype):
        B = np.ones((2, 2), dtype=dtype)
        with pytest.raises(
            ValueError, match="trsm: singular matrix: the diagonal is zero at row 1"
        ):
            mtl5.trsm(1.0, mtl5.matrix(SINGULAR_UPPER.astype(dtype)), mtl5.matrix(B))
        np.testing.assert_array_equal(B, np.ones((2, 2)))
        mtl5.trsm(1.0, mtl5.matrix(SINGULAR_UPPER.astype(dtype)), mtl5.matrix(B), unit_diag=True)
        np.testing.assert_allclose(B, [[-1.0, -1.0], [1.0, 1.0]])

    @pytest.mark.parametrize("A", [np.zeros((2, 2)), SINGULAR_UPPER, np.eye(2)])
    def test_trsm_with_alpha_zero_zeroes_b_without_reading_a(self, A):
        """Reference BLAS: alpha = 0 gives X = 0 and A is not referenced, so a
        singular A is no error (CodeRabbit on #271)."""
        B = np.ones((2, 3))
        mtl5.trsm(0.0, M(A), M(B))
        np.testing.assert_array_equal(B, np.zeros((2, 3)))

    @pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128])
    def test_qr_solve(self, dtype):
        f = mtl5.qr(np.array([[1.0, 0.0], [2.0, 0.0]], dtype=dtype))
        with pytest.raises(ValueError, match="qr.solve: R is singular.*zero at row 1"):
            f.solve(mtl5.vector(np.array([1.0, 2.0], dtype=dtype)))

    def test_qr_solve_on_a_universal_type(self):
        f = mtl5.qr(mtl5.convert(np.array([[1.0, 0.0], [2.0, 0.0]]), "posit32"))
        with pytest.raises(ValueError, match="zero at row 1"):
            f.solve(mtl5.vector_posit32(np.array([1.0, 2.0])))

    def test_a_rank_deficient_r_with_a_tiny_diagonal_still_solves(self):
        """R's last diagonal is 1.3e-15 here, not 0, so it is not refused, and
        the answer is a least-squares solution of the consistent system."""
        A = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
        b = np.array([1.0, 2.0, 3.0])
        x = mtl5.qr(A).solve(V(b)).to_numpy()
        assert np.all(np.isfinite(x))
        np.testing.assert_allclose(A @ x, b, atol=1e-12)


class TestReducedQR:
    """mode="reduced" is the default, as in NumPy: Q m x n, R n x n. The full
    m x m Q of a tall matrix was the only form, and allocated m^2 (#269)."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128])
    def test_reduced_is_the_leading_part_of_complete(self, dtype):
        rng = np.random.default_rng(10)
        A = rng.standard_normal((9, 4)).astype(dtype)
        if np.iscomplexobj(A):
            A = A + 1j * rng.standard_normal((9, 4))
        red, full = mtl5.qr(A), mtl5.qr(A, mode="complete")
        assert red.mode == "reduced" and full.mode == "complete"
        Qr, Rr = red.Q.to_numpy(), red.R.to_numpy()
        Qf, Rf = full.Q.to_numpy(), full.R.to_numpy()
        assert Qr.shape == (9, 4) and Rr.shape == (4, 4)
        assert Qf.shape == (9, 9) and Rf.shape == (9, 4)
        tol = 1e-5 if dtype == np.float32 else 1e-13
        np.testing.assert_allclose(Qr, Qf[:, :4], atol=tol)
        np.testing.assert_allclose(Rr, Rf[:4], atol=tol)
        assert rel_err(Qr @ Rr, A) < tol
        np.testing.assert_allclose(Qr.conj().T @ Qr, np.eye(4), atol=tol)

    def test_matches_numpy_up_to_signs(self):
        A = np.random.default_rng(11).standard_normal((8, 3))
        Q, R = mtl5.qr(A).Q.to_numpy(), mtl5.qr(A).R.to_numpy()
        Qn, Rn = np.linalg.qr(A)
        d = np.sign(np.diag(R)) * np.sign(np.diag(Rn))
        np.testing.assert_allclose(Q * d, Qn, atol=1e-12)
        np.testing.assert_allclose(R * d[:, None], Rn, atol=1e-12)

    def test_a_tall_matrix_never_forms_the_square_q(self):
        """20000 x 5: the complete Q would be 3.2 GB."""
        A = np.random.default_rng(12).standard_normal((20000, 5))
        Q = mtl5.qr(A).Q.to_numpy()
        assert Q.shape == (20000, 5)
        np.testing.assert_allclose(Q.T @ Q, np.eye(5), atol=1e-12)

    def test_a_universal_type(self):
        A = np.random.default_rng(13).standard_normal((7, 3))
        f = mtl5.qr(mtl5.convert(A, "posit32"))
        Q, R = np.asarray(f.Q.to_numpy()), np.asarray(f.R.to_numpy())
        assert Q.shape == (7, 3) and R.shape == (3, 3)
        assert rel_err(Q @ R, A) < 1e-6

    def test_solve_is_the_same_in_both_modes(self):
        A = np.random.default_rng(14).standard_normal((9, 4))
        b = np.random.default_rng(15).standard_normal(9)
        x1 = mtl5.qr(A).solve(V(b)).to_numpy()
        x2 = mtl5.qr(A, mode="complete").solve(V(b)).to_numpy()
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_allclose(x1, np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-10)

    @pytest.mark.parametrize("factor", [mtl5.qr, mtl5.lq])
    def test_an_unknown_mode_is_refused(self, factor):
        with pytest.raises(ValueError, match="mode must be 'reduced' or 'complete'"):
            factor(np.eye(3), mode="r")


class TestReducedLQ:
    @pytest.mark.parametrize("shape", [(3, 8), (8, 3), (5, 5)])
    @pytest.mark.parametrize("dtype", [np.float64, np.complex128])
    def test_reduced_is_the_leading_part_of_complete(self, shape, dtype):
        rng = np.random.default_rng(16)
        A = rng.standard_normal(shape).astype(dtype)
        if np.iscomplexobj(A):
            A = A + 1j * rng.standard_normal(shape)
        k = min(shape)
        red, full = mtl5.lq(A), mtl5.lq(A, mode="complete")
        Lr, Qr = red.L.to_numpy(), red.Q.to_numpy()
        Lf, Qf = full.L.to_numpy(), full.Q.to_numpy()
        assert Lr.shape == (shape[0], k) and Qr.shape == (k, shape[1])
        np.testing.assert_allclose(Qr, Qf[:k], atol=1e-13)
        np.testing.assert_allclose(Lr, Lf[:, :k], atol=1e-13)
        assert rel_err(Lr @ Qr, A) < 1e-13


class TestReducedLQFloat32AndUniversal:
    """TestReducedLQ covers float64 and complex; these are the other element
    type paths of the reduced LQ from #271 (#275)."""

    @pytest.mark.parametrize("shape", [(3, 8), (8, 3), (5, 5)])
    def test_float32(self, shape):
        A = np.random.default_rng(26).standard_normal(shape).astype(np.float32)
        k = min(shape)
        red, full = mtl5.lq(A), mtl5.lq(A, mode="complete")
        Lr, Qr = red.L.to_numpy(), red.Q.to_numpy()
        assert red.mode == "reduced"
        assert Lr.shape == (shape[0], k) and Qr.shape == (k, shape[1])
        assert Lr.dtype == np.float32
        np.testing.assert_allclose(Qr, full.Q.to_numpy()[:k], atol=1e-5)
        np.testing.assert_allclose(Lr, full.L.to_numpy()[:, :k], atol=1e-5)
        assert rel_err(Lr.astype(float) @ Qr.astype(float), A.astype(float)) < 1e-5
        np.testing.assert_allclose(Qr @ Qr.T, np.eye(k), atol=1e-5)

    @pytest.mark.parametrize("shape", [(3, 7), (7, 3)])
    def test_a_universal_type(self, shape):
        A = np.random.default_rng(27).standard_normal(shape)
        k = min(shape)
        f = mtl5.lq(mtl5.convert(A, "posit32"))
        L, Q = np.asarray(f.L.to_numpy()), np.asarray(f.Q.to_numpy())
        assert L.shape == (shape[0], k) and Q.shape == (k, shape[1])
        assert rel_err(L @ Q, A) < 1e-6
        np.testing.assert_allclose(Q @ Q.T, np.eye(k), atol=1e-6)


class TestThinSVD:
    @pytest.mark.parametrize("shape", [(9, 5), (5, 9), (6, 6)])
    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_full_matrices_false(self, shape, dtype):
        A = np.random.default_rng(17).standard_normal(shape).astype(dtype)
        k = min(shape)
        U, s, Vm = mtl5.svd(mtl5.matrix(A), full_matrices=False)
        assert U.shape == (shape[0], k) and Vm.shape == (shape[1], k) and s.shape == (k,)
        tol = 1e-5 if dtype == np.float32 else 1e-10
        assert rel_err(U @ np.diag(s) @ Vm.T, A) < tol
        np.testing.assert_allclose(U.T @ U, np.eye(k), atol=tol)
        np.testing.assert_allclose(s, np.linalg.svd(A.astype(float), compute_uv=False), rtol=tol)

    @pytest.mark.parametrize("full", [True, False])
    @pytest.mark.parametrize("shape", [(9, 5), (5, 9)])
    def test_the_documented_reconstruction_holds_in_both_modes(self, full, shape):
        """The docstring's A = U[:, :k] diag(s) V[:, :k]^T. A plain U diag(s)
        V^T does not even have matching shapes for full rectangular factors
        (CodeRabbit on #271)."""
        A = np.random.default_rng(25).standard_normal(shape)
        k = min(shape)
        U, s, Vm = mtl5.svd(M(A), full_matrices=full)
        assert rel_err(U[:, :k] @ np.diag(s) @ Vm[:, :k].T, A) < 1e-10
        assert "U[:, :k] diag(s) V[:, :k]^T" in mtl5.svd.__doc__

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("tol", [0.0, 1e-30, 1e-300])
    def test_a_tol_below_epsilon_is_epsilon(self, dtype, tol):
        """svd raises tol to the element type's epsilon (#271); pinned
        directly rather than only through float32 convergence (#275)."""
        A = np.random.default_rng(28).standard_normal((7, 5)).astype(dtype)
        eps = float(np.finfo(dtype).eps)
        U, s, Vm = mtl5.svd(mtl5.matrix(A), tol=tol)
        Ue, se, Ve = mtl5.svd(mtl5.matrix(A), tol=eps)
        np.testing.assert_array_equal(s, se)
        np.testing.assert_array_equal(U, Ue)
        np.testing.assert_array_equal(Vm, Ve)

    def test_the_default_is_still_full(self):
        U, _, Vm = mtl5.svd(M(np.random.default_rng(18).standard_normal((9, 5))))
        assert U.shape == (9, 9) and Vm.shape == (5, 5)


F32 = np.float32


def M32(a):
    return mtl5.matrix(np.ascontiguousarray(a, dtype=F32))


def V32(a):
    return mtl5.vector(np.ascontiguousarray(a, dtype=F32))


class TestFloat32:
    """register_eigen<float>, register_blas<float> and register_predicates<float>
    had no test (#269). The default svd tol of 1e-10, below float32's epsilon,
    made every float32 svd raise "did not converge"; it is now raised to
    epsilon."""

    def test_svd_converges_with_the_default_tol(self):
        A = np.random.default_rng(19).standard_normal((6, 4))
        U, s, Vm = mtl5.svd(M32(A))
        Sigma = np.zeros((6, 4))
        Sigma[:4, :4] = np.diag(s)
        assert rel_err(U @ Sigma @ Vm.T, A) < 1e-5

    def test_eigen(self):
        A = np.random.default_rng(20).standard_normal((6, 6))
        S = (A + A.T) / 2
        np.testing.assert_allclose(mtl5.eigvalsh(M32(S)), np.linalg.eigvalsh(S), atol=1e-4)
        w, Q = mtl5.eigh(M32(S))
        assert rel_err(Q @ np.diag(w) @ Q.T, S) < 1e-5
        got = np.sort_complex(np.asarray(mtl5.eigvals(M32(A)), dtype=complex))
        np.testing.assert_allclose(got, np.sort_complex(np.linalg.eigvals(A)), atol=1e-4)
        np.testing.assert_allclose(
            np.sort(mtl5.svdvals(M32(A))), np.sort(np.linalg.svd(A, compute_uv=False)), rtol=1e-5
        )

    def test_blas(self):
        rng = np.random.default_rng(21)
        S = sym(6, seed=21)
        x, y0 = rng.standard_normal(6), rng.standard_normal(6)
        y = y0.astype(F32)
        mtl5.symv(1.5, M32(S), V32(x), 0.5, mtl5.vector(y))
        np.testing.assert_allclose(y, 1.5 * (S @ x) + 0.5 * y0, rtol=1e-5, atol=1e-5)

        T = rng.standard_normal((6, 6)) + 6 * np.eye(6)
        b = rng.standard_normal(6)
        xs = b.astype(F32)
        mtl5.trsv(M32(T), mtl5.vector(xs))
        np.testing.assert_allclose(xs, np.linalg.solve(np.triu(T), b), rtol=1e-5, atol=1e-6)

        A = rng.standard_normal((6, 3))
        C0 = sym(6, seed=22)
        C = C0.astype(F32)
        mtl5.syrk(2.0, M32(A), 0.5, mtl5.matrix(C))
        np.testing.assert_allclose(C, 2.0 * A @ A.T + 0.5 * C0, rtol=1e-5, atol=1e-5)

    def test_predicates(self):
        P = spd(6, seed=23)
        assert mtl5.is_symmetric(M32(P))
        assert mtl5.is_spd(M32(P))
        assert mtl5.is_positive_definite(M32(P))
        assert not mtl5.is_positive_definite(M32(-P))
        S = np.eye(4)
        S[2, 2] = 0.0
        assert mtl5.is_singular(M32(S))
        assert mtl5.numerical_rank(M32(S)) == 3


class TestIsPositiveDefinite:
    """No test called it before #269."""

    def test_spd_is(self):
        assert mtl5.is_positive_definite(M(spd(8, seed=24)))

    def test_negative_definite_and_indefinite_are_not(self):
        assert not mtl5.is_positive_definite(M(-spd(8, seed=24)))
        assert not mtl5.is_positive_definite(M(sym(8, seed=24)))

    def test_a_non_symmetric_matrix_is_not(self):
        N = np.triu(np.ones((3, 3))) + 2 * np.eye(3)
        assert not mtl5.is_positive_definite(M(N))


# --- #302 --------------------------------------------------------------------


class TestQRSolveTakesAnNdarray:
    """QRFactor.solve took only an MTL5 vector; LUFactor.solve takes either."""

    @pytest.mark.parametrize("dt", [np.float32, np.float64, np.complex64, np.complex128])
    def test_ndarray_b(self, dt):
        A = np.array([[2.0, 1.0], [1.0, 3.0], [0.0, 1.0]]).astype(dt)
        x = np.array([1.0, -2.0]).astype(dt)
        b = A @ x
        got = mtl5.qr(A).solve(b).to_numpy()
        np.testing.assert_allclose(got, x, rtol=1e-5 if dt in (np.float32, np.complex64) else 1e-12)
        np.testing.assert_array_equal(got, mtl5.qr(A).solve(mtl5.vector(b.copy())).to_numpy())

    def test_strided_and_read_only_b(self):
        f = mtl5.qr(np.eye(3))
        b = np.arange(6.0)[::2]
        np.testing.assert_array_equal(f.solve(b).to_numpy(), b)
        r = np.ones(3)
        r.flags.writeable = False
        np.testing.assert_array_equal(f.solve(r).to_numpy(), r)

    def test_another_dtype_is_refused(self):
        with pytest.raises(TypeError, match="b must be float64"):
            mtl5.qr(np.eye(3)).solve(np.ones(3, np.float32))
        with pytest.raises(TypeError, match="b must be complex128"):
            mtl5.qr(np.eye(3, dtype=complex)).solve(np.ones(3))


class TestQRRankDeficiency:
    """QR does not pivot, so a numerically rank-deficient A solves to a
    least-squares solution that is not the minimum-norm one. That is
    documented, not refused: a rank threshold on R would also refuse a full
    rank Hilbert matrix, which QR solves backward stably."""

    def test_documented_behaviour(self):
        x = mtl5.qr(np.ones((3, 2))).solve(np.ones(3)).to_numpy()
        np.testing.assert_allclose(np.ones((3, 2)) @ x, np.ones(3), atol=1e-14)
        assert np.linalg.norm(x) > np.linalg.norm([0.5, 0.5]) + 0.1  # not minimum-norm
        for doc in (mtl5.qr.__doc__, mtl5._core.QRFactor_f64.solve.__doc__):
            assert "minimum-norm" in doc and "svd" in doc

    def test_ill_conditioned_full_rank_still_solves(self):
        H = mtl5.generators.hilbert(12).to_numpy()
        b = H @ np.ones(12)
        x = mtl5.qr(H).solve(b).to_numpy()
        assert np.linalg.norm(H @ x - b) <= 1e-14 * np.linalg.norm(b)


class TestEighNeedsSymmetric:
    """eigh/eigvalsh read the whole matrix as if symmetric: a non-symmetric A
    gave eigenvalues of neither triangle from n = 3 up."""

    @pytest.mark.parametrize("fn", ["eigh", "eigvalsh"])
    @pytest.mark.parametrize("dt", [np.float32, np.float64])
    def test_non_symmetric_is_refused(self, fn, dt):
        A = np.random.default_rng(0).standard_normal((4, 4)).astype(dt)
        with pytest.raises(ValueError, match="not symmetric.*mtl5.eig"):
            getattr(mtl5, fn)(mtl5.matrix(A))

    @pytest.mark.parametrize("dt", [np.float32, np.float64])
    def test_a_rounded_product_passes(self, dt):
        X = np.random.default_rng(1).standard_normal((40, 25)).astype(dt)
        S = X @ X.T  # symmetric up to rounding, not bit for bit
        w = mtl5.eigvalsh(mtl5.matrix(S))
        ref = np.linalg.eigvalsh(S.astype(np.float64))
        np.testing.assert_allclose(w, ref, atol=1e-3 * abs(ref).max() if dt == np.float32 else 1e-9)

    def test_symmetric_matches_numpy(self):
        X = np.random.default_rng(2).standard_normal((6, 6))
        S = X + X.T
        w, Q = mtl5.eigh(mtl5.matrix(S))
        np.testing.assert_allclose(np.sort(w), np.linalg.eigvalsh(S), atol=1e-10)
        np.testing.assert_allclose(Q @ np.diag(w) @ Q.T, S, atol=1e-10)

    @pytest.mark.parametrize("fn", ["eigh", "eigvalsh"])
    @pytest.mark.parametrize(
        "where", [((0, 1), (1, 0)), ((0, 1),), ((2, 2),), ((1, 2), (2, 1))], ids=str
    )
    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_is_refused_wherever_it_is(self, fn, where, bad):
        """A NaN max was overwritten by the next finite entry, so the check
        passed it on to MTL5, which caught it with its own message; the check
        now refuses it itself, naming the call and the entry (local
        CodeRabbit review)."""
        S = np.eye(3)
        for ij in where:
            S[ij] = bad
        with pytest.raises(ValueError, match=rf"^{fn}: A has a NaN or infinite entry at \["):
            getattr(mtl5, fn)(mtl5.matrix(S))

    def test_docstring(self):
        assert "must be symmetric" in mtl5.eigh.__doc__
