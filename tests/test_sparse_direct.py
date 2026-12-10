"""Sparse direct solvers: sparse LU, native KLU, orderings, and refactorization.

The properties worth pinning are the ones that distinguish this from
scipy.sparse.linalg.splu: refactorization reuses the analysis and stays
correct, a fill-reducing ordering actually reduces fill, and a narrow factor
refined against a float64 residual recovers full accuracy.
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5

sp = pytest.importorskip("scipy.sparse")

import mtl5.sparse as ms  # noqa: E402


def laplacian_2d(k: int):
    """k x k 5-point Laplacian — structured, SPD, realistic fill."""
    eye = sp.eye(k, format="csr")
    tri = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(k, k), format="csr")
    return (sp.kron(eye, tri) + sp.kron(tri, eye)).tocsr()


def perturbed(A, seed: int):
    """Same sparsity pattern, different values — and symmetry preserved.

    The scaling is a function of (row + col), which is symmetric, so a
    symmetric A stays symmetric. Scaling by linear index instead would quietly
    break symmetry, and the Cholesky/LDL^T factorizations would then solve a
    different (implicitly symmetrized) system than A2 @ x produced.
    """
    B = A.tocoo()
    factor = 1.0 + 0.01 * np.sin(seed * (B.row + B.col).astype(np.float64))
    return sp.coo_matrix((B.data * factor, (B.row, B.col)), shape=A.shape).tocsr()


@pytest.fixture
def system():
    A = laplacian_2d(20)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(A.shape[0])
    return A, x, A @ x


class TestSparseLU:
    def test_solves_accurately(self, system):
        A, xt, b = system
        lu = ms.splu(A)
        x = lu.solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12

    def test_all_orderings_solve(self, system):
        A, xt, b = system
        for name in ms.orderings():
            lu = ms.splu(A, ordering=name)
            assert lu.ordering == name
            x = lu.solve(b).to_numpy()
            assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12, name

    def test_fill_reducing_ordering_reduces_fill(self, system):
        """AMD must beat the natural ordering on a 2-D Laplacian, or the
        ordering is not wired to the symbolic analysis."""
        A, _, _ = system
        assert ms.splu(A, ordering="amd").nnz < ms.splu(A, ordering="natural").nnz

    def test_clean_factor_reports_no_perturbation(self, system):
        A, _, _ = system
        assert ms.splu(A).num_perturbed == 0

    def test_metadata(self, system):
        A, _, _ = system
        lu = ms.splu(A, ordering="amd")
        assert lu.n == A.shape[0]
        assert lu.shape == A.shape
        assert lu.dtype == "f64"
        assert lu.nnz > A.nnz  # a factorization fills in
        assert "SparseLU_f64" in repr(lu)

    def test_float32_factor(self, system):
        A, xt, b = system
        lu = ms.splu(A.astype(np.float32))
        assert lu.dtype == "f32"
        x = np.asarray(lu.solve(b).to_numpy(), dtype=np.float64)
        err = np.linalg.norm(x - xt) / np.linalg.norm(xt)
        # float32 alone lands around 1e-6 — good enough to be a useful factor,
        # far from float64. That gap is what refinement closes below.
        assert 1e-9 < err < 1e-3

    def test_rejects_non_square(self):
        A = sp.random(4, 6, density=0.5, format="csr", random_state=0)
        with pytest.raises(ValueError, match="must be square"):
            ms.splu(A)

    def test_rejects_unknown_ordering(self, system):
        A, _, _ = system
        with pytest.raises(ValueError, match="unknown ordering"):
            ms.splu(A, ordering="metis")

    def test_rhs_length_checked(self, system):
        A, _, _ = system
        lu = ms.splu(A)
        with pytest.raises(ValueError, match="does not match factor size"):
            lu.solve(np.ones(3))


def weak_diagonal(k: int, seed: int = 0):
    """A k x k 5-point grid, made unsymmetric and given a weak diagonal.

    The off-diagonal entries are scaled by random factors in [0.5, 1.5] and
    the diagonal by factors in [0.05, 1]. Full partial pivoting moves about
    half the pivots off the diagonal, so this matrix is where the pivoting
    threshold should make a difference to the fill.
    """
    rng = np.random.default_rng(seed)
    A = laplacian_2d(k) / 4.0
    A.data = A.data * rng.uniform(0.5, 1.5, A.nnz)
    d = A.diagonal()
    return (A - sp.diags(d) + sp.diags(d * rng.uniform(0.05, 1.0, k * k))).tocsr()


class TestThresholdPivoting:
    """A small `threshold` keeps the pivot on the diagonal whenever the
    diagonal is within that factor of the column maximum, which preserves the
    fill-reducing ordering.

    Until MTL5 5.24.1 (MTL5 #917, issue 916), the preferred row was k instead
    of the permuted column's diagonal q[k]. That made the threshold close to
    inert under every ordering except natural.
    """

    @pytest.mark.parametrize("factor", [ms.splu, ms.supernodal_lu])
    @pytest.mark.parametrize("ordering", ["amd", "colamd", "rcm"])
    def test_matches_the_pre_permuted_natural_factor(self, factor, ordering):
        """Factoring A with ordering q prefers the same diagonal as factoring
        A[q][:, q] with the natural ordering, so the two fills agree."""
        A = weak_diagonal(30)
        q = np.asarray(ms.ordering(ms.from_scipy(A), ordering))
        ordered = factor(A, ordering=ordering, threshold=0.01).nnz
        reference = ms.splu(A[q][:, q], ordering="natural", threshold=0.01).nnz
        assert abs(ordered - reference) <= 0.02 * reference, (ordered, reference)

    @pytest.mark.parametrize("factor", [ms.splu, ms.supernodal_lu])
    def test_small_threshold_cuts_fill_under_amd(self, factor):
        A = weak_diagonal(30)
        b = A @ np.ones(A.shape[0])
        full = factor(A, ordering="amd")
        relaxed = factor(A, ordering="amd", threshold=0.01)
        # 63,839 -> 21,907 nonzeros on this matrix; 5.24.0 gave 64,118.
        assert relaxed.nnz < 0.5 * full.nnz
        x = relaxed.solve(b).to_numpy()
        assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-12

    @pytest.mark.parametrize("factor", [ms.klu, ms.splu])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("threshold", [1e300, 1.00000001, 0.0, 2.0, float("nan")])
    def test_a_threshold_outside_zero_one_is_refused(self, factor, dtype, threshold):
        """#225's gap: in float32, 1e300 is inf and 1.00000001 rounds to 1.0;
        both are outside (0, 1] as given, so both are refused."""
        A = weak_diagonal(10).astype(dtype)
        with pytest.raises(ValueError, match=r"threshold must be in \(0, 1\]"):
            factor(A, threshold=threshold)

    @pytest.mark.parametrize("factor", [ms.klu, ms.splu])
    def test_a_tiny_threshold_works_in_float32(self, factor):
        """1e-50 is inside (0, 1], but float32's 0: it was refused there."""
        A = weak_diagonal(10).astype(np.float32)
        f = factor(A, threshold=1e-50)
        b = np.ones(A.shape[0], np.float32)
        x = f.solve(b).to_numpy()
        # Next to no pivoting on a weak diagonal, in float32: accepted and a
        # solve, not an accurate one.
        assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-2

    def test_klu_small_threshold_cuts_fill(self):
        """KLU orders each block with AMD and factors it with sparse LU, so it
        gets the same fix."""
        A = weak_diagonal(30)
        assert ms.klu(A, threshold=0.01).nnz < 0.5 * ms.klu(A).nnz


class TestReprDiagnostics:
    """The repr is where people look first, so the pivoting factorizations
    print num_perturbed and the accumulator, which are otherwise visible only
    as properties."""

    @pytest.mark.parametrize("factor", [ms.splu, ms.klu, ms.supernodal_lu])
    def test_pivoting_factors_show_num_perturbed_and_accumulator(self, factor):
        F = factor(laplacian_2d(6))
        r = repr(F)
        assert f"nnz={F.nnz}" in r
        assert "num_perturbed=0" in r
        assert "accumulator='default'" in r

    @pytest.mark.parametrize("factor", [ms.splu, ms.klu, ms.supernodal_lu])
    def test_a_perturbed_pivot_shows(self, factor):
        """The Neumann Laplacian is singular; its last pivot is rounding
        noise, which a small pivot_perturb replaces."""
        A = laplacian_2d(6)
        A = (A - sp.diags(np.asarray(A.sum(axis=1)).ravel())).tocsr()
        A.eliminate_zeros()
        F = factor(A, pivot_perturb=1e-10)
        assert F.num_perturbed == 1
        assert "num_perturbed=1" in repr(F)

    @pytest.mark.parametrize("factor", [ms.splu, ms.klu, ms.supernodal_lu, ms.supernodal_ldlt])
    def test_accumulator_shows(self, factor):
        A32 = ms.from_scipy(laplacian_2d(6).astype(np.float32))
        assert "accumulator='f64'" in repr(factor(A32, accumulator="f64"))

    def test_supernodal_ldlt_shows_ordering_and_nnz(self):
        F = ms.supernodal_ldlt(laplacian_2d(6), ordering="rcm")
        r = repr(F)
        assert "ordering='rcm'" in r
        assert f"nnz={F.nnz}" in r

    def test_supernodal_lu_shows_ordering(self):
        F = ms.supernodal_lu(laplacian_2d(6), ordering="amd")
        assert "ordering='amd'" in repr(F)
        assert f"nsuper={F.nsuper}" in repr(F)


class TestRefactor:
    def test_refactor_matches_a_full_factor(self, system):
        """The whole premise: reusing the analysis must not change the answer."""
        A, _, _ = system
        A2 = perturbed(A, 7)
        rng = np.random.default_rng(1)
        xt = rng.standard_normal(A.shape[0])
        b = A2 @ xt

        lu = ms.splu(A, ordering="amd")
        lu.refactor(ms.from_scipy(A2))
        refactored = lu.solve(b).to_numpy()

        fresh = ms.splu(A2, ordering="amd").solve(b).to_numpy()
        np.testing.assert_allclose(refactored, fresh, rtol=1e-10)
        assert np.linalg.norm(refactored - xt) / np.linalg.norm(xt) < 1e-12

    def test_repeated_refactor(self, system):
        A, _, _ = system
        lu = ms.splu(A, ordering="amd")
        rng = np.random.default_rng(2)
        for seed in range(1, 4):
            A2 = perturbed(A, seed)
            xt = rng.standard_normal(A.shape[0])
            lu.refactor(ms.from_scipy(A2))
            x = lu.solve(A2 @ xt).to_numpy()
            assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11, seed

    def test_refactor_preserves_the_ordering(self, system):
        A, _, _ = system
        lu = ms.splu(A, ordering="amd")
        nnz_before = lu.nnz
        lu.refactor(ms.from_scipy(perturbed(A, 3)))
        assert lu.ordering == "amd"
        assert lu.nnz == nnz_before  # same pattern => same fill

    def test_failed_refactor_leaves_the_factor_usable(self, system):
        """A zero pivot must leave the factorization exactly as it was.

        This is a strong exception guarantee, and it became load-bearing when
        `.refactor()` moved to MTL5's in-place entry point (#310). The previous
        code got it for free by factoring into a copy and move-assigning only on
        success; the in-place path earns it instead by computing into scratch
        and installing only after the last column succeeds. Same promise, but
        now it is upstream's to keep -- so assert it here rather than assume it.
        """
        A, _, _ = system
        rng = np.random.default_rng(17)
        xt = rng.standard_normal(A.shape[0])
        b = A @ xt

        lu = ms.splu(A, ordering="natural")
        before = lu.solve(b).to_numpy()

        # Same sparsity pattern, numerically singular: zero the stored values of
        # row 0 in place, so the pattern (and thus the replayed pivot sequence)
        # is untouched while the pivot itself vanishes.
        singular = A.copy()
        singular.data[singular.indptr[0] : singular.indptr[1]] = 0.0
        assert singular.nnz == A.nnz, "the pattern must not change"

        with pytest.raises(RuntimeError, match="zero pivot"):
            lu.refactor(ms.from_scipy(singular))

        np.testing.assert_allclose(lu.solve(b).to_numpy(), before, rtol=1e-12)

    def test_refactor_rejects_wrong_size(self, system):
        A, _, _ = system
        lu = ms.splu(A)
        smaller = laplacian_2d(5)
        with pytest.raises(ValueError, match="do not match"):
            lu.refactor(ms.from_scipy(smaller))

    def test_klu_refactor(self, system):
        A, _, _ = system
        A2 = perturbed(A, 11)
        rng = np.random.default_rng(3)
        xt = rng.standard_normal(A.shape[0])
        k = ms.klu(A)
        k.refactor(ms.from_scipy(A2))
        x = k.solve(A2 @ xt).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11


class TestKLU:
    def test_solves_accurately(self, system):
        A, xt, b = system
        x = ms.klu(A).solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12

    def test_block_triangular_form_is_found(self):
        """A block-diagonal matrix is maximally reducible; KLU must see it."""
        blocks = [sp.csr_matrix(np.array([[2.0, 1.0], [1.0, 3.0]])) for _ in range(6)]
        A = sp.block_diag(blocks, format="csr")
        assert ms.klu(A).nblocks >= 6

    def test_irreducible_matrix_is_one_block(self):
        A = laplacian_2d(6)
        assert ms.klu(A).nblocks == 1

    def test_unscaled_variant(self, system):
        A, xt, b = system
        x = ms.klu(A, scale=False).solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12

    def test_metadata(self, system):
        A, _, _ = system
        k = ms.klu(A)
        assert k.n == A.shape[0]
        assert k.dtype == "f64"
        assert k.num_perturbed == 0
        assert "KLU_f64" in repr(k)


class TestOrderings:
    def test_all_are_valid_permutations(self, system):
        A, _, _ = system
        n = A.shape[0]
        for name in ms.orderings():
            p = ms.ordering(A, name)
            assert p.shape == (n,)
            assert sorted(p.tolist()) == list(range(n)), name

    def test_named_helpers_agree(self, system):
        A, _, _ = system
        np.testing.assert_array_equal(ms.amd(A), ms.ordering(A, "amd"))
        np.testing.assert_array_equal(ms.colamd(A), ms.ordering(A, "colamd"))
        np.testing.assert_array_equal(ms.rcm(A), ms.ordering(A, "rcm"))
        np.testing.assert_array_equal(ms.nested_dissection(A), ms.ordering(A, "nd"))

    def test_natural_is_the_identity(self, system):
        A, _, _ = system
        np.testing.assert_array_equal(ms.ordering(A, "natural"), np.arange(A.shape[0]))

    def test_rcm_reduces_bandwidth(self):
        """RCM on a deliberately scrambled banded matrix must recover locality."""
        n = 200
        band = sp.diags([1.0, 4.0, 1.0], [-1, 0, 1], shape=(n, n), format="csr")
        rng = np.random.default_rng(0)
        q = rng.permutation(n)
        scrambled = band[q][:, q].tocsr()

        def bandwidth(M):
            M = M.tocoo()
            return int(np.abs(M.row - M.col).max())

        p = ms.rcm(scrambled)
        assert bandwidth(scrambled[p][:, p].tocsr()) < bandwidth(scrambled)

    def test_unknown_ordering(self, system):
        A, _, _ = system
        with pytest.raises(ValueError, match="unknown ordering"):
            ms.ordering(A, "metis")


class TestNestedDissection:
    """ordering="nd", from MTL5 5.25.0 (MTL5 #920, issue 919)."""

    def test_listed(self):
        assert "nd" in ms.orderings()

    @pytest.mark.parametrize(
        "factor", [ms.splu, ms.supernodal_lu, ms.cholesky, ms.ldlt, ms.supernodal_ldlt, ms.qr]
    )
    def test_every_factorization_accepts_it(self, factor, system):
        A, xt, b = system
        F = factor(A, ordering="nd")
        x = F.solve(b)
        x = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-10

    def test_beats_amd_on_a_large_grid(self):
        """MTL5 measures nnz(L) under ND at 0.84x AMD's on a 256 x 256 grid
        (0.92x at 128); the asymptotic advantage is ND's reason to exist."""
        A = laplacian_2d(256)
        nd = ms.cholesky(A, ordering="nd").nnz
        amd = ms.cholesky(A, ordering="amd").nnz
        assert nd < 0.95 * amd, (nd, amd)


class TestMixedPrecisionDirectSolve:
    """The pairing that has no SciPy equivalent: factor narrow, refine wide."""

    @pytest.fixture
    def system(self):
        A = laplacian_2d(24)
        rng = np.random.default_rng(5)
        x = rng.standard_normal(A.shape[0])
        return A, x, A @ x

    def test_float32_lu_refined_reaches_float64_accuracy(self, system):
        A, xt, b = system
        Ad = ms.from_scipy(A)
        lu32 = ms.splu(A.astype(np.float32), ordering="amd")

        raw = np.asarray(lu32.solve(b).to_numpy(), dtype=np.float64)
        raw_err = np.linalg.norm(raw - xt) / np.linalg.norm(xt)

        x, info = mtl5.mixed.iterative_refine(Ad, lu32, b, max_iter=50, rel_tol=1e-14)
        err = np.linalg.norm(x - xt) / np.linalg.norm(xt)

        assert info["converged"]
        assert info["iters"] > 0
        assert err < 1e-13
        assert err < raw_err / 1e5, "refinement must gain several orders"

    def test_float32_klu_refined(self, system):
        A, xt, b = system
        Ad = ms.from_scipy(A)
        k32 = ms.klu(A.astype(np.float32))
        x, info = mtl5.mixed.iterative_refine(Ad, k32, b, max_iter=50, rel_tol=1e-14)
        assert info["converged"]
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-13

    def test_float64_factor_needs_no_refinement(self, system):
        A, xt, b = system
        Ad = ms.from_scipy(A)
        x, info = mtl5.mixed.iterative_refine(Ad, ms.splu(A), b, max_iter=50, rel_tol=1e-14)
        assert info["iters"] <= 2
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-13

    def test_factor_size_must_match(self, system):
        A, _, b = system
        Ad = ms.from_scipy(A)
        wrong = ms.splu(laplacian_2d(6))
        with pytest.raises(ValueError, match="does not match A"):
            mtl5.mixed.iterative_refine(Ad, wrong, b)


# ===========================================================================
# The symmetric and least-squares factorizations
# ===========================================================================

ALL_SQUARE = ["splu", "klu", "cholesky", "ldlt", "supernodal_lu", "supernodal_ldlt"]


class TestSymmetricFactorizations:
    @pytest.mark.parametrize("kind", ALL_SQUARE)
    def test_every_square_factorization_solves(self, kind, system):
        A, xt, b = system
        fac = getattr(ms, kind)(A)
        x = fac.solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11, kind

    @pytest.mark.parametrize("kind", ALL_SQUARE)
    def test_every_square_factorization_refactors(self, kind, system):
        """refactor must agree with a fresh factorization of the same matrix."""
        A, _, _ = system
        A2 = perturbed(A, 5)
        rng = np.random.default_rng(9)
        xt = rng.standard_normal(A.shape[0])
        b = A2 @ xt

        fac = getattr(ms, kind)(A)
        fac.refactor(ms.from_scipy(A2))
        got = fac.solve(b).to_numpy()

        fresh = getattr(ms, kind)(A2).solve(b).to_numpy()
        np.testing.assert_allclose(got, fresh, rtol=1e-9, err_msg=kind)
        assert np.linalg.norm(got - xt) / np.linalg.norm(xt) < 1e-11, kind

    def test_cholesky_is_sparser_than_lu(self, system):
        """Exploiting symmetry must pay off in fill, or it is not doing so."""
        A, _, _ = system
        assert ms.cholesky(A, ordering="amd").nnz < ms.splu(A, ordering="amd").nnz

    def test_cholesky_rejects_indefinite(self):
        A = sp.csr_matrix(np.diag([1.0, -2.0, 3.0]))
        with pytest.raises(RuntimeError):
            ms.cholesky(A)

    def test_ldlt_diagonal_reveals_inertia(self):
        """LDL^T handles what Cholesky refuses, and D's signs say why."""
        A = sp.csr_matrix(np.array([[2.0, 1.0], [1.0, -3.0]]))
        fac = ms.ldlt(A)
        d = fac.diagonal()
        assert d.shape == (2,)
        assert (d < 0).any(), "an indefinite matrix must show a negative pivot"

    def test_supernodal_lu_forms_supernodes(self, system):
        A, _, _ = system
        assert ms.supernodal_lu(A).nsuper > 0

    def test_supernodal_lu_rejects_natural_ordering(self, system):
        A, _, _ = system
        with pytest.raises(ValueError, match="must be 'amd', 'colamd', 'rcm' or 'nd'"):
            ms.supernodal_lu(A, ordering="natural")

    def test_supernodal_lu_scaled_variant(self, system):
        A, xt, b = system
        x = ms.supernodal_lu(A, scale=True).solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11

    @pytest.mark.parametrize("kind", ["cholesky", "ldlt", "supernodal_ldlt"])
    def test_symmetric_factorizations_reject_non_square(self, kind):
        A = sp.random(4, 6, density=0.5, format="csr", random_state=0)
        with pytest.raises(ValueError, match="must be square"):
            getattr(ms, kind)(A)


class TestSparseQR:
    @pytest.fixture
    def lstsq(self):
        rng = np.random.default_rng(4)
        m, n = 300, 60
        A = sp.random(m, n, density=0.06, format="csr", random_state=3)
        A = (A + sp.eye(m, n, format="csr")).tocsr()
        b = rng.standard_normal(m)
        return A, b

    def test_matches_numpy_lstsq(self, lstsq):
        A, b = lstsq
        x = np.asarray(ms.qr(A).solve(b).to_numpy(), dtype=np.float64)
        ref = np.linalg.lstsq(A.toarray(), b, rcond=None)[0]
        assert np.linalg.norm(x - ref) / np.linalg.norm(ref) < 1e-9

    def test_square_system(self, system):
        A, xt, b = system
        x = np.asarray(ms.qr(A).solve(b).to_numpy(), dtype=np.float64)
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-10

    def test_shape_and_metadata(self, lstsq):
        A, _ = lstsq
        fac = ms.qr(A)
        assert fac.shape == A.shape
        assert fac.dtype == "f64"
        assert fac.nnz > 0
        assert "SparseQR_f64" in repr(fac)

    def test_refactor(self, lstsq):
        A, b = lstsq
        A2 = perturbed(A, 13)
        fac = ms.qr(A)
        fac.refactor(ms.from_scipy(A2))
        x = np.asarray(fac.solve(b).to_numpy(), dtype=np.float64)
        ref = np.linalg.lstsq(A2.toarray(), b, rcond=None)[0]
        assert np.linalg.norm(x - ref) / np.linalg.norm(ref) < 1e-9

    def test_rejects_underdetermined(self):
        A = sp.random(20, 50, density=0.2, format="csr", random_state=0)
        with pytest.raises(ValueError, match="num_rows >= num_cols"):
            ms.qr(A)

    def test_rhs_length_checked(self, lstsq):
        A, _ = lstsq
        with pytest.raises(ValueError, match="does not match the row count"):
            ms.qr(A).solve(np.ones(7))


class TestRefineThroughEveryFactorization:
    """Every square factorization must be usable as a refinement factor, and a
    float32 one must recover float64 accuracy."""

    @pytest.fixture
    def system(self):
        A = laplacian_2d(18)
        rng = np.random.default_rng(6)
        x = rng.standard_normal(A.shape[0])
        return A, x, A @ x

    @pytest.mark.parametrize("kind", ALL_SQUARE)
    def test_float32_factor_refines_to_float64(self, kind, system):
        A, xt, b = system
        Ad = ms.from_scipy(A)
        fac32 = getattr(ms, kind)(A.astype(np.float32))
        x, info = mtl5.mixed.iterative_refine(Ad, fac32, b, max_iter=50, rel_tol=1e-14)
        err = np.linalg.norm(x - xt) / np.linalg.norm(xt)
        assert info["converged"], kind
        assert err < 1e-12, f"{kind}: {err:.2e}"


SYMMETRIC = ["cholesky", "ldlt", "supernodal_ldlt"]
ORDERINGS = ["amd", "rcm", "nd", "natural"]


def lower_sym(D):
    """The symmetric matrix a dense matrix's lower triangle defines."""
    return np.tril(D) + np.tril(D, -1).T


class TestLowerTriangle:
    """The symmetric factorizations read only the lower triangle of A, as
    LAPACK's ?potrf does with uplo='L' (#274). Before, they took the pattern
    and the values of P A P^T's lower triangle, so with a fill-reducing
    ordering they read a mix of A's two triangles, and a matrix storing one
    triangle raised RuntimeError ("column count underestimated")."""

    @pytest.fixture
    def unsym(self):
        """SPD lower triangle; the upper one doubled, so the two disagree."""
        n = 8
        D = 10.0 * np.eye(n) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
        D[0, n - 1] = D[n - 1, 0] = 1.0
        D[np.triu_indices(n, 1)] *= 2.0
        return D

    @pytest.mark.parametrize("kind", SYMMETRIC)
    @pytest.mark.parametrize("ordering", ORDERINGS)
    def test_the_upper_triangle_is_ignored(self, kind, ordering, unsym):
        b = np.arange(1.0, 9.0)
        x = getattr(ms, kind)(sp.csr_matrix(unsym), ordering=ordering).solve(b).to_numpy()
        np.testing.assert_allclose(x, np.linalg.solve(lower_sym(unsym), b), rtol=1e-12)

    @pytest.mark.parametrize("kind", SYMMETRIC)
    @pytest.mark.parametrize("ordering", ORDERINGS)
    def test_the_lower_triangle_alone_is_enough(self, kind, ordering, system):
        A, xt, b = system
        x = getattr(ms, kind)(sp.tril(A, format="csr"), ordering=ordering).solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_the_sweep_example(self, kind):
        """#273: [[4, 1], [0, 3]] is the diagonal matrix by its lower triangle."""
        A = sp.csr_matrix(np.array([[4.0, 1.0], [0.0, 3.0]]))
        np.testing.assert_allclose(
            getattr(ms, kind)(A).solve(np.ones(2)).to_numpy(), [0.25, 1 / 3], rtol=1e-14
        )

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_an_upper_triangle_alone_is_its_diagonal(self, kind):
        D = np.array([[4.0, 1.0, 1.0], [0.0, 5.0, 1.0], [0.0, 0.0, 6.0]])
        x = getattr(ms, kind)(sp.csr_matrix(D)).solve(np.ones(3)).to_numpy()
        np.testing.assert_allclose(x, [1 / 4, 1 / 5, 1 / 6], rtol=1e-14)

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_refactor_reads_the_lower_triangle(self, kind, unsym):
        b = np.arange(1.0, 9.0)
        fac = getattr(ms, kind)(sp.csr_matrix(lower_sym(unsym)))
        A2 = 1.5 * unsym
        fac.refactor(ms.from_scipy(sp.csr_matrix(A2)))
        np.testing.assert_allclose(
            fac.solve(b).to_numpy(), np.linalg.solve(lower_sym(A2), b), rtol=1e-12
        )
        fac.refactor(ms.from_scipy(sp.tril(A2, format="csr")))
        np.testing.assert_allclose(
            fac.solve(b).to_numpy(), np.linalg.solve(lower_sym(A2), b), rtol=1e-12
        )

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_refinement_uses_the_lower_triangle_too(self, kind, system):
        """iterative_refine's residuals must use the matrix that was factored,
        or a lower-only A would refine towards the wrong system."""
        A, xt, b = system
        L = sp.tril(A, format="csr")
        fac32 = getattr(ms, kind)(L.astype(np.float32))
        x, info = mtl5.mixed.iterative_refine(ms.from_scipy(L), fac32, b)
        assert info["converged"], kind
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_a_symmetric_matrix_is_unchanged(self, kind, system):
        A, xt, b = system
        x = getattr(ms, kind)(A).solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11


class TestPivotPerturbIsChecked:
    """pivot_perturb is a finite number >= 0 that fits the element type
    (#274). Before, NaN and negative values were accepted silently, and a
    float32 factor with pivot_perturb=1e300 returned [0, 0]."""

    A = np.array([[4.0, 1.0], [1.0, 3.0]])

    @pytest.mark.parametrize("kind", ["splu", "klu", "supernodal_lu"])
    @pytest.mark.parametrize("bad", [float("nan"), -1.0, -1e-30, float("inf"), -float("inf")])
    def test_bad_values_raise(self, kind, bad):
        with pytest.raises(ValueError, match="pivot_perturb must be a finite number >= 0"):
            getattr(ms, kind)(sp.csr_matrix(self.A), pivot_perturb=bad)

    @pytest.mark.parametrize("kind", ["splu", "klu", "supernodal_lu"])
    def test_overflowing_float32_raises(self, kind):
        with pytest.raises(ValueError, match="pivot_perturb overflows f32, got 1e\\+300"):
            getattr(ms, kind)(sp.csr_matrix(self.A.astype(np.float32)), pivot_perturb=1e300)

    @pytest.mark.parametrize("kind", ["splu", "klu", "supernodal_lu"])
    @pytest.mark.parametrize("np_dt", [np.float32, np.float64])
    @pytest.mark.parametrize("ok", [0.0, 1e-8, 1e-3])
    def test_valid_values_are_accepted(self, kind, np_dt, ok):
        fac = getattr(ms, kind)(sp.csr_matrix(self.A.astype(np_dt)), pivot_perturb=ok)
        assert fac.num_perturbed == 0
        np.testing.assert_allclose(
            fac.solve(np.ones(2)).to_numpy(), np.linalg.solve(self.A, np.ones(2)), rtol=1e-6
        )


class TestRefactorWithAChangedPattern:
    """Every factorization refuses a refactor whose matrix has an entry outside
    the analyzed pattern, with ValueError, and stays usable. Only splu was
    tested before; Cholesky and LDL^T raised RuntimeError("column count
    underestimated") (#274)."""

    @pytest.mark.parametrize("kind", ALL_SQUARE)
    def test_a_new_entry_is_a_value_error(self, kind, system):
        A, xt, b = system
        n = A.shape[0]
        B = A.tolil()
        B[0, n - 1] = B[n - 1, 0] = -0.5
        fac = getattr(ms, kind)(A)
        before = fac.solve(b).to_numpy()
        with pytest.raises(ValueError, match="pattern"):
            fac.refactor(ms.from_scipy(B.tocsr()))
        np.testing.assert_allclose(fac.solve(b).to_numpy(), before, rtol=1e-14)

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_a_new_entry_inside_the_fill_is_factored(self, kind):
        """With the natural ordering, eliminating row 0 of this matrix fills
        (1, 2), so an entry there fits the factor and needs no new analysis."""
        A = np.array([[4.0, 1.0, 1.0], [1.0, 4.0, 0.0], [1.0, 0.0, 4.0]])
        B = A.copy()
        B[1, 2] = B[2, 1] = 0.25
        fac = getattr(ms, kind)(sp.csr_matrix(A), ordering="natural")
        fac.refactor(ms.from_scipy(sp.csr_matrix(B)))
        b = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(fac.solve(b).to_numpy(), np.linalg.solve(B, b), rtol=1e-13)

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_a_moved_entry_with_the_same_column_counts_is_refused(self, kind):
        """(1, 0) moved to (2, 0) keeps every column count of L, which is all
        MTL5's numeric phase checks; the pattern check catches it."""
        A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
        B = np.array([[4.0, 0.0, 1.0], [0.0, 4.0, 1.0], [1.0, 1.0, 4.0]])
        fac = getattr(ms, kind)(sp.csr_matrix(A), ordering="natural")
        with pytest.raises(ValueError, match="pattern"):
            fac.refactor(ms.from_scipy(sp.csr_matrix(B)))

    @pytest.mark.parametrize("kind", SYMMETRIC)
    @pytest.mark.parametrize("ordering", ["natural", "amd"])
    def test_random_pattern_changes_raise_or_solve(self, kind, ordering):
        """Cholesky and LDL^T accepted some pattern changes that fit L's column
        counts and solved them wrongly: 89 of 2446 accepted random cases."""
        rng = np.random.default_rng(0)

        def spd(n):
            M = np.zeros((n, n))
            for i in range(n):
                for j in range(i):
                    if rng.random() < 0.3:
                        M[i, j] = M[j, i] = rng.uniform(-1, 1)
            return M + np.diag(np.abs(M).sum(1) + 1.0)

        accepted = 0
        for _ in range(400):
            n = int(rng.integers(3, 9))
            A, B = spd(n), spd(n)
            b = rng.standard_normal(n)
            fac = getattr(ms, kind)(sp.csr_matrix(A), ordering=ordering)
            try:
                fac.refactor(ms.from_scipy(sp.csr_matrix(B)))
            except ValueError:
                continue
            accepted += 1
            np.testing.assert_allclose(
                fac.solve(b).to_numpy(), np.linalg.solve(B, b), rtol=1e-9, atol=1e-12
            )
        assert accepted > 0, "the search must exercise accepted refactors"

    @pytest.mark.parametrize("kind", SYMMETRIC)
    @pytest.mark.parametrize("ordering", ["natural", "amd"])
    def test_an_entry_that_cancels_in_l_still_refactors(self, kind, ordering):
        """L(2, 1) of this matrix cancels to exactly 0 and MTL5's numeric phase
        drops it, so a pattern read from the numeric factor refused a refactor
        with the same matrix (PR #276 review). The pattern is structural."""
        A = np.array([[4.0, 2.0, 2.0], [2.0, 5.0, 1.0], [2.0, 1.0, 5.0]])
        fac = getattr(ms, kind)(sp.csr_matrix(A), ordering=ordering)
        b = np.array([1.0, 2.0, 3.0])
        for M in (A, 2.0 * A, A + np.diag([1.0, 2.0, 3.0])):
            fac.refactor(ms.from_scipy(sp.csr_matrix(M)))
            np.testing.assert_allclose(fac.solve(b).to_numpy(), np.linalg.solve(M, b), rtol=1e-13)

    @pytest.mark.parametrize("kind", SYMMETRIC)
    def test_a_sparser_refactor_does_not_shrink_the_pattern(self, kind, system):
        """The pattern checked is the analysis's, so refactoring onto a
        sparser matrix and back to the original works."""
        A, xt, b = system
        D = sp.diags(A.diagonal(), format="csr")
        fac = getattr(ms, kind)(A)
        fac.refactor(ms.from_scipy(D))
        np.testing.assert_allclose(fac.solve(b).to_numpy(), b / A.diagonal(), rtol=1e-13)
        fac.refactor(ms.from_scipy(A))
        x = fac.solve(b).to_numpy()
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11

    @pytest.mark.parametrize(
        "kind, breaks",
        [
            ("supernodal_lu", "zero_row"),
            ("cholesky", "negate"),
            ("ldlt", "zero_row"),
            ("supernodal_ldlt", "zero_row"),
        ],
    )
    def test_a_failed_refactor_leaves_the_factor_usable(self, kind, breaks, system):
        """The strong guarantee TestRefactor pins for splu, for the others."""
        A, xt, b = system
        M = A.tocsr(copy=True)
        if breaks == "negate":
            M.data = -M.data  # same pattern, negative definite
        else:
            # Same pattern, singular: row 0 and column 0 zeroed. Zeroing only
            # the row would leave the symmetric factorizations, which read the
            # lower triangle, a nonsingular matrix with a zero (0, 0) entry,
            # whose failure would depend on the ordering.
            M.data[M.indptr[0] : M.indptr[1]] = 0.0
            M.data[M.indices == 0] = 0.0
        fac = getattr(ms, kind)(A)
        before = fac.solve(b).to_numpy()
        with pytest.raises(RuntimeError):
            fac.refactor(ms.from_scipy(M))
        np.testing.assert_allclose(fac.solve(b).to_numpy(), before, rtol=1e-14)


class TestRefinementWithoutRelTol:
    """Sparse refinement with rel_tol=None, the default, which every earlier
    sparse refine test overrode with rel_tol=1e-14."""

    @pytest.fixture
    def setup(self, system):
        A, xt, b = system
        return ms.from_scipy(A), ms.splu(A.astype(np.float32)), xt, b

    def test_converged_means_a_backward_error_at_most_eps(self, setup):
        Ad, f32, xt, b = setup
        x, info = mtl5.mixed.iterative_refine(Ad, f32, b)
        assert set(info) == {"iters", "rel_residual", "converged", "backward_error"}
        assert info["converged"]
        assert info["backward_error"] <= np.finfo(np.float64).eps
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12

    def test_patience_one_stops_no_later(self, setup):
        Ad, f32, _, b = setup
        _, default = mtl5.mixed.iterative_refine(Ad, f32, b)
        _, eager = mtl5.mixed.iterative_refine(Ad, f32, b, patience=1)
        assert eager["iters"] <= default["iters"]
        assert eager["converged"]

    @pytest.mark.parametrize("patience", [0, -1])
    def test_patience_below_one_raises(self, setup, patience):
        Ad, f32, _, b = setup
        with pytest.raises(ValueError, match="patience must be >= 1"):
            mtl5.mixed.iterative_refine(Ad, f32, b, patience=patience)

    def test_scaled(self, setup):
        Ad, f32, xt, b = setup
        x, info = mtl5.mixed.iterative_refine(Ad, f32, b, scaled=True)
        assert info["converged"]
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12

    @pytest.mark.parametrize("where", ["A", "b"])
    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_a_non_finite_input_raises(self, system, where, bad):
        A, _, b = system
        A, b = A.copy(), b.copy()
        if where == "A":
            A.data[3] = bad
        else:
            b[3] = bad
        f = ms.splu(system[0])
        with pytest.raises(ValueError, match="must be finite"):
            mtl5.mixed.iterative_refine(ms.from_scipy(A), f, b)

    @pytest.mark.parametrize("scale", [1e150, 1e-150])
    def test_extreme_scaling(self, system, scale):
        A, xt, _ = system
        As = A * scale
        x, info = mtl5.mixed.iterative_refine(ms.from_scipy(As), ms.splu(As), As @ xt)
        assert info["converged"]
        assert info["backward_error"] <= np.finfo(np.float64).eps
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12


class TestMaxSuper:
    def test_max_super_bounds_the_supernode_width(self, system):
        A, xt, b = system
        n = A.shape[0]
        one = ms.supernodal_lu(A, max_super=1)
        assert one.nsuper == n, "max_super=1 makes every column its own supernode"
        wide = ms.supernodal_lu(A, max_super=64)
        assert wide.nsuper < n
        for fac in (one, ms.supernodal_lu(A, max_super=2), wide):
            x = fac.solve(b).to_numpy()
            assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-11
