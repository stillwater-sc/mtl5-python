"""Smoothers, grid transfer and multigrid.

The load-bearing assertion is `TestMultigridConverges::test_the_convergence
_factor_is_multigrid_like`. A V-cycle that merely reduces the residual has not
demonstrated much — a lone smoother does that too. Multigrid's claim is a
convergence factor bounded well below 1 and roughly *independent of problem
size*, and that is what is checked. An implementation whose coarse-grid
correction is mis-scaled still converges, just slowly, which is exactly how
this was nearly missed during development.
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5

sp = pytest.importorskip("scipy.sparse")
import mtl5.sparse as ms  # noqa: E402

g = mtl5.mg

SMOOTHERS = [
    "jacobi",
    "gauss_seidel",
    "backward_gauss_seidel",
    "symmetric_gauss_seidel",
    "sor",
    "backward_sor",
    "symmetric_sor",
]


def poisson1d(n):
    """1-D Poisson. n = 2^k - 1 keeps the coarsening exact."""
    return sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)).tocsr()


def residual(A, x, b):
    return float(np.linalg.norm(b - A @ x))


class TestSmoothers:
    @pytest.mark.parametrize("kind", SMOOTHERS)
    def test_each_reduces_the_residual(self, kind):
        n = 63
        A = poisson1d(n)
        b = np.ones(n)
        x0 = np.zeros(n)
        x = g.smooth(
            ms.from_scipy(A), mtl5.vector(x0), mtl5.vector(b), kind=kind, sweeps=20
        ).to_numpy()
        assert residual(A, x, b) < residual(A, x0, b)

    @pytest.mark.parametrize("kind", SMOOTHERS)
    def test_more_sweeps_do_not_hurt(self, kind):
        n = 31
        A = poisson1d(n)
        b = np.ones(n)
        few = g.smooth(
            ms.from_scipy(A),
            mtl5.vector(np.zeros(n)),
            mtl5.vector(b),
            kind=kind,
            sweeps=5,
        ).to_numpy()
        many = g.smooth(
            ms.from_scipy(A),
            mtl5.vector(np.zeros(n)),
            mtl5.vector(b),
            kind=kind,
            sweeps=50,
        ).to_numpy()
        assert residual(A, many, b) <= residual(A, few, b)

    def test_sor_with_omega_one_is_gauss_seidel(self):
        """A property of the method, so it pins that omega actually reaches the
        kernel rather than being accepted and dropped."""
        n = 31
        A = ms.from_scipy(poisson1d(n))
        b = mtl5.vector(np.ones(n))
        x0 = mtl5.vector(np.zeros(n))
        sor = g.smooth(A, x0, b, kind="sor", sweeps=10, omega=1.0).to_numpy()
        gs = g.smooth(A, x0, b, kind="gauss_seidel", sweeps=10).to_numpy()
        np.testing.assert_allclose(sor, gs, rtol=1e-12)

    def test_omega_changes_the_result(self):
        n = 31
        A = ms.from_scipy(poisson1d(n))
        b = mtl5.vector(np.ones(n))
        x0 = mtl5.vector(np.zeros(n))
        a = g.smooth(A, x0, b, kind="sor", sweeps=10, omega=1.0).to_numpy()
        c = g.smooth(A, x0, b, kind="sor", sweeps=10, omega=1.5).to_numpy()
        assert not np.allclose(a, c)

    def test_the_input_is_not_modified(self):
        n = 15
        A = ms.from_scipy(poisson1d(n))
        x0 = mtl5.vector(np.zeros(n))
        g.smooth(A, x0, mtl5.vector(np.ones(n)), sweeps=5)
        np.testing.assert_array_equal(x0.to_numpy(), np.zeros(n))

    def test_unknown_smoother(self):
        A = ms.from_scipy(poisson1d(7))
        with pytest.raises(ValueError, match="unknown smoother"):
            g.smooth(A, mtl5.vector(np.zeros(7)), mtl5.vector(np.ones(7)), kind="cheby")

    def test_sweeps_is_validated(self):
        A = ms.from_scipy(poisson1d(7))
        with pytest.raises(ValueError, match="sweeps"):
            g.smooth(A, mtl5.vector(np.zeros(7)), mtl5.vector(np.ones(7)), sweeps=0)

    @pytest.mark.parametrize("kind", ["sor", "backward_sor", "symmetric_sor"])
    @pytest.mark.parametrize("omega", [0.0, 2.0, 2.5, -0.5, float("nan")])
    def test_sor_omega_outside_0_2_is_refused(self, kind, omega):
        """#223: omega=2.5 was accepted and the iterates grew every sweep."""
        A = ms.from_scipy(poisson1d(15))
        with pytest.raises(ValueError, match="0 < omega < 2"):
            g.smooth(A, mtl5.vector(np.zeros(15)), mtl5.vector(np.ones(15)), kind=kind, omega=omega)

    def test_omega_is_ignored_by_non_sor_smoothers(self):
        A = ms.from_scipy(poisson1d(15))
        x = g.smooth(
            A, mtl5.vector(np.zeros(15)), mtl5.vector(np.ones(15)), kind="jacobi", omega=2.5
        )
        assert np.all(np.isfinite(x.to_numpy()))

    @pytest.mark.parametrize("sweeps", [0, -1])
    def test_non_positive_sweeps_are_refused(self, sweeps):
        A = ms.from_scipy(poisson1d(15))
        with pytest.raises(ValueError, match="sweeps"):
            g.smooth(A, mtl5.vector(np.zeros(15)), mtl5.vector(np.ones(15)), sweeps=sweeps)

    @pytest.mark.parametrize("kind", SMOOTHERS)
    def test_zero_diagonal_is_refused(self, kind):
        A = ms.from_scipy(sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 2.0]])))
        with pytest.raises(Exception, match="(?i)diagonal"):
            g.smooth(A, mtl5.vector(np.zeros(2)), mtl5.vector(np.ones(2)), kind=kind)

    def test_smoothers_are_listed(self):
        assert sorted(g.smoothers()) == sorted(SMOOTHERS)


class TestGridTransfer:
    def test_shapes_chain(self):
        R = g.make_restriction_1d(63)
        assert R.shape == (31, 63)
        P = g.make_prolongation_1d(31)
        assert P.shape == (63, 31)

    def test_restrict_then_prolongate_is_smoothing(self):
        """Not an identity — the round trip cannot recover what the coarse grid
        cannot represent. It should preserve a smooth vector approximately and
        annihilate the highest-frequency mode."""
        n = 63
        R, P = g.make_restriction_1d(n), g.make_prolongation_1d(31)
        smooth = np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
        out = g.prolongate(P, g.restrict(R, mtl5.vector(smooth))).to_numpy()
        assert np.dot(out, smooth) / np.dot(smooth, smooth) > 0.5

        oscillatory = np.array([(-1.0) ** i for i in range(n)])
        killed = g.prolongate(P, g.restrict(R, mtl5.vector(oscillatory))).to_numpy()
        assert np.linalg.norm(killed) < 0.5 * np.linalg.norm(oscillatory)

    def test_dimension_mismatch(self):
        R = g.make_restriction_1d(63)
        with pytest.raises(ValueError, match="num_cols"):
            g.restrict(R, mtl5.vector(np.ones(10)))


class TestGalerkin:
    def test_matches_the_dense_triple_product(self):
        n = 63
        A = poisson1d(n)
        R, P = g.make_restriction_1d(n), g.make_prolongation_1d(31)
        Ac = g.galerkin(R, ms.from_scipy(A), P)
        ref = (ms.to_scipy(R) @ A @ ms.to_scipy(P)).toarray()
        np.testing.assert_allclose(ms.to_scipy(Ac).toarray(), ref, atol=1e-14)

    def test_the_result_stays_sparse(self):
        """The reason this exists: R @ A @ P through operator* would return a
        dense matrix, materialising a fine-sized intermediate."""
        n = 127
        Ac = g.galerkin(
            g.make_restriction_1d(n),
            ms.from_scipy(poisson1d(n)),
            g.make_prolongation_1d(63),
        )
        assert Ac.shape == (63, 63)
        assert Ac.nnz < 4 * 63, f"expected a banded coarse operator, got {Ac.nnz} nnz"

    def test_shape_mismatch_is_refused(self):
        n = 63
        with pytest.raises(ValueError, match="chain"):
            g.galerkin(
                g.make_restriction_1d(n),
                ms.from_scipy(poisson1d(31)),
                g.make_prolongation_1d(31),
            )

    def test_p_wider_than_r_is_tall_is_refused(self):
        """#223: R 3x7, A 7x7, P 7x5 chained, and the 3x3 result and row
        buffer were indexed by P's 5 columns: a heap overflow."""
        rng = np.random.default_rng(1)
        R = ms.from_scipy(sp.csr_matrix(rng.standard_normal((3, 7))))
        A = ms.from_scipy(sp.csr_matrix(rng.standard_normal((7, 7))))
        P = ms.from_scipy(sp.csr_matrix(rng.standard_normal((7, 5))))
        with pytest.raises(ValueError, match="P 7x5"):
            g.galerkin(R, A, P)

    def test_non_square_a_is_refused(self):
        rng = np.random.default_rng(2)
        R = ms.from_scipy(sp.csr_matrix(rng.standard_normal((3, 7))))
        A = ms.from_scipy(sp.csr_matrix(rng.standard_normal((7, 6))))
        P = ms.from_scipy(sp.csr_matrix(rng.standard_normal((6, 3))))
        with pytest.raises(ValueError, match="A 7x6"):
            g.galerkin(R, A, P)


class TestMultigridConverges:
    def test_hierarchy_shape(self):
        M = g.multigrid_1d(ms.from_scipy(poisson1d(63)), n_levels=4)
        assert M.n == 63
        assert M.level_sizes == [63, 31, 15, 7]
        assert M.n_levels == 4
        assert "Multigrid" in repr(M)

    def test_coarsening_stops_early_rather_than_overshooting(self):
        """n_levels is an upper bound — a small matrix runs out of grid first."""
        M = g.multigrid_1d(ms.from_scipy(poisson1d(15)), n_levels=8)
        assert M.level_sizes == [15, 7, 3]

    def test_the_convergence_factor_is_multigrid_like(self):
        """The claim. A mis-scaled coarse-grid correction still converges — it
        just degrades to roughly the smoother's own rate, which during
        development looked like 0.77 per cycle rather than this."""
        n = 127
        A = poisson1d(n)
        b = np.ones(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=5)
        x = mtl5.vector(np.zeros(n))
        prev = residual(A, np.zeros(n), b)
        factors = []
        for _ in range(5):
            x = M.vcycle(x, mtl5.vector(b))
            cur = residual(A, x.to_numpy(), b)
            factors.append(cur / prev)
            prev = cur
        assert max(factors[1:]) < 0.2, f"not multigrid-like: {factors}"

    def test_the_factor_does_not_degrade_with_size(self):
        """Mesh independence is what separates multigrid from a smoother: the
        rate should stay put as the problem grows, not worsen with n."""

        def factor(n):
            A = poisson1d(n)
            b = np.ones(n)
            M = g.multigrid_1d(ms.from_scipy(A), n_levels=6)
            x = mtl5.vector(np.zeros(n))
            for _ in range(3):
                x = M.vcycle(x, mtl5.vector(b))
            before = residual(A, x.to_numpy(), b)
            x = M.vcycle(x, mtl5.vector(b))
            return residual(A, x.to_numpy(), b) / before

        small, large = factor(63), factor(255)
        assert large < 0.25, large
        assert large < 4 * small, (small, large)

    def test_it_actually_solves(self):
        n = 63
        A = poisson1d(n)
        rng = np.random.default_rng(0)
        x_true = rng.standard_normal(n)
        b = A @ x_true
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4)
        x = mtl5.vector(np.zeros(n))
        for _ in range(40):
            x = M.vcycle(x, mtl5.vector(b))
        np.testing.assert_allclose(x.to_numpy(), x_true, rtol=1e-6, atol=1e-6)

    def test_wcycle_also_converges(self):
        n = 63
        A = poisson1d(n)
        b = np.ones(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4)
        x = M.vcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b), cycles=0 + 1)
        w = M.wcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b), cycles=1)
        assert residual(A, w.to_numpy(), b) < residual(A, np.zeros(n), b)
        assert residual(A, w.to_numpy(), b) <= residual(A, x.to_numpy(), b) * 1.5

    @pytest.mark.parametrize(
        "kind", ["gauss_seidel", "backward_gauss_seidel", "symmetric_gauss_seidel", "sor"]
    )
    def test_each_smoother_works_in_the_hierarchy(self, kind):
        n = 63
        A = poisson1d(n)
        b = np.ones(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4, smoother=kind)
        x = M.vcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b), cycles=5)
        assert residual(A, x.to_numpy(), b) < 0.1 * residual(A, np.zeros(n), b)

    def test_cycles_argument_compounds(self):
        n = 63
        A = poisson1d(n)
        b = np.ones(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4)
        one = M.vcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b), cycles=1)
        three = M.vcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b), cycles=3)
        assert residual(A, three.to_numpy(), b) < residual(A, one.to_numpy(), b)


class TestSmootherReuse:
    """#223 built each level's smoother once per cycle call instead of once
    per sweep. Pinned here by counting constructions (mg._smoother_builds, a
    test hook) rather than by timing: a rebuild per sweep costs only about
    1.7x, which no order-of-magnitude timing band can tell from noise (#235).
    The smoothers keep scratch between sweeps once they are reused, so the
    second test checks that a cycle's result does not depend on the reuse."""

    @pytest.mark.parametrize("kind", SMOOTHERS)
    @pytest.mark.parametrize("method", ["vcycle", "wcycle"])
    def test_one_build_per_level_per_call(self, kind, method):
        n = 63
        A = poisson1d(n)
        b = mtl5.vector(np.ones(n))
        x0 = mtl5.vector(np.zeros(n))
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4, smoother=kind, nu_pre=3, nu_post=2)
        for cycles in (1, 10):
            before = g._smoother_builds()
            getattr(M, method)(x0, b, cycles=cycles)
            # One per level that smooths. The coarsest level is solved by its
            # LU, factored when the hierarchy was built, so it builds none (#286).
            assert M.coarse_solve == "lu"
            assert g._smoother_builds() - before == M.n_levels - 1

    @pytest.mark.parametrize("kind", SMOOTHERS)
    def test_smooth_builds_one_whatever_the_sweeps(self, kind):
        n = 15
        A = ms.from_scipy(poisson1d(n))
        before = g._smoother_builds()
        g.smooth(A, mtl5.vector(np.zeros(n)), mtl5.vector(np.ones(n)), kind=kind, sweeps=7)
        assert g._smoother_builds() - before == 1

    @pytest.mark.parametrize("kind", SMOOTHERS)
    @pytest.mark.parametrize("method", ["vcycle", "wcycle"])
    def test_k_cycles_are_k_single_cycles_exactly(self, kind, method):
        n = 63
        A = poisson1d(n)
        b = mtl5.vector(np.ones(n))
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4, smoother=kind)
        step = mtl5.vector(np.zeros(n))
        for _ in range(4):
            step = getattr(M, method)(step, b, cycles=1)
        at_once = getattr(M, method)(mtl5.vector(np.zeros(n)), b, cycles=4)
        np.testing.assert_array_equal(at_once.to_numpy(), step.to_numpy())


class TestUndampedJacobiIsAPoorSmoother:
    """Jacobi is excluded from the hierarchy test above, deliberately.

    Multigrid needs a smoother that damps *high-frequency* error, which is what
    the coarse grid cannot represent. Undamped Jacobi does not — its iteration
    matrix has eigenvalues near -1 for the highest modes, so they survive. The
    standard remedy is damped Jacobi with omega around 2/3, and MTL5's `jacobi`
    takes no damping parameter, so it cannot express that.

    Recorded rather than hidden: the exclusion is a property of the method, and
    a reader who tries `smoother='jacobi'` should find out here why it barely
    moves rather than concluding the multigrid is broken.
    """

    def test_it_barely_converges(self):
        n = 63
        A = poisson1d(n)
        b = np.ones(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4, smoother="jacobi")
        x = M.vcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b), cycles=5)
        ratio = residual(A, x.to_numpy(), b) / residual(A, np.zeros(n), b)
        assert ratio > 0.5, (
            f"undamped Jacobi unexpectedly smoothed well (ratio {ratio:.3f}) — "
            "if MTL5 gained a damping parameter, revisit this"
        )

    def test_gauss_seidel_on_the_same_problem_does_converge(self):
        """The control: same hierarchy, same cycles, a smoother that damps."""
        n = 63
        A = poisson1d(n)
        b = np.ones(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=4, smoother="gauss_seidel")
        x = M.vcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b), cycles=5)
        assert residual(A, x.to_numpy(), b) < 0.01 * residual(A, np.zeros(n), b)


class TestRejections:
    def test_non_square(self):
        A = ms.from_scipy(sp.csr_matrix(np.ones((4, 6))))
        with pytest.raises(ValueError, match="square"):
            g.multigrid_1d(A)

    def test_too_few_levels(self):
        with pytest.raises(ValueError, match="n_levels"):
            g.multigrid_1d(ms.from_scipy(poisson1d(63)), n_levels=1)

    def test_too_small_to_coarsen(self):
        with pytest.raises(ValueError, match="too small"):
            g.multigrid_1d(ms.from_scipy(poisson1d(3)))

    def test_unknown_smoother_is_caught_at_build_time(self):
        """Not on the first cycle, which would be a confusing place to learn."""
        with pytest.raises(ValueError, match="unknown smoother"):
            g.multigrid_1d(ms.from_scipy(poisson1d(63)), smoother="chebyshev")

    @pytest.mark.parametrize("pre, post", [(-1, 2), (2, -1)])
    def test_negative_smoothing_steps(self, pre, post):
        """#223: nu_pre=-1 built a hierarchy."""
        with pytest.raises(ValueError, match="nu_pre and nu_post"):
            g.multigrid_1d(ms.from_scipy(poisson1d(15)), nu_pre=pre, nu_post=post)

    def test_zero_smoothing_steps_on_one_side_are_allowed(self):
        M = g.multigrid_1d(ms.from_scipy(poisson1d(63)), nu_pre=0, nu_post=2)
        b = np.ones(63)
        x = M.vcycle(mtl5.vector(np.zeros(63)), mtl5.vector(b), cycles=5).to_numpy()
        assert residual(poisson1d(63), x, b) < residual(poisson1d(63), np.zeros(63), b)

    def test_sor_omega_is_checked_at_build_time(self):
        with pytest.raises(ValueError, match="0 < omega < 2"):
            g.multigrid_1d(ms.from_scipy(poisson1d(63)), smoother="sor", omega=2.5)

    @pytest.mark.parametrize("cycles", [0, -1])
    def test_non_positive_cycles(self, cycles):
        M = g.multigrid_1d(ms.from_scipy(poisson1d(63)))
        for run in (M.vcycle, M.wcycle):
            with pytest.raises(ValueError, match="cycles"):
                run(mtl5.vector(np.zeros(63)), mtl5.vector(np.ones(63)), cycles=cycles)

    def test_mismatched_vector(self):
        M = g.multigrid_1d(ms.from_scipy(poisson1d(63)))
        with pytest.raises(ValueError, match="match the hierarchy"):
            M.vcycle(mtl5.vector(np.zeros(10)), mtl5.vector(np.ones(10)))


class TestPublicSurface:
    def test_mg_is_exported(self):
        assert "mg" in mtl5.__all__
        assert hasattr(mtl5, "mg")

    def test_the_entry_points_exist(self):
        for name in (
            "smooth",
            "smoothers",
            "make_restriction_1d",
            "make_prolongation_1d",
            "restrict",
            "prolongate",
            "galerkin",
            "multigrid_1d",
            "Multigrid",
        ):
            assert hasattr(g, name), f"mtl5.mg.{name} missing"


class TestCoarseSolveIsExact:
    """The coarsest level is solved by a sparse LU factored once (#286). It used
    to be 200 smoother sweeps, which solve a level of 3 or 7 rows but not the
    511 or 255 rows that n_levels=2 or 3 leave at n = 1023: the V-cycle then
    converged at 0.92-0.93 per cycle, against 0.036 with the full hierarchy."""

    @staticmethod
    def factor(n, n_levels):
        A = poisson1d(n)
        b = np.random.default_rng(0).standard_normal(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=n_levels)
        x = mtl5.vector(np.zeros(n))
        prev = residual(A, np.zeros(n), b)
        factors = []
        for _ in range(4):
            x = M.vcycle(x, mtl5.vector(b))
            cur = residual(A, x.to_numpy(), b)
            factors.append(cur / prev)
            prev = cur
        return M, max(factors[1:])

    @pytest.mark.parametrize("n_levels", [2, 3])
    def test_a_shallow_hierarchy_converges_like_a_deep_one(self, n_levels):
        M, f = self.factor(1023, n_levels)
        assert M.coarse_solve == "lu"
        assert M.level_sizes[-1] > 200
        assert f < 0.1, f"coarse level not solved: factor {f}"

    def test_a_singular_coarsest_level_falls_back_to_sweeps(self):
        """B (1, 2, 1) = 0 with full weighting's stencil, so the coarse row of
        that block is exactly zero. The LU refuses it, and the hierarchy keeps
        the sweeps, as before; they then meet the zero diagonal, as before."""
        B = np.array([[2.0, -1, 0], [-1, 1, -1], [0, -1, 2]])
        A = np.zeros((7, 7))
        A[:3, :3] = B
        A[3:, 3:] = poisson1d(4).toarray() + 2 * np.eye(4)
        M = g.multigrid_1d(ms.from_scipy(sp.csr_matrix(A)), n_levels=2)
        assert M.level_sizes == [7, 3]
        assert M.coarse_solve == "sweeps"
        with pytest.raises(RuntimeError, match="diagonal"):
            M.vcycle(mtl5.vector(np.zeros(7)), mtl5.vector(np.ones(7)))


class TestSweepsFallbackSucceeds:
    def test_a_singular_coarse_level_with_a_diagonal_still_converges(self):
        """The other side of the fallback, untested before (#312): a singular
        coarsest level whose diagonal is nonzero keeps the sweeps, and they
        work. A is the Neumann Laplacian scaled so that its null vector is the
        interpolation of the coarse constant, which makes the Galerkin coarse
        matrix singular: the LU refuses it."""
        n = 7
        L = poisson1d(n).toarray()
        L[0, 0] = L[-1, -1] = 1.0
        v = np.array([0.5, 1, 1, 1, 1, 1, 0.5])
        A = L / np.outer(v, v)
        M = g.multigrid_1d(ms.from_scipy(sp.csr_matrix(A)), n_levels=2)
        assert M.level_sizes == [7, 3]
        assert M.coarse_solve == "sweeps"
        b = A @ np.linspace(-1, 1, n)  # consistent: in A's range
        x = np.zeros(n)
        for _ in range(20):
            x = M.vcycle(mtl5.vector(x), mtl5.vector(b)).to_numpy()
        assert residual(A, x, b) < 1e-12


class TestSizes:
    """Full weighting maps 2 m + 1 fine rows onto m coarse ones (#286)."""

    @pytest.mark.parametrize("n", [4, 6, 8, 16])
    def test_an_even_matrix_is_refused_with_the_rule(self, n):
        with pytest.raises(ValueError, match="odd number of rows"):
            g.multigrid_1d(ms.from_scipy(poisson1d(n)))

    @pytest.mark.parametrize(("n", "sizes"), [(13, [13, 6]), (11, [11, 5, 2]), (25, [25, 12])])
    def test_coarsening_stops_at_an_even_level(self, n, sizes):
        """Before, an even level below the first raised make_restriction_1d's
        error, naming a parameter the caller never passed."""
        assert g.multigrid_1d(ms.from_scipy(poisson1d(n)), n_levels=4).level_sizes == sizes

    @pytest.mark.parametrize("n_fine", [0, 1, 2, 4, 6])
    def test_restriction_needs_an_odd_size_of_at_least_3(self, n_fine):
        with pytest.raises(ValueError, match="odd and at least 3"):
            g.make_restriction_1d(n_fine)

    def test_prolongation_needs_at_least_one_coarse_point(self):
        with pytest.raises(ValueError, match="at least 1"):
            g.make_prolongation_1d(0)

    @pytest.mark.parametrize("n_coarse", [1, 2, 3])
    def test_the_transfer_operators_chain(self, n_coarse):
        P = g.make_prolongation_1d(n_coarse)
        R = g.make_restriction_1d(2 * n_coarse + 1)
        assert (P.num_rows, P.num_cols) == (2 * n_coarse + 1, n_coarse)
        assert (R.num_rows, R.num_cols) == (n_coarse, 2 * n_coarse + 1)

    def test_no_smoothing_at_all_is_a_coarse_grid_correction_only(self):
        """nu_pre = nu_post = 0: each cycle is restrict, solve, prolongate. The
        coarse solve is exact, so the correction removes the restricted
        residual, R r = 0, and a second cycle changes nothing. (Not that it
        reduces ||r||: for b = 1 it leaves (1, -1, 1, ...), of the same norm.)"""
        n = 63
        A = poisson1d(n)
        b = np.ones(n)
        M = g.multigrid_1d(ms.from_scipy(A), n_levels=2, nu_pre=0, nu_post=0)
        x1 = M.vcycle(mtl5.vector(np.zeros(n)), mtl5.vector(b)).to_numpy()
        x2 = M.vcycle(mtl5.vector(x1), mtl5.vector(b)).to_numpy()
        R = ms.to_scipy(g.make_restriction_1d(n))
        assert np.linalg.norm(R @ (b - A @ x1)) <= 1e-12 * np.linalg.norm(b)
        np.testing.assert_allclose(x2, x1, rtol=1e-12, atol=1e-12)
