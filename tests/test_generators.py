"""Test-matrix generators and range vectors.

These are checked against the property each matrix is *named for* — Clement's
exact integer spectrum, Hilbert's conditioning growth, randspd's prescribed
eigenvalues — rather than against a stored reference. A generator that produced
plausible-looking numbers with the wrong structure would be worse than useless,
since its whole job is to be a known-pathology input.
"""

from __future__ import annotations

import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

import mtl5

g = mtl5.generators


class TestKnownSpectra:
    def test_clement_has_exact_integer_eigenvalues(self):
        """Clement(n) has eigenvalues -(n-1), -(n-3), ..., n-1 exactly."""
        for n in (5, 7, 10):
            ev = np.sort(np.linalg.eigvals(g.clement(n).to_numpy()).real)
            expected = np.arange(-(n - 1), n, 2, dtype=float)
            np.testing.assert_allclose(ev, expected, atol=1e-9)

    def test_wilkinson_diagonal_is_the_v_shape(self):
        d = np.diag(g.wilkinson(5).to_numpy())
        np.testing.assert_allclose(d, [2, 1, 0, 1, 2])

    def test_wilkinson_rejects_even_n(self):
        with pytest.raises(ValueError, match="must be odd"):
            g.wilkinson(6)

    def test_rosser_is_8x8_and_singular(self):
        R = g.rosser().to_numpy()
        assert R.shape == (8, 8)
        assert np.abs(np.linalg.eigvals(R)).min() < 1e-9, "Rosser has a zero eigenvalue"

    def test_magic_rows_columns_and_diagonals_agree(self):
        for n in (3, 5, 8):
            M = g.magic(n).to_numpy()
            target = M.sum(axis=1)[0]
            np.testing.assert_allclose(M.sum(axis=1), target)
            np.testing.assert_allclose(M.sum(axis=0), target)
            assert np.trace(M) == pytest.approx(target)

    def test_magic_rejects_singly_even(self):
        with pytest.raises(ValueError, match="singly-even"):
            g.magic(6)


class TestConditioning:
    def test_hilbert_conditioning_grows(self):
        conds = [np.linalg.cond(g.hilbert(n).to_numpy()) for n in (4, 6, 8)]
        assert conds[0] < conds[1] < conds[2]
        assert conds[0] > 1e3, "even Hilbert(4) is badly conditioned"

    def test_hilbert_entries(self):
        H = g.hilbert(4).to_numpy()
        expected = 1.0 / (np.arange(4)[:, None] + np.arange(4)[None, :] + 1)
        np.testing.assert_allclose(H, expected, rtol=1e-15)

    def test_minij_is_spd(self):
        M = g.minij(6).to_numpy()
        np.testing.assert_allclose(M, M.T)
        assert (np.linalg.eigvalsh(M) > 0).all()

    def test_lehmer_is_spd_and_symmetric(self):
        L = g.lehmer(6).to_numpy()
        np.testing.assert_allclose(L, L.T)
        assert (np.linalg.eigvalsh(L) > 0).all()

    def test_pascal_is_spd(self):
        P = g.pascal(5).to_numpy()
        np.testing.assert_allclose(P, P.T)
        assert (np.linalg.eigvalsh(P) > 0).all()

    def test_ones(self):
        np.testing.assert_allclose(g.ones(3).to_numpy(), np.ones((3, 3)))
        np.testing.assert_allclose(g.ones(2, 5).to_numpy(), np.ones((2, 5)))
        np.testing.assert_allclose(g.ones(2, None).to_numpy(), np.ones((2, 2)))

    @pytest.mark.parametrize("args", [(3, 0), (0,), (0, 3)])
    def test_ones_rejects_a_zero_extent(self, args):
        # #248: n = 0 was the "not given" sentinel, so ones(3, 0) gave 3x3.
        with pytest.raises(ValueError, match="n must be >= 1"):
            g.ones(*args)


class TestPrescribedStructure:
    def test_randspd_has_exactly_the_requested_spectrum(self):
        target = [1.0, 10.0, 100.0, 1000.0]
        A = g.randspd(4, target).to_numpy()
        np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(A)), target, rtol=1e-9)
        np.testing.assert_allclose(A, A.T, atol=1e-12)

    def test_randspd_rejects_nonpositive_eigenvalues(self):
        with pytest.raises(ValueError, match="must be positive"):
            g.randspd(3, [1.0, -2.0, 3.0])

    @pytest.mark.parametrize("fn", ["randspd", "randsym"])
    def test_rejects_zero_size(self, fn):
        """n=0 with an empty spectrum would otherwise reach randorth(0), which
        hands a zero leading dimension to LAPACK geqrf on a WITH_LAPACK build."""
        with pytest.raises(ValueError, match="n must be >= 1"):
            getattr(g, fn)(0, [])

    def test_randspd_rejects_wrong_count(self):
        with pytest.raises(ValueError, match="exactly n eigenvalues"):
            g.randspd(3, [1.0, 2.0])

    def test_randsym_allows_an_indefinite_spectrum(self):
        target = [-5.0, -1.0, 2.0, 7.0]
        A = g.randsym(4, target).to_numpy()
        np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(A)), target, rtol=1e-9)

    def test_randsvd_hits_the_requested_condition_number(self):
        for kappa in (1e3, 1e6, 1e9):
            A = g.randsvd(20, 20, kappa).to_numpy()
            assert np.linalg.cond(A) == pytest.approx(kappa, rel=1e-6)

    @pytest.mark.parametrize("kappa", [0.5, np.inf, np.nan])
    def test_randsvd_rejects_kappa_below_one_or_not_finite(self, kappa):
        # #248: the binding let kappa = inf through to MTL5's make_sigma.
        with pytest.raises(ValueError, match="randsvd: kappa must be finite and >= 1"):
            g.randsvd(4, 4, kappa)

    @pytest.mark.parametrize("mode", [0, 6, -1])
    def test_randsvd_rejects_mode_out_of_range(self, mode):
        with pytest.raises(ValueError, match="randsvd: mode must be 1-5"):
            g.randsvd(4, 4, 10.0, mode)

    def test_randorth_is_orthogonal(self):
        Q = g.randorth(10).to_numpy()
        assert np.linalg.norm(Q.T @ Q - np.eye(10)) < 1e-12
        assert abs(abs(np.linalg.det(Q)) - 1.0) < 1e-12

    def test_companion_eigenvalues_are_the_polynomial_roots(self):
        # x^3 - 6x^2 + 11x - 6 = (x-1)(x-2)(x-3)
        coeffs = [-6.0, 11.0, -6.0]
        ev = np.sort(np.linalg.eigvals(g.companion(coeffs).to_numpy()).real)
        np.testing.assert_allclose(ev, [1.0, 2.0, 3.0], atol=1e-9)

    def test_vandermonde_structure(self):
        nodes = [1.0, 2.0, 3.0]
        V = g.vandermonde(nodes).to_numpy()
        assert V.shape == (3, 3)
        # Some column (or row) must be the plain powers of the nodes.
        powers = np.vander(nodes, 3, increasing=True)
        assert np.allclose(V, powers) or np.allclose(V, powers.T)


class TestParameterized:
    def test_forsythe_alpha_controls_the_spectrum(self):
        """Eigenvalues are the n-th roots of alpha, so they shrink with alpha."""
        big = np.abs(np.linalg.eigvals(g.forsythe(5, 1e-2).to_numpy())).max()
        small = np.abs(np.linalg.eigvals(g.forsythe(5, 1e-10).to_numpy())).max()
        assert small < big

    def test_kahan_is_upper_triangular(self):
        K = g.kahan(6).to_numpy()
        assert np.allclose(np.tril(K, -1), 0.0)

    def test_moler_is_spd_with_a_small_eigenvalue(self):
        M = g.moler(8).to_numpy()
        ev = np.linalg.eigvalsh(M)
        assert (ev > 0).all()
        assert ev.min() / ev.max() < 1e-3


class TestSparseGenerators:
    def test_laplacian_1d(self):
        L = g.laplacian_1d(10)
        assert L.shape == (10, 10)
        import mtl5.sparse as ms

        dense = ms.to_scipy(L).toarray()
        np.testing.assert_allclose(np.diag(dense), 2.0)
        np.testing.assert_allclose(np.diag(dense, 1), -1.0)

    def test_laplacian_2d_shape_and_spd(self):
        import mtl5.sparse as ms

        L = g.laplacian_2d(6, 6)
        assert L.shape == (36, 36)
        assert (np.linalg.eigvalsh(ms.to_scipy(L).toarray()) > 0).all()

    def test_poisson2d(self):
        L = g.poisson2d(5, 5)
        assert L.shape == (25, 25)

    def test_sparse_generators_reject_dtype(self):
        with pytest.raises(TypeError, match="not supported for the sparse generators"):
            g.laplacian_1d(4, dtype="posit16")


class TestRanges:
    def test_linspace_matches_numpy(self):
        np.testing.assert_allclose(mtl5.linspace(0.0, 1.0, 5).to_numpy(), np.linspace(0.0, 1.0, 5))

    def test_linspace_endpoint_false(self):
        np.testing.assert_allclose(
            mtl5.linspace(0.0, 1.0, 5, endpoint=False).to_numpy(),
            np.linspace(0.0, 1.0, 5, endpoint=False),
        )

    def test_arange_matches_numpy(self):
        np.testing.assert_allclose(mtl5.arange(0, 10, 3).to_numpy(), np.arange(0, 10, 3))

    def test_arange_rejects_zero_step(self):
        with pytest.raises(ValueError, match="step must be nonzero"):
            mtl5.arange(0, 10, 0)

    def test_logspace_matches_numpy(self):
        np.testing.assert_allclose(mtl5.logspace(0.0, 3.0, 4).to_numpy(), np.logspace(0.0, 3.0, 4))

    def test_geomspace_is_a_true_geometric_progression(self):
        """MTL5 fixed Universal's bug where geomspace aliased logspace and read
        its endpoints as exponents — geomspace(1, 1000, 4) is 1,10,100,1000."""
        got = mtl5.geomspace(1.0, 1000.0, 4).to_numpy()
        np.testing.assert_allclose(got, [1.0, 10.0, 100.0, 1000.0], rtol=1e-12)
        np.testing.assert_allclose(got, np.geomspace(1.0, 1000.0, 4), rtol=1e-12)

    def test_geomspace_rejects_zero_endpoint(self):
        with pytest.raises(ValueError, match="must be nonzero"):
            mtl5.geomspace(0.0, 10.0, 4)

    def test_geomspace_needs_endpoints_of_one_sign(self):
        # NumPy gives [-1, nan, 1] here.
        with pytest.raises(ValueError, match="same sign"):
            mtl5.geomspace(-1.0, 1.0, 3)
        np.testing.assert_allclose(mtl5.geomspace(-1.0, -8.0, 4).to_numpy(), [-1, -2, -4, -8])

    @pytest.mark.parametrize("steps", [0, 1])
    @pytest.mark.parametrize("endpoint", [True, False])
    def test_linspace_with_zero_or_one_step(self, steps, endpoint):
        np.testing.assert_array_equal(
            mtl5.linspace(2.0, 3.0, steps, endpoint=endpoint).to_numpy(),
            np.linspace(2.0, 3.0, steps, endpoint=endpoint),
        )

    @pytest.mark.parametrize(
        "args", [(5, 0, -2), (-3, 4, 3), (5, 0, 1), (0, 0, 1), (0, 5, -1)], ids=str
    )
    def test_arange_negative_steps_and_empty_ranges(self, args):
        np.testing.assert_array_equal(mtl5.arange(*args).to_numpy(), np.arange(*args, dtype=float))


class TestDtype:
    @pytest.mark.parametrize("dt", ["f32", "posit16", "posit32", "fp16"])
    def test_dense_generators_honour_dtype(self, dt):
        H = g.hilbert(6, dtype=dt)
        assert H.dtype == dt
        assert H.shape == (6, 6)

    def test_dtype_rounds_rather_than_recomputing(self):
        """The dtype result must equal the float64 result rounded to dtype."""
        exact = g.hilbert(6).to_numpy()
        rounded = g.hilbert(6, dtype="posit16").to_numpy()
        expected = mtl5.convert(exact, "posit16").to_numpy()
        np.testing.assert_array_equal(rounded, expected)

    def test_ranges_honour_dtype(self):
        v = mtl5.linspace(0.0, 1.0, 5, dtype="posit16")
        assert v.dtype == "posit16"
        np.testing.assert_allclose(v.to_numpy(), [0, 0.25, 0.5, 0.75, 1.0])

    @pytest.mark.parametrize("dt", ["i32", "c128", "bogus"])
    def test_dtype_outside_the_convert_set_is_refused(self, dt):
        # dtype= rounds through mtl5.convert, which has no integer or complex
        # types: converting reals to them is not a rounding.
        with pytest.raises(ValueError, match=f"unknown dtype '{dt}'"):
            g.hilbert(3, dtype=dt)

    def test_narrow_dtype_actually_loses_precision(self):
        """Otherwise dtype= is not doing anything."""
        exact = g.hilbert(8).to_numpy()
        narrow = g.hilbert(8, dtype="fp8").to_numpy()
        assert not np.allclose(exact, narrow)


class TestCatalog:
    def test_names_and_kappa(self):
        names = g.testsuite_names()
        assert len(names) > 10
        assert "lambers_ill" in names
        assert g.testsuite_kappa("lambers_ill") > 1e7

    def test_unknown_name_raises(self):
        with pytest.raises(RuntimeError, match="unknown matrix"):
            g.testsuite_kappa("not_a_matrix")

    def test_by_name_is_not_exposed(self):
        """It reads .mtx files from the MTL5 source tree, which a wheel lacks."""
        assert not hasattr(g, "by_name")


class TestPrescribedSpectrumForms:
    """randsvd(m, n, sigma=...) and randspd(n, kappa=..., mode=...) (#165).
    Each takes its new argument by keyword, so the positional forms keep their
    meaning."""

    @pytest.mark.parametrize("m, n", [(6, 4), (4, 6), (5, 5)])
    def test_randsvd_has_exactly_the_singular_values(self, m, n):
        # A repeated value and a gap: what kappa and mode can't describe.
        sigma = [3.0, 2.0, 2.0, 0.5, 1e-6][: min(m, n)]
        A = g.randsvd(m, n, sigma=sigma, seed=4).to_numpy()
        assert A.shape == (m, n)
        np.testing.assert_allclose(
            np.linalg.svd(A, compute_uv=False), sorted(sigma, reverse=True), rtol=1e-9, atol=1e-15
        )

    def test_randsvd_sigma_in_any_order(self):
        s = np.linalg.svd(
            g.randsvd(4, 4, sigma=[0.5, 2.0, 1.0, 4.0], seed=1).to_numpy(), compute_uv=False
        )
        np.testing.assert_allclose(s, [4.0, 2.0, 1.0, 0.5], rtol=1e-12)

    @pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
    def test_randspd_from_kappa_and_mode(self, mode):
        n, kappa = 10, 1e4
        A = g.randspd(n, kappa=kappa, mode=mode, seed=3).to_numpy()
        lam = np.linalg.eigvalsh(A)
        assert np.array_equal(A, A.T)
        assert lam.min() > 0
        assert lam.max() / lam.min() == pytest.approx(kappa, rel=1e-8)
        if mode == 3:
            np.testing.assert_allclose(lam, kappa ** (-np.arange(n)[::-1] / (n - 1)), rtol=1e-9)

    def test_the_positional_forms_keep_their_meaning(self):
        # The second argument is still the eigenvalues, and a third positional
        # argument of randsvd is still kappa.
        assert g.randspd(2, [1.0, 4.0], seed=1).to_numpy().shape == (2, 2)
        assert np.linalg.cond(g.randsvd(4, 4, 100.0, seed=1).to_numpy()) == pytest.approx(100.0)
        with pytest.raises(TypeError):
            g.randspd(3, 1e3)  # a kappa needs its keyword

    def test_dtype_and_seed_pass_through(self):
        a = g.randsvd(5, 3, sigma=[1.0, 0.5, 0.25], seed=9, dtype="f32")
        b = g.randsvd(5, 3, sigma=[1.0, 0.5, 0.25], seed=9)
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy().astype(np.float32))

    @pytest.mark.parametrize(
        "call, match",
        [
            (lambda: g.randsvd(4, 3, sigma=[1.0, 2.0]), "min\\(m, n\\) entries"),
            (lambda: g.randsvd(4, 3, sigma=[1.0, -2.0, 3.0]), "finite and >= 0"),
            (lambda: g.randsvd(4, 3, sigma=[1.0, float("nan"), 3.0]), "finite and >= 0"),
            (lambda: g.randsvd(0, 3, sigma=[]), "n must be >= 1"),
            (lambda: g.randspd(4, kappa=0.5), "kappa must be finite"),
            (lambda: g.randspd(4, kappa=float("inf")), "kappa must be finite"),
            (lambda: g.randspd(4, kappa=10.0, mode=6), "randspd: mode must be 1-5"),
            (lambda: g.randspd(0, kappa=10.0), "n must be >= 1"),
        ],
    )
    def test_invalid_arguments(self, call, match):
        with pytest.raises(ValueError, match=match):
            call()


class TestRandsymIndefinite:
    """randsym_indefinite (MTL5 #970, issue 961): symmetric, cond = kappa, and
    num_negative negative eigenvalues, the signs on a seeded random subset."""

    @pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
    @pytest.mark.parametrize("p", [0, 1, 5, 12])
    def test_inertia_and_condition(self, mode, p):
        n, kappa = 12, 1e4
        A = g.randsym_indefinite(n, kappa, mode, num_negative=p, seed=7).to_numpy()
        assert np.array_equal(A, A.T)
        lam = np.linalg.eigvalsh(A)
        assert (int((lam > 0).sum()), int((lam < 0).sum())) == (n - p, p)
        assert np.max(np.abs(lam)) / np.min(np.abs(lam)) == pytest.approx(kappa, rel=1e-8)

    @pytest.mark.parametrize("p, value", [(0, 1.0), (1, -1.0)])
    def test_n_equal_one_is_plus_or_minus_one(self, p, value):
        # n = 1 has a single eigenvalue, 1 from randsvd's spectrum, so its
        # condition number is 1 whatever kappa is.
        A = g.randsym_indefinite(1, 100.0, num_negative=p, seed=3).to_numpy()
        assert A.tolist() == [[value]]

    def test_magnitudes_are_randsvds_spectrum(self):
        # mode 3: |lambda| geometric from 1 down to 1/kappa, whatever the signs.
        n, kappa = 8, 1e6
        A = g.randsym_indefinite(n, kappa, 3, num_negative=3, seed=1).to_numpy()
        mags = np.sort(np.abs(np.linalg.eigvalsh(A)))[::-1]
        np.testing.assert_allclose(mags, kappa ** (-np.arange(n) / (n - 1)), rtol=1e-9)

    def test_the_signs_fall_on_a_seeded_subset(self):
        # Different seeds put the negative signs on different magnitudes.
        def negated(seed):
            lam = np.linalg.eigvalsh(
                g.randsym_indefinite(10, 1e3, 3, num_negative=4, seed=seed).to_numpy()
            )
            return tuple(np.round(np.log10(np.sort(-lam[lam < 0])), 6))

        assert len({negated(s) for s in range(6)}) > 1

    def test_num_negative_is_keyword_only_and_required(self):
        with pytest.raises(TypeError):
            g.randsym_indefinite(6, 10.0, 3, 2)
        with pytest.raises(TypeError):
            g.randsym_indefinite(6, 10.0)

    @pytest.mark.parametrize(
        "args, kwargs, match",
        [
            ((6, 10.0), {"num_negative": 7}, "num_negative"),
            ((6, 0.5), {"num_negative": 1}, "kappa"),
            ((0, 10.0), {"num_negative": 0}, "randsym_indefinite"),
            # #225: these reached MTL5, whose message said "randsvd".
            ((5, 10.0, 0), {"num_negative": 2}, "randsym_indefinite: mode must be 1-5, got 0"),
            ((5, 10.0, 6), {"num_negative": 2}, "randsym_indefinite: mode must be 1-5, got 6"),
            ((5, float("inf")), {"num_negative": 2}, "randsym_indefinite: kappa must be finite"),
            ((5, float("nan")), {"num_negative": 2}, "randsym_indefinite: kappa must be finite"),
        ],
    )
    def test_invalid_arguments(self, args, kwargs, match):
        with pytest.raises(ValueError, match=match):
            g.randsym_indefinite(*args, **kwargs)

    def test_dtype(self):
        a = g.randsym_indefinite(5, 1e2, num_negative=2, seed=3, dtype="posit32")
        assert a.dtype == "posit32"


class TestSeededRandomGenerators:
    """randorth, randspd, randsym, randsym_indefinite and randsvd take an
    optional keyword seed
    (#154). The same seed gives the same matrix, bit for bit; without one,
    every call still draws a fresh matrix."""

    CALLS = {
        "randorth": lambda **kw: g.randorth(6, **kw),
        "randspd": lambda **kw: g.randspd(4, [1.0, 2.0, 3.0, 4.0], **kw),
        "randsym": lambda **kw: g.randsym(4, [1.0, 2.0, 3.0, -4.0], **kw),
        "randsym_indefinite": lambda **kw: g.randsym_indefinite(6, 1e3, num_negative=2, **kw),
        "randsvd": lambda **kw: g.randsvd(5, 3, 10.0, **kw),
        "randsvd-square": lambda **kw: g.randsvd(4, 4, 1e3, 2, **kw),
        "randsvd-sigma": lambda **kw: g.randsvd(5, 3, sigma=[2.0, 1.0, 0.1], **kw),
        "randspd-kappa": lambda **kw: g.randspd(5, kappa=1e3, mode=5, **kw),
    }

    @pytest.fixture(params=list(CALLS))
    def call(self, request):
        return self.CALLS[request.param]

    def test_the_same_seed_gives_the_same_matrix(self, call):
        a, b = call(seed=42).to_numpy(), call(seed=42).to_numpy()
        assert a.tobytes() == b.tobytes()

    def test_different_seeds_give_different_matrices(self, call):
        assert not np.array_equal(call(seed=1).to_numpy(), call(seed=2).to_numpy())

    def test_no_seed_still_draws_a_fresh_matrix(self, call):
        assert not np.array_equal(call().to_numpy(), call().to_numpy())
        assert not np.array_equal(call(seed=None).to_numpy(), call(seed=None).to_numpy())

    def test_seed_zero_and_the_largest_seed(self, call):
        for seed in (0, 2**64 - 1):
            assert call(seed=seed).to_numpy().tobytes() == call(seed=seed).to_numpy().tobytes()

    def test_the_issue_example(self):
        """#154's report: two randsym calls differed; with a seed they agree."""
        ev = [1.0, 2.0, 3.0, -4.0]
        a, b = g.randsym(4, ev, seed=7), g.randsym(4, ev, seed=7)
        assert np.array_equal(a.to_numpy(), b.to_numpy())

    def test_a_seeded_matrix_keeps_its_structure(self):
        Q = g.randorth(8, seed=3).to_numpy()
        assert np.linalg.norm(Q.T @ Q - np.eye(8)) < 1e-12
        target = [-5.0, -1.0, 2.0, 7.0]
        A = g.randsym(4, target, seed=3).to_numpy()
        np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(A)), target, rtol=1e-9)
        S = g.randspd(4, [1.0, 10.0, 100.0, 1000.0], seed=3).to_numpy()
        np.testing.assert_allclose(np.linalg.eigvalsh(S), [1.0, 10.0, 100.0, 1000.0], rtol=1e-9)
        for kappa in (1e3, 1e9):
            assert np.linalg.cond(g.randsvd(20, 12, kappa, seed=3).to_numpy()) == pytest.approx(
                kappa, rel=1e-6
            )

    def test_seed_is_keyword_only(self):
        with pytest.raises(TypeError):
            g.randorth(4, 42)
        with pytest.raises(TypeError):
            g.randsvd(4, 4, 10.0, 3, 42)

    @pytest.mark.parametrize("seed", [-1, 2**64, 1.5, "42"])
    def test_a_seed_outside_uint64_is_refused(self, seed):
        with pytest.raises(TypeError):
            g.randorth(4, seed=seed)

    def test_dtype_rounds_the_seeded_matrix(self):
        """mtl5.generators' dtype= wrapper passes seed through."""
        a = mtl5.generators.randsym(4, [1.0, 2.0, 3.0, -4.0], seed=5, dtype="f32")
        b = mtl5.generators.randsym(4, [1.0, 2.0, 3.0, -4.0], seed=5)
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy().astype(np.float32))

    def test_the_docstring_mentions_seed(self, call):
        for name in ("randorth", "randspd", "randsym", "randsym_indefinite", "randsvd"):
            assert "seed" in getattr(g, name).__doc__


# --- #299 --------------------------------------------------------------------


class TestGeomspaceRange:
    """geomspace formed stop/start, which overflows: geomspace(1e-300, 1e300, 5)
    gave [1e-300, inf, inf, inf, 1e300]."""

    @pytest.mark.parametrize("endpoint", [True, False])
    @pytest.mark.parametrize(
        ("start", "stop"), [(1e-300, 1e300), (-1e-300, -1e300), (1e300, 1e-300)]
    )
    def test_extreme_ratios_match_numpy(self, start, stop, endpoint):
        got = mtl5.geomspace(start, stop, 5, endpoint=endpoint).to_numpy()
        assert np.all(np.isfinite(got))
        np.testing.assert_allclose(got, np.geomspace(start, stop, 5, endpoint=endpoint), rtol=1e-12)
        assert got[0] == start
        if endpoint:
            assert got[-1] == stop

    def test_ordinary_ratios_keep_mtl5s_values(self):
        """A normal ratio still goes through MTL5's start * ratio**t: the
        values are MTL5's, to the ulp, as before #299."""
        got = mtl5.geomspace(1, 1000, 4).to_numpy().tolist()
        r = 1000.0
        assert got == [1.0, r ** (1 / 3), r ** (2 / 3), 1000.0]

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_endpoints_are_refused(self, bad):
        with pytest.raises(ValueError, match="finite"):
            mtl5.geomspace(bad, 1.0, 3)
        with pytest.raises(ValueError, match="finite"):
            mtl5.geomspace(1.0, bad, 3)


class TestRandomSpectraValues:
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_randsym_refuses_non_finite_eigenvalues(self, bad):
        """randspd and randsvd refused NaN; randsym built a matrix of NaN."""
        with pytest.raises(ValueError, match="randsym: all eigenvalues must be finite"):
            g.randsym(3, [1.0, bad, 2.0])

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_randspd_refuses_non_finite_eigenvalues(self, bad):
        """It refused NaN, but built a matrix of inf from an inf eigenvalue."""
        with pytest.raises(ValueError, match="randspd"):
            g.randspd(3, [1.0, bad, 2.0])

    @pytest.mark.parametrize("fn", [g.randsym, g.randspd])
    def test_an_empty_spectrum(self, fn):
        with pytest.raises(ValueError):
            fn(0, [])


def posit_value(bits: int, nbits: int = 64, es: int = 2) -> Fraction:
    """The exact value of a posit<nbits, es> encoding (no NaR here)."""
    if bits == 0:
        return Fraction(0)
    assert bits != 1 << (nbits - 1), "NaR"
    negative = bits >> (nbits - 1)
    if negative:
        bits = (1 << nbits) - bits
    body = format(bits, f"0{nbits}b")[1:]
    run = len(body) - len(body.lstrip(body[0]))
    k = run - 1 if body[0] == "1" else -run
    rest = body[run + 1 :]
    e = int((rest[:es] or "0").ljust(es, "0"), 2)
    frac = rest[es:]
    f = Fraction(int(frac, 2), 2 ** len(frac)) if frac else Fraction(0)
    v = (1 + f) * Fraction(2) ** (k * 2**es + e)
    return -v if negative else v


def _vlimbs(v, i):
    """The float64 limbs of a cascade vector entry."""
    pytest.importorskip("universal_dtypes")
    return np.frombuffer(v.to_universal()[i : i + 1].tobytes(), np.float64)


def _limbs(m, i, j):
    """The float64 limbs of a cascade entry, from its bit-exact storage."""
    pytest.importorskip("universal_dtypes")
    return np.frombuffer(m.to_universal()[i, j : j + 1].tobytes(), np.float64)


class TestWideDtypesKeepTheirDigits:
    """hilbert(3, dtype="qd_cascade") stored 1/3 as [0.333..., 0, 0, 0]: the
    entries were rounded from float64. The rational generators are evaluated
    in a type wider than float64 now."""

    @pytest.mark.parametrize(
        ("dt", "nlimbs"), [("dd_cascade", 2), ("td_cascade", 3), ("qd_cascade", 4)]
    )
    @pytest.mark.parametrize(
        ("name", "i", "j"), [("hilbert", 0, 2), ("lehmer", 0, 2), ("lotkin", 1, 1)]
    )
    def test_one_third_has_all_its_limbs(self, dt, nlimbs, name, i, j):
        """Each of these entries is 1/3."""
        m = getattr(g, name)(3, dtype=dt)
        assert m.dtype == dt
        limbs = _limbs(m, i, j)
        assert len(limbs) == nlimbs
        assert np.all(limbs[:nlimbs] != 0)
        err = sum(Fraction(float(x)) for x in limbs) - Fraction(1, 3)
        assert abs(err) < Fraction(1, 3) * 2.0 ** (-50 * nlimbs)

    def test_lotkin_first_row_is_exactly_one(self):
        limbs = _limbs(g.lotkin(3, dtype="qd_cascade"), 0, 1)
        assert list(limbs) == [1.0, 0.0, 0.0, 0.0]

    @pytest.mark.parametrize(
        ("name", "i", "j"), [("hilbert", 0, 2), ("lehmer", 0, 2), ("lotkin", 1, 1)]
    )
    def test_posit64_holds_one_third_to_its_precision(self, name, i, j):
        """posit64 holds 1/3 to about 2**-59 near 1. The value is checked, not
        only that its bits differ from float64's 1/3 (#312), and lehmer and
        lotkin are reached too."""
        m = getattr(g, name)(3, dtype="posit64")
        assert m.dtype == "posit64"
        pytest.importorskip("universal_dtypes")
        got = posit_value(int(m.to_universal()[i, j : j + 1].view(np.uint64)[0]))
        err = abs(got - Fraction(1, 3))
        assert err <= Fraction(1, 3) * Fraction(1, 2**59)
        assert err < abs(Fraction(1 / 3) - Fraction(1, 3)) / 16

    @pytest.mark.parametrize("dt", ["f32", "posit32", "fp16", "takum16", "lns16", "fixpnt16"])
    def test_narrow_types_still_round_from_float64(self, dt):
        np.testing.assert_array_equal(
            g.hilbert(5, dtype=dt).to_numpy(), mtl5.convert(g.hilbert(5).to_numpy(), dt).to_numpy()
        )

    def test_docstrings_say_which(self):
        assert "evaluated in that type" in g.hilbert.__doc__
        assert "rounded from float64" in g.frank.__doc__


class TestWideRangeFunctions:
    """arange, linspace, logspace and geomspace with dtype= of a type wider
    than float64 rounded from float64: linspace(0, 1, 4, dtype="qd_cascade")[1]
    was [0.333..., 0, 0, 0] (#312). They are evaluated in the type now."""

    CASCADES = [("dd_cascade", 2), ("td_cascade", 3), ("qd_cascade", 4)]

    @pytest.mark.parametrize(("dt", "nlimbs"), CASCADES)
    def test_linspace_one_third(self, dt, nlimbs):
        v = mtl5.linspace(0, 1, 4, dtype=dt)
        assert v.dtype == dt
        limbs = _vlimbs(v, 1)
        assert np.all(limbs != 0)
        err = sum(Fraction(float(x)) for x in limbs) - Fraction(1, 3)
        assert abs(err) < Fraction(1, 3) * 2.0 ** (-50 * nlimbs)

    @pytest.mark.parametrize(("dt", "nlimbs"), CASCADES)
    def test_arange_past_2_to_the_53(self, dt, nlimbs):
        """Universal's cascade(long long) rounds through double; the integer
        is split exactly instead."""
        v = mtl5.arange(2**53, 2**53 + 3, dtype=dt)
        for i in range(3):
            assert sum(Fraction(float(x)) for x in _vlimbs(v, i)) == 2**53 + i

    @pytest.mark.parametrize(("dt", "nlimbs"), CASCADES)
    def test_logspace_and_geomspace_keep_digits(self, dt, nlimbs):
        from decimal import Decimal, getcontext

        getcontext().prec = 80
        sqrt10, sqrt2 = Decimal(10).sqrt(), Decimal(2).sqrt()
        for v, want in (
            (mtl5.logspace(0, 1, 3, dtype=dt), sqrt10),
            (mtl5.geomspace(1, 2, 3, dtype=dt), sqrt2),
        ):
            got = sum(Decimal(float(x)) for x in _vlimbs(v, 1))
            assert abs(got - want) / want < Decimal(2) ** (-40 * nlimbs)

    def test_geomspace_past_the_ratio_range(self):
        v = mtl5.geomspace(1e-300, 1e300, 5, dtype="dd_cascade").to_numpy()
        np.testing.assert_allclose(v, [1e-300, 1e-150, 1.0, 1e150, 1e300], rtol=1e-14)

    def test_posit64_linspace(self):
        v = mtl5.linspace(0, 1, 4, dtype="posit64")
        assert v.dtype == "posit64"
        pytest.importorskip("universal_dtypes")
        got = posit_value(int(v.to_universal()[1:2].view(np.uint64)[0]))
        assert abs(got - Fraction(1, 3)) <= Fraction(1, 3) * Fraction(1, 2**59)

    def test_posit64_extremes(self):
        """posit64 saturates at 2**248 and tapers toward it. geomspace's ratio
        2**400 is not a posit64, and linspace's stop - start = 2**241 rounds to
        2**240: the middle values were 2**-76 and -2**239 (CodeRabbit on
        #314). linspace is computed in qd_cascade and rounded to posit64."""
        g3 = mtl5.geomspace(2.0**-200, 2.0**200, 3, dtype="posit64").to_numpy()
        np.testing.assert_allclose(g3, [2.0**-200, 1.0, 2.0**200], rtol=1e-15)
        l3 = mtl5.linspace(-(2.0**240), 2.0**240, 3, dtype="posit64").to_numpy()
        np.testing.assert_array_equal(l3, [-(2.0**240), 0.0, 2.0**240])
        # Here posit64 holds only 2**240, 2**242 and 2**244, so the middle
        # value is posit64's rounding of the exact midpoint 2**243 + 2**239
        # (a double): 2**244, as posit rounding goes by the encoding. The
        # difference form in posit64 gave 0 (CodeRabbit on #314).
        mid = mtl5.linspace(2.0**244, 2.0**240, 3, dtype="posit64").to_numpy()[1]
        exact = (2.0**244 + 2.0**240) / 2
        assert mid == mtl5.convert(np.array([exact]), "posit64").to_numpy()[0]
        assert 2.0**240 <= mid <= 2.0**244
        # The midpoint 2**32 + 2**-20 + 3 * 2**-23 is just past a posit64 tie;
        # rounding its leading limb first gave 2**32 (CodeRabbit on #314).
        # A midpoint past maxpos (2**248) saturates to it, and one below
        # minpos to minpos; the limbs saturated one by one and cancelled to
        # about 2**-240 (CodeRabbit on #314).
        top = mtl5.linspace(2.0**400, 3 * 2.0**346, 3, dtype="posit64").to_numpy()
        assert top[1] == 2.0**248
        low = mtl5.linspace(-(2.0**-400), -3 * 2.0**-346, 3, dtype="posit64").to_numpy()
        assert low[1] == -(2.0**-248)
        pytest.importorskip("universal_dtypes")
        mid = mtl5.linspace(2.0**33, 11 * 2.0**-22, 3, dtype="posit64").to_universal()
        bits = int(mid[1:2].view(np.uint64)[0])
        assert posit_value(bits) == Fraction(2**32) + Fraction(1, 2**19)
        np.testing.assert_allclose(
            mtl5.logspace(-60, 60, 3, base=2.0, dtype="posit64").to_numpy(),
            [2.0**-60, 1.0, 2.0**60],
            rtol=1e-15,
        )

    @pytest.mark.parametrize("dt", ["dd_cascade", "td_cascade", "qd_cascade"])
    def test_a_constant_subnormal_run_stays_constant(self, dt):
        """The weighted form halved the smallest subnormal to zero in the
        middle; same-sign endpoints take the difference form (CodeRabbit on
        #314)."""
        s = float.fromhex("0x0.0000000000001p-1022")
        np.testing.assert_array_equal(mtl5.linspace(s, s, 3, dtype=dt).to_numpy(), [s, s, s])
        np.testing.assert_array_equal(
            mtl5.linspace(-s, -s, 4, dtype=dt).to_numpy(), [-s, -s, -s, -s]
        )

    @pytest.mark.parametrize("dt", ["dd_cascade", "posit64"])
    def test_refusals_are_unchanged(self, dt):
        with pytest.raises(ValueError, match="nonzero"):
            mtl5.geomspace(0, 1, 3, dtype=dt)
        with pytest.raises(ValueError, match="same sign"):
            mtl5.geomspace(-1e-300, 1e300, 3, dtype=dt)
        with pytest.raises(ValueError, match="finite"):
            mtl5.geomspace(1, np.inf, 3, dtype=dt)
        with pytest.raises(ValueError, match="step"):
            mtl5.arange(0, 3, 0, dtype=dt)

    @pytest.mark.parametrize("fn", ["arange", "linspace", "logspace", "geomspace"])
    def test_narrow_types_still_round_from_float64(self, fn):
        args = (1, 9, 2) if fn == "arange" else (1, 3, 5)
        f = getattr(mtl5, fn)
        np.testing.assert_array_equal(
            f(*args, dtype="posit32").to_numpy(),
            mtl5.convert(f(*args).to_numpy(), "posit32").to_numpy(),
        )

    def test_docstrings_say_which(self):
        assert "evaluated in that type" in mtl5.linspace.__doc__

    @pytest.mark.parametrize(
        ("start", "stop", "middle"),
        [(2.0**-260, 2.0**-100, 2.0**-180), (2.0**-300, 2.0**200, 2.0**-50)],
    )
    def test_posit64_geomspace_endpoints_past_its_range(self, start, stop, middle):
        """posit64's range is [2**-248, 2**248]. The endpoints were clamped to
        it before the progression was computed, so the middle values were
        2**-174 and 2**-24 (#319). They are computed from the exact endpoints
        in qd_cascade now; an endpoint past the range is that end."""
        v = mtl5.geomspace(start, stop, 3, dtype="posit64").to_numpy()
        assert v[1] == middle
        assert v[0] == 2.0**-248

    @staticmethod
    def _posit64_exact(v, i):
        pytest.importorskip("universal_dtypes")
        return posit_value(int(v.to_universal()[i : i + 1].view(np.uint64)[0]))

    @pytest.mark.parametrize(
        ("make", "want", "half_ulp"),
        [
            # The ratio 1e60 kept about 10 fraction bits in posit64: the middle
            # missed 1 by 1.9e-4 (#319). Near 1 a posit64 ulp is 2**-59.
            (lambda: mtl5.geomspace(1e-30, 1e30, 3, dtype="posit64"), "sqrt(1e-30*1e30)", 2**-60),
            (lambda: mtl5.geomspace(3.0, 7.0, 3, dtype="posit64"), "sqrt(21)", 2**-58),
            (lambda: mtl5.logspace(0.0, 1.0, 3, dtype="posit64"), "sqrt(10)", 2**-59),
        ],
    )
    def test_posit64_geomspace_and_logspace_round_once(self, make, want, half_ulp):
        """Each value is computed in qd_cascade and rounded to posit64 once, so
        it is within half an ulp of the exact value (#319)."""
        from decimal import Decimal, getcontext

        getcontext().prec = 80
        exact = {
            "sqrt(1e-30*1e30)": (Decimal(1e-30) * Decimal(1e30)).sqrt(),
            "sqrt(21)": Decimal(21).sqrt(),
            "sqrt(10)": Decimal(10).sqrt(),
        }[want]
        got = self._posit64_exact(make(), 1)
        err = abs(Decimal(got.numerator) / Decimal(got.denominator) - exact)
        assert err <= Decimal(half_ulp), err

    @pytest.mark.parametrize(
        ("start", "stop", "middle"),
        [
            # posit64 has 49 fraction bits at 2**40, an ulp of 2**-9: the
            # midpoints are exact ties, and go to the even encoding.
            (2.0**40, 2.0**40 + 2.0**-9, 2.0**40),
            (2.0**40 + 2.0**-9, 2.0**40 + 2.0**-8, 2.0**40 + 2.0**-8),
            (-(2.0**40), -(2.0**40 + 2.0**-9), -(2.0**40)),
        ],
    )
    def test_posit64_ties_go_to_even(self, start, stop, middle):
        """posit64_nearest's tie branch, which no test reached (#319)."""
        assert mtl5.linspace(start, stop, 3, dtype="posit64").to_numpy()[1] == middle

    def test_posit64_logspace_saturates_below_its_range(self):
        """1e-300**2 underflows to an exact zero in qd_cascade; posit64 rounds
        a value below its range to minpos, never to zero (local CodeRabbit
        review). Above the range is maxpos, and a zero base still gives 0."""
        assert mtl5.logspace(2, 2, 1, base=1e-300, dtype="posit64").to_numpy()[0] == 2.0**-248
        assert mtl5.logspace(2, 2, 1, base=1e300, dtype="posit64").to_numpy()[0] == 2.0**248
        assert mtl5.logspace(1, 1, 1, base=0.0, dtype="posit64").to_numpy()[0] == 0.0

    def test_posit64_logspace_of_a_negative_base(self):
        """qd_cascade's pow is NaN for a negative base; posit64 logspace gave
        the signed power at an integer exponent before #319, as float64 does,
        and does again (CodeRabbit review, #322). A fractional exponent of a
        negative base is NaR, float64's NaN; tiny powers keep their sign."""
        got = mtl5.logspace(0, 3, 4, base=-2.0, dtype="posit64").to_numpy()
        assert got.tolist() == [1.0, -2.0, 4.0, -8.0]
        half = mtl5.logspace(0, 1, 3, base=-2.0, dtype="posit64").to_numpy()
        assert half[0] == 1.0 and np.isnan(half[1]) and half[2] == -2.0
        tiny = mtl5.logspace(3, 3, 1, base=-1e-300, dtype="posit64").to_numpy()
        assert tiny[0] == -(2.0**-248)
        # 2**53 + 1 is an integer exponent that a double rounds to even: its
        # parity is read in qd_cascade (CodeRabbit review, #322).
        big = mtl5.logspace(2**53, 2**53 + 4, 5, base=-1.0, dtype="posit64").to_numpy()
        assert big.tolist() == [1.0, -1.0, 1.0, -1.0, 1.0]
        # Half-integer steps past 2**53 stay NaR (2**53 + 2 is exact in double).
        frac = mtl5.logspace(2**53, 2**53 + 2, 5, base=-1.0, dtype="posit64").to_numpy()
        assert frac[[0, 2, 4]].tolist() == [1.0, -1.0, 1.0]
        assert np.isnan(frac[[1, 3]]).all()

    def test_posit64_logspace_of_a_zero_base(self):
        """0**0 is 1, 0**e is 0 for e > 0 and NaR for e < 0, as posit64's pow
        gave them before #319. Through qd_cascade's log(0), exponent 0 gave
        NaR and a negative one maxpos (CodeRabbit review, #322)."""
        got = mtl5.logspace(-1, 2, 7, base=0.0, dtype="posit64").to_numpy()
        assert np.isnan(got[:2]).all()  # -1, -0.5
        assert got[2:].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]  # 0, 0.5, ..., 2

    @pytest.mark.parametrize("base", [float("inf"), float("-inf"), float("nan")])
    def test_posit64_logspace_of_a_non_finite_base_is_nar(self, base):
        """posit64 has no infinity: the base is NaR, as convert() makes it,
        at every exponent (qd_cascade's pow saturated inf**e instead)."""
        got = mtl5.logspace(-1, 2, 4, base=base, dtype="posit64").to_numpy()
        assert np.isnan(got).all(), got

    def test_posit64_logspace_saturates_a_power_out_of_range(self):
        """1e-300**0.5 = 1e-150 is below posit64's range, so minpos; main
        clamped the base to minpos first and gave its root, 2**-124."""
        got = mtl5.logspace(0.5, -0.5, 2, base=1e-300, dtype="posit64").to_numpy()
        assert got.tolist() == [2.0**-248, 2.0**248]

    def test_posit64_arange_rounds_once(self):
        """posit64 has 44 fraction bits near 2**62, an ulp of 2**18.
        2**62 + 2**17 + 1 is just past the tie between 2**62 and 2**62 + 2**18,
        so it rounds up; through double it became the tie, 2**62 + 2**17, and
        went to the even 2**62 (#319: this path had no test)."""
        v = mtl5.arange(2**62 + 2**17 + 1, 2**62 + 2**17 + 2, dtype="posit64").to_numpy()
        assert v.tolist() == [2.0**62 + 2.0**18]

    def test_wide_arange_counts_like_mtl5(self):
        """The count is MTL5's closed form now, not the size of a float64
        vector built for it (#319)."""
        for args in [(0, 10, 3), (10, 0, -3), (0, 0, 1), (5, 0, 1), (-(2**63), 2**63 - 1, 2**62)]:
            assert len(mtl5.arange(*args, dtype="qd_cascade").to_numpy()) == len(
                mtl5.arange(*args).to_numpy()
            ), args


class TestSizeOverflow:
    """dense2D allocates rows * cols with no overflow check: ones(2**32, 2**32)
    wrapped to a zero-size block, and the fill wrote past it, a segfault
    (#319). Each generator checks the size first."""

    @pytest.mark.parametrize(
        "call",
        [
            "g.ones(2**32, 2**32)",
            "g.ones(2**33, 2**31)",
            "g.hilbert(2**32)",
            "g.hilbert(2**31, dtype='qd_cascade')",
            "g.clement(2**32)",
            "g.kahan(2**32)",
            "g.randorth(2**32)",
            "g.randsvd(2**32, 2**32, 10.0)",
            "g.laplacian_2d(2**32, 2**32)",
            "g.poisson2d(2**32, 2**32)",
        ],
    )
    def test_a_size_that_overflows_is_refused(self, call, tmp_path):
        code = (
            "import mtl5\n"
            "g = mtl5.generators\n"
            "try:\n"
            f"    {call}\n"
            "except ValueError as e:\n"
            "    print('refused:', e)\n"
        )
        # From tmp_path: at the repository root `python -c` imports the source
        # mtl5/, which has no compiled _core (a non-editable install).
        r = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path
        )
        assert r.returncode == 0, (r.returncode, r.stderr[-500:])
        assert "refused:" in r.stdout and "too large" in r.stdout, r.stdout


class TestEntriesAgainstDefinitions:
    """These were checked structurally only; each is pinned to its definition."""

    def test_lotkin(self):
        n = 4
        ref = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
        ref[0, :] = 1.0
        np.testing.assert_array_equal(g.lotkin(n).to_numpy(), ref)

    def test_frank(self):
        n = 5
        ref = np.array(
            [[n - max(i, j) if j >= i - 1 else 0 for j in range(n)] for i in range(n)], float
        )
        np.testing.assert_array_equal(g.frank(n).to_numpy(), ref)

    def test_pascal(self):
        from math import comb

        n = 6
        ref = np.array([[comb(i + j, i) for j in range(n)] for i in range(n)], float)
        np.testing.assert_array_equal(g.pascal(n).to_numpy(), ref)

    def test_lehmer_and_minij(self):
        n = 5
        idx = np.arange(1, n + 1)
        np.testing.assert_allclose(
            g.lehmer(n).to_numpy(),
            np.minimum.outer(idx, idx) / np.maximum.outer(idx, idx),
            rtol=0,
            atol=0,
        )
        np.testing.assert_array_equal(
            g.minij(n).to_numpy(), np.minimum.outer(idx, idx).astype(float)
        )

    def test_wilkinson(self):
        n = 7
        m = (n - 1) / 2
        ref = np.diag(np.abs(np.arange(n) - m)) + np.eye(n, k=1) + np.eye(n, k=-1)
        np.testing.assert_array_equal(g.wilkinson(n).to_numpy(), ref)

    def test_forsythe(self):
        ref = np.eye(4, k=1)
        ref[-1, 0] = 0.25
        np.testing.assert_array_equal(g.forsythe(4, 0.25).to_numpy(), ref)

    def test_kahan(self):
        """MATLAB's gallery('kahan', n, theta, 25): the 25 eps (n - i) on the
        diagonal keeps column-pivoted QR from swapping tied columns."""
        n, theta = 4, 1.2
        s, c = np.sin(theta), np.cos(theta)
        ref = np.diag(s ** np.arange(n)) @ (np.eye(n) - c * np.triu(np.ones((n, n)), 1))
        ref += 25 * np.finfo(float).eps * np.diag(np.arange(n, 0, -1))
        np.testing.assert_allclose(g.kahan(n, theta).to_numpy(), ref, rtol=1e-15, atol=0)

    @pytest.mark.parametrize("n", [3, 4, 5, 8])
    def test_magic_is_magic(self, n):
        m = g.magic(n).to_numpy()
        total = n * (n * n + 1) / 2
        assert sorted(m.ravel()) == list(range(1, n * n + 1))
        assert np.all(m.sum(axis=0) == total) and np.all(m.sum(axis=1) == total)
        assert np.trace(m) == total and np.trace(np.fliplr(m)) == total

    def test_rosser(self):
        """The classic 8 x 8, whose eigenvalues are known in closed form."""
        ev = np.sort(np.linalg.eigvalsh(g.rosser().to_numpy()))
        ref = np.sort(
            [
                -10 * np.sqrt(10405),
                0,
                510 - 100 * np.sqrt(26),
                1000,
                1000,
                1020,
                510 + 100 * np.sqrt(26),
                10 * np.sqrt(10405),
            ]
        )
        np.testing.assert_allclose(ev, ref, atol=1e-9)

    @pytest.mark.parametrize(("nx", "ny"), [(3, 2), (4, 4)])
    def test_laplacian_2d_and_poisson2d(self, nx, ny):
        import mtl5.sparse as ms

        def t(k):
            return 2 * np.eye(k) - np.eye(k, k=1) - np.eye(k, k=-1)

        lap = np.kron(np.eye(ny), t(nx)) + np.kron(t(ny), np.eye(nx))
        np.testing.assert_array_equal(ms.to_scipy(g.laplacian_2d(nx, ny)).toarray(), lap)
        hx2, hy2 = (nx + 1) ** 2, (ny + 1) ** 2
        poisson = np.kron(np.eye(ny), hx2 * t(nx)) + np.kron(hy2 * t(ny), np.eye(nx))
        np.testing.assert_allclose(ms.to_scipy(g.poisson2d(nx, ny)).toarray(), poisson, rtol=1e-14)


class TestDtypeAcrossFamilies:
    """dtype= ran for f32, posit16, posit32, fp16 and fp8 only."""

    @pytest.mark.parametrize(
        "dt", ["takum16", "takum32", "lns16", "lns32", "fixpnt16", "dd_cascade"]
    )
    def test_hilbert_and_frank(self, dt):
        for name in ("hilbert", "frank"):
            m = getattr(g, name)(4, dtype=dt)
            assert m.dtype == dt and m.shape == (4, 4)
        np.testing.assert_array_equal(
            g.frank(4, dtype=dt).to_numpy(), mtl5.convert(g.frank(4).to_numpy(), dt).to_numpy()
        )
