"""Tests for mtl5.properties (#166): each measure against a known answer."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import mtl5
from mtl5 import properties as P

g = mtl5.generators
D = 2.0**-52


class TestRounding:
    @pytest.mark.parametrize(
        "dtype, u",
        [
            ("f64", 2.0**-53),
            ("f32", 2.0**-24),
            ("fp16", 2.0**-11),
            ("posit32", 2.0**-28),
            # fixpnt<8,4> and fixpnt<16,8>: half the spacing 2**-4, 2**-8.
            ("fixpnt8", 2.0**-5),
            ("fixpnt16", 2.0**-9),
            # lns<16,8>, lns<32,16>: half a step of 2**-8 (2**-16) in log2 is a
            # relative 1.35e-3 (5.3e-6); the largest power of 2 below it.
            ("lns16", 2.0**-10),
            ("lns32", 2.0**-18),
            ("dd_cascade", 2.0**-106),
            ("qd_cascade", 2.0**-212),
        ],
    )
    def test_unit_roundoff(self, dtype, u):
        assert P.unit_roundoff(dtype) == u

    def test_unknown_dtype(self):
        with pytest.raises(ValueError, match="unknown dtype"):
            P.unit_roundoff("f128")

    def test_round_to_keeps_shape_and_returns_float64(self):
        x = np.array([[1.0, 1.0 + 2.0**-30], [3.0, 0.1]])
        y = P.round_to(x, "f32")
        assert y.dtype == np.float64 and y.shape == x.shape
        assert y[0, 1] == 1.0  # 2**-30 is below f32's resolution at 1
        assert y[1, 0] == 3.0

    @pytest.mark.parametrize("x", [np.array([]), np.zeros((0, 3)), np.array(1.1), 1.1])
    def test_round_to_and_rounding_error_keep_empty_and_0d_shapes(self, x):
        shape = np.shape(x)
        y = P.round_to(x, "fp16")
        err = P.rounding_error(x, "fp16")
        assert y.shape == shape and err.shape == shape
        if y.size:
            assert float(y) == 1.099609375  # 1.1 to fp16's 10 fraction bits
            assert 0 < float(err) <= 2.0**-11

    def test_rounding_error(self):
        # fp16: exact at 1, overflows at 1e5, rounds 1e-9 to zero.
        err = P.rounding_error(np.array([1.0, 1e5, 1e-9, 0.1]), "fp16")
        assert err[0] == 0.0
        assert err[1] == np.inf
        assert err[2] == 1.0
        assert 0 < err[3] <= 2.0**-11

    def test_precision_profile(self):
        mags = np.array([1e-9, 1.0, 1e6])
        fp16 = P.precision_profile("fp16", mags)
        assert fp16[0] == 0.0 and fp16[2] == 0.0  # flushed to 0 and overflowed
        assert 3.0 < fp16[1] < 3.7
        f64 = P.precision_profile("f64", [1.0])
        assert 15.6 < f64[0] < 16.3

    def test_precision_profile_of_f64_subnormals(self):
        # At 2**-1070 a float64 has 4 significant bits: about 1.5 digits, not
        # the 17 that halving the spacing before dividing by x would report.
        d = P.precision_profile("f64", [2.0**-1070])[0]
        assert 1.0 < d < 2.0

    def test_precision_profile_of_f64_at_overflow(self):
        # Samples in [max, 2·max) overflow to inf: 0 digits, not NaN.
        d = P.precision_profile("f64", [np.finfo(np.float64).max, 1.0])
        assert d[0] == 0.0 and 15.6 < d[1] < 16.3

    def test_precision_profile_is_seeded(self):
        a = P.precision_profile("posit16", np.logspace(-5, 5, 11), seed=3)
        b = P.precision_profile("posit16", np.logspace(-5, 5, 11), seed=3)
        assert np.array_equal(a, b)

    @pytest.mark.parametrize("samples", [0, -1])
    def test_precision_profile_needs_a_sample(self, samples):
        # 0 raised NumPy's "zero-size array to reduction operation" (#247).
        with pytest.raises(ValueError, match="samples must be >= 1"):
            P.precision_profile("fp16", [1.0], samples=samples)

    def test_precision_profile_with_one_sample(self):
        assert P.precision_profile("fp16", [1.0], samples=1).shape == (1,)

    @pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
    def test_precision_profile_rejects_bad_magnitudes(self, bad):
        with pytest.raises(ValueError, match="finite and positive"):
            P.precision_profile("fp16", [bad, 1.0])


class TestSolutionErrors:
    def test_residual_is_exact(self):
        # 3·fl(1/3) rounds to 1 in float64, so a float64 residual is 0. The
        # exact residual is 1 − 3·fl(1/3) = 2**-54.
        A, x, b = np.array([[3.0]]), np.array([1 / 3]), np.array([1.0])
        assert (b - A @ x)[0] == 0.0
        assert P.residual(A, x, b)[0] == 2.0**-54

    def test_backward_error_of_exact_solution_is_zero(self):
        A = np.array([[2.0, 1.0], [1.0, 3.0]])
        x = np.array([1.0, -1.0])
        assert P.backward_error(A, x, A @ x) == 0.0
        assert P.componentwise_backward_error(A, x, A @ x) == 0.0

    def test_backward_error_of_zero_solution_of_zero_system_is_zero(self):
        # Residual and denominator are both 0: no perturbation is needed.
        assert P.backward_error(np.array([[1.0]]), np.array([0.0]), np.array([0.0])) == 0.0

    @pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
    def test_backward_error_does_not_underflow_or_overflow(self, scale):
        # x = 1 for A x = 0: the residual is −A, and η = 1 at every scale.
        # Unscaled, ‖1e-200‖₂ squares to 0 and η would read 0.
        eta = P.backward_error(np.array([[scale]]), np.array([1.0]), np.array([0.0]))
        assert eta == pytest.approx(1.0, rel=1e-15, abs=0)

    def test_backward_errors_do_not_overflow_in_the_denominator(self):
        # ‖A‖‖x‖ + ‖b‖ = 1.8e308 overflows if formed; the residual is −2e307,
        # so both backward errors are 1/9, not 0.
        A, x, b = np.array([[1e308]]), np.array([1.0]), np.array([8e307])
        assert P.backward_error(A, x, b) == pytest.approx(1 / 9, rel=1e-15, abs=0)
        assert P.componentwise_backward_error(A, x, b) == pytest.approx(1 / 9, rel=1e-15, abs=0)

    def test_backward_errors_when_the_residual_would_underflow(self):
        # A = x = 2**-600, b = 0: the residual −2**-1200 is below float64's
        # range unless the data are scaled first. Both errors are 1.
        A, x, b = np.array([[2.0**-600]]), np.array([2.0**-600]), np.array([0.0])
        assert P.backward_error(A, x, b) == 1.0
        assert P.componentwise_backward_error(A, x, b) == 1.0

    def test_componentwise_backward_error_keeps_small_rows(self):
        # A global scale by max|A| = 1e200 would flush the 1e-200 row to 0
        # and report inf. Each row's residual equals its denominator: ω = 1.
        A, x, b = np.diag([1e200, 1e-200]), np.ones(2), np.zeros(2)
        assert P.componentwise_backward_error(A, x, b) == 1.0
        assert P.backward_error(A, x, b) == pytest.approx(2**-0.5, rel=1e-15, abs=0)

    def test_backward_error_of_zero_x(self):
        # x = 0: eta = ‖b‖ / ‖b‖ = 1 however A and b compare in size.
        A, x, b = np.array([[2.0**600]]), np.array([0.0]), np.array([2.0**-600])
        assert P.backward_error(A, x, b) == 1.0

    def test_componentwise_backward_error_ignores_inactive_columns(self):
        # Column 0 meets x_0 = 0. Row 0's only active term is
        # 2**-600 · 2**-600, so its residual equals its denominator: ω₀ = 1.
        # Letting column 0's 2**600 set row 0's scale would flush that term,
        # leaving row 1's 1/3.
        A = np.array([[2.0**600, 2.0**-600], [0.0, 1.0]])
        x, b = np.array([0.0, 2.0**-600]), np.array([0.0, 2.0**-600 * 2])
        assert P.componentwise_backward_error(A, x, b) == 1.0

    def test_componentwise_backward_error_with_row_exponent_beyond_1100(self):
        # Row 0's terms are 2**1200, so its scale is 2**-1202. The residual
        # 2**600 against a denominator of about 2**1201 gives ω ≈ 2**-601;
        # an exponent clipped to 1100 left b too large and gave 2**-499.
        A = np.array([[2.0**600, 2.0**600], [0.0, 0.0]])
        x, b = np.array([2.0**600, -(2.0**600)]), np.array([2.0**600, 0.0])
        omega = P.componentwise_backward_error(A, x, b)
        # 2**600 / (2·2**1200 + 2**600) = 1 / (2**601 + 1)
        assert omega == pytest.approx(1 / (2.0**601 + 1), rel=1e-15, abs=0)

    def test_backward_error_of_lu_solve_is_near_u(self):
        A = g.randsvd(24, 24, 1e10, 3, seed=5).to_numpy()
        b = A @ np.random.default_rng(5).standard_normal(24)
        x = mtl5.solve(mtl5.matrix(A), mtl5.vector(b)).to_numpy()
        assert P.backward_error(A, x, b) < 8 * 2.0**-53

    def test_componentwise_backward_error_ignores_row_scaling(self):
        A = g.randsvd(12, 12, 1e3, 3, seed=2).to_numpy()
        b = A @ np.ones(12)
        x = mtl5.solve(mtl5.matrix(A), mtl5.vector(b)).to_numpy()
        S = np.ldexp(1.0, -np.arange(12) * 4)[:, None]  # exact power-of-2 row scaling
        assert P.componentwise_backward_error(S * A, x, S[:, 0] * b) == pytest.approx(
            P.componentwise_backward_error(A, x, b), rel=1e-12
        )

    def test_solution_error_keeps_the_residual_in_quad_double(self):
        # The exact residual is [−2d, −2d − d²], and float64 rounds its second
        # component to −2d. A correction solved from that rounded residual is
        # [−2d, 0]. The true error is [−d, −d].
        A = np.array([[1.0, 1.0], [1.0, 1.0 + D]])
        x = np.array([1.0 + D, D])
        b = np.array([1.0, 1.0])
        assert np.array_equal(P.solution_error(A, x, b), [-D, -D])

    def test_solution_error_does_not_subtract_a_rounded_reference(self):
        # x = fl(1/3) solves 3x = 1 with error 1/3 − fl(1/3), about 1.9e-17. A
        # reference rounded to float64 is fl(1/3) itself, which would read 0.
        from fractions import Fraction

        x = np.array([1 / 3])
        exact = float(Fraction(1, 3) - Fraction(x[0]))
        e = P.solution_error(np.array([[3.0]]), x, np.array([1.0]))[0]
        assert e != 0.0
        assert e == pytest.approx(exact, rel=1e-15, abs=0)

    @pytest.mark.parametrize("norm", ["2", "inf", "componentwise"])
    def test_forward_error_of_a_far_off_solution(self, norm):
        # x* = 1e-20 and x = 1: the error is 1 − 1e-20, which rounds to 1, so
        # x + e would cancel to 0 and the ratio to infinity. It is about 1e20.
        fe = P.forward_error(np.array([[1.0]]), np.array([1.0]), np.array([1e-20]), norm=norm)
        assert fe == pytest.approx(1e20, rel=1e-15, abs=0)

    @pytest.mark.parametrize("norm", ["2", "inf", "componentwise"])
    def test_forward_error_with_zero_reference(self, norm):
        # x* = 0: inf for a nonzero x, 0 for x = 0, in every norm.
        A, b = np.array([[1.0]]), np.array([0.0])
        assert P.forward_error(A, np.array([1.0]), b, norm=norm) == np.inf
        assert P.forward_error(A, np.array([0.0]), b, norm=norm) == 0.0

    @pytest.mark.parametrize("norm", ["2", "inf", "componentwise"])
    def test_forward_error_of_huge_vectors(self, norm):
        # x = 0 and x* = (1.3e308, 1.3e308): the error is x*, so the relative
        # error is 1. The unscaled 2-norms overflow to inf, and inf/inf is NaN.
        fe = P.forward_error(np.eye(2), np.zeros(2), np.full(2, 1.3e308), norm=norm)
        assert fe == 1.0

    def test_componentwise_forward_error_keeps_small_components(self):
        # x* = (2**600, 2**-600) and x = (2**600, 0): component 1 is all error.
        # A shared scale of 2**-601 would flush it to 0/0.
        A, b = np.eye(2), np.array([2.0**600, 2.0**-600])
        assert P.forward_error(A, np.array([2.0**600, 0.0]), b, norm="componentwise") == 1.0

    def test_solution_error_when_A_x_overflows(self):
        # A·x = 2**1200 is out of range; the error −2**600 is not.
        e = P.solution_error(np.array([[2.0**600]]), np.array([2.0**600]), np.array([0.0]))
        assert e[0] == -(2.0**600)

    @pytest.mark.parametrize("norm", ["2", "inf", "componentwise"])
    def test_forward_error_when_the_error_overflows(self, norm):
        # x* = 1e308 and x = -1e308: the error 2e308 is out of float64's
        # range, the relative error 2 is not.
        fe = P.forward_error(np.array([[1.0]]), np.array([-1e308]), np.array([1e308]), norm=norm)
        assert fe == 2.0

    def test_forward_error_norms(self):
        # The error is 1e-10 in the small component and 0 in the large one.
        A = np.diag([1.0, 1.0])
        x_true = np.array([1e-6, 1.0])
        x = x_true + np.array([1e-10, 0.0])
        nw = P.forward_error(A, x, x_true, norm="inf")
        cw = P.forward_error(A, x, x_true, norm="componentwise")
        assert nw == pytest.approx(1e-10, rel=1e-6)
        assert cw == pytest.approx(1e-4, rel=1e-6)
        with pytest.raises(ValueError, match="norm"):
            P.forward_error(A, x, x_true, norm="fro")

    def test_shape_and_type_checks(self):
        with pytest.raises(ValueError, match="square"):
            P.residual(np.ones((2, 3)), np.ones(3), np.ones(2))
        with pytest.raises(ValueError, match="do not match"):
            P.residual(np.eye(2), np.ones(3), np.ones(2))
        with pytest.raises(TypeError, match="real"):
            P.residual(np.eye(2) * 1j, np.ones(2), np.ones(2))

    def test_accepts_mtl5_containers(self):
        A = g.randsvd(6, 6, 10.0, 3, seed=1)
        b = mtl5.vector(np.ones(6))
        x = mtl5.solve(A, b)
        assert P.backward_error(A, x, b) == P.backward_error(A.to_numpy(), x.to_numpy(), np.ones(6))


class TestNonFiniteInputs:
    """#247: a NaN solution read as a backward error of 0 (NaN/NaN went to
    _ratio's 0/0 branch), and an inf one as NaN. Every error measure refuses
    a NaN or inf in A, x or b instead."""

    MEASURES = [
        P.residual,
        P.backward_error,
        P.componentwise_backward_error,
        P.solution_error,
        P.forward_error,
    ]

    @pytest.mark.parametrize("measure", MEASURES, ids=lambda f: f.__name__)
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("where", ["A", "x", "b"])
    def test_error_measures_refuse_non_finite_input(self, measure, bad, where):
        args = {"A": np.eye(3), "x": np.ones(3), "b": np.ones(3)}
        args[where] = args[where].copy()
        args[where].flat[0] = bad
        with pytest.raises(ValueError, match=f"{where} must be finite"):
            measure(args["A"], args["x"], args["b"])

    def test_backward_error_of_a_nan_solution_is_not_zero(self):
        # The sweep's repro: this returned 0.0.
        with pytest.raises(ValueError, match="x must be finite"):
            P.backward_error(np.eye(3), np.array([np.nan, 1.0, 1.0]), np.ones(3))

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize("where", ["A", "x", "b"])
    def test_componentwise_cond_refuses_non_finite_input(self, bad, where):
        args = {"A": np.eye(3), "x": np.ones(3), "b": np.ones(3)}
        args[where] = args[where].copy()
        args[where].flat[0] = bad
        with pytest.raises(ValueError, match=f"{where} must be finite"):
            P.componentwise_cond(args["A"], args["x"], args["b"])


class TestConditioning:
    def test_diagonal_matrix_has_componentwise_cond_one(self):
        A = np.diag([1e-8, 1.0, 5.0])
        assert P.componentwise_cond(A) == 1.0
        assert np.linalg.cond(A, np.inf) == pytest.approx(5e8)

    def test_cond_ignores_row_scaling_and_kappa_does_not(self):
        A = g.randsvd(10, 10, 10.0, 3, seed=4).to_numpy()
        S = np.ldexp(1.0, -np.arange(10) * 6)[:, None]
        assert P.componentwise_cond(S * A) == pytest.approx(P.componentwise_cond(A), rel=1e-10)
        assert np.linalg.cond(S * A, np.inf) > 1e10 * np.linalg.cond(A, np.inf)

    def test_cond_x_is_at_most_cond(self):
        A = g.randsvd(10, 10, 1e4, 3, seed=6).to_numpy()
        x = np.random.default_rng(6).standard_normal(10)
        c = P.componentwise_cond(A)
        assert P.componentwise_cond(A, x) <= c * (1 + 1e-12)
        assert P.componentwise_cond(A, x, A @ x) <= 2 * c * (1 + 1e-12)

    def test_cond_rejects_mismatched_vectors(self):
        # A length-1 b would broadcast across both rows instead of failing.
        with pytest.raises(ValueError, match="do not match"):
            P.componentwise_cond(np.eye(2), np.ones(2), np.ones(1))
        with pytest.raises(ValueError, match="do not match"):
            P.componentwise_cond(np.eye(2), np.ones(3))

    @pytest.mark.parametrize("scale", [2.0**600, 2.0**-600, 2.0**-1024])
    def test_cond_at_extreme_scales(self, scale):
        # A 1×1 matrix has cond 1 at any scale; |A||x| at 2**1200 overflows
        # and at 2**-1200 underflows unless scaled, and 1/2**-1024 overflows.
        A, x = np.array([[scale]]), np.array([scale])
        assert P.componentwise_cond(A) == 1.0
        assert P.componentwise_cond(A, x) == 1.0
        if scale > 2.0**-1000:
            # (|A||x| + |b|) / (|A||x|) with b = s: (s² + s) / s² = 1 + 1/s,
            # which for s = 2**-1024 is itself beyond float64's range.
            expected = 1 + 1 / scale
            got = P.componentwise_cond(A, x, np.array([scale]))
            assert got == pytest.approx(expected, rel=1e-15, abs=0)

    def test_b_needs_x(self):
        with pytest.raises(ValueError, match="b needs x"):
            P.componentwise_cond(np.eye(2), b=np.ones(2))

    @pytest.mark.parametrize("with_b", [False, True])
    def test_cond_x_is_undefined_at_zero(self, with_b):
        # It divides by ‖x‖∞: x = 0 gave NaN and a RuntimeWarning (#247).
        b = np.ones(3) if with_b else None
        with pytest.raises(ValueError, match="x must be nonzero"):
            P.componentwise_cond(np.eye(3), np.zeros(3), b)

    def test_cond_of_a_singular_matrix_is_a_linalg_error(self):
        # The documented contract: NumPy's inverse refuses it.
        with pytest.raises(np.linalg.LinAlgError):
            P.componentwise_cond(np.zeros((3, 3)), np.ones(3))


class TestGrowthFactor:
    @staticmethod
    def wilkinson(n):
        W = np.eye(n) - np.tril(np.ones((n, n)), -1)
        W[:, -1] = 1.0
        return W

    @pytest.mark.parametrize("n", [2, 5, 20, 40])
    def test_wilkinson_reaches_two_to_the_n_minus_one(self, n):
        assert P.growth_factor(self.wilkinson(n)) == 2.0 ** (n - 1)

    def test_identity_and_permutation_have_growth_one(self):
        assert P.growth_factor(np.eye(7)) == 1.0
        assert P.growth_factor(np.eye(7)[[3, 0, 6, 1, 5, 2, 4]]) == 1.0

    def test_matches_the_factors(self):
        A = np.random.default_rng(11).standard_normal((30, 30))
        U = mtl5.lu(mtl5.matrix(A)).U.to_numpy()
        assert P.growth_factor(A) == np.abs(U).max() / np.abs(A).max()

    def test_is_scale_invariant_in_float64(self):
        A = np.random.default_rng(12).standard_normal((12, 12))
        rho = P.growth_factor(A)
        for e in (-500, 500):
            assert P.growth_factor(np.ldexp(A, e)) == rho

    @pytest.mark.parametrize("dtype", ["f32", "posit32", "dd_cascade"])
    def test_in_another_format(self, dtype):
        # Wilkinson's matrix is exact in every format, and so is its U, up to 2**(n-1).
        assert P.growth_factor(self.wilkinson(12), dtype) == 2.0**11

    def test_a_format_that_overflows_reads_infinite(self):
        # fp16's largest finite value is 65504 < 2**17.
        assert P.growth_factor(self.wilkinson(18), "fp16") == np.inf

    @pytest.mark.parametrize("dtype, n", [("fixpnt8", 5), ("fixpnt16", 8)])
    def test_a_saturating_format_past_its_range_reads_infinite(self, dtype, n):
        """#225: fixpnt clamps instead of overflowing, so the growth came
        back as its largest value over max|A|: 7.9375 for fixpnt8's 16, and
        127.996 for fixpnt16's 128."""
        assert P.growth_factor(self.wilkinson(n), dtype) == np.inf

    @pytest.mark.parametrize("dtype, n", [("fixpnt8", 3), ("fixpnt16", 7)])
    def test_a_saturating_format_within_its_range_is_exact(self, dtype, n):
        # 4 < 7.9375 and 64 < 127.996: Wilkinson's U is exact in fixpnt.
        assert P.growth_factor(self.wilkinson(n), dtype) == 2.0 ** (n - 1)

    @pytest.mark.parametrize("dtype", ["lns16", "takum16", "takum32"])
    def test_lns_and_takum_saturate_too(self, dtype):
        # A scaled so its U (16 times max|A|) passes the format's largest value.
        _, hi = P._saturation(dtype)
        A = self.wilkinson(5) * 2.0 ** np.floor(np.log2(hi / 8))
        assert P.growth_factor(A, dtype) == np.inf
        B = self.wilkinson(5) * 2.0 ** np.floor(np.log2(hi / 64))
        assert P.growth_factor(B, dtype) == 16.0

    def test_an_entry_past_a_saturating_range_is_refused(self):
        # fixpnt8 would clamp 100 to 7.9375 without a word.
        with pytest.raises(ValueError, match=r"overflows fixpnt8: .*\[-8, 7.9375\]"):
            P.growth_factor(np.array([[100.0]]), "fixpnt8")
        with pytest.raises(ValueError, match="overflows fixpnt8"):
            P.growth_factor(np.array([[-8.5]]), "fixpnt8")
        # The ends themselves are in range.
        assert P.growth_factor(np.array([[-8.0]]), "fixpnt8") == 1.0

    def test_the_saturation_points(self):
        assert P._saturation("fixpnt8") == (-8.0, 7.9375)
        assert P._saturation("f32") == (-np.inf, np.inf)
        assert P._saturation("posit8") == (-(2.0**24), 2.0**24)
        for dtype in ("f64", "dd_cascade", "fp16", "lns32"):  # these keep an infinity
            assert P._saturation(dtype) == (-np.inf, np.inf), dtype

    def test_a_u_entry_at_float64s_largest_value_is_a_value(self):
        """float64's largest finite value is reached, not clamped to: the
        growth here is M / p = 2 - 2**-52, not infinite."""
        M = np.finfo(np.float64).max
        p = 2.0**1023
        assert P.growth_factor(np.array([[p, p], [-p, M - p]])) == 2 - 2.0**-52

    def test_empty_is_one(self):
        assert P.growth_factor(np.zeros((0, 0))) == 1.0

    def test_rejects(self):
        with pytest.raises(ValueError, match="square"):
            P.growth_factor(np.ones((2, 3)))
        with pytest.raises(ValueError, match="finite"):
            P.growth_factor(np.array([[1.0, np.nan], [0.0, 1.0]]))
        with pytest.raises(ValueError, match="zero"):
            P.growth_factor(np.zeros((3, 3)))
        with pytest.raises(ValueError, match="overflows f32"):
            P.growth_factor(np.array([[1e40]]), "f32")  # inf / inf would be NaN
        with pytest.raises(ValueError, match="zero"):
            P.growth_factor(np.array([[1e-50]]), "f32")
        with pytest.raises(ValueError, match="unknown dtype"):
            P.growth_factor(np.eye(2), "f128")
        with pytest.raises(RuntimeError, match="singular"):
            P.growth_factor(np.array([[1.0, 2.0], [2.0, 4.0]]))
        # Finite in f32, but the second pivot overflows to inf - inf = NaN.
        A = 2e38 * np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, 0.0]])
        with pytest.raises(RuntimeError, match="pivot"):
            P.growth_factor(A, "f32")

    def test_a_nan_in_u_reads_as_overflow(self, monkeypatch):
        # inf - inf off the pivots leaves a NaN in U, which max() would return.
        class Factor:
            U = mtl5.matrix(np.array([[1.0, np.nan], [0.0, np.inf]]))

        monkeypatch.setattr(mtl5, "lu", lambda A: Factor())
        assert P.growth_factor(np.eye(2)) == np.inf


class TestSpectra:
    def test_inertia(self):
        assert P.inertia(np.diag([-2.0, 0.0, 3.0, 5.0])) == (2, 1, 1)
        A = g.randsym(12, [-4.0, -2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], seed=2)
        assert P.inertia(A) == (7, 4, 1)

    def test_inertia_of_an_empty_matrix(self):
        assert P.inertia(np.zeros((0, 0))) == (0, 0, 0)
        assert P.ldlt_inertia(np.zeros((0, 0))) == (0, 0)

    def test_inertia_rejects_negative_tol(self):
        with pytest.raises(ValueError, match="tol"):
            P.inertia(np.array([[0.0]]), tol=-1)
        assert P.inertia(np.array([[0.0]]), tol=0) == (0, 0, 1)

    def test_inertia_needs_symmetry(self):
        with pytest.raises(ValueError, match="symmetric"):
            P.inertia(np.array([[1.0, 2.0], [0.0, 1.0]]))

    def test_ldlt_inertia(self):
        A = g.randsym(10, [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], seed=3)
        assert P.ldlt_inertia(A) == (7, 3)
        # An exactly zero first pivot stops the unpivoted factorization.
        assert P.ldlt_inertia(np.array([[0.0, 1.0], [1.0, 0.0]])) is None

    @pytest.mark.parametrize("dtype", ["f32", "posit16", "fp16"])
    def test_ldlt_inertia_in_a_format_agrees_with_inertia(self, dtype):
        # Well conditioned with no tiny pivots, so rounding to a 16-bit format
        # keeps every pivot's sign: the counts are the exact inertia.
        A = g.randsym(8, [-4.0, -3.0, -2.0, 1.0, 2.0, 3.0, 4.0, 5.0], seed=5)
        pos, neg, zero = P.inertia(A)
        assert zero == 0
        assert P.ldlt_inertia(A, dtype) == (pos, neg)

    def test_pseudospectrum_of_normal_matrix_is_distance_to_spectrum(self):
        re, im = np.array([-1.0, 1.0, 3.0]), np.array([0.0, 2.0])
        smin = P.pseudospectrum(np.diag([0.0, 2.0]), re, im)
        Z = re[None, :] + 1j * im[:, None]
        expected = np.minimum(np.abs(Z - 0.0), np.abs(Z - 2.0))
        assert smin.shape == (2, 3)
        assert np.allclose(smin, expected, rtol=1e-13)

    def test_field_of_values_of_symmetric_matrix_is_its_eigenvalue_range(self):
        fv = P.field_of_values(np.diag([1.0, -2.0, 3.0]), m=64)
        assert fv.real.min() == pytest.approx(-2.0)
        assert fv.real.max() == pytest.approx(3.0)
        assert np.abs(fv.imag).max() < 1e-12

    def test_field_of_values_of_a_nonnormal_matrix_is_an_ellipse(self):
        # W([[a, c], [0, b]]) is the ellipse with foci a and b and minor axis
        # |c|: every boundary point has |z − a| + |z − b| = √(|a − b|² + |c|²).
        fv = P.field_of_values(np.array([[1.0, 2.0], [0.0, 3.0]]), m=48)
        assert np.allclose(np.abs(fv - 1.0) + np.abs(fv - 3.0), np.sqrt(8.0), rtol=1e-12)
        assert fv.imag.max() == pytest.approx(1.0) and fv.imag.min() == pytest.approx(-1.0)

    def test_field_of_values_of_jordan_block_is_a_disc(self):
        # W([[0, 1], [0, 0]]) is the disc of radius 1/2.
        fv = P.field_of_values(np.array([[0.0, 1.0], [0.0, 0.0]]), m=32)
        assert np.allclose(np.abs(fv), 0.5, rtol=1e-12)

    def test_eigenvalue_condition_numbers(self):
        # [[1, t], [0, 2]]: both eigenvalues have s = sqrt(1 + t**2).
        _, s = P.eigenvalue_condition_numbers(np.array([[1.0, 3.0], [0.0, 2.0]]))
        assert np.allclose(s, np.sqrt(10.0), rtol=1e-12)
        _, s = P.eigenvalue_condition_numbers(np.diag([1.0, 2.0, 3.0]))
        assert np.allclose(s, 1.0)

    @pytest.mark.parametrize("seed", [None, 0, 1])
    def test_defective_eigenvalues_show_as_large(self, seed):
        # #247: s = inf for a Jordan block, which float64 cannot resolve. For
        # a size-2 block the docstring gives about 1/√u. seed=None is the
        # exactly triangular block (about 1/u); the others rotate it, with a
        # third eigenvalue beside it, so the pair splits by about √u.
        T = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
        if seed is None:
            A = T
        else:
            Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
            A = Q @ T @ Q.T
        w, s = P.eigenvalue_condition_numbers(A)
        pair = np.abs(w - 1.0) < 1e-6
        assert pair.sum() == 2
        assert np.all(s[pair] > 1e6)
        assert np.all(np.isfinite(s))
        assert s[~pair] == pytest.approx(1.0, rel=1e-6)

    def test_henrici_departure_needs_a_square_matrix(self):
        with pytest.raises(ValueError, match="square"):
            P.henrici_departure(np.zeros((2, 3)))

    @pytest.mark.parametrize("scale", [2.0**600, 2.0**-600])
    def test_henrici_departure_at_extreme_scales(self, scale):
        # [[0, s], [0, 0]]: both eigenvalues are 0 and dep = s, where s² is
        # out of float64's range.
        assert P.henrici_departure(np.array([[0.0, scale], [0.0, 0.0]])) == scale
        assert P.henrici_departure(np.zeros((2, 2))) == 0.0

    def test_henrici_departure(self):
        # Normal: 0 up to the cancellation in ‖A‖²_F − Σ|λ|², about √u·‖A‖_F.
        assert P.henrici_departure(np.diag([1.0, 2.0])) < 1e-7
        assert P.henrici_departure(np.array([[0.0, 1.0], [0.0, 0.0]])) == pytest.approx(1.0)


# --- #298 --------------------------------------------------------------------


def _layouts(A):
    """A in C order, Fortran order, transposed twice, sliced, and read-only:
    mtl5.matrix() takes only the first (#298)."""
    ro = np.array(A)
    ro.flags.writeable = False
    big = np.zeros((A.shape[0] * 2, A.shape[1] * 2))
    big[::2, ::2] = A
    return {
        "C": np.ascontiguousarray(A),
        "F": np.asfortranarray(A),
        "TT": np.ascontiguousarray(A.T).T,
        "sliced": big[::2, ::2],
        "read-only": ro,
    }


_SYM = np.array([[4.0, 1.0, 0.0], [1.0, -3.0, 2.0], [0.0, 2.0, 0.5]])
_GEN = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]])


class TestLayouts298:
    @pytest.mark.parametrize("layout", list(_layouts(_SYM)))
    def test_inertia(self, layout):
        assert P.inertia(_layouts(_SYM)[layout]) == P.inertia(_SYM.copy())

    @pytest.mark.parametrize("layout", list(_layouts(_GEN)))
    def test_eigenvalue_condition_numbers(self, layout):
        w, s = P.eigenvalue_condition_numbers(_layouts(_GEN)[layout])
        w0, s0 = P.eigenvalue_condition_numbers(_GEN.copy())
        np.testing.assert_allclose(np.sort_complex(w), np.sort_complex(w0))
        np.testing.assert_allclose(np.sort(s), np.sort(s0))

    @pytest.mark.parametrize("layout", list(_layouts(_GEN)))
    def test_henrici_departure(self, layout):
        assert P.henrici_departure(_layouts(_GEN)[layout]) == P.henrici_departure(_GEN.copy())

    def test_the_input_is_not_written(self):
        A = np.asfortranarray(_GEN)
        before = A.copy()
        P.henrici_departure(A)
        P.eigenvalue_condition_numbers(A)
        np.testing.assert_array_equal(A, before)


class TestUnitRoundoff298:
    @pytest.mark.parametrize(
        ("dtype", "u"),
        [
            # posit<N,2> near 1: N - 5 fraction bits (sign, regime 10, es 2)
            ("posit8", 2.0**-4),
            ("posit16", 2.0**-12),
            ("posit64", 2.0**-60),  # was 2**-53, the float64 probe's limit
            # takum<N,3> near 1: N - 5 mantissa bits
            ("takum16", 2.0**-12),
            ("takum32", 2.0**-28),
            ("fp8", 2.0**-6),  # cfloat<8,2>: 5 fraction bits
            ("cfloat32", 2.0**-24),
            ("td_cascade", 2.0**-159),
        ],
    )
    def test_values(self, dtype, u):
        assert P.unit_roundoff(dtype) == u

    def test_posit64_is_probed_in_posit64(self):
        assert "posit64" in P.unit_roundoff.__doc__

    def test_cached(self, monkeypatch):
        P._probed_unit_roundoff.cache_clear()
        P.unit_roundoff("posit16")
        calls = []
        real = mtl5.convert
        monkeypatch.setattr(mtl5, "convert", lambda *a, **k: calls.append(a) or real(*a, **k))
        assert P.unit_roundoff("posit16") == 2.0**-12
        assert calls == []


class TestGrowthFactorFormats298:
    @staticmethod
    def wilkinson(n):
        A = np.eye(n) - np.tril(np.ones((n, n)), -1)
        A[:, -1] = 1.0
        return A

    @pytest.mark.parametrize("dtype", ["fixpnt16", "lns16", "lns32", "takum16", "takum32"])
    def test_wilkinson_is_exact(self, dtype):
        # Powers of 2 up to 2**5: exact in each, and inside every range.
        assert P.growth_factor(self.wilkinson(6), dtype) == 32.0


class TestPseudospectrum298:
    def test_a_normal_matrix_is_the_distance_to_its_spectrum(self):
        lam = np.array([1.0, -2.0, 0.5])
        re, im = np.linspace(-3, 3, 7), np.linspace(-1, 1, 5)
        got = P.pseudospectrum(np.diag(lam), re, im)
        assert got.shape == (5, 7)
        z = re[None, :] + 1j * im[:, None]
        ref = np.min(np.abs(z[..., None] - lam), axis=-1)
        np.testing.assert_allclose(got, ref, atol=1e-14)

    def test_a_complex_matrix(self):
        A = np.diag([1j, -1j])
        got = P.pseudospectrum(A, [0.0], [1.0, 0.0])
        np.testing.assert_allclose(got[:, 0], [0.0, 1.0], atol=1e-14)

    def test_a_jordan_block_is_far_more_sensitive(self):
        J = np.diag(np.ones(5)) + np.diag(np.ones(4), 1)
        z = [1.01]
        assert P.pseudospectrum(J, z, [0.0])[0, 0] < 1e-6 < 0.01

    def test_empty_matrix_is_refused(self):
        with pytest.raises(ValueError, match="empty"):
            P.pseudospectrum(np.zeros((0, 0)), [0.0], [0.0])

    @pytest.mark.parametrize("bad", [0.0, np.zeros((2, 2))], ids=["scalar", "2-D"])
    def test_grids_must_be_1d(self, bad):
        with pytest.raises(ValueError, match="re must be 1-dimensional"):
            P.pseudospectrum(np.eye(2), bad, [0.0])
        with pytest.raises(ValueError, match="im must be 1-dimensional"):
            P.pseudospectrum(np.eye(2), [0.0], bad)

    def test_empty_grid_gives_an_empty_result(self):
        assert P.pseudospectrum(np.eye(2), [], [0.0]).shape == (1, 0)


class TestEmpty298:
    def test_componentwise_cond(self):
        with pytest.raises(ValueError, match="empty"):
            P.componentwise_cond(np.zeros((0, 0)))

    def test_field_of_values(self):
        with pytest.raises(ValueError, match="empty"):
            P.field_of_values(np.zeros((0, 0)))

    def test_solution_and_forward_error(self):
        Z, e = np.zeros((0, 0)), np.zeros(0)
        assert P.solution_error(Z, e, e).shape == (0,)
        assert P.forward_error(Z, e, e) == 0.0
        assert P.forward_error(Z, e, e, norm="componentwise") == 0.0


class TestSingular298:
    S = np.array([[1.0, 2.0], [2.0, 4.0]])

    @pytest.mark.parametrize(
        "fn",
        [P.solution_error, P.forward_error, lambda A, x, b: P.forward_error(A, x, b, "inf")],
        ids=["solution_error", "forward_error", "forward_error-inf"],
    )
    def test_an_exactly_singular_a_raises(self, fn):
        with pytest.raises(RuntimeError, match="singular"):
            fn(self.S, np.ones(2), np.array([3.0, 6.0]))

    def test_documented(self):
        for fn in (P.solution_error, P.forward_error):
            assert "singular A" in fn.__doc__ and "RuntimeError" in fn.__doc__

    def test_a_nearly_singular_a_has_an_error(self):
        """cond(A) is about 4e15, yet A is nonsingular, so x* exists and the
        quad-double solve finds the error."""
        A = np.array([[1.0, 1.0], [1.0, 1.0 + 2.0**-52]])
        x_true = np.array([1.0, 1.0])
        b = A @ x_true
        e = P.solution_error(A, np.array([1.0, 1.0 + 1e-9]), b)
        assert np.all(np.isfinite(e))


class TestCost298:
    def test_residual_unchanged(self):
        rng = np.random.default_rng(298)
        A = rng.standard_normal((30, 30))
        x = rng.standard_normal(30)
        b = A @ x
        got = P.residual(A, x, b)
        exact = [
            float(Fraction(b_i) - sum(Fraction(a) * Fraction(xj) for a, xj in zip(row, x)))
            for row, b_i in zip(A, b)
        ]
        np.testing.assert_array_equal(got, exact)
        assert got.dtype == np.float64

    def test_residual_takes_no_second_matrix(self, monkeypatch):
        """[b | -A] built whole was an n x n temporary (CodeRabbit on #306);
        no allocation of n * (n + 1) entries is made."""
        n = 40
        A = np.random.default_rng(5).standard_normal((n, n))
        x = np.ones(n)
        sizes = []
        real = np.empty
        monkeypatch.setattr(
            P.np, "empty", lambda shape, *a, **k: sizes.append(shape) or real(shape, *a, **k)
        )
        r = P.residual(A, x, A @ x)
        assert r.shape == (n,)
        assert all(np.prod(sz) <= n + 1 for sz in sizes), sizes

    def test_field_of_values_is_the_extreme_of_each_hermitian_part(self):
        A = np.random.default_rng(3).standard_normal((5, 5))
        m = 16
        pts = P.field_of_values(A, m)
        for theta, p in zip(np.linspace(0, 2 * np.pi, m, endpoint=False), pts):
            R = np.exp(1j * theta) * A
            lam = np.linalg.eigvalsh((R + R.conj().T) / 2)[-1]
            assert abs((np.exp(1j * theta) * p).real - lam) < 1e-12


# --- #320 --------------------------------------------------------------------


class TestGrowthFactorAsymmetricRange320:
    def test_a_u_at_the_end_a_does_not_hold_reads_infinite(self):
        """fixpnt8 runs from -8 to 7.9375. A holds -8, so max|A| = 8, and U's
        10.5 clamped to +7.9375 passed the test against max|A| as growth 1."""
        A = np.array([[-8.0, 7.0], [4.0, 7.0]])
        U = mtl5.lu(mtl5.convert(A, "fixpnt8")).U.to_numpy()
        assert U.max() == 7.9375 and A.max() < 7.9375
        assert P.growth_factor(A, "fixpnt8") == float("inf")

    def test_the_end_a_holds_itself_is_not_saturation(self):
        """A U that keeps A's own -8 is not clamped growth (#225)."""
        A = np.array([[-8.0, 0.0], [0.0, 1.0]])
        assert P.growth_factor(A, "fixpnt8") == 1.0


_A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
_x = np.array([1.0, -2.0, 0.5])
_b = _A @ _x


class TestWideContainers320:
    """Containers wider than float64 are refused (the user's decision on
    #320): every measure runs in float64, so it measured fl64(x) silently."""

    MEASURES = {
        "residual": P.residual,
        "backward_error": P.backward_error,
        "componentwise_backward_error": P.componentwise_backward_error,
        "solution_error": P.solution_error,
        "forward_error": P.forward_error,
    }

    @pytest.mark.parametrize("dtype", ["dd_cascade", "td_cascade", "qd_cascade", "posit64"])
    @pytest.mark.parametrize("measure", list(MEASURES))
    @pytest.mark.parametrize("which", ["A", "x"])
    def test_refused(self, dtype, measure, which):
        args = {"A": _A, "x": _x}
        args[which] = mtl5.convert(args[which], dtype)
        with pytest.raises(TypeError, match=rf"{which} is a {dtype} container, wider than float64"):
            self.MEASURES[measure](args["A"], args["x"], _b)

    @pytest.mark.parametrize("dtype", ["dd_cascade", "posit64"])
    def test_growth_factor_refuses_one_too(self, dtype):
        with pytest.raises(TypeError, match="wider than float64"):
            P.growth_factor(mtl5.convert(_A, dtype), "f64")

    def test_the_rounded_value_can_still_be_measured(self):
        xd = mtl5.convert(_x, "dd_cascade")
        assert P.backward_error(_A, xd.to_numpy(), _b) == 0.0

    @pytest.mark.parametrize("dtype", ["f32", "posit32", "fp16", "lns32", "fixpnt16"])
    def test_narrower_containers_are_measured(self, dtype):
        """Only f64 containers were tested (#320). A narrower container's
        values are exact in float64, and measured as they are."""
        if dtype == "f32":
            A, x = mtl5.matrix(_A.astype(np.float32)), mtl5.vector(_x.astype(np.float32))
        else:
            A, x = mtl5.convert(_A, dtype), mtl5.convert(_x, dtype)
        An = np.asarray(A.to_numpy(), dtype=np.float64)
        xn = np.asarray(x.to_numpy(), dtype=np.float64)
        for fn in self.MEASURES.values():
            np.testing.assert_array_equal(fn(A, x, _b), fn(An, xn, _b))


class TestOneFactorization320:
    """solution_error and forward_error factor A in quad-double once: each
    of two _qd_solve calls factored it, and the componentwise norm's second
    scale could reach four factorizations."""

    @pytest.fixture
    def counts(self, monkeypatch):
        calls = {"lu": 0, "solve": 0}
        lu, solve = mtl5.lu, mtl5.solve

        def counted_lu(*a, **k):
            calls["lu"] += 1
            return lu(*a, **k)

        def counted_solve(*a, **k):
            calls["solve"] += 1
            return solve(*a, **k)

        monkeypatch.setattr(mtl5, "lu", counted_lu)
        monkeypatch.setattr(mtl5, "solve", counted_solve)
        return calls

    @pytest.mark.parametrize(
        "call",
        [
            lambda: P.solution_error(_A, _x + 1e-9, _b),
            lambda: P.forward_error(_A, _x + 1e-9, _b),
            lambda: P.forward_error(_A, _x + 1e-9, _b, norm="inf"),
            lambda: P.forward_error(_A, _x + 1e-9, _b, norm="componentwise"),
        ],
        ids=["solution_error", "forward_error-2", "forward_error-inf", "componentwise"],
    )
    def test_once(self, counts, call):
        call()
        assert counts == {"lu": 1, "solve": 0}

    def test_once_at_both_scales(self, counts):
        """x = -1e308 for x* = 1e308: the error 2e308 overflows at x's own
        scale, so the componentwise norm tries the shared scale too."""
        A = np.eye(2)
        x = np.array([-1e308, 1.0])
        b = np.array([1e308, 1.0])
        assert P.forward_error(A, x, b, norm="componentwise") == 2.0
        assert counts == {"lu": 1, "solve": 0}

    def test_the_results_are_unchanged(self):
        """Same quad-double LU, so the same bits as mtl5.solve gave."""
        rng = np.random.default_rng(320)
        A = rng.standard_normal((8, 8))
        x = rng.standard_normal(8)
        b = A @ x
        xc = np.linalg.solve(A, b)
        As, xs, bs, t = P._scaled_system(A, xc, b)
        Aq = mtl5.convert(As, "qd_cascade")
        n = len(b)
        M = mtl5.convert(np.hstack([np.eye(n), -As]), "qd_cascade")
        r = mtl5.matvec(M, mtl5.convert(np.concatenate([bs, xs]), "qd_cascade"))
        want = np.ldexp(np.asarray(mtl5.solve(Aq, r).to_numpy(), dtype=np.float64), t)
        np.testing.assert_array_equal(P.solution_error(A, xc, b), want)


class TestMore320:
    @pytest.mark.parametrize("layout", ["C", "F"])
    def test_the_input_is_not_written(self, layout):
        """The C-contiguous float64 array is the one mtl5.matrix views without
        a copy; the old test used a Fortran array, which _matrix copies."""
        S, G = _layouts(_SYM)[layout], _layouts(_GEN)[layout]
        before_S, before_G = S.copy(), G.copy()
        P.henrici_departure(G)
        P.eigenvalue_condition_numbers(G)
        P.inertia(S)
        P.ldlt_inertia(S)
        P.ldlt_inertia(S, "posit32")
        P.componentwise_cond(G)
        P.growth_factor(G)
        np.testing.assert_array_equal(S, before_S)
        np.testing.assert_array_equal(G, before_G)

    @pytest.mark.parametrize("layout", list(_layouts(_GEN)))
    def test_matrix_takes_every_layout(self, layout):
        """The plots copy through astype(np.float64) before _matrix, so their
        strided and read-only cases never reached it (#320)."""
        a = _layouts(_GEN)[layout]
        np.testing.assert_array_equal(P._matrix(a).to_numpy(), _GEN)

    def test_field_of_values_of_a_complex_matrix(self):
        """W(diag(i, -i)) is the segment [-i, i] (only real A were tested)."""
        pts = P.field_of_values(np.diag([1j, -1j]), 16)
        np.testing.assert_allclose(pts.real, 0.0, atol=1e-15)
        assert pts.imag.min() == pytest.approx(-1.0) and pts.imag.max() == pytest.approx(1.0)

    @pytest.mark.parametrize("tol", [-1.0, float("nan")])
    def test_eigenvalue_condition_numbers_refuses_a_bad_tol(self, tol):
        with pytest.raises(ValueError, match="tol must be >= 0"):
            P.eigenvalue_condition_numbers(_GEN, tol=tol)

    def test_eigenvalue_condition_numbers_takes_a_tol(self):
        w, s = P.eigenvalue_condition_numbers(_GEN, tol=1e-6)
        w0, s0 = P.eigenvalue_condition_numbers(_GEN)
        np.testing.assert_allclose(np.sort_complex(w), np.sort_complex(w0), atol=1e-5)

    def test_eigenvalue_condition_numbers_needs_a_square_matrix(self):
        with pytest.raises(ValueError, match="A must be square"):
            P.eigenvalue_condition_numbers(np.ones((2, 3)))
