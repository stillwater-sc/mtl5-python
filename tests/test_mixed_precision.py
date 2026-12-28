"""Mixed precision: convert(), accumulator policies, and iterative refinement.

The point of these tests is not just "does it run" — it is that choosing a wider
accumulator measurably improves accuracy, and that the quire is exact.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import mtl5


def exact_sum_of_squares(a) -> float:
    """The correctly-rounded float64 value of ``sum(a[i]**2)``.

    The obvious reference, ``np.dot(a, a)``, is *not* exact — it is itself a
    sequential float64 accumulation carrying its own rounding error. That makes
    it useless for ranking accumulators that are more accurate than float64:
    the ``f64`` accumulator reproduces it bit for bit and scores a perfect 0,
    while the exact quire differs from it and therefore scores *worse*. Tests
    built on it rank accumulators by agreement with float64 rather than by
    accuracy, and penalise the quire for being right.

    ``math.fsum`` is correctly rounded regardless of summation order, so it is
    the true value to within one rounding, and the quire reproduces it exactly.
    ``np.longdouble`` is not a portable substitute: it is 80-bit only on x86
    Linux, and plain float64 on Windows and macOS/arm64, where it would
    silently reintroduce the same defect.

    See https://github.com/stillwater-sc/mtl5-python/issues/62.
    """
    return math.fsum(float(x) * float(x) for x in a)


QUIRE_DTYPES = [
    "fp8",
    "fp16",
    "posit8",
    "posit16",
    "posit32",
    "posit64",
    "fixpnt8",
    "fixpnt16",
    "lns16",
    "lns32",
]


def _wrap32(x: int) -> int:
    """Reduce an exact integer to what an int32 accumulator holds.

    Two's-complement wrapping is MTL5's documented contract for integer lanes,
    and it is what makes an integer reduction bit-identical across lane counts,
    backends and thread partitions. Tests assert against this rather than
    against "no overflow", so they stay true in the regime these operand widths
    actually run in.
    """
    return ((x + 2**31) % 2**32) - 2**31


class TestConvert:
    def test_dtypes_listed(self):
        d = mtl5.dtypes()
        assert "posit16" in d and "f32" in d and "lns32" in d

    def test_roundtrip_shape_and_dtype(self):
        x = np.linspace(-2.0, 2.0, 32)
        for dt in mtl5.dtypes():
            v = mtl5.convert(x, dt)
            assert v.dtype == dt
            assert len(v) == 32
            assert v.to_numpy().shape == (32,)

    def test_matrix_convert(self):
        A = np.arange(12, dtype=np.float64).reshape(3, 4)
        M = mtl5.convert(A, "posit32")
        assert M.shape == (3, 4)
        npt = M.to_numpy()
        assert npt.shape == (3, 4)
        # posit32 has ~28 bits of significand near 1; small integers are exact.
        np.testing.assert_allclose(npt, A, rtol=0, atol=0)

    def test_native_convert_yields_view_classes(self):
        x = np.linspace(0.0, 1.0, 8)
        assert isinstance(mtl5.convert(x, "f64"), mtl5.DenseVector_f64)
        assert isinstance(mtl5.convert(x, "f32"), mtl5.DenseVector_f32)

    def test_quantization_actually_loses_information(self):
        """A narrow type must round — otherwise convert() is not doing its job."""
        x = np.array([1.0 + 2.0**-12])
        assert mtl5.convert(x, "fp8").to_numpy()[0] != x[0]
        assert mtl5.convert(x, "posit64").to_numpy()[0] == x[0]

    def test_unknown_dtype(self):
        with pytest.raises(ValueError, match="unknown dtype"):
            mtl5.convert(np.zeros(3), "bfloat16")

    @pytest.mark.parametrize("dtype", ["fixpnt8", "fixpnt16"])
    @pytest.mark.parametrize("shape", [(3,), (1, 3)])
    def test_nan_into_fixpnt_is_refused(self, dtype, shape):
        """#225: fixpnt has no NaN, and Universal stored one as 0."""
        x = np.array([1.0, np.nan, 2.0]).reshape(shape)
        with pytest.raises(ValueError, match=f"{dtype} has no NaN"):
            mtl5.convert(x, dtype)

    @pytest.mark.parametrize(
        "dtype, lo, hi", [("fixpnt8", -8.0, 7.9375), ("fixpnt16", -128.0, 127.99609375)]
    )
    def test_fixpnt_saturates_past_its_range(self, dtype, lo, hi):
        x = np.array([np.inf, -np.inf, 1e6, -1e6, hi, lo])
        np.testing.assert_array_equal(mtl5.convert(x, dtype).to_numpy(), [hi, lo, hi, lo, hi, lo])

    def test_nan_survives_into_a_format_that_has_one(self):
        for dtype in ("f32", "posit16", "lns32", "dd_cascade"):
            assert np.isnan(mtl5.convert(np.array([np.nan]), dtype).to_numpy()[0]), dtype

    @pytest.mark.parametrize("dtype", ["posit16", "fixpnt8", "f64"])
    def test_empty_input(self, dtype):
        assert mtl5.convert(np.zeros(0), dtype).to_numpy().shape == (0,)
        assert mtl5.convert(np.zeros((0, 3)), dtype).to_numpy().shape == (0, 3)

    @pytest.mark.parametrize("dtype", ["posit16", "fixpnt16", "f64"])
    def test_non_contiguous_input_is_read_in_order(self, dtype):
        a = np.arange(12.0).reshape(3, 4)
        for view in (a[:, ::2], a.T, a[::2], np.arange(10.0)[::3]):
            assert not view.flags.c_contiguous
            np.testing.assert_array_equal(mtl5.convert(view, dtype).to_numpy(), view)


class TestAccumulatorPolicy:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(0)
        return rng.standard_normal(4000)

    def test_accumulators_advertised(self):
        for dt in QUIRE_DTYPES + ["f32", "f64"]:
            assert "quire" in mtl5.mixed.accumulators(dt)
        for dt in ("takum32", "dd_cascade"):
            assert "quire" not in mtl5.mixed.accumulators(dt)

    def test_quire_is_exact_for_posit(self, data):
        """The headline claim: an exact dot product, not merely a better one.

        Asserted as exact equality. A tolerance here would be the weaker claim,
        and would hide the reference being only as good as float64.
        """
        v = mtl5.convert(data, "posit16")
        rounded = v.to_numpy()  # the posit16 values, as float64
        exact = exact_sum_of_squares(rounded)
        got = mtl5.mixed.dot(v, v, accumulator="quire")
        assert got == exact

    def test_wider_accumulator_is_monotonically_better(self, data):
        v = mtl5.convert(data, "posit16")
        rounded = v.to_numpy()
        exact = exact_sum_of_squares(rounded)

        def relerr(acc):
            return abs(mtl5.mixed.dot(v, v, accumulator=acc) - exact) / abs(exact)

        in_precision = relerr(None)
        f32 = relerr("f32")
        f64 = relerr("f64")
        quire = relerr("quire")

        # Accumulating 4000 posit16 products in posit16 is catastrophic; each
        # widening step must strictly improve on it.
        assert in_precision > 1e-3, "expected in-precision accumulation to be poor"
        assert f32 < in_precision
        assert f64 < f32
        # The quire is exact, so it does not merely tie float64 -- it hits the
        # true value. Stated as == 0.0 rather than <= f64 because that is the
        # actual property; <= f64 follows from it and would also be satisfied
        # by a quire that was merely no worse.
        assert quire <= f64
        assert quire == 0.0, f"the quire should be exact, got {quire}"

    def test_fma_accumulator_available(self, data):
        v = mtl5.convert(data, "posit16")
        rounded = v.to_numpy()
        exact = float(np.dot(rounded, rounded))
        got = mtl5.mixed.dot(v, v, accumulator="fma")
        assert abs(got - exact) / abs(exact) < 1e-12

    def test_result_element_rounds_back(self, data):
        """result='element' rounds the accumulator out to the element type."""
        v = mtl5.convert(data[:64], "posit8")
        wide = mtl5.mixed.dot(v, v, accumulator="quire", result="f64")
        narrow = mtl5.mixed.dot(v, v, accumulator="quire", result="element")
        # posit8 near this magnitude is coarse, so the round-back must show.
        assert narrow != wide
        assert mtl5.convert(np.array([narrow]), "posit8").to_numpy()[0] == narrow

    def test_native_float_accumulates_in_double(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal(10000).astype(np.float32)
        v = mtl5.convert(x.astype(np.float64), "f32")
        exact = float(np.dot(x.astype(np.float64), x.astype(np.float64)))
        wide = mtl5.mixed.dot(v, v, accumulator="f64")
        assert abs(wide - exact) / abs(exact) < 1e-14

    def test_quire_rejected_where_unavailable(self):
        v = mtl5.convert(np.ones(4), "takum32")
        with pytest.raises(ValueError, match="not available for dtype"):
            mtl5.mixed.dot(v, v, accumulator="quire")

    def test_unknown_accumulator(self):
        v = mtl5.convert(np.ones(4), "posit16")
        with pytest.raises(ValueError, match="unknown accumulator"):
            mtl5.mixed.dot(v, v, accumulator="float128")

    def test_length_mismatch(self):
        a = mtl5.convert(np.ones(4), "posit16")
        b = mtl5.convert(np.ones(5), "posit16")
        with pytest.raises(ValueError, match="same length"):
            mtl5.mixed.dot(a, b, accumulator="f64")


def exact_dot(a, b) -> Fraction:
    """The exact value of ``sum(a[i] * b[i])`` over binary floating-point data.

    ``math.fsum`` is not enough here: for float64 operands each product is
    already rounded before fsum sees it. Fractions carry every product exactly.
    """
    return sum((Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a, b)), Fraction(0))


def round_to_float32(q: Fraction) -> float:
    """Round an exact value to the nearest float32, ties to even.

    ``np.float32(float(q))`` rounds twice, through float64 first, and can land
    one ulp off on a tie. The correctly rounded float32 is within one ulp of
    that double-rounded one, so pick it from the three candidates by exact
    distance.
    """
    f = np.float32(float(q))
    candidates = [np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))]

    def key(c):
        return (abs(Fraction(float(c)) - q), int(np.array(c).view(np.uint32)) & 1)

    return float(min(candidates, key=key))


class TestNativeQuire:
    """accumulator='quire' on float32 and float64 (Universal 5.8.0, universal#1703).

    The claim is not "more accurate than float64" but "correctly rounded": the
    exact dot product, rounded once to nearest, ties to even. Every assertion is
    an equality against a Fraction-exact reference.
    """

    NP = {"f32": np.float32, "f64": np.float64}

    def _operands(self, dtype, n=2000, seed=11):
        rng = np.random.default_rng(seed)
        a = rng.standard_normal(n).astype(self.NP[dtype])
        b = rng.standard_normal(n).astype(self.NP[dtype])
        return a, b

    @pytest.mark.parametrize("dtype", ["f32", "f64"])
    def test_advertised(self, dtype):
        assert "quire" in mtl5.mixed.accumulators(dtype)

    @pytest.mark.parametrize("dtype", ["f32", "f64"])
    def test_dot_is_correctly_rounded(self, dtype):
        a, b = self._operands(dtype)
        va = mtl5.convert(a.astype(np.float64), dtype)
        vb = mtl5.convert(b.astype(np.float64), dtype)
        expected = float(exact_dot(a, b))
        assert mtl5.mixed.dot(va, vb, accumulator="quire") == expected
        # The ndarray overload takes the same path.
        assert mtl5.mixed.dot(a, b, accumulator="quire") == expected

    def test_float32_result_element_is_a_correctly_rounded_float32(self):
        a, b = self._operands("f32")
        got = mtl5.mixed.dot(a, b, accumulator="quire", result="element")
        assert got == round_to_float32(exact_dot(a, b))

    def test_float64_result_element_matches_f64(self):
        a, b = self._operands("f64")
        assert mtl5.mixed.dot(a, b, accumulator="quire", result="element") == mtl5.mixed.dot(
            a, b, accumulator="quire"
        )

    def test_cancellation_is_exact(self):
        """1e16 + 1 rounds to 1e16 in float64; the quire keeps the 1."""
        a = np.array([1e16, 1.0, -1e16])
        b = np.ones(3)
        assert mtl5.mixed.dot(a, b, accumulator="quire") == 1.0

    def test_intermediate_overflow_is_not_an_overflow(self):
        """max * 2 overflows float64, but the quire holds it, so the exact sum
        2 max - 2 max is 0 rather than inf - inf = nan."""
        big = np.finfo(np.float64).max
        a = np.array([big, big])
        b = np.array([2.0, -2.0])
        assert mtl5.mixed.dot(a, b, accumulator="quire") == 0.0

    @pytest.mark.parametrize("dtype", ["f32", "f64"])
    def test_zero_times_inf_is_nan(self, dtype):
        a = np.array([0.0, 1.0], dtype=self.NP[dtype])
        b = np.array([np.inf, 1.0], dtype=self.NP[dtype])
        assert math.isnan(mtl5.mixed.dot(a, b, accumulator="quire"))

    @pytest.mark.parametrize("dtype", ["f32", "f64"])
    def test_norm_is_the_root_of_the_correctly_rounded_sum(self, dtype):
        a, _ = self._operands(dtype)
        v = mtl5.convert(a.astype(np.float64), dtype)
        expected = math.sqrt(float(exact_dot(a, a)))
        assert mtl5.mixed.norm(v, 2, accumulator="quire") == expected

    @pytest.mark.parametrize("dtype", ["f32", "f64"])
    def test_frobenius_norm(self, dtype):
        rng = np.random.default_rng(12)
        A = rng.standard_normal((30, 40)).astype(self.NP[dtype])
        M = mtl5.convert(A.astype(np.float64), dtype)
        flat = A.ravel()
        expected = math.sqrt(float(exact_dot(flat, flat)))
        assert mtl5.mixed.frobenius_norm(M, accumulator="quire") == expected


class TestAccumulatedNorms:
    """`norm(ord=2)` and `frobenius_norm` go through
    `mtl::two_norm<Acc, double>` / `mtl::frobenius_norm<Acc, double>`.

    Until stillwater-sc/mtl5#379 added the `Result` parameter they could not:
    `two_norm<Acc>` rounded back to the element type, so every accumulator
    returned the same number and `accumulator=` was unobservable. The ordering
    test below is the one that could not be written then — it would have passed
    trivially while asserting nothing.
    """

    def test_a_wider_accumulator_is_strictly_better(self):
        """posit16 elements, where the accumulator has room to matter. Measured
        against the exact norm of the same posit16 data, so the only error is
        the accumulation.

        The reference was ``np.longdouble``, which is 80-bit only on x86 Linux
        and plain float64 on Windows and macOS/arm64 -- so on two of the three
        CI platforms the ``err["quire"] == 0.0`` assertion below was being made
        against a float64 reference and passing on luck. ``math.fsum`` is
        correctly rounded everywhere.
        """
        rng = np.random.default_rng(0)
        v = mtl5.convert(rng.standard_normal(4000), "posit16")
        exact = math.sqrt(exact_sum_of_squares(v.to_numpy()))

        err = {
            acc: abs(mtl5.mixed.norm(v, 2, accumulator=acc) - exact) / exact
            for acc in ("f32", "f64", "quire")
        }
        assert err["f64"] < err["f32"], err
        assert err["quire"] <= err["f64"], err
        assert err["quire"] == 0.0, f"the quire should be exact, got {err['quire']}"

    def test_the_accumulator_beats_no_accumulator(self):
        """Without one, the sum is carried in posit16 and loses badly."""
        rng = np.random.default_rng(0)
        v = mtl5.convert(rng.standard_normal(4000), "posit16")
        none = mtl5.mixed.norm(v, 2)
        wide = mtl5.mixed.norm(v, 2, accumulator="quire")
        assert abs(none - wide) / wide > 1e-2, (none, wide)

    def test_norm_matches_numpy_with_wide_accumulator(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal(3000)
        v = mtl5.convert(x, "posit32")
        exact = float(np.linalg.norm(v.to_numpy()))
        for acc in ("f64", "fma", "quire"):
            got = mtl5.mixed.norm(v, 2, accumulator=acc)
            assert got == pytest.approx(exact, rel=1e-12)

    def test_frobenius_norm(self):
        rng = np.random.default_rng(6)
        A = rng.standard_normal((40, 50))
        M = mtl5.convert(A, "posit32")
        exact = float(np.linalg.norm(M.to_numpy(), "fro"))
        assert mtl5.mixed.frobenius_norm(M, accumulator="quire") == pytest.approx(exact, rel=1e-12)

    def test_non_euclidean_ord_rejected(self):
        v = mtl5.convert(np.ones(4), "posit16")
        with pytest.raises(ValueError, match="only ord=2"):
            mtl5.mixed.norm(v, 1, accumulator="f64")


class TestMixedMatmul:
    def test_accumulator_improves_matmul(self):
        rng = np.random.default_rng(7)
        n = 60
        A = rng.standard_normal((n, n))
        Am = mtl5.convert(A, "posit16")
        Ar = Am.to_numpy()
        exact = Ar @ Ar

        def relerr(acc):
            got = mtl5.mixed.matmul(Am, Am, accumulator=acc).to_numpy()
            return np.linalg.norm(got - exact) / np.linalg.norm(exact)

        assert relerr("f64") < relerr(None)
        assert relerr("quire") <= relerr("f64")

    def test_matvec_accumulator(self):
        rng = np.random.default_rng(8)
        n = 80
        A = rng.standard_normal((n, n))
        x = rng.standard_normal(n)
        Am, xm = mtl5.convert(A, "posit16"), mtl5.convert(x, "posit16")
        exact = Am.to_numpy() @ xm.to_numpy()
        got = mtl5.mixed.matvec(Am, xm, accumulator="quire").to_numpy()
        # The products are exact in the quire; only the final store rounds.
        assert np.linalg.norm(got - exact) / np.linalg.norm(exact) < 1e-2

    def test_shape_checks(self):
        A = mtl5.convert(np.ones((2, 3)), "posit16")
        B = mtl5.convert(np.ones((2, 3)), "posit16")
        with pytest.raises(ValueError, match="A.num_cols"):
            mtl5.mixed.matmul(A, B, accumulator="f64")


class TestLuIterativeRefine:
    @pytest.fixture
    def system(self):
        rng = np.random.default_rng(3)
        n = 100
        A = rng.standard_normal((n, n)) + n * np.eye(n)
        x = rng.standard_normal(n)
        return A, x, A @ x

    def test_low_precision_factor_reaches_high_accuracy(self, system):
        A, xt, b = system
        x, info = mtl5.mixed.lu_iterative_refine(
            A, b, working="posit16", max_iter=30, rel_tol=1e-14
        )
        assert info["converged"]
        assert info["iters"] > 0, "a posit16 factor must need correction steps"
        err = np.linalg.norm(x - xt) / np.linalg.norm(xt)
        assert err < 1e-12, f"refinement did not recover accuracy: {err:.2e}"

    def test_f64_working_needs_no_refinement(self, system):
        A, xt, b = system
        x, info = mtl5.mixed.lu_iterative_refine(A, b, working="f64", max_iter=30, rel_tol=1e-14)
        assert info["iters"] == 0
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-12

    def test_result_is_the_best_iterate(self, system):
        """An over-long max_iter must never degrade the answer."""
        A, xt, b = system
        short, _ = mtl5.mixed.lu_iterative_refine(A, b, working="fp16", max_iter=5)
        long, _ = mtl5.mixed.lu_iterative_refine(A, b, working="fp16", max_iter=200)
        e_short = np.linalg.norm(short - xt)
        e_long = np.linalg.norm(long - xt)
        assert e_long <= e_short * (1 + 1e-9)

    def test_scaled_variant_runs(self, system):
        A, xt, b = system
        x, _ = mtl5.mixed.lu_iterative_refine(
            A, b, working="posit16", max_iter=30, rel_tol=1e-14, scaled=True
        )
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-10

    def test_unknown_working_precision(self, system):
        A, _, b = system
        with pytest.raises(ValueError, match="unknown working precision"):
            mtl5.mixed.lu_iterative_refine(A, b, working="bfloat16")

    def test_shape_validation(self):
        with pytest.raises(ValueError, match="must be square"):
            mtl5.mixed.lu_iterative_refine(np.ones((2, 3)), np.ones(2), working="f64")
        with pytest.raises(ValueError, match="len\\(b\\)"):
            mtl5.mixed.lu_iterative_refine(np.eye(3), np.ones(2), working="f64")


class TestLuIterativeRefineDefaults:
    """#223: rel_tol defaulted to 0, which MTL5 reads as "no test", so every
    solve reported converged=False, a solved system and a diverged one alike.
    The default now refines until the result stops improving and reports
    converged when the normwise backward error is at most float64 eps."""

    EPS = np.finfo(np.float64).eps

    @pytest.fixture
    def system(self):
        rng = np.random.default_rng(0)
        n = 50
        A = rng.standard_normal((n, n))  # cond ~ 2e2: ||r||/||b|| stalls above eps
        b = rng.standard_normal(n)
        return A, b

    @pytest.mark.parametrize("working", ["f64", "f32", "cfloat32", "takum32", "dd_cascade"])
    def test_a_solved_system_reports_converged(self, system, working):
        A, b = system
        x, info = mtl5.mixed.lu_iterative_refine(A, b, working)
        assert info["converged"], info
        assert info["backward_error"] <= self.EPS
        assert info["backward_error"] == pytest.approx(mtl5.mixed.backward_error(A, x, b), abs=0)
        # The case a rel_tol of eps on ||r||/||b|| would have called a failure.
        assert info["rel_residual"] > self.EPS

    def test_an_unconverged_refinement_reports_false(self, system):
        A, b = system
        _, info = mtl5.mixed.lu_iterative_refine(A, b, "fp16", max_iter=1)
        assert not info["converged"]
        assert info["backward_error"] > self.EPS

    def test_explicit_zero_means_the_default(self, system):
        A, b = system
        _, default = mtl5.mixed.lu_iterative_refine(A, b, "f32")
        _, zero = mtl5.mixed.lu_iterative_refine(A, b, "f32", rel_tol=0.0)
        assert zero == default

    def test_a_positive_rel_tol_keeps_mtl5_semantics(self, system):
        A, b = system
        _, info = mtl5.mixed.lu_iterative_refine(A, b, "f32", rel_tol=1e-6)
        assert info["converged"] and info["rel_residual"] <= 1e-6
        _, info = mtl5.mixed.lu_iterative_refine(A, b, "f32", rel_tol=self.EPS)
        assert not info["converged"], "||r||/||b|| cannot reach eps here"

    @pytest.mark.parametrize("bad", [-1e-3, float("nan")])
    def test_bad_rel_tol(self, system, bad):
        A, b = system
        with pytest.raises(ValueError, match="rel_tol"):
            mtl5.mixed.lu_iterative_refine(A, b, "f64", rel_tol=bad)


class TestLuIterativeRefineWorkingTypes:
    """#223: cfloat32, takum16/32 and the cascades are in mtl5.dtypes() but
    were refused as working precisions."""

    def test_every_dtype_is_a_working_precision(self):
        rng = np.random.default_rng(5)
        n = 12
        A = rng.standard_normal((n, n)) + n * np.eye(n)
        xt = rng.standard_normal(n)
        b = A @ xt
        for w in mtl5.dtypes():
            if w == "fp8":  # e2m5: the diagonal (about 12) overflows it
                continue
            x, info = mtl5.mixed.lu_iterative_refine(A, b, w, scaled=True, max_iter=60)
            assert np.all(np.isfinite(x)), w
            if w != "fixpnt8":  # 4 fraction bits: too coarse to refine to double
                err = np.linalg.norm(x - xt) / np.linalg.norm(xt)
                assert err < 1e-10, f"{w}: forward error {err:.1e}"
                assert info["converged"], w

    def test_an_overflowing_working_type_raises(self):
        """fp8 overflowed without a NaN pivot and returned an all-NaN x with
        no error."""
        rng = np.random.default_rng(5)
        A = rng.standard_normal((12, 12)) + 12 * np.eye(12)
        b = A @ rng.standard_normal(12)
        with pytest.raises(RuntimeError, match="'fp8' working precision overflowed"):
            mtl5.mixed.lu_iterative_refine(A, b, "fp8")

    def test_an_underflowing_working_type_reports_not_converged(self):
        """The other way fp8 fails: x underflows to 0. That is finite, so it is
        returned, and backward_error 1 says it is no solution."""
        rng = np.random.default_rng(5)
        A = rng.standard_normal((12, 12)) + 12 * np.eye(12)
        _, info = mtl5.mixed.lu_iterative_refine(A, np.ones(12), "fp8")
        assert not info["converged"]
        assert info["backward_error"] == pytest.approx(1.0)

    def test_unknown_names_the_valid_ones(self):
        with pytest.raises(ValueError, match="takum32.*dd_cascade"):
            mtl5.mixed.lu_iterative_refine(np.eye(2), np.ones(2), "bfloat16")


class TestLuIterativeRefineEdges:
    def test_singular(self):
        with pytest.raises(RuntimeError, match="zero or NaN pivot"):
            mtl5.mixed.lu_iterative_refine(np.zeros((3, 3)), np.ones(3), "f64")

    @pytest.mark.parametrize("where", ["A", "b"])
    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_non_finite_input_is_refused(self, where, value):
        """It used to return an all-NaN x with rel_residual 0.0."""
        A, b = np.eye(3), np.ones(3)
        (A if where == "A" else b)[1] = value
        with pytest.raises(ValueError, match="must be finite"):
            mtl5.mixed.lu_iterative_refine(A, b, "f64")

    def test_max_iter_zero_returns_the_initial_solve(self):
        A = 2.0 * np.eye(3)
        x, info = mtl5.mixed.lu_iterative_refine(A, np.ones(3), "f64", max_iter=0)
        assert info["iters"] == 0
        np.testing.assert_allclose(x, 0.5)
        assert info["converged"]

    def test_empty_system(self):
        x, info = mtl5.mixed.lu_iterative_refine(np.zeros((0, 0)), np.zeros(0), "f64")
        assert x.shape == (0,)
        assert info["converged"] and info["backward_error"] == 0.0

    def test_patience(self):
        with pytest.raises(ValueError, match="patience"):
            mtl5.mixed.lu_iterative_refine(np.eye(2), np.ones(2), "f64", patience=0)
        rng = np.random.default_rng(6)
        A = rng.standard_normal((30, 30))
        b = rng.standard_normal(30)
        _, short = mtl5.mixed.lu_iterative_refine(A, b, "f64", patience=1, max_iter=50)
        _, long = mtl5.mixed.lu_iterative_refine(A, b, "f64", patience=5, max_iter=50)
        assert short["iters"] < long["iters"]


class TestBackwardError:
    def test_shape_errors(self):
        with pytest.raises(ValueError, match="must be square"):
            mtl5.mixed.backward_error(np.ones((2, 3)), np.ones(3), np.ones(2))
        with pytest.raises(ValueError, match="len\\(x\\)/len\\(b\\)"):
            mtl5.mixed.backward_error(np.eye(3), np.ones(2), np.ones(3))

    def test_zero_denominator(self):
        """A, x and b all zero: the residual norm, 0, not 0/0."""
        assert mtl5.mixed.backward_error(np.zeros((2, 2)), np.zeros(2), np.zeros(2)) == 0.0

    def test_an_overflowing_denominator_is_not_zero(self):
        """||A|| ||x|| + ||b|| overflows here (||A||inf = 2e308), and the
        ratio rnorm / inf read as 0, a perfect solution. The true value is
        1e300 / (2e308 + 1e300), about 5e-9."""
        A = np.array([[1e308, -1e308], [0.0, 1.0]])
        x = np.ones(2)
        b = np.array([1e300, 1.0])
        got = mtl5.mixed.backward_error(A, x, b)
        assert got == pytest.approx(1 / (2e8 + 1), rel=1e-12, abs=0)  # 1e300 / (2e308 + 1e300)

    def test_an_underflowing_product_is_not_zero(self):
        """A x and ||A|| ||x|| both underflow to 0 unscaled, and 0 / 0 read
        as 0. With b = 0 the residual is A x itself: backward error 1."""
        tiny = 2.0**-600
        assert mtl5.mixed.backward_error(
            np.array([[tiny]]), np.array([tiny]), np.zeros(1)
        ) == pytest.approx(1.0)

    def test_b_survives_when_the_scale_factors_would_cancel(self):
        """A = [[a, -a], [a, -a]], a = 2^536, x = [2^537, 2^537]: A x = 0
        and ||A|| ||x|| = 2^1074 overflows, while b = 2^1023 is finite. A
        combined scale 2^-536 * 2^-537 rounds to 0 and would drop b. The
        value is 2^1023 / (2^1074 + 2^1023) = 1 / (2^51 + 1)."""
        a = 2.0**536
        A = np.array([[a, -a], [a, -a]])
        x = np.full(2, 2.0**537)
        b = np.full(2, 2.0**1023)
        got = mtl5.mixed.backward_error(A, x, b)
        assert got == pytest.approx(1 / (2.0**51 + 1), rel=1e-12, abs=0)

    @pytest.mark.parametrize(
        "A, x, b, expected",
        [
            (np.zeros((2, 2)), np.ones(2), np.ones(2), 1.0),  # r = b, denominator ||b||
            (np.eye(2), np.zeros(2), np.full(2, 1e-300), 1.0),
            (np.zeros((2, 2)), np.full(2, 1e300), np.full(2, 1e-300), 1.0),
        ],
    )
    def test_degenerate_scales(self, A, x, b, expected):
        assert mtl5.mixed.backward_error(A, x, b) == pytest.approx(expected)

    def test_scaling_does_not_change_an_ordinary_result(self):
        rng = np.random.default_rng(8)
        A = rng.standard_normal((20, 20))
        x = rng.standard_normal(20)
        b = rng.standard_normal(20)
        ref = np.max(np.abs(b - A @ x)) / (
            np.max(np.abs(A).sum(axis=1)) * np.max(np.abs(x)) + np.max(np.abs(b))
        )
        assert mtl5.mixed.backward_error(A, x, b) == pytest.approx(ref, rel=1e-12, abs=0)

    @pytest.mark.parametrize("which", [0, 1, 2])
    def test_non_finite_input_gives_nan(self, which):
        """MTL5 takes the norms with std::max, which drops a NaN and used to
        report 0 for an all-NaN x."""
        args = [np.eye(2), np.ones(2), np.ones(2)]
        args[which] = args[which].copy()
        args[which].flat[0] = np.nan
        assert np.isnan(mtl5.mixed.backward_error(*args))

    def test_exact_solution_has_tiny_backward_error(self):
        rng = np.random.default_rng(4)
        n = 50
        A = rng.standard_normal((n, n)) + n * np.eye(n)
        b = rng.standard_normal(n)
        x = np.linalg.solve(A, b)
        assert mtl5.mixed.backward_error(A, x, b) < 1e-14

    def test_zero_vector_has_backward_error_one(self):
        A = np.eye(4)
        b = np.ones(4)
        assert mtl5.mixed.backward_error(A, np.zeros(4), b) == pytest.approx(1.0)


class TestSparseIterativeRefine:
    @pytest.fixture
    def spd_system(self):
        sp = pytest.importorskip("scipy.sparse")
        rng = np.random.default_rng(0)
        n = 300
        off = -np.ones(n - 1)
        A = sp.diags([off, 4.0 * np.ones(n), off], [-1, 0, 1], format="csr")
        x = rng.standard_normal(n)
        return A, x, A @ x

    def test_refines_through_ic0(self, spd_system):
        import mtl5.sparse as ms

        A, xt, b = spd_system
        Am = ms.from_scipy(A)
        M = mtl5._core.IC0_f64(Am)
        x, info = mtl5.mixed.iterative_refine(Am, M, b, max_iter=100, rel_tol=1e-12)
        assert info["converged"]
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-10

    def test_default_reports_converged_by_backward_error(self, spd_system):
        """#223: the same default as the dense refinement."""
        import mtl5.sparse as ms

        A, _, b = spd_system
        Am = ms.from_scipy(A)
        x, info = mtl5.mixed.iterative_refine(Am, mtl5._core.IC0_f64(Am), b, max_iter=200)
        assert info["converged"], info
        assert info["backward_error"] <= np.finfo(np.float64).eps
        dense_bwd = mtl5.mixed.backward_error(A.toarray(), x, b)
        assert info["backward_error"] == pytest.approx(dense_bwd, rel=1e-12, abs=0)

    def test_too_few_iterations_report_false(self):
        sp = pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        # IC(0) of a tridiagonal matrix is its exact Cholesky factor, which
        # needs no refinement; a 2-D Laplacian's is incomplete.
        k = 12
        T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(k, k))
        A = (sp.kron(sp.eye(k), T) + sp.kron(T, sp.eye(k))).tocsr()
        b = np.ones(k * k)
        Am = ms.from_scipy(A)
        _, info = mtl5.mixed.iterative_refine(Am, mtl5._core.IC0_f64(Am), b, max_iter=1)
        assert not info["converged"]
        assert info["backward_error"] > np.finfo(np.float64).eps

    def test_scaled(self, spd_system):
        import mtl5.sparse as ms

        A, xt, b = spd_system
        Am = ms.from_scipy(A)
        x, info = mtl5.mixed.iterative_refine(
            Am, mtl5._core.ILU0_f64(Am), b, max_iter=200, scaled=True
        )
        assert info["converged"]
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-10

    def test_non_square_a(self):
        sp = pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        M = mtl5._core.ILU0_f64(ms.from_scipy(sp.eye(3, format="csr")))
        with pytest.raises(ValueError, match="must be square"):
            mtl5.mixed.iterative_refine(
                ms.from_scipy(sp.csr_matrix(np.ones((3, 4)))), M, np.ones(3)
            )

    @pytest.mark.parametrize("where", ["A", "b"])
    def test_non_finite_input_is_refused(self, spd_system, where):
        import mtl5.sparse as ms

        A, _, b = spd_system
        A, b = A.copy(), b.copy()
        M = mtl5._core.IC0_f64(ms.from_scipy(A))
        if where == "A":
            A.data[0] = np.nan
        else:
            b[0] = np.inf
        with pytest.raises(ValueError, match="must be finite"):
            mtl5.mixed.iterative_refine(ms.from_scipy(A), M, b)

    def test_size_mismatch_rejected(self, spd_system):
        import mtl5.sparse as ms

        A, _, _ = spd_system
        Am = ms.from_scipy(A)
        M = mtl5._core.IC0_f64(Am)
        with pytest.raises(ValueError, match="len\\(b\\)"):
            mtl5.mixed.iterative_refine(Am, M, np.ones(5))


class TestFormerlyBrokenUpstream:
    """Regressions for MTL5 defects this binding work found and upstream fixed.

    Each was a case the upstream tests did not reach, so they are kept here as
    well: an ILU(0) that never got checked against a known solve, and the IC(0)
    control that always got it right.
    """

    def _diagonal_system(self):
        sp = pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        d = np.array([4.0, 2.0, 8.0])
        return ms.from_scipy(sp.diags([d], [0], format="csr")), d, np.ones(3)

    def test_ilu0_solve_is_exact_on_a_diagonal_matrix(self):
        """stillwater-sc/mtl5#323: the back substitution used to count the
        diagonal twice, returning (b - d*b)/d for every input."""
        Am, d, b = self._diagonal_system()
        got = mtl5._core.ILU0_f64(Am).solve(b).to_numpy()
        np.testing.assert_allclose(got, b / d, rtol=1e-14)

    def test_ic0_solve_is_exact_on_a_diagonal_matrix(self):
        """The control that was always correct, kept alongside it."""
        Am, d, b = self._diagonal_system()
        got = mtl5._core.IC0_f64(Am).solve(b).to_numpy()
        np.testing.assert_allclose(got, b / d, rtol=1e-14)

    def test_refinement_through_ilu0_now_converges(self):
        """With #323 fixed, ILU(0) is usable as a refinement factorization —
        before, it drove x to zero and reported rel_residual 1.0."""
        sp = pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        n = 200
        off = -np.ones(n - 1)
        A = sp.diags([off, 4.0 * np.ones(n), off], [-1, 0, 1], format="csr")
        rng = np.random.default_rng(0)
        xt = rng.standard_normal(n)
        Am = ms.from_scipy(A)
        x, info = mtl5.mixed.iterative_refine(
            Am, mtl5._core.ILU0_f64(Am), A @ xt, max_iter=100, rel_tol=1e-12
        )
        assert info["converged"]
        assert np.linalg.norm(x - xt) / np.linalg.norm(xt) < 1e-10


class TestIntegerAccumulator:
    """`accumulator='i32'` over 8- and 16-bit integer operands (#88 phase 2).

    MTL5 v5.11.0 routes `dot<int32_t>` over narrow integer operands onto the
    hardware widening multiply-accumulate — vpmaddwd / vpdpbusd on x86, SMLAL /
    SDOT on NEON. An int32 accumulator is what those instructions accumulate
    into, so it is the accumulator this path exists for.
    """

    NARROW = [(np.int8, "i8"), (np.int16, "i16"), (np.uint8, "u8")]

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_accumulators_offers_only_i32(self, dt, suffix):
        assert mtl5.mixed.accumulators(suffix) == ["i32"]

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_matches_an_exact_int64_reference(self, dt, suffix):
        rng = np.random.default_rng(0)
        info = np.iinfo(dt)
        a = rng.integers(info.min, info.max + 1, size=2000, dtype=dt)
        b = rng.integers(info.min, info.max + 1, size=2000, dtype=dt)
        got = mtl5.mixed.dot(a, b, accumulator="i32")
        want = int(np.dot(a.astype(np.int64), b.astype(np.int64)))
        assert int(got) == _wrap32(want)

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_container_and_ndarray_forms_agree(self, dt, suffix):
        a = np.arange(1, 17, dtype=dt)
        via_np = mtl5.mixed.dot(a, a, accumulator="i32")
        via_vec = mtl5.mixed.dot(mtl5.vector(a), mtl5.vector(a), accumulator="i32")
        assert via_np == via_vec

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_accumulator_is_required(self, dt, suffix):
        """Omitting it means element precision, which is exactly the wrapping
        phase 1 refused to expose. Ask rather than silently redefine None."""
        v = mtl5.vector(np.full(6, 100, dtype=dt))
        with pytest.raises(ValueError, match="requires an explicit accumulator"):
            mtl5.mixed.dot(v, v)

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_result_element_is_refused(self, dt, suffix):
        """Rounding the int32 sum back to an 8- or 16-bit element would
        re-introduce the wrap the accumulator exists to avoid."""
        v = mtl5.vector(np.full(6, 100, dtype=dt))
        with pytest.raises(ValueError, match="does not accept result="):
            mtl5.mixed.dot(v, v, accumulator="i32", result="element")

    def test_i32_is_refused_on_non_integer_dtypes(self):
        v = mtl5.vector(np.ones(4))
        with pytest.raises(ValueError, match="not available for dtype"):
            mtl5.mixed.dot(v, v, accumulator="i32")

    def test_the_wrap_is_twos_complement_not_undefined(self):
        """Overflow is the contract, not an error case — and it is well defined.

        This is what the v5.11.0 pin buys: before it, the generic integer loops
        were UB on overflow rather than the documented modular wrap, and for
        these operand widths overflow is the normal regime.

        Full range i8: each -128 * -128 product is 16384, so an int32 holds
        exactly 131071 terms and 131072 is the first that does not.
        """
        for n in (131071, 131072, 131073):
            a = np.full(n, -128, dtype=np.int8)
            exact = n * 16384
            assert int(mtl5.mixed.dot(a, a, accumulator="i32")) == _wrap32(exact)
        assert 131071 * 16384 <= 2**31 - 1, "131071 terms must still be exact"
        assert 131072 * 16384 > 2**31 - 1, "...and 131072 must not"

    def test_i16_headroom_is_two_products(self):
        """One full-range i16 product uses 2^30 of the int32 range, so two
        already overflow it — five orders of magnitude less headroom than i8,
        which is why the quantized-inference instructions are 8-bit."""
        one = np.full(1, -32768, dtype=np.int16)
        assert int(mtl5.mixed.dot(one, one, accumulator="i32")) == 2**30
        two = np.full(2, -32768, dtype=np.int16)
        assert int(mtl5.mixed.dot(two, two, accumulator="i32")) == _wrap32(2**31)


class TestIntegerAccumulatorMixedSignedness:
    """`u8 x i8` is VNNI's native pairing on x86 — unsigned activations against
    signed weights — and is what quantized inference is written in.

    MTL5 accepts every pairing at the `dot` level and swaps the operands onto
    whichever form the machine implements, because a dot product is symmetric.
    The kernel below it (`simd::reduce_dot_widen`) rejects `(int8, uint8)`, but
    that restriction is the kernel's; re-exposing it here would refuse a call
    the library can serve.
    """

    def _operands(self):
        rng = np.random.default_rng(7)
        u = rng.integers(0, 256, size=2048, dtype=np.uint8)
        i = rng.integers(-128, 128, size=2048, dtype=np.int8)
        return u, i, int(np.dot(u.astype(np.int64), i.astype(np.int64)))

    def test_u8_times_i8(self):
        u, i, exact = self._operands()
        assert int(mtl5.mixed.dot(u, i, accumulator="i32")) == _wrap32(exact)

    def test_i8_times_u8_is_accepted_too(self):
        u, i, exact = self._operands()
        assert int(mtl5.mixed.dot(i, u, accumulator="i32")) == _wrap32(exact)

    def test_the_two_orders_agree(self):
        u, i, _ = self._operands()
        assert mtl5.mixed.dot(u, i, accumulator="i32") == mtl5.mixed.dot(i, u, accumulator="i32")

    def test_container_form_works_for_pairs(self):
        u, i, exact = self._operands()
        got = mtl5.mixed.dot(mtl5.vector(u), mtl5.vector(i), accumulator="i32")
        assert int(got) == _wrap32(exact)


def _wrap(x: np.ndarray, dtype) -> np.ndarray:
    """An exact int64 matrix reduced to what a 32-bit accumulator holds: two's
    complement for int32, plain mod 2^32 for uint32."""
    return (x.astype(np.int64) & 0xFFFFFFFF).astype(np.uint32).view(dtype)


def _ref_matmul(a: np.ndarray, b: np.ndarray, dtype=np.int32) -> np.ndarray:
    """The naive triple loop, exactly: int64 has room for every sum below."""
    return _wrap(a.astype(np.int64) @ b.astype(np.int64), dtype)


# Ragged in every dimension, including k not a multiple of the quad depth (4),
# and large enough to cross the blocked nest's mc / kc / nc tiles.
GEMM_SHAPES = [(1, 1, 1), (3, 5, 2), (37, 53, 29), (130, 67, 150), (260, 515, 140)]


def _int_operands(dt_a, dt_b, m, k, n, seed=0):
    rng = np.random.default_rng(seed)
    ia, ib = np.iinfo(dt_a), np.iinfo(dt_b)
    a = rng.integers(ia.min, ia.max + 1, size=(m, k), dtype=dt_a)
    b = rng.integers(ib.min, ib.max + 1, size=(k, n), dtype=dt_b)
    return a, b


class TestIntegerMatmul:
    """`mixed.matmul(A, B, accumulator='i32')` over 8- and 16-bit operands (#96).

    The result-type rule: an integer matmul returns a matrix of the
    ACCUMULATOR's type. i8 @ i8 is a DenseMatrix_i32.
    """

    PAIRS = [
        (np.int8, np.int8),
        (np.int16, np.int16),
        (np.uint8, np.uint8),
        (np.uint8, np.int8),
        (np.int8, np.uint8),
    ]
    IDS = ["i8xi8", "i16xi16", "u8xu8", "u8xi8", "i8xu8"]

    @pytest.mark.parametrize("dt_a,dt_b", PAIRS, ids=IDS)
    @pytest.mark.parametrize("m,k,n", GEMM_SHAPES)
    def test_bit_identical_to_the_naive_loop(self, dt_a, dt_b, m, k, n):
        """Integer addition mod 2^32 is associative, so the blocked nest must
        equal the naive triple loop EXACTLY -- the assertion a float GEMM cannot
        make, and the one that pins every tile and tail of the nest."""
        a, b = _int_operands(dt_a, dt_b, m, k, n)
        got = mtl5.mixed.matmul(a, b, accumulator="i32")
        assert isinstance(got, mtl5.DenseMatrix_i32)
        np.testing.assert_array_equal(got.to_numpy(), _ref_matmul(a, b))

    @pytest.mark.parametrize("dt_a,dt_b", PAIRS, ids=IDS)
    def test_container_and_ndarray_forms_agree(self, dt_a, dt_b):
        a, b = _int_operands(dt_a, dt_b, 17, 33, 9, seed=1)
        via_np = mtl5.mixed.matmul(a, b, accumulator="i32").to_numpy()
        via_mat = mtl5.mixed.matmul(mtl5.matrix(a), mtl5.matrix(b), accumulator="i32").to_numpy()
        np.testing.assert_array_equal(via_np, via_mat)

    def test_the_sum_wraps_as_twos_complement(self):
        """Full-range i8: each -128 * -128 is 16384, so 131072 terms is the first
        depth an int32 entry cannot hold. The wrap is the contract."""
        for k in (131071, 131072, 131073):
            a = np.full((2, k), -128, dtype=np.int8)
            b = np.full((k, 3), -128, dtype=np.int8)
            got = mtl5.mixed.matmul(a, b, accumulator="i32").to_numpy()
            assert np.all(got == _wrap32(k * 16384))

    @pytest.mark.parametrize("dt", [np.int8, np.int16, np.uint8])
    def test_accumulator_is_required(self, dt):
        a = np.full((2, 6), 100, dtype=dt)
        with pytest.raises(ValueError, match="requires an explicit accumulator"):
            mtl5.mixed.matmul(a, a.T.copy())

    def test_only_i32_is_accepted(self):
        a = np.ones((2, 2), dtype=np.int8)
        with pytest.raises(ValueError, match="unknown accumulator"):
            mtl5.mixed.matmul(a, a, accumulator="i64")

    def test_shape_check(self):
        with pytest.raises(ValueError, match="A.num_cols"):
            mtl5.mixed.matmul(
                np.ones((2, 3), dtype=np.int8), np.ones((2, 3), dtype=np.int8), accumulator="i32"
            )

    def test_non_integer_matmul_is_unchanged(self):
        """The other overloads keep returning the element type."""
        a = mtl5.convert(np.eye(3), "posit16")
        got = mtl5.mixed.matmul(a, a, accumulator="f64")
        assert isinstance(got, mtl5.DenseMatrix_posit16)


class TestQuadMatmul:
    """`mixed.matmul_quad` -- the VNNI / SDOT micro-kernel, by name only (#96)."""

    QUAD = [
        (np.int8, np.int8, np.int32, "DenseMatrix_i32"),
        (np.uint8, np.int8, np.int32, "DenseMatrix_i32"),
        (np.uint8, np.uint8, np.uint32, "DenseMatrix_u32"),
    ]
    IDS = ["i8xi8", "u8xi8", "u8xu8"]

    @pytest.mark.parametrize("dt_a,dt_b,acc,cls", QUAD, ids=IDS)
    @pytest.mark.parametrize("m,k,n", GEMM_SHAPES)
    def test_bit_identical_to_the_naive_loop(self, dt_a, dt_b, acc, cls, m, k, n):
        """Checked against an int64 reference computed here, outside any timing:
        a kernel returning nonsense must fail, not produce a well-formed result."""
        a, b = _int_operands(dt_a, dt_b, m, k, n, seed=2)
        got = mtl5.mixed.matmul_quad(a, b)
        assert isinstance(got, getattr(mtl5, cls))
        np.testing.assert_array_equal(got.to_numpy(), _ref_matmul(a, b, acc))

    @pytest.mark.parametrize("dt_a,dt_b,acc,cls", QUAD, ids=IDS)
    def test_container_and_ndarray_forms_agree(self, dt_a, dt_b, acc, cls):
        a, b = _int_operands(dt_a, dt_b, 19, 41, 7, seed=3)
        via_np = mtl5.mixed.matmul_quad(a, b).to_numpy()
        via_mat = mtl5.mixed.matmul_quad(mtl5.matrix(a), mtl5.matrix(b)).to_numpy()
        np.testing.assert_array_equal(via_np, via_mat)

    def test_u8xu8_uses_the_full_unsigned_range(self):
        """255 * 255 * 33027 > 2^31: an int32 result would read negative here."""
        k = 33027
        a = np.full((1, k), 255, dtype=np.uint8)
        got = mtl5.mixed.matmul_quad(a, a.T.copy()).to_numpy()
        assert got.dtype == np.uint32
        assert int(got[0, 0]) == 255 * 255 * k

    @pytest.mark.parametrize("form", ["ndarray", "container"])
    def test_i8xu8_is_refused_not_reordered(self, form):
        """A GEMM is not symmetric, so (i8, u8) cannot be swapped onto (u8, i8)."""
        a, b = _int_operands(np.int8, np.uint8, 4, 8, 4)
        if form == "container":
            a, b = mtl5.matrix(a), mtl5.matrix(b)
        with pytest.raises(ValueError, match=r"does not take \(i8, u8\)"):
            mtl5.mixed.matmul_quad(a, b)

    def test_i16_is_not_a_quad_operand(self):
        a = np.ones((2, 2), dtype=np.int16)
        with pytest.raises(TypeError):
            mtl5.mixed.matmul_quad(a, a)

    def test_shape_check(self):
        with pytest.raises(ValueError, match="A.num_cols"):
            mtl5.mixed.matmul_quad(np.ones((2, 3), dtype=np.int8), np.ones((2, 3), dtype=np.int8))


class TestTheKernelIsChosenByName:
    """The two GEMM kernels agree bit for bit, so no result can show which one
    ran -- upstream's inference bug passed a fully green suite for exactly that
    reason. These tests use what DOES differ: the pairings and the signature.
    """

    def test_matmul_takes_the_pairing_matmul_quad_cannot(self):
        """If matmul were routed through the quad kernel for 'the pairs it can
        take', this pairing would be the one place the routing shows."""
        a, b = _int_operands(np.int8, np.uint8, 5, 12, 6)
        got = mtl5.mixed.matmul(a, b, accumulator="i32").to_numpy()
        np.testing.assert_array_equal(got, _ref_matmul(a, b))
        with pytest.raises(ValueError):
            mtl5.mixed.matmul_quad(a, b)

    def test_matmul_quad_has_no_accumulator_to_read_as_a_kernel_choice(self):
        a = np.ones((2, 2), dtype=np.int8)
        with pytest.raises(TypeError):
            mtl5.mixed.matmul_quad(a, a, accumulator="i32")

    def test_each_entry_point_names_its_kernel(self):
        assert "mtl::mult<int32_t>" in mtl5.mixed.matmul.__doc__
        assert "mtl::mult_quad" in mtl5.mixed.matmul_quad.__doc__


class TestQuadCapability:
    """`build_info()['quad_dot']` / `['quad_dot_native']` (#96 phase 4)."""

    PAIRINGS = ("u8xi8", "i8xi8", "u8xu8")

    def test_three_states(self):
        assert mtl5.build_info()["quad_dot"] in ("none", "partial", "all")

    def test_per_pairing_answers_cover_matmul_quad(self):
        native = mtl5.build_info()["quad_dot_native"]
        assert set(native) == set(self.PAIRINGS)
        assert all(isinstance(v, bool) for v in native.values())

    def test_summary_agrees_with_the_pairings(self):
        info = mtl5.build_info()
        n = sum(info["quad_dot_native"].values())
        want = "none" if n == 0 else "all" if n == len(self.PAIRINGS) else "partial"
        assert info["quad_dot"] == want

    def test_no_quad_isa_means_none(self):
        """The ISAs that carry a native quad op upstream: AVX3_DL / AVX10.2 on
        x86, DOTPROD / I8MM on ARM. Without any of them, and without Highway,
        every pairing is emulated."""
        info = mtl5.build_info()
        isa = info["build_isa"]
        isa = " ".join(isa) if isinstance(isa, (list, tuple)) else str(isa)
        quad_isa = any(t in isa for t in ("AVX3_DL", "AVX10", "DOTPROD", "I8MM"))
        if not info["highway_simd"] or not quad_isa:
            assert info["quad_dot"] == "none"


class TestIntegerMatmulLayouts:
    """The integer ndarray overloads of `mixed.matmul` and `matmul_quad` take
    C-contiguous arrays and never convert the dtype, so a transposed or sliced
    operand matched no overload and raised nanobind's TypeError (#286). The
    Python wrappers make it contiguous, keeping the dtype, as `mixed.dot` does."""

    LAYOUTS = {
        "transposed": lambda x: np.ascontiguousarray(x.T).T,
        "column-sliced": lambda x: np.repeat(x, 2, axis=1)[:, ::2],
        "fortran": np.asfortranarray,
    }

    @pytest.mark.parametrize("layout", list(LAYOUTS))
    @pytest.mark.parametrize("dt_a,dt_b", TestIntegerMatmul.PAIRS, ids=TestIntegerMatmul.IDS)
    def test_matmul(self, layout, dt_a, dt_b):
        a, b = _int_operands(dt_a, dt_b, 9, 13, 7, seed=3)
        a2, b2 = self.LAYOUTS[layout](a), self.LAYOUTS[layout](b)
        assert not (a2.flags.c_contiguous and b2.flags.c_contiguous)
        got = mtl5.mixed.matmul(a2, b2, accumulator="i32")
        np.testing.assert_array_equal(got.to_numpy(), _ref_matmul(a, b))

    @pytest.mark.parametrize("layout", list(LAYOUTS))
    @pytest.mark.parametrize("dt_a,dt_b,acc,cls", TestQuadMatmul.QUAD, ids=TestQuadMatmul.IDS)
    def test_matmul_quad(self, layout, dt_a, dt_b, acc, cls):
        a, b = _int_operands(dt_a, dt_b, 9, 13, 7, seed=4)
        got = mtl5.mixed.matmul_quad(self.LAYOUTS[layout](a), self.LAYOUTS[layout](b))
        assert isinstance(got, getattr(mtl5, cls))
        np.testing.assert_array_equal(got.to_numpy(), _ref_matmul(a, b, acc))

    def test_the_dtype_is_still_never_converted(self):
        """Contiguous, not cast: an int32 operand still has no overload."""
        with pytest.raises(TypeError):
            mtl5.mixed.matmul(np.ones((2, 2), np.int32), np.ones((2, 2), np.int32))

    @pytest.mark.parametrize("dt_a,dt_b", TestIntegerMatmul.PAIRS, ids=TestIntegerMatmul.IDS)
    def test_an_empty_inner_dimension_gives_zeros(self, dt_a, dt_b):
        got = mtl5.mixed.matmul(
            np.ones((2, 0), dt_a), np.ones((0, 3), dt_b), accumulator="i32"
        ).to_numpy()
        np.testing.assert_array_equal(got, np.zeros((2, 3), np.int32))


class TestSparseIterativeRefineOverloads:
    """#286: two overloads took PreconditionerWrapper types that were no longer
    registered, so they never matched and showed raw C++ names in help()."""

    def test_no_signature_names_an_unregistered_type(self):
        doc = mtl5.mixed.iterative_refine.__doc__
        assert "PreconditionerWrapper" not in doc
        assert "mtl::" not in doc
        assert "Refine a solution of A x = b" in doc

    @pytest.fixture
    def system(self):
        sp = pytest.importorskip("scipy.sparse")
        import mtl5.sparse as ms

        n = 40
        A = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n)).tocsr()
        b = np.arange(1.0, n + 1)
        return ms, A, b

    @pytest.mark.parametrize("factory", ["ilu0", "ic0"])
    def test_ilu0_and_ic0_still_refine(self, system, factory):
        ms, A, b = system
        x, info = mtl5.mixed.iterative_refine(
            ms.from_scipy(A), getattr(ms, factory)(A), b, max_iter=60
        )
        assert info["converged"]
        np.testing.assert_allclose(A @ x, b, rtol=1e-13)

    def test_a_float32_factor_refines_to_float64_accuracy(self, system):
        ms, A, b = system
        lu32 = ms.splu(A.astype(np.float32))
        x, info = mtl5.mixed.iterative_refine(ms.from_scipy(A), lu32, b, max_iter=50)
        assert info["converged"]
        assert info["backward_error"] <= np.finfo(np.float64).eps

    @pytest.mark.parametrize("factory", ["diagonal", "ssor", "identity"])
    def test_other_preconditioners_are_refused(self, system, factory):
        """Only ILU(0), IC(0) and the direct factorizations are bound."""
        ms, A, b = system
        with pytest.raises(TypeError):
            mtl5.mixed.iterative_refine(ms.from_scipy(A), getattr(ms, factory)(A), b)


class TestConvertInputs:
    """convert() from float32 and integer input, not only float64 (#286)."""

    @pytest.mark.parametrize("name", ["posit32", "fp16", "dd_cascade", "lns32"])
    @pytest.mark.parametrize("dtype", [np.float32, np.int8, np.int32, np.int64, np.uint8])
    def test_same_as_through_float64(self, name, dtype):
        kind = np.dtype(dtype).kind
        if kind == "f":
            a = (np.arange(-6, 6) * 3 / 7).astype(dtype)
        elif kind == "u":
            a = np.array([0, 1, 7, 100, np.iinfo(dtype).max], dtype=dtype)
        else:
            a = np.array([np.iinfo(dtype).min, -3, 0, 1, 7, np.iinfo(dtype).max], dtype=dtype)
        got = mtl5.convert(a, name).to_numpy()
        np.testing.assert_array_equal(got, mtl5.convert(a.astype(np.float64), name).to_numpy())


class TestUniversalNormOrd:
    """Only ord=2 has an accumulator policy; the one- and infinity-norms are
    refused on every Universal type, not only posit16 (#286)."""

    @pytest.mark.parametrize("name", ["posit32", "fp16", "lns16", "takum32", "qd_cascade"])
    @pytest.mark.parametrize("ord_", [1, 0, 3])
    def test_non_euclidean_ord_is_refused(self, name, ord_):
        v = mtl5.convert(np.ones(4), name)
        with pytest.raises(ValueError, match="only ord=2"):
            mtl5.mixed.norm(v, ord_)

    @pytest.mark.parametrize("name", ["posit32", "fp16", "takum32", "qd_cascade"])
    def test_ord_2_is_the_euclidean_norm(self, name):
        """3, 4 and 5 are exact in each of these (lns16 rounds 3 to 3.002)."""
        v = mtl5.convert(np.array([3.0, 4.0]), name)
        assert mtl5.mixed.norm(v, 2) == 5.0


class TestInt64IntoWideTypes:
    """int64 into a cascade went through float64, and Universal's
    cascade(long long) rounds through double too: 2**53 + 1 lost its 1 (#312).
    test_same_as_through_float64 above compares to_numpy() values, which are
    rounded to float64 either way; the limbs show the difference."""

    @staticmethod
    def _limb_sums(obj):
        from fractions import Fraction

        pytest.importorskip("universal_dtypes")
        u = obj.to_universal()
        flat = np.frombuffer(u.tobytes(), np.float64).reshape(u.size, -1)
        return [sum(Fraction(float(x)) for x in row) for row in flat]

    VALUES = [2**53 + 1, -(2**53) - 1, np.iinfo(np.int64).max, np.iinfo(np.int64).min, 7, 0]

    @pytest.mark.parametrize("dt", ["dd_cascade", "td_cascade", "qd_cascade"])
    def test_vector_is_exact(self, dt):
        v = mtl5.convert(np.array(self.VALUES, np.int64), dt)
        assert v.dtype == dt
        assert self._limb_sums(v) == [int(x) for x in self.VALUES]

    @pytest.mark.parametrize("dt", ["dd_cascade", "qd_cascade"])
    def test_matrix_is_exact(self, dt):
        a = np.array(self.VALUES, np.int64).reshape(2, 3)
        assert self._limb_sums(mtl5.convert(a, dt)) == [int(x) for x in self.VALUES]

    def test_a_strided_array_is_exact(self):
        a = np.array([2**53 + 1, 0, 2**53 + 3, 0], np.int64)[::2]
        assert self._limb_sums(mtl5.convert(a, "dd_cascade")) == [2**53 + 1, 2**53 + 3]

    def test_posit64_rounds_once(self):
        """posit64 has 44 fraction bits near 2**62, an ulp of 2**18:
        2**62 + 2**17 + 1 is just past the tie and rounds up. Through double it
        became the tie 2**62 + 2**17 and went to the even 2**62. The vector
        and matrix paths had no test (#319)."""
        n = 2**62 + 2**17 + 1
        want = [2.0**62 + 2.0**18, -(2.0**62 + 2.0**18)]
        v = mtl5.convert(np.array([n, -n], np.int64), "posit64")
        assert v.dtype == "posit64" and v.to_numpy().tolist() == want
        m = mtl5.convert(np.array([[n, -n]], np.int64), "posit64")
        assert m.to_numpy().tolist() == [want]

    @pytest.mark.parametrize("dt", ["posit32", "fp16", "f32", "lns32"])
    def test_other_types_still_go_through_float64(self, dt):
        """A pin, not a regression test: these types took float64 before #312
        too, and still do."""
        a = np.array([2**53 + 1, -5, 3], np.int64)
        np.testing.assert_array_equal(
            mtl5.convert(a, dt).to_numpy(), mtl5.convert(a.astype(np.float64), dt).to_numpy()
        )

    def test_a_float_array_does_not_take_the_int64_overload(self):
        v = mtl5.convert(np.array([0.5, 1.25]), "dd_cascade")
        np.testing.assert_array_equal(v.to_numpy(), [0.5, 1.25])


class TestUniversalDocstrings:
    """They named mtl5.to_universal(), which does not exist, and promised it
    for fp8 and cfloat32, which have no to_universal (#312)."""

    def _classes(self):
        for name in dir(mtl5):
            if name.startswith(("DenseVector_", "DenseMatrix_")):
                cls = getattr(mtl5, name)
                suffix = name.split("_", 1)[1]
                if suffix in mtl5.dtypes() and suffix not in ("f32", "f64"):
                    yield suffix, cls

    def test_each_names_only_what_it_has(self):
        seen = 0
        for suffix, cls in self._classes():
            seen += 1
            docs = cls.__doc__ + cls.to_numpy.__doc__
            assert "mtl5.to_universal" not in docs, suffix
            has = suffix in mtl5._universal_interop.SUPPORTED
            assert ("to_universal" in docs) == has, suffix
            if has:
                pytest.importorskip("universal_dtypes")
                assert hasattr(cls, "to_universal"), suffix
        assert seen >= 2 * 16

    @pytest.mark.parametrize("suffix", ["dd_cascade", "qd_cascade", "posit64"])
    def test_wide_types_say_what_float64_drops(self, suffix):
        import re

        doc = getattr(mtl5, f"DenseVector_{suffix}").__doc__
        assert "53 bits" in doc, doc
        width = int(re.search(r"of this type's (\d+) bits", doc).group(1))
        assert width > 53

    def test_a_narrow_type_says_nothing_of_53_bits(self):
        assert "53 bits" not in mtl5.DenseVector_posit32.__doc__

    def test_qr_solve_says_which_b_it_takes(self):
        assert "NumPy array of the factor's dtype" in mtl5.qr(np.eye(2)).solve.__doc__
        f = mtl5.qr(mtl5.convert(np.eye(2), "posit32"))
        assert "convert b first" in f.solve.__doc__
