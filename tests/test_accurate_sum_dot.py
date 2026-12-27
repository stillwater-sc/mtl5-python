"""SumK and DotK, the compensated and exact accumulators, and GenDot / GenSum.

Ogita, Rump and Oishi, "Accurate sum and dot product", SIAM J. Sci. Comput.
26(6), 2005. The claims tested are the paper's error bounds, against exact
references computed with `fractions.Fraction`, on the paper's own
ill-conditioned test data (`mtl5.generators.gen_dot` / `gen_sum`).
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import reduce

import numpy as np
import pytest

import mtl5
import mtl5.sparse as ms

U64 = 2.0**-53  # unit roundoff of float64
U32 = 2.0**-24  # and of float32


def exact_dot(x, y) -> Fraction:
    return sum((Fraction(float(a)) * Fraction(float(b)) for a, b in zip(x, y)), Fraction(0))


def exact_sum(p) -> Fraction:
    return sum((Fraction(float(a)) for a in p), Fraction(0))


def round_f64(q: Fraction) -> float:
    # Fraction.__float__ divides numerator by denominator, which Python rounds
    # correctly, to nearest even.
    return float(q)


def round_f32(q: Fraction) -> float:
    """The float32 nearest to q, ties to even. Rounding q to float64 first and
    then to float32 can round twice in the wrong direction near a tie, so the
    neighbours of that first guess are compared exactly."""
    guess = np.float32(float(q))
    cands = [
        np.nextafter(guess, np.float32(-np.inf)),
        guess,
        np.nextafter(guess, np.float32(np.inf)),
    ]
    best = min(cands, key=lambda c: (abs(Fraction(float(c)) - q), int(c.view(np.int32)) & 1))
    return float(best)


def gamma(m: int, u: float) -> float:
    return m * u / (1 - m * u)


def rel_err(got: float, exact: Fraction) -> float:
    return float(abs(Fraction(got) - exact) / abs(exact))


# ---------------------------------------------------------------------------
# sum_k
# ---------------------------------------------------------------------------
class TestSumK:
    def test_cancellation_that_a_plain_sum_loses(self):
        p = np.array([1e16, 1.0, -1e16])
        assert mtl5.sum_k(p, k=1) == 0.0  # 1e16 + 1 rounds back to 1e16
        assert mtl5.sum_k(p) == 1.0

    def test_k1_is_the_plain_recursive_sum(self):
        p = np.random.default_rng(1).standard_normal(1000) * 1e3
        assert mtl5.sum_k(p, k=1) == reduce(lambda a, b: a + b, p.tolist(), 0.0)

    # k runs to the maximum of 10: an off-by-one in the C++ dispatch over
    # K = 1..10 would show only at the top of the range (#235). At cond 1e100
    # the bound for k = 7 is about 1e16 times looser than for k = 8, so a k
    # dispatched to K - 1 fails it.
    @pytest.mark.parametrize("cond", [1e4, 1e12, 1e20, 1e40, 1e100])
    @pytest.mark.parametrize("k", range(2, 11))
    def test_meets_the_papers_bound(self, cond, k):
        g = mtl5.generators.gen_sum(200, cond, seed=7)
        p = np.asarray(g.p)
        n = len(p)
        s = exact_sum(p)
        S = sum(abs(Fraction(float(a))) for a in p)
        got = mtl5.sum_k(p, k=k)
        if k == 2:  # Proposition 4.5
            bound = U64 * abs(s) + Fraction(gamma(n - 1, U64)) ** 2 * S
        else:  # Proposition 4.10
            bound = (U64 + 3 * Fraction(gamma(n - 1, U64)) ** 2) * abs(s) + Fraction(
                gamma(2 * n - 2, U64)
            ) ** k * S
        assert abs(Fraction(got) - s) <= bound

    def test_each_pass_buys_a_factor_of_u(self):
        # At cond ~ 1e40, Sum2 is useless, Sum3 is far better, and Sum4
        # is correctly rounded or within an ulp of it.
        g = mtl5.generators.gen_sum(200, 1e40, seed=3)
        p = np.asarray(g.p)
        s = exact_sum(p)
        errs = [rel_err(mtl5.sum_k(p, k=k), s) for k in (2, 3, 4)]
        assert errs[0] > 1e-3
        assert errs[1] < errs[0]
        assert errs[2] <= 2 * U64

    def test_float32(self):
        g = mtl5.generators.gen_sum(100, 1e12, seed=5, dtype="f32")
        p = np.asarray(g.p)
        assert p.dtype == np.float32
        got = mtl5.sum_k(p, k=4)
        assert np.float32(got) == got  # a float32 result, widened losslessly
        assert got == round_f32(exact_sum(p)) == g.sum

    def test_empty_and_single(self):
        assert mtl5.sum_k(np.array([])) == 0.0
        assert mtl5.sum_k(np.array([2.5]), k=5) == 2.5

    def test_densevector(self):
        p = np.array([1e16, 1.0, -1e16, 3.0])
        assert mtl5.sum_k(mtl5.vector(p)) == mtl5.sum_k(p) == 4.0

    @pytest.mark.parametrize("k", [0, -1, 11])
    def test_k_out_of_range(self, k):
        with pytest.raises(ValueError, match="k must be between 1 and 10"):
            mtl5.sum_k(np.ones(3), k=k)

    @pytest.mark.parametrize("k", [8, 9, 10])
    def test_correctly_rounded_at_the_top_of_the_range(self, k):
        # Each pass gains a factor of about 1e16, so from k = 8 a sum at cond
        # 1e100 rounds correctly. A k = 10 that reached no K would return 0.
        g = mtl5.generators.gen_sum(200, 1e100, seed=7)
        assert mtl5.sum_k(g.p, k=k) == g.sum != 0.0


# ---------------------------------------------------------------------------
# dot_k
# ---------------------------------------------------------------------------
class TestDotK:
    @pytest.mark.parametrize("cond", [1e4, 1e12, 1e24, 1e40, 1e100])
    @pytest.mark.parametrize("k", range(2, 11))
    def test_meets_the_papers_bound(self, cond, k):
        g = mtl5.generators.gen_dot(100, cond, seed=11)
        x, y = np.asarray(g.x), np.asarray(g.y)
        n = len(x)
        d = exact_dot(x, y)
        xy = exact_dot(np.abs(x), np.abs(y))
        got = mtl5.dot_k(x, y, k=k)
        if k == 2:  # Proposition 5.5
            bound = U64 * abs(d) + Fraction(gamma(n, U64)) ** 2 * xy
        else:  # Proposition 5.11
            g4 = Fraction(gamma(4 * n - 2, U64))
            bound = (U64 + 2 * g4**2) * abs(d) + g4**k * xy
        assert abs(Fraction(got) - d) <= bound

    def test_generator_value_is_the_exact_dot_rounded(self):
        g = mtl5.generators.gen_dot(60, 1e30, seed=2)
        assert g.dot == round_f64(exact_dot(g.x, g.y))

    def test_dot2_is_the_compensated_accumulator_bit_for_bit(self):
        for seed in range(5):
            g = mtl5.generators.gen_dot(100, 1e20, seed=seed)
            x, y = np.asarray(g.x), np.asarray(g.y)
            assert mtl5.dot_k(x, y, k=2) == mtl5.mixed.dot(x, y, accumulator="compensated")

    def test_float32(self):
        g = mtl5.generators.gen_dot(50, 1e10, seed=4, dtype="f32")
        x, y = np.asarray(g.x), np.asarray(g.y)
        assert x.dtype == y.dtype == np.float32
        got = mtl5.dot_k(x, y, k=4)
        assert got == round_f32(exact_dot(x, y)) == g.dot

    def test_densevector(self):
        g = mtl5.generators.gen_dot(30, 1e8, seed=9)
        x, y = np.asarray(g.x), np.asarray(g.y)
        assert mtl5.dot_k(g.x, g.y, k=3) == mtl5.dot_k(x, y, k=3)

    def test_empty(self):
        assert mtl5.dot_k(np.array([]), np.array([])) == 0.0

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="same length"):
            mtl5.dot_k(np.ones(3), np.ones(4))

    @pytest.mark.parametrize("k", [1, 0, 11])
    def test_k_out_of_range(self, k):
        with pytest.raises(ValueError, match="k must be between 2 and 10"):
            mtl5.dot_k(np.ones(3), np.ones(3), k=k)

    @pytest.mark.parametrize("k", [8, 9, 10])
    def test_correctly_rounded_at_the_top_of_the_range(self, k):
        g = mtl5.generators.gen_dot(100, 1e100, seed=11)
        assert mtl5.dot_k(g.x, g.y, k=k) == g.dot != 0.0

    def test_float32_with_float64_widens_exactly(self):
        # nanobind converts the float32 operand to float64, which is exact, so
        # the result is the float64 DotK of the same values.
        x = np.random.default_rng(8).standard_normal(20).astype(np.float32)
        y = np.random.default_rng(9).standard_normal(20)
        assert mtl5.dot_k(x, y, k=3) == mtl5.dot_k(x.astype(np.float64), y, k=3)


# ---------------------------------------------------------------------------
# accumulator='compensated' and 'exact'
# ---------------------------------------------------------------------------
class TestAccumulators:
    @pytest.mark.parametrize("dt", ["f32", "f64"])
    def test_advertised_for_ieee(self, dt):
        acc = mtl5.mixed.accumulators(dt)
        assert "compensated" in acc and "exact" in acc

    @pytest.mark.parametrize("dt", ["posit16", "takum32", "dd_cascade", "fp16"])
    def test_not_advertised_elsewhere(self, dt):
        acc = mtl5.mixed.accumulators(dt)
        assert "compensated" not in acc and "exact" not in acc

    @pytest.mark.parametrize("acc", ["compensated", "exact"])
    def test_refused_for_universal_types(self, acc):
        v = mtl5.convert(np.ones(4), "posit16")
        with pytest.raises(ValueError, match="float32 and float64"):
            mtl5.mixed.dot(v, v, accumulator=acc)

    @pytest.mark.parametrize("acc", ["compensated", "exact"])
    def test_refused_for_sparse_factorizations(self, acc):
        A = mtl5.generators.laplacian_2d(4, 4)
        with pytest.raises(ValueError, match="sparse"):
            ms.splu(A, accumulator=acc)

    @pytest.mark.parametrize("cond", [1e10, 1e50, 1e150, 1e300])
    def test_exact_is_correctly_rounded_at_any_condition_number(self, cond):
        g = mtl5.generators.gen_dot(80, cond, seed=13)
        x, y = np.asarray(g.x), np.asarray(g.y)
        assert mtl5.mixed.dot(x, y, accumulator="exact") == round_f64(exact_dot(x, y)) == g.dot

    def test_exact_float32_rounds_once(self):
        g = mtl5.generators.gen_dot(80, 1e20, seed=17, dtype="f32")
        x, y = np.asarray(g.x), np.asarray(g.y)
        q = exact_dot(x, y)
        # result='element' rounds the exact sum once, to float32.
        assert mtl5.mixed.dot(x, y, accumulator="exact", result="element") == round_f32(q)
        # The default delivers it rounded once to float64 instead.
        assert mtl5.mixed.dot(x, y, accumulator="exact") == round_f64(q)

    def test_exact_norm_is_the_rounded_square_root_of_the_exact_sum(self):
        x = np.random.default_rng(3).standard_normal(500) * 1e3
        ss = round_f64(sum((Fraction(float(v)) ** 2 for v in x), Fraction(0)))
        assert mtl5.mixed.norm(mtl5.vector(x), accumulator="exact") == math.sqrt(ss)

    def test_compensated_beats_plain_on_ill_conditioned_data(self):
        g = mtl5.generators.gen_dot(100, 1e14, seed=21)
        x, y = np.asarray(g.x), np.asarray(g.y)
        d = exact_dot(x, y)
        plain = rel_err(mtl5.mixed.dot(x, y, accumulator="f64"), d)
        comp = rel_err(mtl5.mixed.dot(x, y, accumulator="compensated"), d)
        assert comp <= 2 * U64 < 1e-6 < plain


# ---------------------------------------------------------------------------
# gen_dot / gen_sum
# ---------------------------------------------------------------------------
class TestGenerators:
    def test_seeded_and_deterministic(self):
        a = mtl5.generators.gen_dot(40, 1e20, seed=1)
        b = mtl5.generators.gen_dot(40, 1e20, seed=1)
        c = mtl5.generators.gen_dot(40, 1e20, seed=2)
        assert np.array_equal(np.asarray(a.x), np.asarray(b.x))
        assert np.array_equal(np.asarray(a.y), np.asarray(b.y))
        assert (a.dot, a.cond) == (b.dot, b.cond)
        assert not np.array_equal(np.asarray(a.x), np.asarray(c.x))

    def test_dot_result_fields(self):
        g = mtl5.generators.gen_dot(50, 1e16, seed=6)
        assert isinstance(g, mtl5.IllConditionedDot)
        x, y = np.asarray(g.x), np.asarray(g.y)
        assert x.shape == y.shape == (50,)
        d = exact_dot(x, y)
        want = 2 * exact_dot(np.abs(x), np.abs(y)) / abs(d)
        assert g.cond == pytest.approx(float(want), rel=1e-12)
        # The anticipated condition number is reached to within a few decades.
        assert 1e13 < g.cond < 1e19

    def test_sum_result_fields(self):
        g = mtl5.generators.gen_sum(64, 1e16, seed=6)
        assert isinstance(g, mtl5.IllConditionedSum)
        p = np.asarray(g.p)
        assert p.shape == (64,)
        s = exact_sum(p)
        assert g.sum == round_f64(s)
        want = sum(abs(Fraction(float(a))) for a in p) / abs(s)
        assert g.cond == pytest.approx(float(want), rel=1e-12)

    @pytest.mark.parametrize(
        "call,match",
        [
            (lambda: mtl5.generators.gen_dot(5, 1e10, seed=0), "n must be >= 6"),
            (lambda: mtl5.generators.gen_dot(10, 0.5, seed=0), "c must be >= 1"),
            (lambda: mtl5.generators.gen_dot(10, 1e40, seed=0, dtype="f32"), "too large"),
            (lambda: mtl5.generators.gen_dot(10, 1e10, seed=0, dtype="posit16"), "dtype"),
            (lambda: mtl5.generators.gen_sum(13, 1e10, seed=0), "even and >= 12"),
            (lambda: mtl5.generators.gen_sum(10, 1e10, seed=0), "even and >= 12"),
        ],
    )
    def test_invalid_arguments(self, call, match):
        with pytest.raises(ValueError, match=match):
            call()

    def test_seed_is_required(self):
        with pytest.raises(TypeError):
            mtl5.generators.gen_dot(10, 1e10)


# ---------------------------------------------------------------------------
# Layout and dtype: nanobind's conversion pass must not change the precision
# ---------------------------------------------------------------------------
class TestLayoutKeepsPrecision:
    """A strided or mixed-dtype array matches no overload exactly, and
    nanobind's second pass would cast it for the first overload that takes a
    cast. That narrowed a strided float64 array to float32 in mixed.dot, and
    widened a strided float32 array to float64 in sum_k."""

    def test_strided_float32_sum_stays_float32(self):
        x = np.array([1, 0, 2**-24, 0], dtype=np.float32)[::2]
        assert mtl5.sum_k(x) == mtl5.sum_k(np.ascontiguousarray(x)) == 1.0

    def test_strided_float32_dot_stays_float32(self):
        x = np.array([1, 0, 2**-24, 0], dtype=np.float32)[::2]
        y = np.ones(4, dtype=np.float32)[::2]
        assert mtl5.dot_k(x, y) == 1.0

    @pytest.mark.parametrize("acc", [None, "f64", "compensated", "exact"])
    def test_strided_float64_mixed_dot_is_not_narrowed(self, acc):
        x = np.array([1 + 2**-30, 0, 1, 0])[::2]
        y = np.ones(4)[::2]
        assert mtl5.mixed.dot(x, y, accumulator=acc) == 2 + 2**-30

    def test_strided_float64_sum_and_dot(self):
        x = np.array([1e16, 9, 1.0, 9, -1e16, 9])[::2]
        assert mtl5.sum_k(x) == 1.0
        assert mtl5.dot_k(x, np.ones(6)[::2]) == 1.0

    def test_lists_and_integers_are_float64(self):
        assert mtl5.sum_k([1e16, 1.0, -1e16]) == 1.0
        assert mtl5.dot_k([1, 2], [3, 4]) == 11.0
        big = np.array([2**53, 1, -(2**53)], dtype=np.int64)
        assert mtl5.sum_k(big) == 1.0

    def test_float32_with_float64_in_mixed_dot_is_float64(self):
        x = np.array([1 + 2**-30, 1.0])
        y = np.ones(2, dtype=np.float32)
        assert mtl5.mixed.dot(x, y, accumulator="exact") == 2 + 2**-30

    def test_float32_container_with_float64_array_is_float64(self):
        x = np.array([1 + 2**-30, 1.0])
        y32 = mtl5.vector(np.ones(2, dtype=np.float32))
        assert mtl5.dot_k(x, y32) == 2 + 2**-30
        assert mtl5.dot_k(y32, x) == 2 + 2**-30
        assert mtl5.mixed.dot(y32, x, accumulator="exact") == 2 + 2**-30
        x64 = mtl5.vector(x)
        assert mtl5.dot_k(x64, np.ones(2, dtype=np.float32)) == 2 + 2**-30

    def test_two_containers_of_different_types_are_float64(self):
        """A DenseVector_f32 with a DenseVector_f64, neither an ndarray (#291)."""
        x64 = mtl5.vector(np.array([1 + 2**-30, 1.0]))
        y32 = mtl5.vector(np.ones(2, dtype=np.float32))
        assert mtl5.dot_k(x64, y32) == 2 + 2**-30
        assert mtl5.dot_k(y32, x64) == 2 + 2**-30

    @pytest.mark.parametrize("dt", [np.float32, np.float64])
    def test_container_with_array_of_the_same_dtype(self, dt):
        x = np.array([1.0, 2.0], dtype=dt)
        v = mtl5.vector(np.array([3.0, 4.0], dtype=dt))
        assert mtl5.dot_k(v, x) == mtl5.dot_k(x, v) == 11.0
        assert mtl5.dot_k(v, [1, 2]) == 11.0
        assert mtl5.mixed.dot(v, x, accumulator="exact") == 11.0

    def test_core_functions_refuse_rather_than_cast(self):
        x = np.array([1, 0, 2**-24, 0], dtype=np.float32)[::2]
        with pytest.raises(TypeError):
            mtl5._core.sum_k(x)
        # mtl5.mixed is the C++ submodule, with its dot replaced by the
        # wrapper; the C++ function itself is kept as _core_mixed_dot.
        with pytest.raises(TypeError):
            mtl5._core_mixed_dot(np.ones(4)[::2], np.ones(4)[::2])


# ---------------------------------------------------------------------------
# Non-finite, overflowing and subnormal input (#235)
# ---------------------------------------------------------------------------
SUM_KS = list(range(1, 11))
DOT_KS = list(range(2, 11))


class TestNonFiniteAndSubnormal:
    """Pinned on main as measured. A textbook TwoSum of an infinity gives an
    error term of inf - inf = NaN, so the sweep (#228) expected sum_k to turn an
    infinite sum into NaN. It does not: every k returns the infinity, as a plain
    sum does, and only a NaN input or opposite infinities give NaN."""

    @pytest.mark.parametrize("k", SUM_KS)
    def test_an_infinity_stays_infinite(self, k):
        assert mtl5.sum_k([np.inf, 1.0], k) == np.inf
        assert mtl5.sum_k([-np.inf, 1.0], k) == -np.inf

    @pytest.mark.parametrize("k", SUM_KS)
    def test_opposite_infinities_are_nan(self, k):
        assert math.isnan(mtl5.sum_k([np.inf, -np.inf], k))

    @pytest.mark.parametrize("k", SUM_KS)
    def test_an_intermediate_overflow_is_infinite(self, k):
        # The exact sum, 1e308, is finite: the recursive sum overflows at its
        # first addition, and no compensation brings it back.
        assert mtl5.sum_k([1e308, 1e308, -1e308], k) == np.inf

    @pytest.mark.parametrize("k", SUM_KS)
    def test_a_nan_propagates(self, k):
        assert math.isnan(mtl5.sum_k(np.array([np.nan, 1.0]), k))
        assert math.isnan(mtl5.sum_k(np.array([1.0, np.nan], dtype=np.float32), k))

    @pytest.mark.parametrize("k", DOT_KS)
    def test_an_overflowing_product_is_infinite_as_in_numpy(self, k):
        assert mtl5.dot_k([1e200], [1e200], k) == np.dot([1e200], [1e200]) == np.inf

    @pytest.mark.parametrize("k", DOT_KS)
    def test_dot_with_an_infinity_or_a_nan(self, k):
        assert mtl5.dot_k([np.inf, 1.0], [1.0, 1.0], k) == np.inf
        assert math.isnan(mtl5.dot_k([np.nan, 1.0], [1.0, 1.0], k))

    @pytest.mark.parametrize("k", SUM_KS)
    def test_subnormals_add_exactly(self, k):
        tiny = 5e-324  # the smallest float64 subnormal
        assert mtl5.sum_k(np.array([tiny, tiny]), k) == 2 * tiny

    @pytest.mark.parametrize("k", range(2, 11))
    @pytest.mark.parametrize("dt", [np.float64, np.float32])
    def test_a_subnormal_survives_cancellation(self, k, dt):
        # 1 + tiny rounds to 1, so the plain sum loses tiny; the compensated
        # sums keep it, in float32 as in float64.
        tiny = np.finfo(dt).smallest_subnormal
        p = np.array([tiny, 1.0, -1.0], dtype=dt)
        assert mtl5.sum_k(p, k=1) == 0.0
        assert mtl5.sum_k(p, k) == float(tiny)


# ---------------------------------------------------------------------------
# What the wrappers accept (#235)
# ---------------------------------------------------------------------------
class TestInputTypes:
    """mtl5.sum_k / dot_k make the layout contiguous and widen integers, bools
    and float16 (mtl5/__init__.py `_ieee`). Anything else that is not float32
    or float64 is refused by the C++ overloads, never cast."""

    @pytest.mark.parametrize(
        "x",
        [
            np.ones(3, dtype=np.complex128),
            np.ones(3, dtype=np.complex64),
            np.ones((2, 2)),
            np.ones(3, dtype=np.longdouble),
            ["a", "b"],
        ],
        ids=["complex128", "complex64", "2-D", "longdouble", "strings"],
    )
    def test_refused(self, x):
        if isinstance(x, np.ndarray) and x.dtype == np.longdouble:
            if np.dtype(np.longdouble).itemsize == 8:
                pytest.skip("longdouble is float64 on this platform")
        with pytest.raises(TypeError):
            mtl5.sum_k(x)
        with pytest.raises(TypeError):
            mtl5.dot_k(x, x)

    @pytest.mark.parametrize("name", ["posit16", "fp16", "cfloat32", "takum32", "dd_cascade"])
    def test_a_non_ieee_container_is_refused(self, name):
        # The error-free transformations are defined for binary IEEE types
        # only; cfloat32 emulates binary32 but is not the hardware type.
        v = mtl5.convert(np.ones(3), name)
        with pytest.raises(TypeError):
            mtl5.sum_k(v)
        with pytest.raises(TypeError):
            mtl5.dot_k(v, v)

    @pytest.mark.parametrize("dt", [np.int8, np.int64, np.complex128])
    def test_a_native_non_float_container_is_refused(self, dt):
        # Containers pass through unconverted, so an integer DenseVector is
        # refused where an integer ndarray would be widened to float64.
        v = mtl5.vector(np.ones(3, dtype=dt))
        with pytest.raises(TypeError):
            mtl5.sum_k(v)
        with pytest.raises(TypeError):
            mtl5.dot_k(v, v)
        if dt is not np.complex128:
            assert mtl5.sum_k(np.ones(3, dtype=dt)) == 3.0

    def test_float16_is_summed_in_float32(self):
        x = np.array([2048, 1, -2048, 0.5], dtype=np.float16)
        assert mtl5.sum_k(x) == mtl5.sum_k(x.astype(np.float32)) == 1.5
        assert mtl5.dot_k(x, x) == mtl5.dot_k(x.astype(np.float32), x.astype(np.float32))

    def test_bool_is_float64(self):
        b = np.array([True, False, True])
        assert mtl5.sum_k(b) == 2.0
        assert mtl5.dot_k(b, b) == 2.0

    def test_a_read_only_array(self):
        x = np.array([1e16, 1.0, -1e16])
        x.flags.writeable = False
        assert mtl5.sum_k(x) == 1.0
        assert mtl5.dot_k(x, np.ones(3)) == 1.0
        assert mtl5.dot_k(x, x) == 2e32 + 1.0

    def test_a_zero_length_densevector(self):
        v = mtl5.vector(np.array([]))
        assert len(v) == 0
        assert mtl5.sum_k(v, k=10) == 0.0
        assert mtl5.dot_k(v, v, k=10) == 0.0

    def test_a_scalar_is_a_vector_of_one(self):
        """Accepted, as np.sum and np.dot accept one: np.ascontiguousarray
        makes a 0-d input 1-d (#235 asked to accept or refuse it, and pin
        which)."""
        assert mtl5.sum_k(5.0) == np.sum(5.0) == 5.0
        assert mtl5.sum_k(np.float32(2.5)) == 2.5
        assert mtl5.sum_k(np.array(7.0)) == 7.0
        assert mtl5.dot_k(2.0, 3.0) == np.dot(2.0, 3.0) == 6.0


def test_a_strided_integer_array_is_summed_exactly():
    """_ieee made it contiguous, then cast it: two copies, now one (#302)."""
    x = np.arange(20, dtype=np.int32)[::3]
    assert mtl5.sum_k(x) == float(x.sum())
    assert mtl5.dot_k(x, x) == float(x.astype(np.int64) @ x)
    h = np.arange(8, dtype=np.float16)[::2]
    assert mtl5.sum_k(h) == float(h.astype(np.float32).sum())
