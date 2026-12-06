"""Tests for the extended number types — cfloat32, the takums, and the cascades.

These five were bound for the number-system benchmarks (#69), which needed a
wider spread of formats than posit/fixpnt/lns gave us:

  cfloat32    IEEE binary32 through the emulation layer. The control: paired
              against hardware `float` it isolates emulation overhead from the
              cost of any particular format.
  takum32     the linear takum: tapered, with a different taper from posit's.
  takum16     the 16-bit takum, added later to compare against posit16 and
              fp16 at the same width.
  dd/td/qd    cascades of 2/3/4 doubles — the only bound formats carrying MORE
              precision than float64.

A caveat that shapes every tolerance below: convert() takes float64 in and
to_numpy() hands float64 back, so a cascade's extra precision is only
observable in INTERMEDIATE accumulation, never at the Python boundary. A
round-tripped qd_cascade is exactly as accurate as a round-tripped float64;
what it buys is that the dot product in between did not lose anything.
"""

from fractions import Fraction

import numpy as np
import numpy.testing as npt
import pytest

import mtl5

# Tolerances are for a round trip through float64, so they reflect each
# format's own precision — except the cascades, which are pinned at float64
# because that is what the boundary carries (see the module docstring).
EXTENDED = [
    ("cfloat32", 1e-6),
    ("takum16", 1e-2),  # ~11 bits near 1; a 48-term gemv loses 2e-3
    ("takum32", 1e-6),
    ("dd_cascade", 1e-14),
    ("td_cascade", 1e-14),
    ("qd_cascade", 1e-14),
]
EXTENDED_NAMES = [name for name, _ in EXTENDED]

# A single conversion rounds once, so it is held to half an ulp, not to the
# BLAS tolerances above: takum16's 1e-2 would pass a conversion that truncated,
# or one that rounded to 8 bits instead of 11 (#235). takum16 keeps 9 fraction
# bits at the smallest |x| of the round-trip grid (about 0.065) and 11 near 1;
# takum32 keeps 25 and 27; the cascades carry float64 through exactly.
ROUNDTRIP_RTOL = {
    "cfloat32": 2.0**-24,
    "takum16": 2.0**-10,
    "takum32": 2.0**-26,
    "dd_cascade": 0.0,
    "td_cascade": 0.0,
    "qd_cascade": 0.0,
}


@pytest.mark.parametrize("name, tol", EXTENDED)
class TestExtendedTypeBasics:
    def test_listed_in_dtypes(self, name, tol):
        assert name in mtl5.dtypes()

    def test_vector_factory_and_class(self, name, tol):
        factory = getattr(mtl5, f"vector_{name}")
        vec_cls = getattr(mtl5, f"DenseVector_{name}")

        v = factory(np.array([1.0, 2.0, 3.0, 4.0]))
        assert isinstance(v, vec_cls)
        assert v.dtype == name
        assert len(v) == 4

    def test_matrix_factory_and_class(self, name, tol):
        factory = getattr(mtl5, f"matrix_{name}")
        mat_cls = getattr(mtl5, f"DenseMatrix_{name}")

        A = np.arange(12, dtype=np.float64).reshape(3, 4)
        M = factory(A)
        assert isinstance(M, mat_cls)
        assert M.shape == (3, 4)
        npt.assert_allclose(M.to_numpy(), A, rtol=ROUNDTRIP_RTOL[name], atol=0)

    def test_convert_roundtrip(self, name, tol):
        x = np.linspace(-2.0, 2.0, 32)
        v = mtl5.convert(x, name)
        assert v.dtype == name
        npt.assert_allclose(v.to_numpy(), x, rtol=ROUNDTRIP_RTOL[name], atol=0)

    def test_small_integers_are_exact(self, name, tol):
        # Every one of these formats has enough significand to hold small
        # integers exactly, so this is a rounding-free check that conversion
        # is wired to the right type.
        x = np.array([0.0, 1.0, 2.0, 4.0, 8.0, -3.0])
        v = mtl5.convert(x, name)
        npt.assert_allclose(v.to_numpy(), x, rtol=0, atol=0)


@pytest.mark.parametrize("name, tol", EXTENDED)
class TestExtendedTypeBlas:
    """dot / gemv / gemm through the mixed-precision entry points."""

    @staticmethod
    def _operands(n=48, seed=0):
        rng = np.random.default_rng(seed)
        return (
            rng.standard_normal(n),
            rng.standard_normal(n),
            rng.standard_normal((n, n)),
            rng.standard_normal((n, n)),
        )

    def test_dot(self, name, tol):
        a, b, _, _ = self._operands()
        got = mtl5.mixed.dot(mtl5.convert(a, name), mtl5.convert(b, name))
        npt.assert_allclose(got, float(a @ b), rtol=tol)

    # gemv/gemm accuracy is stated NORMWISE, not elementwise. An elementwise
    # rtol is the wrong instrument here: a result entry that lands near zero
    # through cancellation has a large relative error while its absolute error
    # is negligible, so elementwise rtol reports a failure that says nothing
    # about the kernel. ||computed - exact|| / ||exact|| is the standard
    # measure and is what the benchmark reports too.
    @staticmethod
    def _rel_err(got, exact):
        return float(np.linalg.norm(got - exact) / np.linalg.norm(exact))

    def test_gemv(self, name, tol):
        a, _, A, _ = self._operands()
        y = mtl5.mixed.matvec(mtl5.convert(A, name), mtl5.convert(a, name))
        assert self._rel_err(np.asarray(y.to_numpy()), A @ a) < tol

    def test_gemm(self, name, tol):
        _, _, A, B = self._operands()
        C = mtl5.mixed.matmul(mtl5.convert(A, name), mtl5.convert(B, name))
        assert self._rel_err(np.asarray(C.to_numpy()), A @ B) < tol

    def test_two_norm(self, name, tol):
        a, _, _, _ = self._operands()
        got = mtl5.mixed.norm(mtl5.convert(a, name), 2)
        npt.assert_allclose(got, float(np.linalg.norm(a)), rtol=tol)


class TestExtendedTypeQuire:
    """Quire availability follows Universal's fdp.hpp, not our type list.

    cfloat has one, so cfloat32 accumulates exactly. takum and the cascades do
    not, and must reject accumulator='quire' at runtime with the same clean
    error native float gets — never a silent fallback to a lesser accumulator,
    which would quietly invalidate an exactness claim.
    """

    def test_cfloat32_supports_quire(self):
        rng = np.random.default_rng(1)
        a, b = rng.standard_normal(64), rng.standard_normal(64)
        got = mtl5.mixed.dot(
            mtl5.convert(a, "cfloat32"),
            mtl5.convert(b, "cfloat32"),
            accumulator="quire",
        )
        # An exact accumulation of binary32 products beats the same dot summed
        # in binary32, so compare against the float64 reference generously —
        # the point is that it ran and stayed accurate, not the exact digits.
        npt.assert_allclose(got, float(a @ b), rtol=1e-6)

    @pytest.mark.parametrize("name", ["takum32", "dd_cascade", "td_cascade", "qd_cascade"])
    def test_quire_rejected_where_unavailable(self, name):
        rng = np.random.default_rng(2)
        a, b = rng.standard_normal(16), rng.standard_normal(16)
        with pytest.raises(ValueError, match="quire"):
            mtl5.mixed.dot(mtl5.convert(a, name), mtl5.convert(b, name), accumulator="quire")

    @pytest.mark.parametrize("name", mtl5.dtypes())
    def test_advertised_accumulators_are_exactly_the_accepted_ones(self, name):
        """accumulators() must agree with what dot() actually takes, for EVERY
        bound dtype.

        Asserted by executing each advertised accumulator rather than comparing
        against a second hardcoded list, which would just be the same mistake
        written twice. accumulators() previously answered from a denylist of
        the native dtypes and so failed open — it advertised a quire for every
        other dtype, which was right only until takum32 and the cascades
        arrived without one.
        """
        rng = np.random.default_rng(5)
        a, b = rng.standard_normal(8), rng.standard_normal(8)
        va, vb = mtl5.convert(a, name), mtl5.convert(b, name)

        for acc in mtl5.mixed.accumulators(name):
            mtl5.mixed.dot(va, vb, accumulator=acc)  # must not raise

        if "quire" not in mtl5.mixed.accumulators(name):
            with pytest.raises(ValueError, match="quire"):
                mtl5.mixed.dot(va, vb, accumulator="quire")

    def test_accumulators_rejects_an_unknown_dtype(self):
        # The denylist form returned a quire-bearing list for any string at
        # all, including typos.
        with pytest.raises(ValueError):
            mtl5.mixed.accumulators("not_a_dtype")


class TestCfloat32IsEmulatedBinary32:
    """cfloat32 must round exactly like hardware binary32 — that equivalence is
    what makes it a valid control for emulation-overhead measurements. If it
    drifted from `float` semantics, a cfloat32/float ratio would be measuring
    two different computations."""

    def test_matches_numpy_float32_rounding(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(256) * 1e3
        got = mtl5.convert(x, "cfloat32").to_numpy()
        npt.assert_array_equal(got, x.astype(np.float32).astype(np.float64))

    def test_loses_precision_float64_keeps(self):
        # 1 + 2^-40 is representable in binary64 and not in binary32.
        x = np.array([1.0 + 2.0**-40])
        assert mtl5.convert(x, "cfloat32").to_numpy()[0] == 1.0

    # The edges of binary32, compared bit for bit with np.float32 (#235).
    F32_MAX = float(np.finfo(np.float32).max)  # 2^128 - 2^104
    # Halfway from F32_MAX to 2^128, where binary32 overflows. F32_MAX's
    # significand is odd, so the tie goes to infinity.
    OVERFLOW_MIDPOINT = 2.0**128 - 2.0**103
    TINY = 2.0**-149  # the smallest binary32 subnormal
    EDGES = {
        "max": F32_MAX,
        "just under the overflow midpoint": float(np.nextafter(OVERFLOW_MIDPOINT, 0.0)),
        "at the overflow midpoint, a tie to inf": OVERFLOW_MIDPOINT,
        "just over the overflow midpoint": float(np.nextafter(OVERFLOW_MIDPOINT, np.inf)),
        "between the midpoint and 2^128": F32_MAX * (1 + 2.0**-24),
        "past 3.4e38": 3.5e38,
        "far past": 1e39,
        "far past, negative": -1e39,
        "inf": np.inf,
        "-inf": -np.inf,
        "-0.0": -0.0,
        "subnormal": 1e-40,
        "smallest subnormal": TINY,
        "half the smallest, a tie to 0": TINY / 2,
        "just over half the smallest": TINY * 0.5000001,
        "below half the smallest": TINY / 4,
        "1.5 tiny, a tie up to even": TINY * 1.5,
        "2.5 tiny, a tie down to even": TINY * 2.5,
        "-2.5 tiny": -TINY * 2.5,
        "1 + 2^-24, a tie to 1": 1.0 + 2.0**-24,
        "1 + 3 * 2^-24, a tie up to even": 1.0 + 3 * 2.0**-24,
        "1 + 2^-24 + 2^-50, past the tie": 1.0 + 2.0**-24 + 2.0**-50,
    }

    @pytest.mark.parametrize("label", list(EDGES))
    def test_edges_match_numpy_float32_bit_for_bit(self, label):
        x = np.array([self.EDGES[label]])
        got = mtl5.convert(x, "cfloat32").to_numpy()
        with np.errstate(over="ignore"):
            want = x.astype(np.float32).astype(np.float64)
        assert got.view(np.uint64)[0] == want.view(np.uint64)[0], (got[0], want[0])

    def test_nan_stays_nan(self):
        got = mtl5.convert(np.array([np.nan, 1.0]), "cfloat32").to_numpy()
        assert np.isnan(got[0]) and got[1] == 1.0
        m = mtl5.convert(np.array([[np.nan, -0.0]]), "cfloat32").to_numpy()
        assert np.isnan(m[0, 0]) and np.signbit(m[0, 1])


class TestTakumEdges:
    """The linear takum at its edges (#235): round to nearest, ties to even;
    saturation at maxpos and minpos, about 2^255 and 2^-255, never infinity or
    zero; and NaR, its one non-real, for NaN and both infinities."""

    # Fraction bits in [1, 2): n - 5 (sign, direction, 3 regime bits, and a
    # characteristic of 0 that takes no bits).
    FRACTION_BITS = {"takum16": 11, "takum32": 27}

    @pytest.mark.parametrize("name", ["takum16", "takum32"])
    def test_rounds_to_nearest_ties_to_even_on_the_grid(self, name):
        p = self.FRACTION_BITS[name]
        ulp = 2.0**-p
        rng = np.random.default_rng(6)
        j = rng.integers(0, 2**p - 1, size=200).astype(np.float64)
        c = lambda x: mtl5.convert(np.asarray(x), name).to_numpy()  # noqa: E731
        # Below and above the midpoint go to the nearer neighbour.
        npt.assert_array_equal(c(1 + (j + 0.25) * ulp), 1 + j * ulp)
        npt.assert_array_equal(c(1 + (j + 0.75) * ulp), 1 + (j + 1) * ulp)
        # At it, to the even one: a truncating or ties-away conversion fails.
        even = j + (j % 2)
        npt.assert_array_equal(c(1 + (j + 0.5) * ulp), 1 + even * ulp)

    @pytest.mark.parametrize("name", ["takum16", "takum32"])
    def test_the_grid_is_exact(self, name):
        # Every point of the grid is representable, and one bit finer is not.
        p = self.FRACTION_BITS[name]
        c = lambda x: mtl5.convert(np.asarray(x), name).to_numpy()  # noqa: E731
        assert c([1 + 2.0**-p])[0] == 1 + 2.0**-p
        assert c([1 + 2.0 ** -(p + 1)])[0] == 1.0  # a tie, to the even 1

    @pytest.mark.parametrize("name", ["takum16", "takum32"])
    def test_overflow_saturates_at_maxpos(self, name):
        big = np.array([1e300, np.finfo(np.float64).max, 2.0**256, -1e300])
        got = mtl5.convert(big, name).to_numpy()
        maxpos = got[0]
        assert np.isfinite(got).all()
        assert 2.0**254 < maxpos <= 2.0**255
        npt.assert_array_equal(got, [maxpos, maxpos, maxpos, -maxpos])
        # maxpos is reached, not passed: the largest finite value converts to
        # itself.
        assert mtl5.convert(np.array([maxpos]), name).to_numpy()[0] == maxpos

    @pytest.mark.parametrize("name", ["takum16", "takum32"])
    def test_underflow_saturates_at_minpos_not_zero(self, name):
        tiny = np.array([1e-300, 5e-324, -1e-300])
        got = mtl5.convert(tiny, name).to_numpy()
        minpos = got[0]
        assert 2.0**-256 <= minpos < 2.0**-254
        npt.assert_array_equal(got, [minpos, minpos, -minpos])
        assert mtl5.convert(np.array([0.0]), name).to_numpy()[0] == 0.0

    @pytest.mark.parametrize("name", ["takum16", "takum32"])
    def test_nan_and_infinities_are_nar(self, name):
        got = mtl5.convert(np.array([np.nan, np.inf, -np.inf, 1.0]), name).to_numpy()
        assert np.isnan(got[:3]).all()
        assert got[3] == 1.0


class TestCascadesExceedFloat64Internally:
    """The cascades' reason for existing: intermediate accumulation that
    float64 cannot do. The boundary is float64 either way, so this has to be
    measured on a sum whose ERROR is visible after rounding back."""

    def test_cascade_dot_beats_float64_on_a_cancelling_sum(self):
        # Classic catastrophic-cancellation pattern: large terms that cancel,
        # leaving a small exact answer. float64 loses the low bits during
        # accumulation; a cascade carries them.
        n = 1000
        rng = np.random.default_rng(4)
        a = rng.standard_normal(n) * 1e8
        b = np.ones(n)

        # The reference is summed as exact rationals, then rounded once. This
        # assertion is an EQUALITY, so it cannot rest on math.fsum: CPython
        # documents that on builds whose C library adds in extended precision,
        # an intermediate sum can double-round and leave fsum off by one ulp.
        # That caveat is tolerable when the claim is "within a tolerance" (it
        # is how the accumulator tests state theirs) and not tolerable here.
        # Fraction has no such caveat — the sum is exact by construction and
        # float() rounds it correctly exactly once.
        exact_rational = sum(Fraction(float(ai)) * Fraction(float(bi)) for ai, bi in zip(a, b))
        exact = float(exact_rational)

        naive = float(np.dot(a, b))
        cascade = mtl5.mixed.dot(mtl5.convert(a, "qd_cascade"), mtl5.convert(b, "qd_cascade"))

        err_naive = abs(naive - exact)
        err_cascade = abs(cascade - exact)
        # The cascade must be at least as good, and the inputs are exactly
        # representable, so it should be exact.
        assert err_cascade <= err_naive
        assert err_cascade == 0.0
        # Guard the premise: if float64 also happened to be exact here, the
        # test would pass while demonstrating nothing about the cascade.
        assert err_naive > 0.0

    @staticmethod
    def _ill_conditioned(cond, m=3):
        """m rows x_i and m columns y_i whose dots are ill-conditioned (GenDot),
        with each dot's correctly rounded value."""
        gs = [mtl5.generators.gen_dot(64, cond, seed=s) for s in range(m)]
        X = np.vstack([np.asarray(g.x) for g in gs])
        Y = np.column_stack([np.asarray(g.y) for g in gs])
        return X, Y, np.array([g.dot for g in gs])

    # At cond 1e20 a float64 dot has no correct digit. dd (106 bits) keeps
    # about 1e20 * 2^-106 * n ~ 1e-10 of relative error; td and qd (159 and
    # 212 bits) are correctly rounded. Measured: f64 4.7e4, dd 6e-12, td 0.
    CASCADE_REL_ERR = {"dd_cascade": 1e-9, "td_cascade": 0.0, "qd_cascade": 0.0}

    @pytest.mark.parametrize("name", ["dd_cascade", "td_cascade", "qd_cascade"])
    def test_cascade_gemm_beats_float64_on_ill_conditioned_products(self, name):
        X, Y, exact = self._ill_conditioned(1e20)
        f64_err = np.abs(np.diag(X @ Y) - exact) / np.abs(exact)
        assert f64_err.max() > 1.0  # the premise: float64 gets nothing right
        C = mtl5.mixed.matmul(mtl5.convert(X, name), mtl5.convert(Y, name)).to_numpy()
        err = np.abs(np.diag(C) - exact) / np.abs(exact)
        assert err.max() <= self.CASCADE_REL_ERR[name]

    @pytest.mark.parametrize("name", ["dd_cascade", "td_cascade", "qd_cascade"])
    def test_cascade_gemv_beats_float64_on_an_ill_conditioned_product(self, name):
        X, Y, exact = self._ill_conditioned(1e20, m=1)
        A = np.vstack([X[0], 2 * X[0]])  # scaling by 2 is exact
        y = Y[:, 0]
        want = np.array([exact[0], 2 * exact[0]])
        assert np.max(np.abs(A @ y - want) / np.abs(want)) > 1e-3
        got = mtl5.mixed.matvec(mtl5.convert(A, name), mtl5.convert(y, name)).to_numpy()
        assert np.max(np.abs(got - want) / np.abs(want)) <= self.CASCADE_REL_ERR[name]

    @pytest.mark.parametrize("name", ["dd_cascade", "td_cascade", "qd_cascade"])
    def test_cascade_roundtrip_is_float64_exact(self, name):
        # Boundary precision is float64 by construction — assert it rather than
        # leave a reader wondering whether the extra digits survive convert().
        x = np.array([1.0 + 2.0**-40, np.pi, 1e-300, 1e300])
        npt.assert_array_equal(mtl5.convert(x, name).to_numpy(), x)
