"""Tests for dense vector operations across multiple precisions."""

import numpy as np
import numpy.testing as npt
import pytest

import mtl5


class TestZeroCopyVectorF64:
    def test_zero_copy_from_numpy(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        v = mtl5.vector(a)
        assert isinstance(v, mtl5.DenseVector_f64)
        assert v.is_view
        assert len(v) == 3

    def test_shares_memory(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        v = mtl5.vector(a)
        # Modify via MTL5 view → visible in NumPy
        v[0] = 99.0
        assert a[0] == 99.0

    def test_numpy_to_mtl5_to_numpy_shares_memory(self):
        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        v = mtl5.vector(a)
        b = v.to_numpy()
        # Modify via returned NumPy array → visible in original
        b[2] = 42.0
        assert a[2] == 42.0

    def test_modify_numpy_visible_in_mtl5(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        v = mtl5.vector(a)
        a[1] = -7.0
        assert v[1] == -7.0

    def test_copy_is_independent(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        v = mtl5.vector_copy(a)
        assert not v.is_view
        v[0] = 99.0
        assert a[0] == 1.0  # original unchanged

    def test_dtype(self):
        v = mtl5.vector(np.array([1.0], dtype=np.float64))
        assert v.dtype == "f64"

    def test_device(self):
        v = mtl5.vector(np.array([1.0]))
        assert v.device == "cpu"

    def test_repr(self):
        v = mtl5.vector(np.array([1.0, 2.0]))
        r = repr(v)
        assert "DenseVector_f64" in r
        assert "view" in r
        assert "cpu" in r

    def test_index_error(self):
        v = mtl5.vector(np.array([1.0, 2.0]))
        with pytest.raises(IndexError):
            _ = v[5]


class TestZeroCopyVectorF32:
    def test_zero_copy_f32(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        v = mtl5.vector(a)
        assert isinstance(v, mtl5.DenseVector_f32)
        assert v.is_view
        assert v.dtype == "f32"

    def test_shares_memory_f32(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        v = mtl5.vector(a)
        v[0] = 99.0
        assert a[0] == np.float32(99.0)

    def test_to_numpy_preserves_dtype(self):
        a = np.array([1.0, 2.0], dtype=np.float32)
        v = mtl5.vector(a)
        result = v.to_numpy()
        assert result.dtype == np.float32


class TestZeroCopyVectorInt:
    def test_i32(self):
        a = np.array([10, 20, 30], dtype=np.int32)
        v = mtl5.vector(a)
        assert isinstance(v, mtl5.DenseVector_i32)
        assert v.dtype == "i32"
        assert v[2] == 30

    def test_i64(self):
        a = np.array([10, 20, 30], dtype=np.int64)
        v = mtl5.vector(a)
        assert isinstance(v, mtl5.DenseVector_i64)
        assert v.dtype == "i64"


class TestNarrowIntegerStorage:
    """int8 / int16 / uint8 — the operand types of MTL5's widening integer
    kernels. Storage only for now: see TestNarrowIntegerHasNoArithmetic."""

    NARROW = [(np.int8, "i8"), (np.int16, "i16"), (np.uint8, "u8")]

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_dispatches_to_its_own_type(self, dt, suffix):
        """The bug this closes: with no i8/i16/u8 overload registered, nanobind's
        converting second pass handed these to the float overload (registered
        first), so `vector(int8 array)` returned a DenseVector_f32 that reported
        is_view=True while being a view of the converted temporary."""
        v = mtl5.vector(np.array([10, 20, 30], dtype=dt))
        assert isinstance(v, getattr(mtl5, f"DenseVector_{suffix}"))
        assert v.dtype == suffix
        assert v[2] == 30

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_is_actually_zero_copy(self, dt, suffix):
        """`is_view` alone would not have caught the old behaviour — the view of
        the converted temporary reported True. Writing through the NumPy array
        is what distinguishes an alias from a copy."""
        a = np.array([10, 20, 30], dtype=dt)
        v = mtl5.vector(a)
        assert v.is_view
        a[0] = 99
        assert v[0] == 99, "the vector must alias the NumPy buffer, not a copy"

    @pytest.mark.parametrize("dt,suffix", NARROW, ids=[s for _, s in NARROW])
    def test_matrix_and_round_trip(self, dt, suffix):
        base = np.arange(6, dtype=dt).reshape(2, 3)
        m = mtl5.matrix(base)
        assert isinstance(m, getattr(mtl5, f"DenseMatrix_{suffix}"))
        assert m.dtype == suffix
        np.testing.assert_array_equal(m.to_numpy(), base)
        assert m.to_numpy().dtype == np.dtype(dt)


class TestNarrowIntegerHasNoArithmetic:
    """`dot`, `norm` and `__matmul__` are deliberately not registered for
    i8/i16/u8.

    All three default to accumulating in the ELEMENT type, which on 8- and
    16-bit operands overflows almost immediately. One input covers all of them,
    since each sums the same six products — vectors of six 100s, and a 6x6 of
    100s. Exact dot and exact A@A element are both 60000; exact two_norm is
    244.9490. Measured:

        dot       i8 -> 96       i16 -> -5536    u8 -> 96
        two_norm  i8 -> 9.798    i16 -> nan      u8 -> 9.798
        A @ A     i8 -> 96       i16 -> -5536    u8 -> 96

    two_norm is sqrt(dot), which is what makes the i16 nan legible: the sum
    wrapped negative, and sqrt(-5536) has no answer to give.

    These are MTL5's documented two's-complement wrapping and become correct
    once an int32 accumulator is supplied. i16 has real headroom — a 2x2 of
    100s gives the exact 20000 — so its failure needs a longer k rather than
    being immediate, but that is a difference of degree: k=4 already wraps it,
    and nothing in the API tells a caller where the edge is.

    A TypeError is the honest answer until the accumulator exists. If this test
    starts failing because someone registered the generic overloads, the fix is
    the accumulator, not deleting the test.
    """

    @pytest.mark.parametrize("dt", [np.int8, np.int16, np.uint8], ids=["i8", "i16", "u8"])
    def test_dot_is_not_offered(self, dt):
        v = mtl5.vector(np.full(6, 100, dtype=dt))
        with pytest.raises(TypeError):
            mtl5.dot(v, v)

    @pytest.mark.parametrize("dt", [np.int8, np.int16, np.uint8], ids=["i8", "i16", "u8"])
    def test_norm_is_not_offered(self, dt):
        v = mtl5.vector(np.full(6, 100, dtype=dt))
        with pytest.raises(TypeError):
            mtl5.norm(v, 2)

    @pytest.mark.parametrize("dt", [np.int8, np.int16, np.uint8], ids=["i8", "i16", "u8"])
    def test_matmul_is_not_offered(self, dt):
        """`register_native_matrix` registers `__matmul__` on the class itself,
        so splitting norm/dot out of `register_native` was not enough — the
        narrow types still exposed a matrix product that accumulates in the
        element type (a 6x6 of 100s gave 96 where the answer is 60000)."""
        m = mtl5.matrix(np.full((6, 6), 100, dtype=dt))
        with pytest.raises(TypeError):
            m @ m

    @pytest.mark.parametrize("dt", [np.int8, np.int16, np.uint8], ids=["i8", "i16", "u8"])
    def test_matvec_is_not_offered(self, dt):
        m = mtl5.matrix(np.full((6, 6), 100, dtype=dt))
        v = mtl5.vector(np.full(6, 100, dtype=dt))
        with pytest.raises(TypeError):
            m @ v

    def test_existing_types_keep_their_matmul(self):
        """The split must not have removed arithmetic from f32/f64/i32/i64."""
        for dt in (np.float64, np.float32, np.int32, np.int64):
            a = np.eye(2, dtype=dt) * 3
            m = mtl5.matrix(a)
            np.testing.assert_array_equal((m @ m).to_numpy(), a @ a)


class TestNonContiguous:
    """A non-contiguous array is rejected rather than silently repacked.

    This used to be accepted, and what it did was worse than the old docstring
    said. nanobind's converting pass repacks layout AND dtype together, and it
    takes the first overload that converts — which is float32. So a float64
    slice came back as a *float32* vector, losing precision, while reporting
    `is_view=True` and not aliasing anything:

        a = np.array([0.1, 1.0, 0.2, 2.0, 0.3, 3.0])
        mtl5.vector(a[::2])[0]  ->  0.10000000149011612   (exact f64: 0.1)

    The values in the old test (1.0, 3.0, 5.0) are exact in float32, which is
    why it never noticed. `.noconvert()` on the factories makes this a
    TypeError; `np.ascontiguousarray` is the deliberate way to ask for the copy.
    """

    def test_non_contiguous_is_rejected(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        with pytest.raises(TypeError):
            mtl5.vector(a[::2])

    def test_ascontiguousarray_is_the_way_through(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        v = mtl5.vector(np.ascontiguousarray(a[::2]))
        assert isinstance(v, mtl5.DenseVector_f64), "and it keeps float64"
        assert len(v) == 3
        assert v[1] == pytest.approx(3.0)
        # An explicit copy, so mutation does not reach the source -- same
        # end behaviour as before, but now the caller asked for it.
        v[0] = 99.0
        assert a[0] == 1.0

    def test_a_float64_slice_no_longer_becomes_float32(self):
        """The regression this closes: silent precision loss on ordinary
        slicing. 0.1 is not representable in float32."""
        a = np.array([0.1, 1.0, 0.2, 2.0, 0.3, 3.0], dtype=np.float64)
        with pytest.raises(TypeError):
            mtl5.vector(a[::2])
        v = mtl5.vector(np.ascontiguousarray(a[::2]))
        assert v[0] == 0.1, "float64 must survive the round trip exactly"


class TestFactoryRejectsUnregisteredDtypes:
    """`.noconvert()` also stops unregistered dtypes being silently converted.

    Before, `mtl5.vector(np.arange(4, dtype=np.float16))` returned a
    DenseVector_f32 reporting is_view=True — a view of the converted temporary,
    so writes through the NumPy array were invisible.
    """

    @pytest.mark.parametrize(
        "dt",
        [np.float16, np.uint16, np.uint64],
        ids=["f16", "u16", "u64"],
    )
    def test_unregistered_dtype_raises(self, dt):
        with pytest.raises(TypeError):
            mtl5.vector(np.arange(4, dtype=dt))

    @pytest.mark.parametrize(
        "dt",
        [
            np.float32,
            np.float64,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint32,
            np.complex64,
            np.complex128,
        ],
    )
    def test_registered_dtypes_still_dispatch_exactly(self, dt):
        v = mtl5.vector(np.arange(4, dtype=dt))
        assert v.to_numpy().dtype == np.dtype(dt)


class TestNorm:
    def test_l2_norm_f64(self):
        a = np.array([3.0, 4.0], dtype=np.float64)
        assert mtl5.norm(a) == pytest.approx(5.0)

    def test_l2_norm_f32(self):
        a = np.array([3.0, 4.0], dtype=np.float32)
        assert mtl5.norm(a) == pytest.approx(5.0, rel=1e-6)

    def test_norm_on_view(self):
        a = np.array([3.0, 4.0])
        v = mtl5.vector(a)
        assert mtl5.norm(v) == pytest.approx(5.0)

    def test_l1_norm(self):
        a = np.array([-3.0, 4.0])
        assert mtl5.norm(a, ord=1) == pytest.approx(7.0)

    def test_linf_norm(self):
        a = np.array([-3.0, 4.0, -1.0])
        assert mtl5.norm(a, ord=-1) == pytest.approx(4.0)

    def test_norm_matches_numpy(self, rng):
        a = rng.standard_normal(100)
        npt.assert_allclose(mtl5.norm(a), np.linalg.norm(a), rtol=1e-14)

    def test_norm_f32_matches_numpy(self, rng):
        a = rng.standard_normal(100).astype(np.float32)
        npt.assert_allclose(mtl5.norm(a), np.linalg.norm(a), rtol=1e-5)


class TestDot:
    def test_dot_f64(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float64)
        assert mtl5.dot(a, b) == pytest.approx(32.0)

    def test_dot_on_views(self):
        a_np = np.array([1.0, 2.0, 3.0])
        b_np = np.array([4.0, 5.0, 6.0])
        a = mtl5.vector(a_np)
        b = mtl5.vector(b_np)
        assert mtl5.dot(a, b) == pytest.approx(32.0)

    def test_dot_f32(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        assert mtl5.dot(a, b) == pytest.approx(32.0, rel=1e-6)

    def test_dot_i32(self):
        a = np.array([1, 2, 3], dtype=np.int32)
        b = np.array([4, 5, 6], dtype=np.int32)
        assert mtl5.dot(a, b) == pytest.approx(32.0)

    def test_dot_matches_numpy(self, rng):
        a = rng.standard_normal(200)
        b = rng.standard_normal(200)
        npt.assert_allclose(mtl5.dot(a, b), np.dot(a, b), rtol=1e-14)

    def test_dot_length_mismatch(self):
        with pytest.raises(ValueError):
            mtl5.dot(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))


class TestDeviceAPI:
    def test_devices(self):
        devs = mtl5.devices()
        assert "cpu" in devs

    def test_to_cpu(self):
        a = np.array([1.0, 2.0, 3.0])
        v = mtl5.vector(a)
        v2 = v.to("cpu")
        assert v2.device == "cpu"
        assert not v2.is_view  # to() returns an owning copy

    def test_to_unknown_device_raises(self):
        v = mtl5.vector(np.array([1.0]))
        with pytest.raises(RuntimeError, match="not available"):
            v.to("gpu")


# --- i32/i64 accumulate wider (#301) ----------------------------------------
# dot, norm and matmul summed in the element type and wrapped: norm of one
# int64 2**40 was 0.0 and three int32 50000s dotted to -1089934592. The user's
# decision: they accumulate wider. dot and matmul sum the exact products in
# 128 bits; norm sums in double.


class TestIntegerOpsAccumulateWider:
    @pytest.mark.parametrize("wrap", [np.asarray, mtl5.vector], ids=["ndarray", "vector"])
    def test_int32_dot_past_the_int32_range(self, wrap):
        x = wrap(np.full(3, 50000, np.int32))
        assert mtl5.dot(x, x) == 7.5e9

    @pytest.mark.parametrize("wrap", [np.asarray, mtl5.vector], ids=["ndarray", "vector"])
    def test_int64_norm_of_a_large_entry(self, wrap):
        assert mtl5.norm(wrap(np.array([2**40], np.int64))) == 2.0**40

    @pytest.mark.parametrize("ord_", [1, 2, -1])
    def test_int32_norms(self, ord_):
        x = np.full(6, 100000, np.int32)
        expect = {1: 6e5, 2: np.sqrt(6) * 1e5, -1: 1e5}[ord_]
        assert mtl5.norm(x, ord_) == pytest.approx(expect, rel=1e-15)

    def test_int64_norm_of_the_most_negative_value(self):
        """abs(INT64_MIN) does not fit in int64; the norm takes it in double."""
        x = np.array([np.iinfo(np.int64).min], np.int64)
        assert mtl5.norm(x, 1) == mtl5.norm(x, -1) == 2.0**63

    def test_int64_dot_is_exact_before_rounding(self):
        """Products past 2**64 are summed exactly: the int64 sum here would
        wrap, and a float64 one would lose the +-1 terms entirely."""
        a = np.array([2**40, 1, -(2**40)], np.int64)
        b = np.array([2**40, 1, 2**40], np.int64)
        assert mtl5.dot(a, b) == 1.0

    def test_int64_dot_rounds_once(self):
        a = np.array([3037000499, 7], np.int64)
        exact = 3037000499**2 + 49
        assert mtl5.dot(a, a) == float(exact)

    def test_int64_dot_reaches_the_128_bit_sum(self):
        """Every other test's sum fits int64; this one is 2**125 (#312). A pin
        of the 128-bit branch: 2**125 is exact under either rounding, so it
        does not tell round-once from round-twice (the next test does)."""
        x = np.array([2**62, 2**62], np.int64)
        assert mtl5.dot(x, x) == 2.0**125

    def test_int64_dot_past_int64_rounds_once(self):
        """hi * 2**64 + lo rounded twice gave ...443e+36, 1 ulp low (#312)."""
        a = np.array([6185790146177360691, -6034810765211066763], np.int64)
        b = np.array([781024633590528536, -169538841724490174], np.int64)
        exact = 6185790146177360691 * 781024633590528536 + 6034810765211066763 * 169538841724490174
        assert mtl5.dot(a, b) == float(exact) == 5.854389309546444e36

    def test_int64_dot_rounds_once_in_a_fuzz(self):
        """float(int) rounds Python's exact integer once, to nearest even."""
        rng = np.random.default_rng(12)
        info = np.iinfo(np.int64)
        for _ in range(3000):
            n = int(rng.integers(1, 5))
            a = rng.integers(info.min, info.max, n, dtype=np.int64, endpoint=True)
            b = rng.integers(info.min, info.max, n, dtype=np.int64, endpoint=True)
            exact = sum(int(x) * int(y) for x, y in zip(a, b, strict=True))
            if abs(exact) < 2**127:
                assert mtl5.dot(a, b) == float(exact), (a, b)

    @pytest.mark.parametrize("dt", [np.int32, np.int64])
    def test_fast_and_exact_paths_agree(self, dt):
        """Below the magnitude bound the sums run in plain int64, above it in
        the 128-bit sum (#312). Both give NumPy's exact result where it fits.
        A pin: the 128-bit sum gave these results before the fast path too."""
        rng = np.random.default_rng(3)
        info = np.iinfo(dt)
        for hi in (100, 2**15, int(info.max)):
            a = rng.integers(-hi, hi, (7, 9), dtype=dt, endpoint=True)
            b = rng.integers(-hi, hi, (9, 5), dtype=dt, endpoint=True)
            exact = [
                [sum(int(a[i, p]) * int(b[p, j]) for p in range(9)) for j in range(5)]
                for i in range(7)
            ]
            fits = all(info.min <= v <= info.max for row in exact for v in row)
            if fits:
                got = (mtl5.matrix(a) @ mtl5.matrix(b)).to_numpy()
                assert got.tolist() == exact
            else:
                with pytest.raises(OverflowError):
                    mtl5.matrix(a) @ mtl5.matrix(b)
            exact_dot = sum(int(u) * int(v) for u, v in zip(a[0], a[1], strict=True))
            assert mtl5.dot(a[0], a[1]) == float(exact_dot)

    @pytest.mark.parametrize("dt", [np.int32, np.int64])
    def test_the_wide_sum_succeeds_where_the_entries_cancel(self, dt):
        """Past the bound max|A| max|B| k < 2**62 the products are summed in
        128 bits. test_fast_and_exact_paths_agree's int32 maximum always
        overflows, so it reached only the raise (#319): here the products
        cancel and the entry is 0."""
        top = int(np.iinfo(dt).max)
        a = np.array([[top, -top], [-top, top]], dt)
        b = np.array([[top, 1], [top, 1]], dt)
        assert top * top * 2 >= 2**62  # past the bound: the 128-bit sum
        assert (mtl5.matrix(a) @ mtl5.matrix(b)).to_numpy().tolist() == [[0, 0], [0, 0]]

    def test_int32_matvec(self):
        a = np.full((2, 3), 20000, np.int32)
        x = np.array([20000, 20000, -20000], np.int32)
        np.testing.assert_array_equal((mtl5.matrix(a) @ mtl5.vector(x)).to_numpy(), a @ x)
        big = np.full(3, 50000, np.int32)  # 7.5e9 does not fit int32
        with pytest.raises(OverflowError, match="does not fit in i32"):
            mtl5.matrix(np.full((2, 3), 50000, np.int32)) @ mtl5.vector(big)

    def test_int64_dot_beyond_128_bits_raises(self):
        x = np.full(4, np.iinfo(np.int64).min, np.int64)  # 4 * 2**126 = 2**128
        with pytest.raises(OverflowError, match="128 bits"):
            mtl5.dot(x, x)

    def test_partial_sums_may_leave_128_bits(self):
        """Eight products of 2**124 reach 2**127, out of range, and eight more
        bring the exact sum back to 0: the wrap is counted, not sticky."""
        a = np.full(16, 2**62, np.int64)
        b = np.array([2**62] * 8 + [-(2**62)] * 8, np.int64)
        assert mtl5.dot(a, b) == 0.0
        assert mtl5.dot(-a, b) == 0.0
        m = mtl5.matrix(a.reshape(1, 16)) @ mtl5.matrix(b.reshape(16, 1))
        assert m.to_numpy()[0, 0] == 0

    def test_int32_matmul_exact_when_it_fits(self):
        a = np.full((3, 3), 20000, np.int32)  # entries 1.2e9 < 2**31
        m = mtl5.matrix(a)
        np.testing.assert_array_equal((m @ m).to_numpy(), np.full((3, 3), 1_200_000_000))

    def test_int32_matmul_that_does_not_fit_raises(self):
        """The exact entry is 7.5e9: it no longer wraps to -1089934592."""
        m = mtl5.matrix(np.full((3, 3), 50000, np.int32))
        with pytest.raises(OverflowError, match="does not fit in i32"):
            m @ m

    def test_int64_matmul_and_matvec(self):
        a = np.full((3, 3), 50000, np.int64)
        m = mtl5.matrix(a)
        np.testing.assert_array_equal((m @ m).to_numpy(), a @ a)
        x = np.array([2**40, -1, 3], np.int64)
        np.testing.assert_array_equal((m @ mtl5.vector(x)).to_numpy(), a @ x)

    @pytest.mark.parametrize("dt", [np.int32, np.int64])
    def test_empty_product_with_a_huge_inner_dimension(self, dt):
        """A (0, 2**40) x (2**40, 0) product of zero-size operands is empty.
        exact_int_matmul returns before allocating its column buffer, which
        here would be 2**40 entries (CodeRabbit on #303). gcc at -O3 elides
        the unused buffer anyway, so on Linux this pins the result rather than
        failing before the fix."""
        k = 2**40
        out = mtl5.matrix(np.zeros((0, k), dt)) @ mtl5.matrix(np.zeros((k, 0), dt))
        assert out.to_numpy().shape == (0, 0)

    @pytest.mark.parametrize("dt", [np.int32, np.int64])
    def test_a_zero_inner_dimension_gives_zeros(self, dt):
        """(2, 0) x (0, 3) takes the fast path with no row of B to read
        (local CodeRabbit review)."""
        out = mtl5.matrix(np.zeros((2, 0), dt)) @ mtl5.matrix(np.zeros((0, 3), dt))
        np.testing.assert_array_equal(out.to_numpy(), np.zeros((2, 3), dt))

    def test_int64_matmul_entry_past_int64_raises(self):
        a = np.full((2, 2), 2**32, np.int64)  # entry 2 * 2**64
        m = mtl5.matrix(a)
        with pytest.raises(OverflowError, match="does not fit in i64"):
            m @ m


class TestNdarrayDtypesAreNotConverted:
    """The ndarray norm/dot overloads were not noconvert, so a dtype with no
    overload went to the float32 one (#301)."""

    def test_uint32_dot_is_exact(self):
        x = np.array([16777217], np.uint32)  # 2**24 + 1: not a float32
        assert mtl5.dot(x, x) == 16777217.0**2

    @pytest.mark.parametrize("dt", [np.int8, np.int16, np.uint8, np.uint16, np.uint32])
    def test_narrow_ints_widen_exactly(self, dt):
        """The sum of squares is odd and past 2**25, so the float32 overload
        these went to before #303 rounds it (#312: 3, 4, 12 did not)."""
        top = int(np.iinfo(dt).max)
        n = 2**25 // top**2 + 2
        x = np.array([top] * n + [1], dt)
        exact = n * top**2 + 1
        assert exact > 2**25 and exact % 2 == 1
        assert mtl5.dot(x, x) == float(exact)
        assert mtl5.norm(x) == pytest.approx(np.sqrt(float(exact)), rel=1e-15)

    def test_uint8_norm_is_not_float32(self):
        assert mtl5.norm(np.ones(3, np.uint8)) == np.sqrt(3.0)

    def test_float16_is_accepted(self):
        """float16 went to float32 before #303 too, and float16 to float32 is
        exact, so no value tells the routes apart: this pins that float16 is
        taken, not refused, and computed in float32 (#312)."""
        x = np.array([0.1, 3.0], np.float16)
        assert mtl5.dot(x, x) == pytest.approx(float(np.dot(x.astype(np.float64), x)), rel=1e-7)

    def test_mixed_int_widths(self):
        """3 * (2**24 + 1) is no float32 (#312: 3 * 2**40 was)."""
        a = np.array([3, 1], np.int32)
        b = np.array([2**24 + 1, 2**40], np.int64)
        assert mtl5.dot(a, b) == float(3 * (2**24 + 1) + 2**40)
        assert mtl5.dot(b, a) == float(3 * (2**24 + 1) + 2**40)

    @pytest.mark.parametrize("dt", [np.uint64, np.bool_])
    def test_other_dtypes_are_refused(self, dt):
        with pytest.raises(TypeError, match="Cast it first"):
            mtl5.norm(np.ones(3, dt))

    @pytest.mark.parametrize(
        ("da", "db", "expect"),
        [
            (np.int32, np.float64, 6.5),
            (np.int64, np.float32, 6.5),
            (np.int32, np.complex128, 6.5 + 0j),
        ],
    )
    def test_an_integer_with_a_float_takes_numpys_result_type(self, da, db, expect):
        """Converting, an int32/float64 pair matched the complex overload and
        came back (6.5+0j) (CodeRabbit on #303)."""
        a, b = np.array([1, 2], da), np.array([1.5, 2.5], db)
        got = mtl5.dot(a, b)
        assert got == expect and type(got) is type(expect)
        assert mtl5.dot(b, a) == expect

    def test_complex_norm_does_not_convert(self):
        """sqrt(1 + 1e-10) is 1.0 in complex64: only complex128 keeps it
        (#312: the norm 5 of [3, 4j] is exact in both)."""
        assert mtl5.norm(np.array([3, 4j], np.complex64)) == 5.0
        assert mtl5.norm(np.array([1, 1e-5j])) == pytest.approx(np.sqrt(1 + 1e-10), rel=1e-15)
        assert mtl5.norm(np.array([1, 1e-5j])) != 1.0

    def test_a_noncontiguous_int_array(self):
        """10 * 32767**2 + 1 is no float32 (#312: 0, 3, 6, 9 were)."""
        x = np.full(22, 32767, np.int16)
        x[-2] = 1
        x = x[::2]  # ten 32767s and a 1
        assert not x.flags.c_contiguous
        assert mtl5.dot(x, x) == float(10 * 32767**2 + 1)
