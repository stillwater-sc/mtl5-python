"""Tests for pandas ExtensionDtype/ExtensionArray for Universal types."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

import mtl5  # noqa: E402


def p16(x):
    """x rounded to posit16: a float for a scalar, an array for an array."""
    arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
    out = mtl5.vector_posit16(arr).to_numpy().astype(np.float64)
    return float(out[0]) if np.ndim(x) == 0 else out


@pytest.fixture
def Posit16Dtype():
    return mtl5.Posit16Dtype


@pytest.fixture
def Posit16Array():
    return mtl5.Posit16Array


class TestPosit16Dtype:
    def test_dtype_name(self, Posit16Dtype):
        assert Posit16Dtype().name == "posit16"

    def test_dtype_kind(self, Posit16Dtype):
        assert Posit16Dtype().kind == "f"

    def test_construct_from_string(self, Posit16Dtype):
        dt = Posit16Dtype.construct_from_string("posit16")
        assert isinstance(dt, Posit16Dtype)

    def test_construct_from_string_invalid(self, Posit16Dtype):
        with pytest.raises(TypeError):
            Posit16Dtype.construct_from_string("not_a_real_type")

    def test_repr(self, Posit16Dtype):
        assert repr(Posit16Dtype()) == "Posit16Dtype()"


class TestPosit16Array:
    def test_create_from_list(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0])
        assert len(arr) == 3
        assert arr[0] == 1.0

    def test_create_from_numpy(self, Posit16Array):
        arr = Posit16Array(np.array([1.0, 2.0, 3.0]))
        assert len(arr) == 3

    def test_create_from_read_only_numpy(self, Posit16Array):
        """pandas 3's Series.to_numpy() is read-only (copy-on-write)."""
        a = np.array([1.0, 2.0, 3.0])
        a.flags.writeable = False
        assert Posit16Array(a)[2] == 3.0

    def test_pd_array_from_a_dataframe_column(self, Posit16Dtype):
        df = pd.DataFrame({"t": [20.5, 21.25], "h": [50.0, 55.0]})
        col = pd.array(df["t"].to_numpy(), dtype=Posit16Dtype())
        assert col[1] == p16(21.25)

    def test_dtype_property(self, Posit16Array, Posit16Dtype):
        arr = Posit16Array([1.0, 2.0])
        assert isinstance(arr.dtype, Posit16Dtype)

    def test_nbytes(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0])
        assert arr.nbytes == 6  # 16 bits per element × 3

    def test_getitem_scalar(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0])
        assert arr[0] == 1.0
        assert arr[2] == 3.0

    def test_getitem_slice(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0, 4.0])
        sub = arr[1:3]
        assert isinstance(sub, Posit16Array)
        assert len(sub) == 2

    def test_setitem(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0])
        arr[1] = 99.0
        assert arr[1] == p16(99.0)

    def test_isna(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0])
        assert not arr.isna().any()

    def test_copy_independence(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0])
        copy = arr.copy()
        copy[0] = 99.0
        assert arr[0] == 1.0

    def test_concat(self, Posit16Array):
        a = Posit16Array([1.0, 2.0])
        b = Posit16Array([3.0, 4.0])
        combined = Posit16Array._concat_same_type([a, b])
        assert len(combined) == 4

    def test_arithmetic_add(self, Posit16Array):
        a = Posit16Array([1.0, 2.0, 3.0])
        b = Posit16Array([4.0, 5.0, 6.0])
        result = a + b
        assert isinstance(result, Posit16Array)
        assert result[0] == 5.0

    def test_arithmetic_scalar(self, Posit16Array):
        a = Posit16Array([1.0, 2.0, 3.0])
        result = a * 2.0
        assert isinstance(result, Posit16Array)
        assert result[1] == 4.0

    def test_to_numpy(self, Posit16Array):
        arr = Posit16Array([1.0, 2.0, 3.0])
        np_arr = arr.to_numpy()
        assert np_arr.dtype == np.float64
        assert len(np_arr) == 3


class TestPandasSeriesIntegration:
    def test_create_series(self, Posit16Dtype):
        s = pd.Series([1.0, 2.0, 3.0], dtype=Posit16Dtype())
        assert isinstance(s.dtype, Posit16Dtype)
        assert len(s) == 3

    def test_series_sum(self, Posit16Dtype):
        s = pd.Series([1.0, 2.0, 3.0], dtype=Posit16Dtype())
        assert s.sum() == 6.0

    def test_series_indexing(self, Posit16Dtype):
        s = pd.Series([1.0, 2.0, 3.0, 4.0], dtype=Posit16Dtype())
        # Slicing returns a Series
        sub = s.iloc[1:3]
        assert len(sub) == 2

    def test_series_to_numpy(self, Posit16Dtype):
        s = pd.Series([1.0, 2.0, 3.0], dtype=Posit16Dtype())
        np_arr = s.to_numpy()
        assert np_arr.dtype == np.float64

    def test_construct_from_string_dtype(self):
        # The dtype should be discoverable by name
        s = pd.Series([1.0, 2.0, 3.0], dtype="posit16")
        assert s.dtype.name == "posit16"


# The values of the reductions, operators and NA tests below are exact:
# each result must equal the float64 result rounded to posit16, so a
# missing rounding step fails.


@pytest.fixture
def s():
    return pd.Series(pd.array([1.0, 2.5, 3.0], dtype="posit16"))


class TestReductions:
    def test_sum_mean(self, s):
        assert s.sum() == 6.5
        assert s.mean() == p16(6.5 / 3)
        assert s.mean() != 6.5 / 3  # rounded, not float64

    def test_min_max_median_prod(self, s):
        assert (s.min(), s.max(), s.median(), s.prod()) == (1.0, 3.0, 2.5, 7.5)

    def test_std_var_sem(self, s):
        var = float(np.var([1.0, 2.5, 3.0], ddof=1))
        assert s.var() == p16(var)
        assert s.std() == p16(np.sqrt(var))
        assert s.sem() == p16(np.sqrt(var) / np.sqrt(3))
        assert s.var(ddof=0) == p16(float(np.var([1.0, 2.5, 3.0])))

    def test_any_all(self):
        z = pd.Series(pd.array([0.0, 1.0], dtype="posit16"))
        assert z.any() and not z.all()

    def test_skipna(self):
        n = pd.Series(pd.array([1.0, np.nan, 2.0], dtype="posit16"))
        assert n.sum() == 3.0
        assert np.isnan(n.sum(skipna=False))
        assert np.isnan(n.sum(min_count=3))
        assert n.count() == 2

    def test_empty(self):
        e = pd.Series([], dtype="posit16")
        assert e.sum() == 0.0
        assert e.prod() == 1.0
        assert np.isnan(e.mean())
        assert np.isnan(e.min())

    def test_unsupported_reduction_raises(self, s):
        with pytest.raises(TypeError, match="posit16 does not support reduction 'kurt'"):
            s.array._reduce("kurt")

    def test_groupby_sum(self, s):
        g = s.groupby([0, 0, 1]).sum()
        assert g.dtype.name == "posit16"
        assert list(g) == [3.5, 3.0]

    def test_agg(self, s):
        r = s.agg(["sum", "mean"])
        assert list(r) == [6.5, p16(6.5 / 3)]

    def test_describe_is_numeric(self, s):
        d = s.describe()
        assert list(d.index) == ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        assert d["count"] == 3
        assert d["mean"] == p16(6.5 / 3)
        assert d["max"] == 3.0

    def test_dataframe_describe_includes_the_column(self, s):
        d = pd.DataFrame({"p": s, "f": [1.0, 2.0, 3.0]}).describe()
        assert list(d.columns) == ["p", "f"]

    def test_cumsum(self):
        n = pd.Series(pd.array([0.1, np.nan, 0.2], dtype="posit16"))
        c = n.cumsum()
        assert c.dtype.name == "posit16"
        assert c[0] == p16(0.1)
        assert np.isnan(c[1])
        assert c[2] == p16(p16(0.1) + p16(0.2))


class TestValueCounts:
    def test_encounter_order_without_sort(self):
        s = pd.Series([2.0, 1.0, 1.0], dtype="posit16")
        assert s.value_counts(sort=False).index.tolist() == [2.0, 1.0]
        assert s.value_counts().index.tolist() == [1.0, 2.0]
        assert s.value_counts().tolist() == [2, 1]


class TestOperators:
    def test_reflected_arithmetic(self, s):
        for r in (2 * s, s * 2):
            assert r.dtype.name == "posit16"
            assert list(r) == [2.0, 5.0, 6.0]
        assert list(1 + s) == [2.0, 3.5, 4.0]
        assert list(4 - s) == [3.0, 1.5, 1.0]
        assert list(1 / s) == list(p16(1 / np.array([1.0, 2.5, 3.0])))
        assert list(2**s) == list(p16(2 ** np.array([1.0, 2.5, 3.0])))

    def test_result_is_rounded(self, s):
        r = s / 3
        assert list(r) == list(p16(np.array([1.0, 2.5, 3.0]) / 3))

    def test_unary(self, s):
        assert list(-s) == [-1.0, -2.5, -3.0]
        assert list(+s) == [1.0, 2.5, 3.0]
        assert list(abs(-s)) == [1.0, 2.5, 3.0]
        assert (-s).dtype.name == "posit16"

    def test_comparisons(self, s):
        for op, expected in [
            (s > 1, [False, True, True]),
            (s >= 2.5, [False, True, True]),
            (s < 2.5, [True, False, False]),
            (s <= 1, [True, False, False]),
            (s == 2.5, [False, True, False]),
            (s != 2.5, [True, False, True]),
        ]:
            assert op.dtype == bool
            assert list(op) == expected

    def test_compare_two_arrays(self, s):
        other = pd.Series(pd.array([1.0, 2.0, 4.0], dtype="posit16"))
        assert list(s > other) == [False, True, False]

    @pytest.mark.parametrize("other", ["1", "x", pd.Timestamp("2020-01-01")])
    def test_non_numbers_compare_as_float64_does(self, s, other):
        # "1" is not 1.0: no float conversion may reinterpret the operand.
        f = s.astype("float64")
        assert list(s == other) == list(f == other) == [False] * 3
        assert list(s != other) == list(f != other) == [True] * 3

    def test_ordering_or_arithmetic_with_a_string_raises(self, s):
        with pytest.raises(TypeError):
            s < "x"  # noqa: B015
        with pytest.raises(TypeError):
            s + "1"

    def test_zero_d_array_operand_is_a_scalar(self, s):
        a = s.array
        for r in (np.array(3.0) / a, a / np.array(3.0)):
            assert isinstance(r, mtl5.Posit16Array)
        assert list(a / np.array(3.0)) == list(p16(np.array([1.0, 2.5, 3.0]) / 3))
        assert list(np.array(3.0) / a) == list(p16(3 / np.array([1.0, 2.5, 3.0])))

    def test_numpy_scalar_on_the_left(self, s):
        r = np.float64(2.0) * s.array
        assert isinstance(r, mtl5.Posit16Array)
        assert list(r) == [2.0, 5.0, 6.0]


class TestMissingValues:
    @pytest.mark.parametrize("na", [pd.NA, None, np.nan])
    def test_setitem_na(self, Posit16Array, na):
        b = Posit16Array([1.0, 2.0, 3.0])
        b[0] = na
        assert np.isnan(b[0])
        assert list(b.isna()) == [True, False, False]

    def test_setitem_zero_d_array(self, Posit16Array):
        b = Posit16Array([1.0, 2.0, 3.0])
        b[0] = np.array(0.1)
        assert b[0] == p16(0.1)

    def test_setitem_list_with_na(self, Posit16Array):
        b = Posit16Array([1.0, 2.0, 3.0])
        b[[0, 2]] = [pd.NA, 0.1]
        assert np.isnan(b[0]) and b[2] == p16(0.1)

    def test_setitem_mask(self, Posit16Array):
        b = Posit16Array([1.0, 2.0, 3.0])
        b[np.array([True, False, True])] = 0.3
        assert list(b) == [p16(0.3), 2.0, p16(0.3)]

    def test_construct_with_na(self):
        a = pd.array([1.0, pd.NA, None, np.nan], dtype="posit16")
        assert list(a.isna()) == [False, True, True, True]

    def test_take_fill_and_fillna(self):
        n = pd.Series(pd.array([1.0, np.nan], dtype="posit16"))
        t = n.array.take([0, -1], allow_fill=True)
        assert t[0] == 1.0 and np.isnan(t[1])
        t = n.array.take([-1], allow_fill=True, fill_value=0.1)
        assert t[0] == p16(0.1)  # the fill value is rounded too
        f = n.fillna(0.1)
        assert f.dtype.name == "posit16"
        assert list(f) == [1.0, p16(0.1)]

    def test_to_numpy_na_value(self):
        n = pd.Series(pd.array([1.0, np.nan], dtype="posit16"))
        assert list(n.to_numpy(na_value=-1.0)) == [1.0, -1.0]
        obj = n.array.to_numpy(na_value=pd.NA)
        assert obj.dtype == object and obj[1] is pd.NA

    def test_list_indexing(self, Posit16Array):
        b = Posit16Array([1.0, 2.0, 3.0])
        assert list(b[[2, 0]]) == [3.0, 1.0]
        assert list(b[np.array([True, False, True])]) == [1.0, 3.0]


class TestAliasing:
    def test_to_numpy_is_a_copy(self, s):
        buf = s.array.to_numpy()
        buf[0] = 0.1
        assert s.array[0] == 1.0

    def test_asarray_is_read_only(self, s):
        view = np.asarray(s.array)
        with pytest.raises(ValueError, match="read-only"):
            view[0] = 0.1

    def test_array_copy_false_refuses_to_copy(self, s):
        with pytest.raises(ValueError, match="needs a copy"):
            s.array.__array__(dtype=np.float32, copy=False)
        assert s.array.__array__(dtype=np.float32).dtype == np.float32

    def test_copy_false_shares_storage(self, Posit16Array):
        # Documented: Posit16Array(other) shares other's storage, as copy=False
        # allows; copy=True gives an independent array.
        b = Posit16Array([1.0, 2.0])
        c = Posit16Array(b, copy=False)
        c[0] = 5.0
        assert b[0] == 5.0
        d = Posit16Array(b, copy=True)
        d[0] = 7.0
        assert b[0] == 5.0

    def test_copy_false_keeps_read_only(self, Posit16Array):
        b = Posit16Array([1.0, 2.0])
        b._readonly = True  # as pandas 3 marks Index.array
        with pytest.raises(ValueError, match="read-only"):
            Posit16Array(b, copy=False)[0] = 5.0
        c = Posit16Array(b, copy=True)
        c[0] = 5.0
        assert b[0] == 1.0

    def test_multidimensional_index_is_refused(self, Posit16Array):
        with pytest.raises(IndexError, match="1-D"):
            Posit16Array([1.0, 2.0])[:, None]

    def test_slice_is_a_view_others_are_copies(self, Posit16Array):
        b = Posit16Array([1.0, 2.0, 3.0])
        b[0:2][0] = 9.0
        assert b[0] == 9.0
        b[[0, 1]][0] = 4.0
        b.copy()[0] = 4.0
        b.take([0])[0] = 4.0
        assert b[0] == 9.0


class TestComplexInputIsRefused:
    """posit16 is real. The constructor and __setitem__ cast with
    astype(float64), which kept the real part of a complex value and only
    warned, while arithmetic refused it (#291)."""

    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    def test_constructor(self, dtype):
        with pytest.raises(TypeError, match="complex"):
            mtl5.Posit16Array(np.array([1 + 2j, 3.0], dtype=dtype))

    def test_constructor_with_an_object_array(self):
        with pytest.raises(TypeError, match="complex"):
            mtl5.Posit16Array(np.array([1.0, 2 + 0j, None], dtype=object))

    def test_series(self):
        with pytest.raises(TypeError, match="complex"):
            pd.Series(np.array([1 + 2j]), dtype="posit16")

    def test_setitem_with_an_array(self):
        a = mtl5.Posit16Array(np.array([1.0, 2.0]))
        with pytest.raises(TypeError, match="complex"):
            a[0:1] = np.array([3 + 4j])
        np.testing.assert_array_equal(a.astype(float), [1.0, 2.0])

    @pytest.mark.parametrize(
        "value",
        [3 + 4j, np.complex64(3 + 4j), np.complex128(3 + 4j), np.clongdouble(3 + 4j)],
        ids=["complex", "complex64", "complex128", "clongdouble"],
    )
    def test_setitem_with_a_scalar(self, value):
        """float() keeps the real part of NumPy's complex scalars, with only a
        warning; a Python complex it refuses (CodeRabbit on #294)."""
        a = mtl5.Posit16Array(np.array([1.0, 2.0]))
        with pytest.raises(TypeError, match="complex"):
            a[0] = value
        np.testing.assert_array_equal(a.astype(float), [1.0, 2.0])

    @pytest.mark.parametrize(
        "value",
        [3 + 4j, np.complex128(3 + 4j), np.clongdouble(3 + 4j)],
        ids=["complex", "complex128", "clongdouble"],
    )
    def test_take_fill_value(self, value):
        a = mtl5.Posit16Array(np.array([1.0, 2.0]))
        with pytest.raises(TypeError, match="complex"):
            a.take([0, -1], allow_fill=True, fill_value=value)

    def test_arithmetic(self):
        with pytest.raises(TypeError):
            mtl5.Posit16Array(np.array([1.0])) + (1 + 1j)

    @pytest.mark.parametrize(
        "values",
        [[1, 2.5, 3 + 0j], [1.0, None, 2j], [1.0, pd.NA, np.complex64(1)], [2j]],
        ids=["int-float-complex", "none", "pd-na", "only-complex"],
    )
    def test_every_mix_with_a_complex_is_refused(self, values):
        """The check runs pandas' infer_dtype first and the Python loop only for
        the kinds it cannot rule out (#312); every mix still finds the complex."""
        with pytest.raises(TypeError, match="complex"):
            mtl5.Posit16Array(np.array(values, dtype=object))

    def test_object_arrays_of_reals_still_convert(self):
        a = mtl5.Posit16Array(np.array([1, 2.5, None, pd.NA, np.nan], dtype=object))
        got = a.astype(float)
        np.testing.assert_array_equal(got[:2], [1.0, 2.5])
        assert np.isnan(got[2:]).all()

    def test_a_complex_nan_is_refused_too(self):
        """pandas counts complex(1, nan) as missing; it is still complex, and
        refused on every path as scalar assignment refuses it."""
        z = complex(1, np.nan)
        with pytest.raises(TypeError, match="complex"):
            mtl5.Posit16Array(np.array([1.0, z], dtype=object))
        a = mtl5.Posit16Array(np.array([1.0, 2.0]))
        with pytest.raises(TypeError, match="complex"):
            a[0:1] = np.array([z], dtype=object)
        with pytest.raises(TypeError, match="complex"):
            a[0] = z
        with pytest.raises(TypeError, match="complex"):
            a.take([0, -1], allow_fill=True, fill_value=z)

    def test_missing_values_in_an_object_array_still_work(self):
        a = mtl5.Posit16Array(np.array([1.0, None, 2.5], dtype=object))
        np.testing.assert_array_equal(a.astype(float), [1.0, np.nan, 2.5])


class TestRangeEnds:
    """Posit16 has no infinity: inf is NaR, held as NaN, and a finite value
    beyond the range saturates to maxpos (#291 pins it)."""

    MAXPOS = 72057594037927936.0  # 2**56, posit16's maxpos with es = 2

    def test_huge_values_saturate(self):
        got = mtl5.Posit16Array(np.array([1e300, -1e300, 1e200 * 1e100])).astype(float)
        np.testing.assert_array_equal(got, [self.MAXPOS, -self.MAXPOS, self.MAXPOS])

    def test_arithmetic_overflow_saturates(self):
        a = mtl5.Posit16Array(np.array([1e200]))
        np.testing.assert_array_equal((a * 1e200).astype(float), [self.MAXPOS])

    def test_infinities_are_nar(self):
        got = mtl5.Posit16Array(np.array([np.inf, -np.inf, 1.0])).astype(float)
        assert np.isnan(got[0]) and np.isnan(got[1]) and got[2] == 1.0


class TestAccumulationsRoundOncePerEntry:
    """cumsum/cumprod keep a float64 running value and round each entry once,
    the module's stance for reductions, documented for these too (#291)."""

    def test_cumsum(self):
        s = pd.Series([0.1] * 5, dtype="posit16")
        x = mtl5_round(0.1)
        expected = [mtl5_round(k * x) for k in range(1, 6)]
        np.testing.assert_array_equal(s.cumsum().astype(float), expected)
        assert s.cumsum().iloc[-1] == 0.5

    def test_cumprod(self):
        s = pd.Series([1.1] * 6, dtype="posit16")
        x = mtl5_round(1.1)
        expected = [mtl5_round(x**k) for k in range(1, 7)]
        np.testing.assert_array_equal(s.cumprod().astype(float), expected)

    def test_not_the_sum_of_rounded_partials(self):
        """Ten 0.1s: rounded once per entry the last is exactly 1.0; rounding
        after each addition, as a posit16 loop would, drifts to 1.00048828125."""
        s = pd.Series([0.1] * 10, dtype="posit16")
        x, step = mtl5_round(0.1), 0.0
        for _ in range(10):
            step = mtl5_round(step + x)
        assert step == 1.00048828125
        assert s.cumsum().iloc[-1] == 1.0


def mtl5_round(v: float) -> float:
    """v rounded to posit16, through MTL5's own conversion."""
    return float(mtl5.convert(np.array([float(v)]), "posit16").to_numpy()[0])
