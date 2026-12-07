"""pandas' own ExtensionArray conformance suite, run on Posit16Array.

pandas ships these base classes for extension-array authors
(``pandas.tests.extension.base``). The fixtures below are the ones the suite
asks for. Reductions and accumulations differ from pandas' float64 reference
by design: they compute in float64 and round the result to posit16, so the
reference is rounded the same way before the comparison.
"""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
base = pytest.importorskip("pandas.tests.extension.base")
tm = pytest.importorskip("pandas._testing")

from pandas.tests.extension.conftest import *  # noqa: E402,F401,F403

import mtl5  # noqa: E402

# pandas 2.0 has no BaseReduceTests (it split them by kind until 2.1).
if not hasattr(base, "BaseReduceTests"):
    pytest.skip("the conformance suite needs pandas >= 2.1", allow_module_level=True)

Posit16Array = mtl5.Posit16Array
Posit16Dtype = mtl5.Posit16Dtype

# The suite's interface tests pin the length of the `data` fixture: 100 up
# to pandas 2, 10 from pandas 3.
_N = 10 if int(pd.__version__.split(".")[0]) >= 3 else 100

# pandas 3.0's test_contains asks for this fixture, which 3.0 defines only in
# pandas' top-level conftest; from 3.1 the extension conftest imported above
# has it too. pandas' own definition, for 3.0.
if "using_nan_is_na" not in globals():

    @pytest.fixture(params=[True, False])
    def using_nan_is_na(request):
        with pd.option_context("future.distinguish_nan_and_na", not request.param):
            yield request.param


def _rounded(x: float) -> float:
    return float(mtl5.vector_posit16(np.array([x], dtype=np.float64)).to_numpy()[0])


@pytest.fixture
def dtype():
    return Posit16Dtype()


@pytest.fixture
def data():
    # Distinct posit16 values, data[0] != data[1], as the suite requires.
    return Posit16Array(np.r_[np.arange(1, _N - 1) / 4.0, 30.0, 40.0])


@pytest.fixture
def data_for_twos():
    return Posit16Array(np.full(_N, 2.0))


@pytest.fixture
def data_missing():
    return Posit16Array([np.nan, 1.5])


@pytest.fixture(params=["data", "data_missing"])
def all_data(request, data, data_missing):
    return data if request.param == "data" else data_missing


@pytest.fixture
def data_repeated(data):
    def gen(count):
        for _ in range(count):
            yield data

    return gen


@pytest.fixture
def data_for_sorting():
    return Posit16Array([2.0, 3.0, 1.0])


@pytest.fixture
def data_missing_for_sorting():
    return Posit16Array([2.0, np.nan, 1.0])


@pytest.fixture
def data_for_grouping():
    return Posit16Array([2.0, 2.0, np.nan, np.nan, 1.0, 1.0, 2.0, 3.0])


@pytest.fixture
def na_cmp():
    return lambda a, b: np.isnan(a) and np.isnan(b)


@pytest.fixture
def na_value():
    return np.nan


# Fixtures that live in pandas' top-level conftest, which needs hypothesis.
@pytest.fixture(params=["eq", "ne", "gt", "ge", "lt", "le"])
def comparison_op(request):
    return tm.get_op_from_name(request.param)


@pytest.fixture(
    params=["sum", "max", "min", "mean", "prod", "std", "var", "median", "kurt", "skew", "sem"]
)
def all_numeric_reductions(request):
    return request.param


@pytest.fixture(params=["all", "any"])
def all_boolean_reductions(request):
    return request.param


@pytest.fixture(params=["cumsum", "cumprod", "cummin", "cummax"])
def all_numeric_accumulations(request):
    return request.param


@pytest.fixture(params=[None, lambda x: x])
def sort_by_key(request):
    return request.param


class TestDtype(base.BaseDtypeTests):
    pass


class TestInterface(base.BaseInterfaceTests):
    pass


class TestConstructors(base.BaseConstructorsTests):
    pass


class TestGetitem(base.BaseGetitemTests):
    pass


class TestSetitem(base.BaseSetitemTests):
    pass


class TestMissing(base.BaseMissingTests):
    pass


class TestMethods(base.BaseMethodsTests):
    pass


class TestCasting(base.BaseCastingTests):
    pass


class TestGroupby(base.BaseGroupbyTests):
    pass


class TestReshaping(base.BaseReshapingTests):
    pass


class TestPrinting(base.BasePrintingTests):
    pass


class TestIndex(base.BaseIndexTests):
    pass


class TestUnaryOps(base.BaseUnaryOpsTests):
    pass


class TestComparisonOps(base.BaseComparisonOpsTests):
    pass


class TestReduce(base.BaseReduceTests):
    def _supports_reduction(self, ser, op_name):
        return op_name not in ("kurt", "skew")

    def check_reduce(self, ser, op_name, skipna):
        if op_name == "count":
            assert ser.count() == ser.astype("float64").count()
            return
        result = getattr(ser, op_name)(skipna=skipna)
        expected = getattr(ser.astype("float64"), op_name)(skipna=skipna)
        if op_name in ("any", "all"):
            assert result == expected
        elif np.isnan(expected):
            assert np.isnan(result)
        else:
            assert result == _rounded(expected)


class TestAccumulate(base.BaseAccumulateTests):
    def _supports_accumulation(self, ser, op_name):
        return True

    def check_accumulate(self, ser, op_name, skipna):
        result = getattr(ser, op_name)(skipna=skipna)
        expected = getattr(ser.astype("float64"), op_name)(skipna=skipna)
        expected = pd.Series(Posit16Array(expected.to_numpy()), index=expected.index)
        tm.assert_series_equal(result, expected)
