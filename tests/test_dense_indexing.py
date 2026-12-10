"""Indexing the dense containers: negative, out-of-range and bool indices (#268).

The vector and matrix classes took ``size_t`` indices, so ``v[-1]`` was
nanobind's "incompatible function arguments" TypeError, not the last entry.
They now share the tensor's index rule (#248, #254): a negative index counts
from the end, an out-of-range one is an IndexError, and a bool is a TypeError,
as NumPy reads it as a mask.
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5

# Copied in each test: mtl5.vector and mtl5.matrix are zero-copy, so a write
# would change these for the tests after it.
VECTOR_DATA = np.array([1.0, 2.0, 3.0])
MATRIX_DATA = np.arange(6.0).reshape(2, 3)


def native(dt):
    """The vector and matrix factories for a NumPy-native dtype."""
    return (lambda a: mtl5.vector(a.astype(dt)), lambda a: mtl5.matrix(a.astype(dt)))


# (id, vector factory, matrix factory, value to assign)
KINDS = [
    ("f64", *native(np.float64), 9.0),
    ("f32", *native(np.float32), 9.0),
    ("i64", *native(np.int64), 9),
    ("c128", *native(np.complex128), 9 + 1j),
    ("posit16", mtl5.vector_posit16, mtl5.matrix_posit16, 9.0),
]


@pytest.fixture(params=KINDS, ids=[k[0] for k in KINDS])
def kind(request):
    return request.param


class TestVector:
    def test_a_negative_index_counts_from_the_end(self, kind):
        _, vec, _, _ = kind
        v = vec(VECTOR_DATA.copy())
        assert v[-1] == 3.0
        assert v[-3] == 1.0

    def test_a_negative_index_writes_where_it_reads(self, kind):
        _, vec, _, val = kind
        v = vec(VECTOR_DATA.copy())
        v[-1] = val
        assert v[2] == val
        assert v[-1] == val

    @pytest.mark.parametrize("i", [3, -4, 2**70, -(2**70)])
    def test_out_of_range_is_an_index_error(self, kind, i):
        _, vec, _, val = kind
        v = vec(VECTOR_DATA.copy())
        with pytest.raises(IndexError, match="out of range for axis 0 with size 3"):
            v[i]
        with pytest.raises(IndexError, match="out of range for axis 0 with size 3"):
            v[i] = val

    @pytest.mark.parametrize("key", [True, np.bool_(True)], ids=["bool", "numpy.bool"])
    def test_a_bool_is_refused(self, kind, key):
        _, vec, _, val = kind
        v = vec(VECTOR_DATA.copy())
        with pytest.raises(TypeError, match="vector indices must be integers, not (numpy\\.)?bool"):
            v[key]
        with pytest.raises(TypeError, match="vector indices must be integers"):
            v[key] = val

    def test_a_float_is_refused(self, kind):
        _, vec, _, _ = kind
        with pytest.raises(TypeError, match="not float"):
            vec(VECTOR_DATA.copy())[1.0]

    def test_an_integer_like_index_is_taken(self, kind):
        """Anything with __index__ is an index, as in NumPy."""
        _, vec, _, _ = kind
        assert vec(VECTOR_DATA.copy())[np.int64(-1)] == 3.0


class TestMatrix:
    def test_negative_indices_count_from_the_end(self, kind):
        _, _, mat, _ = kind
        m = mat(MATRIX_DATA.copy())
        assert m[-1, 0] == 3.0
        assert m[0, -1] == 2.0
        assert m[-1, -1] == 5.0

    def test_a_negative_index_writes_where_it_reads(self, kind):
        _, _, mat, val = kind
        m = mat(MATRIX_DATA.copy())
        m[-1, -2] = val
        assert m[1, 1] == val

    @pytest.mark.parametrize(
        ("key", "axis"),
        [
            ((2, 0), "axis 0 with size 2"),
            ((-3, 0), "axis 0 with size 2"),
            ((0, 3), "axis 1 with size 3"),
        ],
    )
    def test_out_of_range_names_the_axis(self, kind, key, axis):
        _, _, mat, val = kind
        m = mat(MATRIX_DATA.copy())
        with pytest.raises(IndexError, match=axis):
            m[key]
        with pytest.raises(IndexError, match=axis):
            m[key] = val

    @pytest.mark.parametrize("key", [(True, 0), (0, np.bool_(False))], ids=["bool", "numpy.bool"])
    def test_a_bool_is_refused(self, kind, key):
        _, _, mat, _ = kind
        with pytest.raises(TypeError, match="matrix indices must be integers, not (numpy\\.)?bool"):
            mat(MATRIX_DATA.copy())[key]

    @pytest.mark.parametrize("key", [0, (0,), (0, 0, 0)])
    def test_a_key_that_is_not_a_pair_is_refused(self, kind, key):
        _, _, mat, _ = kind
        with pytest.raises(TypeError, match="tuple of two integers"):
            mat(MATRIX_DATA.copy())[key]

    def test_a_list_of_two_still_works(self, kind):
        """The size_t-pair binding accepted a list; the new one keeps that."""
        _, _, mat, _ = kind
        assert mat(MATRIX_DATA.copy())[[1, 2]] == 5.0
