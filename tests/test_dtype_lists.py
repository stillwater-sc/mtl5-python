"""The element-type lists stay in step (#235).

Three lists name the bound element types: `type_suffix<T>()` in
python/src/mtl5_types.hpp (the source of truth), the classes the module
exports, and `mtl5.dtypes()`, which is what `convert()` can target. A type
added to one list and not the others would otherwise go unnoticed until a
caller asked for it.

How a container is built differs by kind. A NumPy-native type (float, complex,
integer) has no factory of its own: `mtl5.vector` and `mtl5.matrix` pick the
class from the ndarray's dtype, zero-copy. The Universal types have none in
NumPy, so each has a `vector_<suffix>` / `matrix_<suffix>` factory that
converts from float64.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import mtl5

TYPES_HPP = Path(__file__).resolve().parent.parent / "python" / "src" / "mtl5_types.hpp"

# Not convert() targets: converting reals to an integer type is a quantization
# scheme, not a cast, and convert() has no complex overload.
INTEGER = {"i8", "i16", "i32", "i64", "u8", "u32"}
COMPLEX = {"c64", "c128"}
# The suffix of each NumPy-native type, as mtl5.vector picks it from the dtype.
NATIVE = {
    "f32": np.float32,
    "f64": np.float64,
    "c64": np.complex64,
    "c128": np.complex128,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
    "u32": np.uint32,
}


def bound(prefix):
    return {m.group(1) for n in dir(mtl5) if (m := re.fullmatch(prefix + r"_(\w+)", n))}


BOUND = bound("DenseVector")


def test_every_vector_class_has_its_matrix_class():
    assert BOUND, "no DenseVector_<suffix> classes found"
    assert bound("DenseMatrix") == BOUND


def test_factories_are_exactly_the_universal_types():
    universal = BOUND - set(NATIVE)
    # vector_copy / matrix_copy are not factories of a type.
    assert bound("vector") - {"copy"} == universal
    assert bound("matrix") - {"copy"} == universal


@pytest.mark.parametrize("name", sorted(NATIVE))
def test_vector_and_matrix_pick_the_native_class_from_the_dtype(name):
    dt = NATIVE[name]
    assert type(mtl5.vector(np.ones(3, dtype=dt))) is getattr(mtl5, f"DenseVector_{name}")
    assert type(mtl5.matrix(np.ones((2, 2), dtype=dt))) is getattr(mtl5, f"DenseMatrix_{name}")


@pytest.mark.skipif(not TYPES_HPP.exists(), reason="the C++ sources are not present")
def test_the_bound_suffixes_are_type_suffix():
    src = TYPES_HPP.read_text()
    suffixes = set(
        re.findall(r'constexpr const char\* type_suffix<[^>]+>\(\)\s*\{\s*return "(\w+)"', src)
    )
    assert len(suffixes) >= 26, f"the pattern found only {sorted(suffixes)}"
    assert suffixes == BOUND


def test_dtypes_is_every_bound_type_but_the_integers_and_complex():
    dt = mtl5.dtypes()
    assert len(dt) == len(set(dt))
    assert set(dt) == BOUND - INTEGER - COMPLEX


@pytest.mark.parametrize("name", mtl5.dtypes())
def test_each_dtype_has_its_classes_and_converts_to_them(name):
    v = mtl5.convert(np.array([1.0, 2.0]), name)
    assert isinstance(v, getattr(mtl5, f"DenseVector_{name}"))
    assert v.dtype == name
    M = mtl5.convert(np.ones((2, 2)), name)
    assert isinstance(M, getattr(mtl5, f"DenseMatrix_{name}"))
    if name not in NATIVE:
        assert type(getattr(mtl5, f"vector_{name}")(np.array([1.0]))) is type(v)
        assert type(getattr(mtl5, f"matrix_{name}")(np.ones((1, 1)))) is type(M)


@pytest.mark.parametrize("name", sorted(INTEGER | COMPLEX))
def test_convert_refuses_the_integer_and_complex_types(name):
    with pytest.raises(ValueError, match="unknown dtype"):
        mtl5.convert(np.ones(3), name)


def test_the_universal_dtype_list_is_every_non_native_type():
    """_UNIVERSAL_DTYPES is hand-copied and drives cholesky's dispatch: a type
    missing from it fell through to the native overloads (#302)."""
    assert set(mtl5._UNIVERSAL_DTYPES) == BOUND - set(NATIVE)
    assert len(mtl5._UNIVERSAL_DTYPES) == len(set(mtl5._UNIVERSAL_DTYPES))
