"""pandas ExtensionDtype/ExtensionArray for MTL5 Universal number types.

This module provides a pandas extension type backed by MTL5's posit16.
pandas Series and DataFrames can store columns in it and use the standard
pandas operations: arithmetic and comparisons, reductions (``sum``,
``mean``, ``std``, ...), ``groupby``/``agg`` and ``describe``.

Values are held as float64, every one exactly representable in posit16
(or NaN, the missing value). Each operation that makes new values, such as
arithmetic or a reduction, computes in float64 and rounds the result to
posit16. Reductions therefore accumulate in float64 and round once, like a
quire, rather than rounding after every addition. The cumulative operations
(``cumsum``, ``cumprod``) do the same for each entry: entry k is the float64
running value rounded once, not the sum of k already-rounded posit16 partial
sums. ``Series([0.1] * 10, dtype="posit16").cumsum()`` ends at exactly 1.0,
where rounding after each addition would drift to 1.00048828125.

Posit16 has no infinity: inf and -inf are stored as NaN (posit's NaR), and a
finite value beyond the range saturates to maxpos (about 7.2e16). Complex
input is refused with TypeError.

This is a pure-Python implementation built on the existing MTL5
DenseVector_* types. It does NOT register the type with NumPy (see
docs/designs/custom-dtype-feasibility.md for why).

Only posit16 is implemented, as a reference for the other Universal types.
"""

from __future__ import annotations

import numbers
import operator
from typing import Any

import numpy as np

try:
    import pandas as pd
    from pandas.api.extensions import (
        ExtensionArray,
        ExtensionDtype,
        no_default,
        register_extension_dtype,
    )
    from pandas.api.indexers import check_array_indexer
    from pandas.api.types import infer_dtype, is_list_like, pandas_dtype

    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

import mtl5


def _quantize(values: np.ndarray) -> np.ndarray:
    """Round a 1-D float64 array to posit16 values; NaN and ±inf become NaN."""
    return np.asarray(mtl5.vector_posit16(values).to_numpy(), dtype=np.float64)


if HAS_PANDAS:

    def _refuse_complex():
        # The constructor and __setitem__ cast with astype(float64), which keeps
        # the real part of a complex value and only warns (#291); arithmetic
        # already refused complex operands (_operand).
        raise TypeError("posit16 is a real type: complex values have no posit16 value")

    # infer_dtype kinds that hold no complex value.
    _REAL_KINDS = frozenset(
        ("floating", "integer", "mixed-integer-float", "empty", "boolean", "decimal")
    )

    def _as_float64(values) -> np.ndarray:
        """``values`` as a float64 array, with every pandas missing value as NaN.
        A complex value, in a complex array or an object one, is a TypeError."""
        if isinstance(values, Posit16Array):
            return values._data
        arr = np.asarray(values)
        if arr.dtype.kind == "c":
            _refuse_complex()
        if arr.dtype == object:
            # Before the missing-value mask: pandas counts complex(1, nan)
            # as missing, and scalar assignment refuses it.
            # infer_dtype is one C pass; the Python loop, which cost 60 ms per
            # 1e6 values (#312), runs only for the kinds it cannot rule out
            # (None and pd.NA make an array "mixed"). skipna=False, so a
            # complex(1, nan) is seen.
            kind = pd.api.types.infer_dtype(arr.ravel(), skipna=False)
            if kind == "complex":
                _refuse_complex()
            if kind not in _REAL_KINDS and any(
                isinstance(v, (complex, np.complexfloating)) for v in arr.ravel()
            ):
                _refuse_complex()
            mask = pd.isna(arr)
            out = np.full(arr.shape, np.nan)
            out[~mask] = arr[~mask].astype(np.float64)
            return out
        return arr.astype(np.float64, copy=False)

    @register_extension_dtype
    class Posit16Dtype(ExtensionDtype):
        """pandas ExtensionDtype for MTL5 posit16."""

        name = "posit16"
        type = float
        kind = "f"  # floating
        na_value = np.nan
        _metadata = ()

        @property
        def _is_numeric(self) -> bool:
            # Makes describe() and DataFrame numeric selection treat it as a number.
            return True

        @classmethod
        def construct_array_type(cls):
            return Posit16Array

        def __repr__(self) -> str:
            return "Posit16Dtype()"

    _NUMERIC_KINDS = ("floating", "integer", "mixed-integer-float", "boolean", "empty")

    _REDUCTIONS = {
        "sum": np.sum,
        "prod": np.prod,
        "min": np.min,
        "max": np.max,
        "mean": np.mean,
        "median": np.median,
    }

    class Posit16Array(ExtensionArray):
        """pandas ExtensionArray of posit16 values.

        The values are a float64 array in which every element is a posit16
        value or NaN (missing). ``Posit16Array(other_posit16_array)`` shares
        the other array's storage, as ``copy=False`` allows, so a write to
        one is seen by the other; pass ``copy=True`` for independent arrays.
        Arrays from slices, ``take``, ``copy`` and arithmetic never share
        storage with their source, except a basic slice, which is a view, as
        in NumPy.
        """

        __array_priority__ = 1000  # NumPy defers binary operators to this class

        # pandas 3 marks an array read-only (Index.array, copy-on-write views);
        # pandas 2 never sets it.
        _readonly = False

        def __init__(self, values, copy: bool = False):
            if isinstance(values, Posit16Array):
                if copy:
                    self._data = values._data.copy()
                else:
                    # Shared storage: a read-only source stays read-only here.
                    self._data = values._data
                    self._readonly = values._readonly
                return
            arr = _as_float64(values)
            if arr.ndim != 1:
                raise ValueError("Posit16Array requires 1-D input")
            # _quantize always returns a new array, so copy has nothing to add.
            self._data = _quantize(arr)

        @classmethod
        def _from_quantized(cls, data: np.ndarray) -> Posit16Array:
            """Wrap float64 values that are already posit16 values, without rounding."""
            obj = cls.__new__(cls)
            obj._data = data
            return obj

        # ---- Required ExtensionArray API -----------------------------------
        @classmethod
        def _from_sequence(cls, scalars, *, dtype=None, copy=False):
            if dtype is None and infer_dtype(scalars, skipna=True) == "boolean":
                # pandas calls this without a dtype to ask whether the values
                # belong here (Series.combine with a comparison, for one).
                # Booleans don't; with dtype="posit16" they convert as 0 and 1.
                raise TypeError("booleans are not posit16 values")
            return cls(scalars, copy=copy)

        @classmethod
        def _from_scalars(cls, scalars, *, dtype):
            # pandas 3 asks here whether the result of Series.map or
            # Series.combine is posit16. Only numbers are: booleans from a
            # comparison, strings and the rest get pandas' own inference.
            if infer_dtype(scalars, skipna=True) not in (
                "floating",
                "integer",
                "mixed-integer-float",
            ):
                raise TypeError("not posit16 values")
            return cls(scalars)

        def _values_for_factorize(self):
            return self._data, np.nan

        @classmethod
        def _from_factorized(cls, values, original):
            return cls._from_quantized(np.asarray(values, dtype=np.float64))

        def __getitem__(self, item):
            if is_list_like(item) or isinstance(item, tuple):
                item = check_array_indexer(self, item)
            result = self._data[item]
            if np.ndim(result) == 0:
                return float(result)
            if result.ndim != 1:
                raise IndexError(f"Posit16Array is 1-D; this index gives a {result.ndim}-D result")
            out = type(self)._from_quantized(result)
            if self._readonly and np.shares_memory(result, self._data):
                out._readonly = True  # a view of a read-only array stays read-only
            return out

        def __setitem__(self, key, value):
            if self._readonly:
                raise ValueError("Cannot modify read-only array")
            key = check_array_indexer(self, key)
            if isinstance(value, Posit16Array):
                self._data[key] = value._data
                return
            if not is_list_like(value):
                # float() keeps the real part of a NumPy complex scalar
                # (complex128, clongdouble) with only a warning.
                if isinstance(value, (complex, np.complexfloating)):
                    _refuse_complex()
                value = np.nan if pd.isna(value) else float(value)
            arr = _as_float64(value)
            if arr.ndim == 0:
                self._data[key] = _quantize(arr.reshape(1))[0]
            else:
                self._data[key] = _quantize(arr.ravel()).reshape(arr.shape)

        def __len__(self) -> int:
            return len(self._data)

        @property
        def dtype(self) -> Posit16Dtype:
            return Posit16Dtype()

        @property
        def nbytes(self) -> int:
            return 2 * len(self._data)  # 16 bits per element

        def isna(self) -> np.ndarray:
            return np.isnan(self._data)

        def duplicated(self, keep="first") -> np.ndarray:
            return pd.Series(self._data).duplicated(keep=keep).to_numpy()

        def take(self, indices, *, allow_fill: bool = False, fill_value: Any = None):
            from pandas.api.extensions import take as pd_take

            if isinstance(fill_value, (complex, np.complexfloating)):
                _refuse_complex()  # before isna, which counts complex(1, nan) as missing
            if fill_value is None or pd.isna(fill_value):
                fill_value = np.nan
            else:
                fill_value = _quantize(np.array([float(fill_value)]))[0]
            result = pd_take(self._data, indices, allow_fill=allow_fill, fill_value=fill_value)
            return type(self)._from_quantized(np.asarray(result, dtype=np.float64))

        def copy(self):
            return type(self)._from_quantized(self._data.copy())

        @classmethod
        def _concat_same_type(cls, to_concat):
            return cls._from_quantized(np.concatenate([arr._data for arr in to_concat]))

        # ---- Conversion ----------------------------------------------------
        def _readonly_view(self) -> np.ndarray:
            view = self._data.view()
            view.flags.writeable = False
            return view

        def __array__(self, dtype=None, copy=None):
            # A writable alias would let a caller store a value that is not a
            # posit16 value, so without a copy the result is read-only.
            if dtype is None or np.dtype(dtype) == np.float64:
                return self._data.copy() if copy else self._readonly_view()
            if copy is False:
                raise ValueError(f"converting posit16 to {np.dtype(dtype)} needs a copy")
            return self._data.astype(dtype)

        def to_numpy(self, dtype=None, copy: bool = False, na_value=no_default):
            # Always a new array: the caller may write to it.
            mask = self.isna()
            if na_value is not no_default and mask.any():
                if dtype is None and not isinstance(na_value, (float, int, np.number)):
                    dtype = object
                result = self._data.astype(dtype if dtype is not None else np.float64)
                result[mask] = na_value
                return result
            return self._data.astype(dtype if dtype is not None else np.float64)

        def astype(self, dtype, copy: bool = True):
            dtype = pandas_dtype(dtype)
            if isinstance(dtype, Posit16Dtype):
                return self.copy() if copy else self
            if isinstance(dtype, np.dtype):
                return self.to_numpy(dtype=dtype)
            return super().astype(dtype, copy=copy)

        def value_counts(self, dropna: bool = True):
            counts = pd.Series(self._data).value_counts(
                sort=False, dropna=dropna
            )  # pandas sorts after, if asked
            index = pd.Index(type(self)._from_quantized(counts.index.to_numpy(np.float64)))
            return pd.Series(counts.to_numpy(), index=index, name="count")

        # ---- Reductions ------------------------------------------------------
        def _reduce(self, name: str, *, skipna: bool = True, keepdims: bool = False, **kwargs):
            data = self._data
            if skipna:
                data = data[~np.isnan(data)]
            if name == "count":
                return int(np.count_nonzero(~np.isnan(self._data)))
            if name in ("any", "all"):
                # NaN is truthy in NumPy, so only skipna=True drops it.
                result: Any = bool(getattr(np, name)(data != 0))
                return np.array([result]) if keepdims else result
            if name in _REDUCTIONS:
                # An empty sum is 0 and an empty product 1, unless min_count
                # asks for more values; the other reductions need one.
                needed = kwargs.get("min_count", 0) if name in ("sum", "prod") else 1
                value = np.nan if len(data) < needed else float(_REDUCTIONS[name](data))
            elif name in ("std", "var", "sem"):
                ddof = kwargs.get("ddof", 1)
                n = len(data)
                if n - ddof <= 0:
                    value = np.nan
                else:
                    var = float(np.var(data, ddof=ddof))
                    value = {
                        "var": var,
                        "std": np.sqrt(var),
                        "sem": np.sqrt(var) / np.sqrt(n),
                    }[name]
            else:
                raise TypeError(f"posit16 does not support reduction '{name}'")
            rounded = _quantize(np.array([value]))
            if keepdims:
                return type(self)._from_quantized(rounded)
            return float(rounded[0])

        def _accumulate(self, name: str, *, skipna: bool = True, **kwargs):
            # Each entry is the float64 running value, rounded once: the stance
            # the module docstring states for reductions (#291).
            funcs = {
                "cumsum": np.cumsum,
                "cumprod": np.cumprod,
                "cummin": np.minimum.accumulate,
                "cummax": np.maximum.accumulate,
            }
            if name not in funcs:
                raise TypeError(f"posit16 does not support accumulation '{name}'")
            data = self._data
            mask = np.isnan(data)
            if skipna and mask.any():
                # Skip the missing values, as pandas does for float64: they stay NaN.
                neutral = {"cumsum": 0.0, "cumprod": 1.0, "cummin": np.inf, "cummax": -np.inf}
                result = funcs[name](np.where(mask, neutral[name], data))
                result[mask] = np.nan
            else:
                result = funcs[name](data)
            return type(self)._from_quantized(_quantize(np.asarray(result, dtype=np.float64)))

        # ---- Arithmetic and comparisons --------------------------------------
        def _operand(self, other):
            """``other`` as float64, or None when it isn't numbers (a string,
            a timestamp, a complex value), which no float conversion may
            reinterpret: ``"1"`` is not 1.0."""
            if isinstance(other, Posit16Array):
                return other._data
            if isinstance(other, np.ndarray) and other.ndim == 0:
                other = other[()]  # a 0-d array is a scalar, as in __setitem__
            if not is_list_like(other):
                if isinstance(other, (numbers.Real, np.integer, np.floating)):
                    return np.float64(other)
                return np.float64(np.nan) if pd.isna(other) else None
            arr = np.asarray(other)
            if arr.dtype.kind in "biuf":
                return arr.astype(np.float64)
            if arr.dtype == object and infer_dtype(arr, skipna=True) in _NUMERIC_KINDS:
                return _as_float64(arr)
            return None

        def _arith(self, other, op):
            if isinstance(other, (pd.Series, pd.Index, pd.DataFrame)):
                return NotImplemented
            rhs = self._operand(other)
            if rhs is None:
                return NotImplemented  # Python then raises TypeError
            with np.errstate(all="ignore"):
                result = np.asarray(op(self._data, rhs), dtype=np.float64)
            if result.ndim != 1:
                result = np.broadcast_to(result, self._data.shape)
            return type(self)._from_quantized(_quantize(np.ascontiguousarray(result)))

        def _cmp(self, other, op):
            if isinstance(other, (pd.Series, pd.Index, pd.DataFrame)):
                return NotImplemented
            rhs = self._operand(other)
            if rhs is None:
                # Not numbers: compare as Python objects, as float64 does.
                # == is False and != True; an ordering raises TypeError.
                rhs = np.asarray(other, dtype=object) if is_list_like(other) else other
                return np.asarray(op(self._data.astype(object), rhs), dtype=bool)
            return np.asarray(op(self._data, rhs), dtype=bool)

        def __add__(self, other):
            return self._arith(other, operator.add)

        def __radd__(self, other):
            return self._arith(other, lambda a, b: b + a)

        def __sub__(self, other):
            return self._arith(other, operator.sub)

        def __rsub__(self, other):
            return self._arith(other, lambda a, b: b - a)

        def __mul__(self, other):
            return self._arith(other, operator.mul)

        def __rmul__(self, other):
            return self._arith(other, lambda a, b: b * a)

        def __truediv__(self, other):
            return self._arith(other, operator.truediv)

        def __rtruediv__(self, other):
            return self._arith(other, lambda a, b: b / a)

        def __floordiv__(self, other):
            return self._arith(other, operator.floordiv)

        def __rfloordiv__(self, other):
            return self._arith(other, lambda a, b: b // a)

        def __mod__(self, other):
            return self._arith(other, operator.mod)

        def __rmod__(self, other):
            return self._arith(other, lambda a, b: b % a)

        def __pow__(self, other):
            return self._arith(other, operator.pow)

        def __rpow__(self, other):
            return self._arith(other, lambda a, b: b**a)

        # Posits are symmetric about zero, so negation and abs are exact.
        def __neg__(self):
            return type(self)._from_quantized(-self._data)

        def __pos__(self):
            return self.copy()

        def __abs__(self):
            return type(self)._from_quantized(np.abs(self._data))

        def __eq__(self, other):
            return self._cmp(other, operator.eq)

        def __ne__(self, other):
            return self._cmp(other, operator.ne)

        def __lt__(self, other):
            return self._cmp(other, operator.lt)

        def __le__(self, other):
            return self._cmp(other, operator.le)

        def __gt__(self, other):
            return self._cmp(other, operator.gt)

        def __ge__(self, other):
            return self._cmp(other, operator.ge)

        __hash__ = None  # mutable, and __eq__ is elementwise


def _ensure_pandas() -> None:
    """Raise a clear error if pandas is not installed."""
    if not HAS_PANDAS:
        raise ImportError(
            "pandas is required for mtl5.pandas_ext. Install with: pip install 'mtl5[pandas]'"
        )
