"""MTL5 Python bindings — NumPy/SciPy/JAX/PyTorch interop with hardware accelerator dispatch."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import NamedTuple as _NamedTuple

try:
    import mtl5._core as _core
except ImportError as _exc:  # pragma: no cover - environment-dependent
    raise ImportError(
        f"mtl5: the compiled extension mtl5._core could not be imported ({_exc}). "
        "If you launched Python from the repository root, the source 'mtl5/' "
        "directory shadows the installed package but has no compiled extension — "
        "run from another directory. Otherwise build/install it: 'pip install .' "
        "(or 'pip install -e .' for a development checkout)."
    ) from _exc

# Single source of truth: pyproject.toml → installed package metadata.
# The C++ module also reads this at build time via CMake.
# Falls back to the C++ extension's version when running from a source tree
# without installed metadata (e.g. an in-place build without pip install).
try:
    __version__ = _pkg_version("mtl5")
except _PackageNotFoundError:
    try:
        from mtl5._core import __version__  # noqa: F811
    except ImportError:
        __version__ = "0.0.0-dev"

# Guard against a compiled extension that is older than this Python layer — the
# classic "updated the source, forgot to rebuild the C++ extension", most often
# with an editable `pip install -e .` where the .py files advance while _core
# stays at the last build.
#
# Every _core import below is wrapped, and the ImportError is reframed rather
# than checked for in advance. The previous form probed a fixed tuple of
# submodules ("tensor", "view", "mg", ...) and so only noticed staleness that
# happened to remove one of those seven. It missed the real case: #69-#73 added
# CLASSES (DenseMatrix_cfloat32 and friends), all seven submodules still
# existed, the guard passed, and a user got the bare
# "cannot import name 'DenseMatrix_cfloat32' from 'mtl5._core'" it exists to
# prevent. Extending the tuple would only re-arm that trap for the next symbol;
# catching the failure covers every name with no list to maintain.
#
# A version-string compare would NOT work here: with an editable install the
# metadata and _core versions both stay at the old build while only the source
# advances.
try:
    from mtl5 import tensor  # noqa: F401  -- submodule, imported for mtl5.tensor
    from mtl5._core import (
        # Cholesky factorization objects
        CholeskyFactor_c64,
        CholeskyFactor_c128,
        CholeskyFactor_f32,
        CholeskyFactor_f64,
        # Complex types (zero-copy views over complex64/complex128)
        DenseMatrix_c64,
        DenseMatrix_c128,
        # Extended number types (#69) — emulated binary32, takum, and the float
        # cascades. isort keeps this block alphabetical, so these land split across
        # the family comments rather than together; the comment above each name is
        # the one that applies to it.
        DenseMatrix_cfloat32,
        DenseMatrix_dd_cascade,
        # Native IEEE types (zero-copy views)
        DenseMatrix_f32,
        DenseMatrix_f64,
        # Universal fixpnt types
        DenseMatrix_fixpnt8,
        DenseMatrix_fixpnt16,
        # Universal cfloat types
        DenseMatrix_fp8,
        DenseMatrix_fp16,
        DenseMatrix_i8,
        DenseMatrix_i16,
        DenseMatrix_i32,
        DenseMatrix_i64,
        # Universal lns types
        DenseMatrix_lns16,
        DenseMatrix_lns32,
        # Universal posit types
        DenseMatrix_posit8,
        DenseMatrix_posit16,
        DenseMatrix_posit32,
        DenseMatrix_posit64,
        # Extended number types, continued
        DenseMatrix_qd_cascade,
        DenseMatrix_takum16,
        DenseMatrix_takum32,
        DenseMatrix_td_cascade,
        DenseMatrix_u8,
        DenseMatrix_u32,
        DenseVector_c64,
        DenseVector_c128,
        DenseVector_cfloat32,
        DenseVector_dd_cascade,
        DenseVector_f32,
        DenseVector_f64,
        DenseVector_fixpnt8,
        DenseVector_fixpnt16,
        DenseVector_fp8,
        DenseVector_fp16,
        DenseVector_i8,
        DenseVector_i16,
        DenseVector_i32,
        DenseVector_i64,
        DenseVector_lns16,
        DenseVector_lns32,
        DenseVector_posit8,
        DenseVector_posit16,
        DenseVector_posit32,
        DenseVector_posit64,
        DenseVector_qd_cascade,
        DenseVector_takum16,
        DenseVector_takum32,
        DenseVector_td_cascade,
        DenseVector_u8,
        DenseVector_u32,
        # QR / LQ factorization objects — complex only; the real ones are reached
        # through mtl5.qr()/mtl5.lq(), which dispatch on dtype.
        LQFactor_c64,
        LQFactor_c128,
        # LU factorization objects
        LUFactor_c64,
        LUFactor_c128,
        LUFactor_f32,
        LUFactor_f64,
        QRFactor_c64,
        QRFactor_c128,
        # Complex operations
        adjoint,
        # N-dimensional array layer (mtl/array)
        array,
        # Backend management
        backends,
        # Build introspection
        build_info,
        cholesky,
        condition_number,
        conj,
        # Mixed precision
        convert,
        # Device management
        devices,
        # Operations
        dot,
        dot_real,
        dtypes,
        eig,
        eigh,
        eigvals,
        eigvalsh,
        frobenius_norm,
        ger,
        get_backend,
        # Threading
        get_num_threads,
        has_inf,
        has_nan,
        inertia,
        inv,
        is_banded,
        is_diagonal,
        is_diagonally_dominant,
        is_empty,
        is_finite,
        is_hermitian,
        is_indefinite,
        is_invertible,
        is_lower_triangular,
        is_nonsingular,
        is_normal,
        is_normalized,
        is_orthogonal,
        is_orthogonal_to,
        is_positive_definite,
        is_singular,
        is_spd,
        is_square,
        is_symmetric,
        is_triangular,
        is_unit,
        is_unitary,
        is_upper_triangular,
        is_zero,
        ldlt_solve,
        lu,
        matmul,
        matrix,
        matrix_cfloat32,
        matrix_copy,
        matrix_dd_cascade,
        matrix_fixpnt8,
        matrix_fixpnt16,
        matrix_fp8,
        matrix_fp16,
        matrix_lns16,
        matrix_lns32,
        matrix_posit8,
        matrix_posit16,
        matrix_posit32,
        matrix_posit64,
        matrix_qd_cascade,
        matrix_takum16,
        matrix_takum32,
        matrix_td_cascade,
        matvec,
        # Smoothers, grid transfer and multigrid
        mg,
        # Mixed-precision submodule (element / accumulator / result precisions)
        mixed,
        norm,
        nullity,
        numerical_rank,
        rcond,
        set_backend,
        set_num_threads,
        solve,
        spectral_radius,
        svd,
        svdvals,
        symm,
        symv,
        syr2k,
        syrk,
        system_info,
        transpose,
        trmm,
        trmv,
        trsm,
        trsv,
        vector,
        vector_cfloat32,
        vector_copy,
        vector_dd_cascade,
        vector_fixpnt8,
        vector_fixpnt16,
        vector_fp8,
        vector_fp16,
        vector_lns16,
        vector_lns32,
        vector_posit8,
        vector_posit16,
        vector_posit32,
        vector_posit64,
        vector_qd_cascade,
        vector_takum16,
        vector_takum32,
        vector_td_cascade,
        # Matrix views
        view,
    )
    from mtl5._core import arange as _arange
    from mtl5._core import det as _det
    from mtl5._core import dot_k as _core_dot_k
    from mtl5._core import generators as _generators
    from mtl5._core import geomspace as _geomspace
    from mtl5._core import linspace as _linspace
    from mtl5._core import logspace as _logspace
    from mtl5._core import sum_k as _core_sum_k
except ImportError as _exc:  # pragma: no cover - depends on a stale build
    # Only reframe a failure that is actually about _core. An ImportError from
    # somewhere else (numpy missing inside tensor.py, say) must surface as
    # itself rather than be mislabelled a stale build.
    if "_core" not in str(_exc):
        raise

    try:
        _pkg = _pkg_version("mtl5")
    except _PackageNotFoundError:
        _pkg = "<no installed metadata>"

    raise ImportError(
        "mtl5: the compiled extension (mtl5._core) is out of sync with the "
        f"Python package — {_exc}.\n"
        f"  Python package : {__file__}\n"
        f"  compiled _core : {getattr(_core, '__file__', '<unknown>')}\n"
        f"  versions       : package metadata {_pkg!r}, compiled _core "
        f"{getattr(_core, '__version__', '<unknown>')!r}\n"
        "This usually means the C++ extension was not rebuilt after the source "
        "was updated (common with an editable 'pip install -e .').\n"
        "Rebuild or reinstall:\n"
        "  pip install -e . --force-reinstall --no-deps   # rebuild a dev install\n"
        "  # or a clean wheel install, from outside the repository:\n"
        "  pip uninstall -y mtl5 && pip install mtl5\n"
        "Also avoid launching Python from the repository root, where the source "
        "'mtl5/' directory shadows the installed package."
    ) from _exc

_UNIVERSAL_DTYPES = (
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
    "cfloat32",
    "takum16",
    "takum32",
    "dd_cascade",
    "td_cascade",
    "qd_cascade",
)


_NUMPY_TO_MTL5 = {
    "float32": "f32",
    "float64": "f64",
    "complex64": "c64",
    "complex128": "c128",
}

_COMPLEX_SUFFIXES = ("c64", "c128")


def _reject_complex(name: str, prefix: str, suffix: str, shown: str = "") -> None:
    """Raise for complex input to a factorization that has no complex form.

    The test is whether the instantiation exists, not a fixed list: QR and LQ
    have complex forms (a complex Householder), and so does Cholesky, as
    A = L L^H. `ldlt` and `bunch_kaufman` have none, being LDL^T rather than
    LDL^H; without this the caller would get nanobind's overload dump instead
    of somewhere to go.
    """
    if suffix not in _COMPLEX_SUFFIXES:
        return
    if hasattr(_core, f"{prefix}_{suffix}"):
        return
    raise TypeError(
        f"{name}: not available for {shown or suffix} — MTL5 has no complex {name}. "
        "Complex is supported for qr/lq/cholesky/solve/lu/inv/det/matmul/matvec/norm/dot; "
        "use mtl5.solve() for a general complex system, or mtl5.ldlt_solve() "
        "for a complex symmetric one."
    )


def _as_mtl5_matrix(name: str, prefix: str, A):
    """Normalize A to (mtl5_matrix, dtype_suffix).

    Accepts an MTL5 matrix from mtl5.matrix()/mtl5.convert(), or a NumPy
    float32/float64 array, which is wrapped zero-copy — matching what
    mtl5.cholesky() has always accepted.

    `name` is the public function ("qr", "ldlt", ...) and is what the errors
    quote; `prefix` is the internal class prefix and never reaches the user.
    """
    import numpy as _np

    if isinstance(A, _np.ndarray):
        suffix = _NUMPY_TO_MTL5.get(A.dtype.name)
        if suffix is None:
            # Only suggest convert() for the factorizations that actually have
            # Universal instantiations, or the user earns a second TypeError.
            #
            # Since #73 every bound factorization has them, so the else branch
            # has no caller today. It stays for the next factorization added
            # ahead of its instantiations — this probe reads coverage off _core
            # rather than a hardcoded list, which is why it tracked qr and lu
            # gaining theirs in #69, then lq/cholesky/ldlt/bunch_kaufman in #73,
            # without an edit either time.
            hint = (
                " For another number system, convert first: mtl5.convert(a, 'posit32')."
                if _has_universal_support(prefix)
                else f" {name}() supports float32 and float64 only."
            )
            raise TypeError(
                f"{name}: NumPy arrays must be float32 or float64, got {A.dtype.name}.{hint}"
            )
        _reject_complex(name, prefix, suffix, A.dtype.name)
        A = _np.ascontiguousarray(A)
        # A read-only array (pandas 3's to_numpy()) cannot be viewed, and every
        # factorization copies its input anyway (#116).
        return (matrix(A) if A.flags.writeable else matrix_copy(A)), suffix

    dt = getattr(A, "dtype", None)
    if not isinstance(dt, str):
        raise TypeError(
            f"{name}: expected an MTL5 matrix (from mtl5.matrix() or "
            f"mtl5.convert()) or a NumPy array, got {type(A).__name__}"
        )
    _reject_complex(name, prefix, dt)
    return A, dt


def _has_universal_support(prefix: str) -> bool:
    """Whether `prefix` is instantiated beyond float32/float64."""
    return hasattr(_core, f"{prefix}_posit32")


def _factor(name: str, prefix: str, A, **kwargs):
    """Construct the Factor class matching A's element type."""
    mat, dt = _as_mtl5_matrix(name, prefix, A)
    cls = getattr(_core, f"{prefix}_{dt}", None)
    if cls is None:
        available = "float32/float64"
        if _has_universal_support(prefix):
            available += " and the Universal dtypes"
        raise TypeError(f"{name} is not available for dtype '{dt}' — it supports {available}.")
    return cls(mat, **kwargs)


def qr(A, mode: str = "reduced"):
    """Householder QR of a tall-or-square matrix (num_rows >= num_cols).

    Accepts float32/float64 (and complex), plus every Universal dtype via
    `mtl5.convert()`. Returns a factorization exposing `.solve(b)` (least
    squares), `.Q` and `.R`.

    `mode` is NumPy's: ``"reduced"``, the default, gives an m x n `.Q` with
    orthonormal columns and an n x n `.R`; ``"complete"`` gives the m x m `.Q`
    and the m x n `.R`. The complete Q of a 100000 x 10 matrix is 100000 x
    100000, so ask for it only when the orthogonal complement is wanted. Until
    #269 the complete form was the only one, so code that read `.Q` as m x m
    needs ``mode="complete"``. `.solve(b)` is the same in both modes, and
    raises ValueError when R has an exact zero on its diagonal. `b` is an MTL5
    vector or a NumPy array of the factor's dtype.

    QR does not pivot columns, so `.solve` does not detect a numerically
    rank-deficient A: for ``ones((3, 2))``, R[1, 1] is 1.6e-16 and the answer
    is ``[1.3e-16, 1.0]``, a least-squares solution but not the minimum-norm
    ``[0.5, 0.5]``. Use `mtl5.svd` for the minimum-norm solution. A full-rank
    but ill-conditioned A, such as a Hilbert matrix, still solves backward
    stably, which a rank threshold on R would refuse.

    From 16 bits up the Universal types factorize usefully; `fixpnt16` is
    coarse (residual about 1.5e-2 on an 8x8 in-range matrix) but honest. The
    8-bit formats are not usable: `posit8`, `fp8` and `fixpnt8` give residuals
    of 0.04 to 0.11. Read the result before trusting a narrow format.

    Before MTL5 5.22.0, `fp8`, `fixpnt8` and `fixpnt16` failed silently: every
    reflector fell back to the identity, so `.Q` came back as the exact
    identity and `.R` as the upper triangle of A, which scores a perfect
    orthogonality check. MTL5 5.22.0's reflector takes LAPACK `dlarfg`'s sign,
    which these formats can hold, so they now get real, if coarse, factors.
    """
    return _factor("qr", "QRFactor", A, mode=mode)


def lq(A, mode: str = "reduced"):
    """Householder LQ: A = L Q, with L lower trapezoidal and Q orthogonal.

    Accepts any shape: unlike `qr`, which needs num_rows >= num_cols, there is
    no shape restriction. With k = min(num_rows, num_cols), `mode="reduced"`,
    the default as for `qr`, gives an m x k `.L` and a k x n `.Q` with
    orthonormal rows; `mode="complete"` gives the m x n `.L` and the n x n
    `.Q`. Until #269 the complete form was the only one.

    Accepts float32/float64 (and complex), plus every Universal dtype via
    `mtl5.convert()`. Being the row-space counterpart of `qr`, it shares that
    machinery and its limits: `fixpnt16` is coarse but usable (residual about
    1.3e-2), and the 8-bit formats are not usable. Before MTL5 5.22.0, `fp8`,
    `fixpnt8` and `fixpnt16` degenerated to `Q == I` here as in `qr`. Read the
    result before trusting a narrow format.

    Returns a factorization exposing `.L` and `.Q`.
    """
    return _factor("lq", "LQFactor", A, mode=mode)


def bunch_kaufman(A):
    """Bunch-Kaufman LDL^T: symmetric indefinite with 1x1/2x2 block pivoting.

    The pivoting variant of `ldlt`, so it handles a symmetric matrix that plain
    `ldlt` rejects on a zero pivot. Available for float32/float64 and every
    Universal dtype via `mtl5.convert()`.

    Returns a factorization exposing `.solve(b)` and `.ipiv()`.
    """
    return _factor("bunch_kaufman", "BunchKaufmanFactor", A)


def ldlt(A):
    """LDL^T factorization of a symmetric matrix.

    Takes no square roots, so unlike `cholesky` it tolerates an indefinite
    matrix; `.diagonal()` returns D, whose signs give the inertia, and `.L` the
    unit lower triangular factor, as a new matrix. It does not pivot, so a zero
    pivot raises.

    Available for float32/float64 and every Universal dtype, which is what
    makes a Cholesky-versus-LDL^T comparison across number systems possible.
    The integer element types (i32/i64) are not supported.
    """
    return _factor("ldlt", "LDLTFactor", A)


# Convenience aliases — default to f64
DenseVector = DenseVector_f64
DenseMatrix = DenseMatrix_f64
LUFactor = LUFactor_f64
CholeskyFactor = CholeskyFactor_f64


# ---------------------------------------------------------------------------
# NumPy input to the dense solvers (#152)
#
# solve, inv, lu, cholesky, matmul and det take a float32 or float64 NumPy
# array, or a complex one where a complex overload exists, as the
# factorizations above do. Their C++ ndarray arguments are `noconvert`:
# nanobind's converting pass would otherwise hand an integer, float16 or
# non-contiguous array to the first overload that accepts a cast, the float32
# one, so a float64 array in Fortran order came back in single precision. Here
# any layout is made C-contiguous with the dtype kept; any other dtype is
# refused, with the cast to make; and a float32/float64 pair goes to the wider
# type, which is exact.
# ---------------------------------------------------------------------------
def _dense_array(name: str, a):
    """a, C-contiguous, if it is a NumPy array of a dtype the C++ overloads
    take; a TypeError naming the cast to make for any other NumPy dtype.
    Anything that is not a NumPy array is returned as it is."""
    import numpy as _np

    if not isinstance(a, _np.ndarray):
        return a
    if a.dtype.name not in _NUMPY_TO_MTL5:
        if a.dtype.kind in "biuf":
            hint = " Cast it first, e.g. a.astype(np.float64)."
        else:
            hint = " For a universal_dtypes array, wrap it first: mtl5.matrix(a) or mtl5.vector(a)."
        raise TypeError(
            f"{name}: NumPy arrays must be float32 or float64 (or complex64/complex128), "
            f"got {a.dtype.name}.{hint}"
        )
    return _np.ascontiguousarray(a)


def _operands(names, args, kwargs):
    """The leading operands, positional or by keyword, in parameter order, and
    the keywords that remain. A keyword whose earlier operands are missing is
    left where it is, for the binding to report."""
    vals, kwargs = list(args), dict(kwargs)
    for n in names[len(vals) :]:
        if n not in kwargs:
            break
        vals.append(kwargs.pop(n))
    return vals, kwargs


def _promote_pair(vals, names):
    """Two NumPy operands of different float or complex dtypes go to NumPy's
    result type, which holds both exactly: float32 with complex128 is
    complex128 (#302). A float32/float64 pair of an ndarray and a DenseVector
    is _common_float's."""
    if len(names) == 2 and len(vals) >= 2:
        import numpy as _np

        a, b = vals[0], vals[1]
        if (
            isinstance(a, _np.ndarray)
            and isinstance(b, _np.ndarray)
            and a.dtype != b.dtype
            and {a.dtype.kind, b.dtype.kind} <= {"f", "c"}
        ):
            t = _np.result_type(a.dtype, b.dtype)
            vals[0], vals[1] = a.astype(t, copy=False), b.astype(t, copy=False)
        else:
            vals[:2] = _common_float(a, b)
    return vals


def _wrap_complex(a):
    """A complex NumPy array as the MTL5 container its overloads take: the C++
    complex overloads take containers only, so a complex ndarray got the
    overload dump (#302). Zero-copy for a writable array; a read-only one is
    copied, as the factorizations do."""
    import numpy as _np

    if not (isinstance(a, _np.ndarray) and a.dtype.kind == "c"):
        return a
    if a.ndim == 2:
        return matrix(a) if a.flags.writeable else matrix_copy(a)
    if a.ndim == 1:
        return vector(a) if a.flags.writeable else vector_copy(a)
    return a


def _explain_mismatch(name, vals, err):
    """A TypeError naming the operands' dtypes, for two MTL5 operands of
    different element types: no overload mixes them, and nanobind's overload
    dump does not say which operand is which (#302)."""
    dts = [getattr(v, "dtype", None) if type(v).__module__ == "mtl5._core" else None for v in vals]
    dts = [d for d in dts if isinstance(d, str)]
    if len(dts) >= 2 and len(set(dts)) > 1:
        raise TypeError(
            f"{name}: the operands have different element types, {' and '.join(dts)}; "
            "no overload mixes them. Convert one first, e.g. mtl5.matrix(A.to_numpy()"
            ".astype(np.complex128)), or pass NumPy arrays, which are widened to a "
            "common type."
        ) from err


def _refusing_narrowing(fn, *names, ndarray_result=False):
    """fn, with its NumPy arguments checked and made contiguous first, a pair
    of operands, `names`, of two float or complex dtypes taken to the common
    one, and a complex ndarray wrapped as an MTL5 container. With
    `ndarray_result`, a call on NumPy arrays returns a NumPy array, as the real
    ndarray overload of solve does.

    A call with no NumPy argument, which is every call on mtl5 containers,
    goes straight to fn: the benchmark guard's per-call floor
    (tests/test_benchmark_regression.py) is a 1x1 matmul, and the full path
    costs about 1.5 us. Its TypeError is looked at only after it is raised."""
    import functools

    import numpy as _np

    ndarray = _np.ndarray

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        args = tuple(_from_dlpack(a) for a in args)
        kwargs = {k: _from_dlpack(v) for k, v in kwargs.items()}
        for a in args:
            if isinstance(a, ndarray):
                break
        else:
            if not kwargs:
                try:
                    return fn(*args)
                except TypeError as err:
                    _explain_mismatch(fn.__name__, args, err)
                    raise
        vals, kwargs = _operands(names, args, kwargs)
        vals = [_dense_array(fn.__name__, a) for a in vals]
        kwargs = {k: _dense_array(fn.__name__, v) for k, v in kwargs.items()}
        vals = _promote_pair(vals, names)
        wrapped = [_wrap_complex(a) for a in vals]
        complex_nd = any(w is not v for w, v in zip(wrapped, vals))
        kwargs = {k: _wrap_complex(v) for k, v in kwargs.items()}
        try:
            out = fn(*wrapped, **kwargs)
        except TypeError as err:
            _explain_mismatch(fn.__name__, wrapped, err)
            raise
        return out.to_numpy() if ndarray_result and complex_nd else out

    return wrapper


solve = _refusing_narrowing(solve, "A", "b", ndarray_result=True)
inv = _refusing_narrowing(inv, "A")
lu = _refusing_narrowing(lu, "A")
matmul = _refusing_narrowing(matmul, "A", "B")


_NOT_FOREIGN = frozenset(("numpy", "mtl5._core", "builtins"))


def _from_dlpack(a):
    """A CPU array of another framework (a PyTorch tensor, a JAX array) as a
    zero-copy NumPy array, so it takes the NumPy routing and its messages
    (#312): a float64 tensor b for a float32 factor was converted silently,
    and a torch int16 dot gave nanobind's overload dump. A NumPy array, an
    MTL5 container, or anything DLPack cannot export (a GPU tensor, one that
    requires grad) is returned as it is."""
    t = type(a)
    # Type checks first, cheapest first: this runs on every operand of every
    # call, MTL5 containers included, whose per-call cost is guarded.
    if t.__module__ in _NOT_FOREIGN or not hasattr(t, "__dlpack__"):
        return a
    import numpy as _np

    if isinstance(a, _np.ndarray):
        return a
    try:
        return _np.from_dlpack(a)
    except (TypeError, ValueError, RuntimeError, BufferError):
        return a


def _contiguous_floats(fn, *names):
    """fn, with its NumPy arguments made C-contiguous and a float32/float64
    pair taken to the wider type.

    The C++ ndarray overloads are noconvert, for float32/float64,
    complex64/complex128 and int32/int64 (#301). They used to convert: a uint32
    or uint8 array went to the float32 overload, and dot([16777217] uint32,
    same) gave 281474976710656. So other dtypes are routed here, exactly:
    integers of up to 32 bits to int64, whose dot and norm accumulate wider,
    a mixed int32/int64 pair to int64, and float16 to float32. Any other
    dtype raises TypeError naming the cast."""
    import functools

    import numpy as _np

    exact = {"int32", "int64", *_NUMPY_TO_MTL5}

    def fix(a):
        if not isinstance(a, _np.ndarray):
            return a
        if a.dtype.name in exact:
            return _np.ascontiguousarray(a)
        if a.dtype.kind in "iu" and a.dtype.itemsize <= 4:
            return _np.ascontiguousarray(a, dtype=_np.int64)
        if a.dtype.name == "float16":
            return _np.ascontiguousarray(a, dtype=_np.float32)
        raise TypeError(
            f"{fn.__name__}: NumPy arrays must be float, complex or integer, up to "
            f"int64, got {a.dtype.name}. Cast it first, e.g. a.astype(np.int64) "
            "if its values fit, or a.astype(np.float64)."
        )

    def same_int_width(vals):
        """A pair of ndarrays of two integer widths goes to int64, exactly; an
        integer with a float or complex goes to NumPy's result type. The float
        pairs are _promote_pair's."""
        if len(names) == 2 and len(vals) >= 2:
            a, b = vals[0], vals[1]
            if isinstance(a, ndarray) and isinstance(b, ndarray) and a.dtype != b.dtype:
                kinds = {a.dtype.kind, b.dtype.kind}
                # copy=False: the operand already of the target type is not
                # copied, which doubled a 1e7-element dot's time (#312).
                if kinds == {"i"}:
                    vals[0] = a.astype(_np.int64, copy=False)
                    vals[1] = b.astype(_np.int64, copy=False)
                elif "i" in kinds:
                    t = _np.result_type(a.dtype, b.dtype)
                    vals[0], vals[1] = a.astype(t, copy=False), b.astype(t, copy=False)
        return vals

    ndarray = _np.ndarray

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        args = tuple(_from_dlpack(a) for a in args)
        kwargs = {k: _from_dlpack(v) for k, v in kwargs.items()}
        for a in args:
            if isinstance(a, ndarray):
                break
        else:
            if not kwargs:
                return fn(*args)
        vals, kwargs = _operands(names, args, kwargs)
        vals = same_int_width([fix(a) for a in vals])
        return fn(*_promote_pair(vals, names), **{k: fix(v) for k, v in kwargs.items()})

    return wrapper


def _exact_int64_convert(fn):
    """convert, with a non-contiguous int64 array made contiguous: only a
    C-contiguous one matches the exact int64 overload, so a strided one was
    rounded through float64 into the cascades and posit64 (#312)."""
    import functools

    import numpy as _np

    @functools.wraps(fn)
    def wrapper(a, dtype):
        if isinstance(a, _np.ndarray) and a.dtype == _np.int64:
            a = _np.ascontiguousarray(a)
        return fn(a, dtype)

    return wrapper


convert = _exact_int64_convert(convert)
norm = _contiguous_floats(norm, "x")
dot = _contiguous_floats(dot, "a", "b")


def _factor_solve(cls, dtype_name, wrap=False):
    """cls.solve, refusing an ndarray b of another dtype, as mtl5.solve does.

    The ndarray overload of LUFactor/CholeskyFactor.solve used to convert any
    b to the factor's type: an int64 b went to float64 silently, and a float64
    b to a float32 factor lost its low digits (#301). A b of the factor's dtype
    is made C-contiguous, as before. With `wrap`, for a solve that has no
    ndarray overload (QRFactor's, #302), it is passed as an MTL5 vector."""
    import functools

    import numpy as _np

    core = cls.solve

    @functools.wraps(core)
    def solve(self, b):
        b = _from_dlpack(b)
        if isinstance(b, _np.ndarray):
            if b.dtype.name != dtype_name:
                raise TypeError(
                    f"{type(self).__name__}.solve: b must be {dtype_name}, the "
                    f"factor's dtype, got {b.dtype.name}. Cast it first, "
                    f"b.astype(np.{dtype_name}), or factor A in the wider type."
                )
            b = _np.ascontiguousarray(b)
            if wrap and b.ndim == 1:
                b = vector(b) if b.flags.writeable else vector_copy(b)
        return core(self, b)

    cls.solve = solve


for _cls, _dt in (
    (LUFactor_f32, "float32"),
    (LUFactor_f64, "float64"),
    (CholeskyFactor_f32, "float32"),
    (CholeskyFactor_f64, "float64"),
):
    _factor_solve(_cls, _dt)
for _sfx, _dt in (
    ("f32", "float32"),
    ("f64", "float64"),
    ("c64", "complex64"),
    ("c128", "complex128"),
):
    _factor_solve(getattr(_core, f"QRFactor_{_sfx}"), _dt, wrap=True)
del _cls, _dt, _sfx


# Re-export det (avoids shadowing the builtin namespace)
def det(A):
    """Compute the determinant of a matrix via LU factorization. A is an MTL5
    matrix or a float or complex NumPy array; a complex one gives a complex
    determinant, the product of its LU factor's U diagonal with the sign of
    the row interchanges."""
    A = _wrap_complex(_dense_array("det", A))
    if getattr(A, "dtype", None) in _COMPLEX_SUFFIXES:
        if not hasattr(A, "shape"):
            # A 1-D complex array wraps to a vector: refuse it as the real
            # overloads do, not with AttributeError on A.shape (#312).
            raise TypeError(f"det: A must be a 2-D matrix, got a {type(A).__name__}")
        # MTL5 binds det for float32/float64 only (#302).
        import numpy as _np

        if A.shape[0] != A.shape[1]:
            raise ValueError("det: A must be square")
        if A.shape[0] == 0:
            return complex(1.0)
        try:
            f = lu(A)
        except RuntimeError:
            # A zero pivot, or a NaN one. A NaN pivot also comes from an inf
            # input, inf - inf in the elimination: [[inf, 1], [inf, 1]] gave 0j
            # where real det and NumPy give NaN (#312). So any non-finite entry
            # gives NaN, as _det does; only a finite A is singular.
            return complex(0.0) if _np.isfinite(A.to_numpy()).all() else complex("nan+nanj")
        swaps = int(_np.count_nonzero(f.pivots != _np.arange(len(f.pivots))))
        return _scaled_product(_np.diagonal(f.U.to_numpy()), negate=swaps % 2 == 1)
    return _det(A)


def _scaled_product(values, negate=False):
    """The product of complex values, with the running product kept in
    [0.5, 1) in magnitude and its binary exponent carried apart, so it
    neither overflows nor underflows before the end: in complex64, or even
    complex128, [2**-80, 2**-80, 2**80, 2**80] underflowed to 0 and
    [2**600, 2**600, 2**-600, 2**-600] overflowed to inf, for a determinant
    of exactly 1 (local CodeRabbit review). Rescaling by powers of 2 is exact."""
    import math

    def size(z):
        # Not abs(z): it raises OverflowError for complex(1.3e308, 1.3e308),
        # whose components are finite (CodeRabbit on #305).
        return max(abs(z.real), abs(z.imag))

    def split(z):
        """z as (mantissa, exponent), its larger component in [0.5, 1) in
        magnitude; a zero, NaN or inf as itself, with exponent 0."""
        a = size(z)
        if a == 0 or not math.isfinite(a):
            return z, 0
        _, k = math.frexp(a)  # exact, subnormals included
        return complex(math.ldexp(z.real, -k), math.ldexp(z.imag, -k)), k

    m, e = complex(-1.0 if negate else 1.0), 0
    for z in values:
        # Each factor is normalized before it is multiplied in: 0.5 * 2**-1074
        # rounds to 0 (local CodeRabbit review).
        mz, kz = split(complex(z))
        m, km = split(m * mz)
        e += kz + km
        if m == 0 or not math.isfinite(size(m)):
            break  # an exact zero, or a NaN or inf that rescaling cannot help
    return complex(_ldexp_inf(m.real, e), _ldexp_inf(m.imag, e))


def _ldexp_inf(x, e):
    """math.ldexp, with an overflow giving a signed inf, as float arithmetic
    does, rather than OverflowError."""
    import math

    try:
        return math.ldexp(x, e)
    except OverflowError:
        return math.copysign(math.inf, x)


_native_cholesky = cholesky


def cholesky(A):  # noqa: F811
    """Cholesky factorization A = L L^T of a symmetric positive definite matrix.

    Accepts float32/float64 matrices and NumPy arrays, and — since Phase 3 —
    the Universal dtypes as well, so it can be compared against `ldlt` in the
    same precision. `.solve(b)` solves with the factor, and `.L` returns L as a
    new matrix. For complex input the factorization is A = L L^H, so
    reconstruct with `L @ L.conj().T`.
    """
    A = _dense_array("cholesky", A)
    dt = getattr(A, "dtype", None)
    if isinstance(dt, str) and dt in _UNIVERSAL_DTYPES:
        return getattr(_core, f"CholeskyFactor_{dt}")(A)
    if isinstance(dt, str):
        _reject_complex("cholesky", "CholeskyFactor", dt)
    else:
        shown = getattr(dt, "name", "")
        _reject_complex("cholesky", "CholeskyFactor", _NUMPY_TO_MTL5.get(shown, ""), shown)
    return _native_cholesky(A)


# ---------------------------------------------------------------------------
# Generators and range vectors
#
# The C++ side produces float64. `dtype=` rounds to the requested element type,
# which is the right semantics for a test matrix of a type no wider than
# float64: the definitions are over the reals, and rounding the float64 entry
# loses nothing such a type could hold. A wider type (the cascades, posit64)
# needs its own digits, so the rational generators are evaluated in it (#299).
# ---------------------------------------------------------------------------
_WIDE_DTYPES = ("dd_cascade", "td_cascade", "qd_cascade", "posit64")
_WIDE_RATIONAL = ("hilbert", "lehmer", "lotkin")


def _retype(obj, dtype: str):
    """Round a float64 generator result to `dtype`, or pass it through."""
    if dtype == "f64":
        return obj
    if not hasattr(obj, "to_numpy"):
        raise TypeError(
            "dtype= is not supported for the sparse generators; they are "
            "float64 CSR. Convert with mtl5.sparse.from_scipy(...astype(...))."
        )
    return convert(obj.to_numpy(), dtype)


def _make_generator(name):
    fn = getattr(_generators, name)
    wide = name in _WIDE_RATIONAL

    def wrapper(*args, dtype: str = "f64", **kwargs):
        if wide and dtype in _WIDE_DTYPES:
            return getattr(_generators, f"_{name}_{dtype}")(*args, **kwargs)
        return _retype(fn(*args, **kwargs), dtype)

    wrapper.__name__ = name
    doc = fn.__doc__ or ""
    if wide:
        note = (
            "\n\nGenerated in float64; pass dtype= for another element type "
            "(see mtl5.dtypes()). For a type no wider than float64 the float64 "
            "entries are rounded to it; for one wider (" + ", ".join(_WIDE_DTYPES) + ") "
            "each entry is evaluated in that type, so it keeps the type's digits."
        )
    else:
        note = (
            "\n\nGenerated in float64; pass dtype= to round to another element "
            "type (see mtl5.dtypes()). The entries are rounded from float64, also "
            "for a type wider than float64, such as the cascades."
        )
    wrapper.__doc__ = doc + note
    return wrapper


# ---------------------------------------------------------------------------
# Accurate sums and dot products
#
# The ndarray arguments of these C++ functions are `noconvert`: nanobind's
# second overload pass would otherwise give a strided or mixed-dtype array to
# the first overload that accepts a cast, which can change -- even narrow --
# the working precision. Here the layout is made contiguous with the dtype
# kept, so a strided float32 view stays float32 and a strided float64 view
# stays float64.
# ---------------------------------------------------------------------------
def _contiguous(a):
    """A C-contiguous ndarray with a's dtype; mtl5 containers pass through."""
    if type(a).__module__ == "mtl5._core":
        return a
    import numpy as _np

    return _np.ascontiguousarray(a)


def _ieee(a):
    """As _contiguous, and float32 or float64: an integer or boolean array (or
    a list of them) becomes float64, exactly up to 2**53, and float16
    becomes float32, exactly."""
    if type(a).__module__ == "mtl5._core":
        return a
    import numpy as _np

    # One copy at most: the cast and the layout in one step, not two (#302).
    a = _np.asarray(a)
    if a.dtype.kind in "biu":
        return _np.ascontiguousarray(a, dtype=_np.float64)
    if a.dtype.kind == "f" and a.dtype.itemsize < 4:
        return _np.ascontiguousarray(a, dtype=_np.float32)
    return _np.ascontiguousarray(a)


def _float_dtype(a):
    """The floating dtype of an ndarray or a native float vector or matrix, else None."""
    import numpy as _np

    if isinstance(a, _np.ndarray):
        return a.dtype if a.dtype.kind == "f" else None
    # The matrices too: solve(mtl5.matrix(A), b) with an ndarray b gave
    # nanobind's overload dump, even of one dtype (#312).
    return {
        "DenseVector_f32": _np.dtype(_np.float32),
        "DenseVector_f64": _np.dtype(_np.float64),
        "DenseMatrix_f32": _np.dtype(_np.float32),
        "DenseMatrix_f64": _np.dtype(_np.float64),
    }.get(type(a).__name__)


def _common_float(a, b):
    """Two floating operands -- ndarrays or native float DenseVectors -- of
    different dtypes, or of different kinds (an ndarray with a DenseVector),
    go to ndarrays of the wider dtype: the narrower widens exactly, and the C++
    overloads take two ndarrays or two DenseVectors of one type. Anything else
    is returned as it is."""
    import numpy as _np

    ta, tb = _float_dtype(a), _float_dtype(b)
    if ta is not None and tb is not None and (ta != tb or type(a) is not type(b)):
        t = _np.result_type(ta, tb)
        return _np.asarray(a).astype(t, copy=False), _np.asarray(b).astype(t, copy=False)
    return a, b


def sum_k(x, k: int = 2) -> float:
    """The sum of x as if computed in k-fold working precision, rounded once to
    x's type: Ogita-Rump-Oishi SumK, and Sum2 for k = 2 (the default). k = 1 is
    the plain recursive sum.

    The error is about u abs(s) + (phi u)^k sum(abs(x)), with u the unit
    roundoff and s the exact sum: each pass buys another factor of u against the
    condition number sum(abs(x)) / abs(s). Cost: (6k - 5)(n - 1) flops and one
    copy of x.

    x is a float32 or float64 array (any layout), a DenseVector_f32 or _f64, or
    a list. A float32 input is summed in float32; integers and lists of them are
    summed as float64. k runs from 1 to 10. Needs strict IEEE arithmetic: no
    -ffast-math.
    """
    return _core_sum_k(_ieee(x), k)


def dot_k(x, y, k: int = 2) -> float:
    """The dot product of x and y as if computed in k-fold working precision,
    rounded once: Ogita-Rump-Oishi Dot2 for k = 2 (the default), DotK for k >= 3.

    The error is about u abs(x.y) + (phi u)^k abs(x).abs(y). Dot2 is the same
    loop as `mtl5.mixed.dot(x, y, accumulator="compensated")` and gives the same
    bits; larger k keeps 2n error terms. For the correctly rounded value at any
    condition number, use `accumulator="exact"`.

    x and y are float32 or float64 arrays (any layout), DenseVectors or lists. A
    float32 and a float64 operand are computed in float64. k runs from 2 to 10.
    Needs strict IEEE arithmetic: no -ffast-math.
    """
    x, y = _common_float(_ieee(x), _ieee(y))
    return _core_dot_k(x, y, k)


_core_mixed_dot = mixed.dot


def _mixed_dot(a, b, accumulator=None, result=None):
    a, b = _common_float(_contiguous(a), _contiguous(b))
    return _core_mixed_dot(a, b, accumulator=accumulator, result=result)


_mixed_dot.__name__ = _mixed_dot.__qualname__ = "dot"
_mixed_dot.__module__ = "mtl5.mixed"
_mixed_dot.__doc__ = (
    "dot(a, b, accumulator=None, result=None)\n\n"
    "Dot product with an accumulator policy: the element precision is the "
    "operands', the accumulator is `accumulator=` (see "
    "mtl5.mixed.accumulators(dtype)), and `result=` is 'f64' (the default, "
    "the accumulator rounded once to double) or 'element' (rounded once to the "
    "element type).\n\n"
    "An ndarray of any layout keeps its dtype: it is made contiguous, not "
    "cast. A float32 and a float64 operand are computed in float64.\n\n"
    "The overloads, one per element type:\n\n" + (_core_mixed_dot.__doc__ or "")
)
mixed.dot = _mixed_dot


_core_mixed_matmul = mixed.matmul
_core_mixed_matmul_quad = mixed.matmul_quad


def _mixed_matmul(A, B, accumulator=None):
    return _core_mixed_matmul(_contiguous(A), _contiguous(B), accumulator=accumulator)


def _mixed_matmul_quad(A, B):
    return _core_mixed_matmul_quad(_contiguous(A), _contiguous(B))


# The integer ndarray overloads take C-contiguous arrays and never convert the
# dtype (noconvert), so a transposed or sliced int8 array matched none of them
# and got nanobind's overload dump (#286). As for dot: made contiguous, not cast.
for _mm_wrapper, _mm_core, _mm_sig in (
    (_mixed_matmul, _core_mixed_matmul, "matmul(A, B, accumulator=None)"),
    (_mixed_matmul_quad, _core_mixed_matmul_quad, "matmul_quad(A, B)"),
):
    _mm_wrapper.__name__ = _mm_wrapper.__qualname__ = _mm_sig.split("(")[0]
    _mm_wrapper.__module__ = "mtl5.mixed"
    # Each overload's signature as an RST literal: the 2-D ndarray ones read
    # shape=(*, *), which docutils takes for unterminated emphasis, and the
    # -W docs build fails on it.
    _mm_overloads = "\n".join(
        f"``{_line}``" if _line.startswith(_mm_wrapper.__name__ + "(") else _line
        for _line in (_mm_core.__doc__ or "").splitlines()
    )
    _mm_wrapper.__doc__ = (
        _mm_sig + "\n\n"
        "An integer ndarray of any layout keeps its dtype: it is made contiguous, "
        "not cast.\n\nThe overloads:\n\n" + _mm_overloads
    )
mixed.matmul = _mixed_matmul
mixed.matmul_quad = _mixed_matmul_quad
del _mm_wrapper, _mm_core, _mm_sig, _mm_overloads


class IllConditionedDot(_NamedTuple):
    """`mtl5.generators.gen_dot`'s result: x . y is `dot`, rounded to nearest from
    the exact value, with achieved condition number `cond` = 2 abs(x).abs(y) /
    abs(x.y)."""

    x: object
    y: object
    dot: float
    cond: float


class IllConditionedSum(_NamedTuple):
    """`mtl5.generators.gen_sum`'s result: the sum of `p` is `sum`, rounded to
    nearest from the exact value, with achieved condition number `cond` =
    sum(abs(p)) / abs(sum(p))."""

    p: object
    sum: float
    cond: float


def _gen_dot(n, cond, seed, dtype="f64"):
    return IllConditionedDot(*_generators.gen_dot(n, cond, seed, dtype))


def _gen_sum(n, cond, seed, dtype="f64"):
    return IllConditionedSum(*_generators.gen_sum(n, cond, seed, dtype))


_gen_dot.__name__, _gen_sum.__name__ = "gen_dot", "gen_sum"
_gen_dot.__doc__ = (
    (_generators.gen_dot.__doc__ or "")
    + "\n\nThe result is an IllConditionedDot(x, y, dot, cond). Generated in "
    "dtype ('f64' or 'f32') itself, not rounded from float64: rounding would "
    "undo the cancellation the construction arranges."
)
_gen_sum.__doc__ = (
    (_generators.gen_sum.__doc__ or "")
    + "\n\nThe result is an IllConditionedSum(p, sum, cond). Generated in "
    "dtype ('f64' or 'f32') itself, not rounded from float64."
)


class _Generators:
    """Named test matrices with known pathologies.

    Every dense generator takes `dtype=` — `mtl5.generators.hilbert(8,
    dtype="posit16")` gives the correctly rounded posit16 Hilbert matrix, which
    is the usual starting point for a conditioning experiment.
    """

    _DENSE = (
        "clement frank pascal wilkinson rosser magic hilbert lehmer lotkin minij "
        "ones forsythe kahan moler companion vandermonde randorth randspd randsym "
        "randsym_indefinite randsvd"
    ).split()
    # Sparse generators still go through the wrapper so `dtype=` produces the
    # explanatory TypeError rather than nanobind's arity error.
    _SPARSE = ("laplacian_1d", "laplacian_2d", "poisson2d")
    # Pure data — no matrix, so no dtype.
    _PASSTHROUGH = ("testsuite_names", "testsuite_kappa")


for _n in [*_Generators._DENSE, *_Generators._SPARSE]:
    setattr(_Generators, _n, staticmethod(_make_generator(_n)))
for _n in _Generators._PASSTHROUGH:
    setattr(_Generators, _n, staticmethod(getattr(_generators, _n)))
_Generators.gen_dot = staticmethod(_gen_dot)
_Generators.gen_sum = staticmethod(_gen_sum)

generators = _Generators()


def _range_fn(fn, name):
    # A type wider than float64 has its own evaluation (#312), as the wide
    # rational generators do: linspace(0, 1, 4, dtype="qd_cascade")[1] was 1/3
    # rounded to float64.
    def wrapper(*args, dtype: str = "f64", **kwargs):
        if dtype in _WIDE_DTYPES:
            return getattr(_core, f"_{name}_{dtype}")(*args, **kwargs)
        return _retype(fn(*args, **kwargs), dtype)

    wrapper.__name__ = name
    wrapper.__doc__ = (fn.__doc__ or "") + (
        "\n\nGenerated in float64; pass dtype= for another element type (see "
        "mtl5.dtypes()). For a type no wider than float64 the float64 values are "
        "rounded to it; for one wider (" + ", ".join(_WIDE_DTYPES) + ") each value "
        "is evaluated in that type, so it keeps the type's digits."
    )
    return wrapper


arange = _range_fn(_arange, "arange")
linspace = _range_fn(_linspace, "linspace")
logspace = _range_fn(_logspace, "logspace")
geomspace = _range_fn(_geomspace, "geomspace")


# universal_dtypes arrays in and out, bit for bit (#14): mtl5.vector() and
# mtl5.matrix() (and their _copy forms) take an ndarray[posit16] and friends,
# and the containers of those types gain .to_universal().
from mtl5 import _universal_interop  # noqa: E402

vector = _universal_interop.wrap_factory(vector, "vector")
vector_copy = _universal_interop.wrap_factory(vector_copy, "vector")
matrix = _universal_interop.wrap_factory(matrix, "matrix")
matrix_copy = _universal_interop.wrap_factory(matrix_copy, "matrix")
_universal_interop.install()

# np.asarray() on a dense container (#17), so scikit-learn and other libraries
# that validate input through NumPy accept mtl5.matrix()/mtl5.vector().
from mtl5 import _array_protocol  # noqa: E402

_array_protocol.install()

# `io` is a Python module wrapping _core.io — it adds NumPy coercion and
# documents the two behaviours that differ from scipy.io. Importing it here
# binds mtl5.io to the wrapper rather than the bare extension submodule.
from mtl5 import io  # noqa: E402

# Optional pandas extension types — only loaded if pandas is installed
try:
    from mtl5.pandas_ext import HAS_PANDAS  # noqa: F401

    if HAS_PANDAS:
        from mtl5.pandas_ext import Posit16Array, Posit16Dtype  # noqa: F401
except ImportError:
    HAS_PANDAS = False


__all__ = [
    "__version__",
    # Typed vector classes — IEEE
    "DenseVector",
    # Complex
    "DenseVector_c64",
    "DenseVector_c128",
    "DenseVector_f32",
    "DenseVector_f64",
    "DenseVector_i8",
    "DenseVector_i16",
    "DenseVector_i32",
    "DenseVector_i64",
    "DenseVector_u8",
    "DenseVector_u32",
    # Typed vector classes — Universal cfloat
    "DenseVector_fp8",
    "DenseVector_fp16",
    # Typed vector classes — Universal posit
    "DenseVector_posit8",
    "DenseVector_posit16",
    "DenseVector_posit32",
    "DenseVector_posit64",
    # Typed vector classes — Universal fixpnt
    "DenseVector_fixpnt8",
    "DenseVector_fixpnt16",
    # Typed vector classes — Universal lns
    "DenseVector_lns16",
    "DenseVector_lns32",
    "DenseVector_cfloat32",
    "DenseVector_takum16",
    "DenseVector_takum32",
    "DenseVector_dd_cascade",
    "DenseVector_td_cascade",
    "DenseVector_qd_cascade",
    # Typed matrix classes — IEEE
    "DenseMatrix",
    "DenseMatrix_c64",
    "DenseMatrix_c128",
    "DenseMatrix_f32",
    "DenseMatrix_f64",
    "DenseMatrix_i8",
    "DenseMatrix_i16",
    "DenseMatrix_i32",
    "DenseMatrix_i64",
    "DenseMatrix_u8",
    "DenseMatrix_u32",
    # Typed matrix classes — Universal cfloat
    "DenseMatrix_fp8",
    "DenseMatrix_fp16",
    # Typed matrix classes — Universal posit
    "DenseMatrix_posit8",
    "DenseMatrix_posit16",
    "DenseMatrix_posit32",
    "DenseMatrix_posit64",
    # Typed matrix classes — Universal fixpnt
    "DenseMatrix_fixpnt8",
    "DenseMatrix_fixpnt16",
    # Typed matrix classes — Universal lns
    "DenseMatrix_lns16",
    "DenseMatrix_lns32",
    "DenseMatrix_cfloat32",
    "DenseMatrix_takum16",
    "DenseMatrix_takum32",
    "DenseMatrix_dd_cascade",
    "DenseMatrix_td_cascade",
    "DenseMatrix_qd_cascade",
    # Factorization classes
    "LQFactor_c64",
    "LQFactor_c128",
    "QRFactor_c64",
    "QRFactor_c128",
    "LUFactor",
    "LUFactor_c64",
    "LUFactor_c128",
    "LUFactor_f32",
    "LUFactor_f64",
    "CholeskyFactor",
    "CholeskyFactor_c64",
    "CholeskyFactor_c128",
    "CholeskyFactor_f32",
    "CholeskyFactor_f64",
    # Device & backend management
    "backends",
    "devices",
    "get_backend",
    "set_backend",
    # Mixed precision
    "array",
    "mg",
    "tensor",
    "view",
    "mixed",
    "convert",
    "dtypes",
    # Build introspection & threading
    "build_info",
    "system_info",
    "get_num_threads",
    "set_num_threads",
    # Eigenvalues, SVD, BLAS L2/L3, and property predicates
    "condition_number",
    "nullity",
    "numerical_rank",
    "rcond",
    "svd",
    "svdvals",
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "ger",
    "has_inf",
    "has_nan",
    "inertia",
    "is_banded",
    "is_diagonal",
    "is_diagonally_dominant",
    "is_empty",
    "is_finite",
    "is_hermitian",
    "is_indefinite",
    "is_invertible",
    "is_lower_triangular",
    "is_nonsingular",
    "is_normal",
    "is_normalized",
    "is_orthogonal",
    "is_orthogonal_to",
    "is_positive_definite",
    "is_singular",
    "is_spd",
    "is_square",
    "is_symmetric",
    "is_triangular",
    "is_unit",
    "is_unitary",
    "is_upper_triangular",
    "is_zero",
    "spectral_radius",
    "sum_k",
    "symm",
    "symv",
    "syr2k",
    "syrk",
    "trmm",
    "trmv",
    "trsm",
    "trsv",
    # Operations
    # I/O
    "io",
    # Generators and range vectors
    "generators",
    "IllConditionedDot",
    "IllConditionedSum",
    "arange",
    "geomspace",
    "linspace",
    "logspace",
    "bunch_kaufman",
    "cholesky",
    "ldlt",
    "ldlt_solve",
    "lq",
    "qr",
    "adjoint",
    "conj",
    "det",
    "dot",
    "dot_k",
    "dot_real",
    "frobenius_norm",
    "inv",
    "lu",
    "matmul",
    "matrix",
    "matrix_copy",
    "matvec",
    "norm",
    "solve",
    "transpose",
    "vector",
    "vector_copy",
    # Universal type factories — cfloat
    "matrix_fp8",
    "matrix_fp16",
    "vector_fp8",
    "vector_fp16",
    # Universal type factories — posit
    "matrix_posit8",
    "matrix_posit16",
    "matrix_posit32",
    "matrix_posit64",
    "vector_posit8",
    "vector_posit16",
    "vector_posit32",
    "vector_posit64",
    # Universal type factories — fixpnt
    "matrix_fixpnt8",
    "matrix_fixpnt16",
    "vector_fixpnt8",
    "vector_fixpnt16",
    # Universal type factories — lns
    "matrix_lns16",
    "matrix_lns32",
    "matrix_cfloat32",
    "matrix_takum16",
    "matrix_takum32",
    "matrix_dd_cascade",
    "matrix_td_cascade",
    "matrix_qd_cascade",
    "vector_lns16",
    "vector_lns32",
    "vector_cfloat32",
    "vector_takum16",
    "vector_takum32",
    "vector_dd_cascade",
    "vector_td_cascade",
    "vector_qd_cascade",
]


# The pandas ExtensionDtype surface only exists when pandas is installed, so it
# joins __all__ here rather than being listed statically — a static entry would
# break `from mtl5 import *` on an install without pandas.
__all__ += ["HAS_PANDAS"]
if HAS_PANDAS:
    __all__ += ["Posit16Array", "Posit16Dtype"]
