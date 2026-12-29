"""MTL5 sparse matrix operations — SciPy interop, iterative solvers, preconditioners.

This submodule provides:

- `SparseMatrix_f32` / `SparseMatrix_f64` — MTL5 CSR sparse matrices
- `SparseMatrixCOO_*` / `SparseMatrixELL_*` — the COO and ELL storage formats
- `from_scipy(sp)` — convert a scipy.sparse matrix to MTL5
- `to_scipy(A)` — convert any MTL5 sparse matrix back to scipy.sparse
- `csr_matrix(data, indices, indptr, shape)` — direct CSR construction
- `coo_matrix(row, col, data, shape)` — triplet construction; duplicates sum
- `ell_matrix(A)` — fixed-width layout, for near-uniform row widths
- `sparse_vector(size, indices, values)` — MTL5's sparse vector: sorted
  (index, value) pairs, with accumulation, `crop` and a sparse-dense `dot`
- `as_linear_operator(A)` — wrap an MTL5 sparse matrix as a SciPy
  `LinearOperator`, enabling use with scipy.sparse.linalg iterative solvers
- `accumulator=` on `splu`/`klu`/`supernodal_lu`/`supernodal_ldlt` — type the
  dense numeric workspace, so a float32 factor accumulates in float64. Measured
  on an ill-conditioned matrix (cond ~2.8e10) factored in float32, the forward
  error always improves; by how much varies with ordering and platform (roughly
  1.3x-3x). Paired with `mtl5.mixed.iterative_refine` it is 4 iterations to
  1.4e-10 instead of 6 to 2.0e-9. See the README.
- `cg`, `gmres`, `bicgstab` and the rest of `solvers()` — iterative Krylov
  solvers returning (x, info), or (x, info, report) with `full_output=True`;
  `callback=` sees the residual norm of every iteration
- `ilu0`, `ic0` — incomplete LU/Cholesky preconditioners
- `GrowthError` — raised by `klu(...).refactor(A, min_rgrowth=g)` when the
  kept pivots no longer fit the new values; `.rgrowth` is the measured growth

scipy is an optional dependency: importing this module without scipy installed
yields the bare MTL5 SparseMatrix bindings, but the conversion helpers raise
ImportError when called.

**There is no CSC.** MTL5's `compressed2D` took an orientation parameter that
was inert — the inserter, element access and `mult` all treated the storage as
row-major whichever tag you passed. Upstream now rejects `col_major` at compile
time, but has no column-major container, so `from_scipy` converts a `csc_matrix`
to CSR at the boundary rather than pretending to hold it. The thing CSC is usually
wanted for here — a transpose product that does not round-trip through scipy —
is available directly as `A.rmatvec(x)`, which uses MTL5's own transpose view.
"""

from __future__ import annotations

import operator
from typing import NamedTuple

import numpy as np

from mtl5._core import (
    BlockDiagonal_f32,
    BlockDiagonal_f64,
    Diagonal_f32,
    Diagonal_f64,
    GrowthError,
    IC0_f32,
    IC0_f64,
    Identity_f32,
    Identity_f64,
    ILDL_f32,
    ILDL_f64,
    ILU0_f32,
    ILU0_f64,
    ILUT_f32,
    ILUT_f64,
    KLU_f32,
    KLU_f64,
    Preconditioner_f32,
    Preconditioner_f64,
    SparseCholesky_f32,
    SparseCholesky_f64,
    SparseLDLT_f32,
    SparseLDLT_f64,
    SparseLU_f32,
    SparseLU_f64,
    SparseMatrix_f32,
    SparseMatrix_f64,
    SparseMatrixCOO_f32,
    SparseMatrixCOO_f64,
    SparseMatrixELL_f32,
    SparseMatrixELL_f64,
    SparseQR_f32,
    SparseQR_f64,
    SparseVector_f32,
    SparseVector_f64,
    SSOR_f32,
    SSOR_f64,
    SupernodalLDLT_f32,
    SupernodalLDLT_f64,
    SupernodalLU_f32,
    SupernodalLU_f64,
    _krylov,
    _ordering,
    orderings,
    preconditioners,
    solvers,
)
from mtl5._core import vector as _vector
from mtl5._core import vector_copy as _vector_copy

try:
    import scipy.sparse as _sp
    from scipy.sparse.linalg import LinearOperator as _LinearOperator

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    _sp = None
    _LinearOperator = None


def _ensure_scipy() -> None:
    if not HAS_SCIPY:
        raise ImportError(
            "scipy is required for mtl5.sparse interop helpers. Install with: pip install scipy"
        )


def _sparse_class_for_dtype(dtype: np.dtype):
    """Map a NumPy dtype to the corresponding MTL5 sparse class."""
    dt = np.dtype(dtype)
    if dt == np.float64:
        return SparseMatrix_f64
    if dt == np.float32:
        return SparseMatrix_f32
    raise TypeError(f"Unsupported sparse dtype: {dt}. Supported: float32, float64.")


def csr_matrix(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: tuple[int, int],
):
    """Construct an MTL5 CSR sparse matrix directly from the three CSR arrays.

    The dtype of `data` selects which SparseMatrix_* class to instantiate.
    Indices/indptr are converted to int64 if not already.
    """
    data = np.ascontiguousarray(data)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    nrows, ncols = int(shape[0]), int(shape[1])
    cls = _sparse_class_for_dtype(data.dtype)
    return cls(nrows, ncols, indptr, indices, data)


def _coo_class_for_dtype(dtype: np.dtype):
    dt = np.dtype(dtype)
    if dt == np.float64:
        return SparseMatrixCOO_f64
    if dt == np.float32:
        return SparseMatrixCOO_f32
    raise TypeError(f"Unsupported sparse dtype: {dt}. Supported: float32, float64.")


def coo_matrix(
    row: np.ndarray,
    col: np.ndarray,
    data: np.ndarray,
    shape: tuple[int, int],
):
    """Construct an MTL5 COO matrix from scipy-style (row, col, data) triplets.

    Duplicate coordinates accumulate rather than overwrite, matching
    `scipy.sparse.coo_matrix`: the duplicates stay in the triplet list, `nnz`
    counts them separately, reading an element sums them, and `tocsr()` folds
    them into one entry.
    """
    data = np.ascontiguousarray(data)
    row = np.ascontiguousarray(row, dtype=np.int64)
    col = np.ascontiguousarray(col, dtype=np.int64)
    nrows, ncols = int(shape[0]), int(shape[1])
    cls = _coo_class_for_dtype(data.dtype)
    return cls(nrows, ncols, row, col, data)


def sparse_vector(size: int, indices=None, values=None, *, dtype="f64", accumulate: bool = False):
    """An MTL5 sparse vector of dimension ``size``: sorted (index, value) pairs.

    With ``indices`` and ``values``, entry ``indices[k]`` gets ``values[k]``.
    A repeated index keeps the last value, or with ``accumulate=True`` sums
    them, through MTL5's ``vec_inserter`` with ``update_plus``. The indices
    must be integers, of any integer type, and negative ones count from the
    end. ``dtype`` is ``"f64"`` or ``"f32"``.

    Reads are O(log nnz) (``v[i]``, 0 when absent), ``v.dot(x)`` takes nnz
    multiply-adds against a dense ``x``, and ``crop(threshold)`` drops the
    entries smaller in magnitude than ``threshold``.
    """
    classes = {"f64": SparseVector_f64, "f32": SparseVector_f32}
    if dtype not in classes:
        raise TypeError(f"unsupported dtype {dtype!r}: use 'f64' or 'f32'")
    v = classes[dtype](int(size))
    if indices is None and values is None:
        return v
    if indices is None or values is None:
        raise ValueError("give both indices and values, or neither")
    np_dtype = np.float64 if dtype == "f64" else np.float32
    raw = np.asarray(indices).reshape(-1)
    if raw.size == 0:
        raw = raw.astype(np.int64)
    elif not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"indices must be integers, not {raw.dtype}")
    val = np.ascontiguousarray(values, dtype=np_dtype).reshape(-1)
    if len(raw) != len(val):
        raise ValueError("indices and values must have the same length")
    # Range-check the indices as given, before int64: a uint64 2**64 - 1
    # would otherwise wrap to -1, a valid index counted from the end.
    n = int(size)
    if raw.size and (int(raw.min()) < -n or int(raw.max()) >= n):
        bad = raw[(raw < -n) | (raw >= n)][0] if raw.dtype.kind == "i" else raw[raw >= n][0]
        raise IndexError(f"index {int(bad)} out of range for a sparse vector of size {n}")
    idx = np.ascontiguousarray(raw, dtype=np.int64)
    # Hand the entries over in index order. The storage is two sorted arrays,
    # so each out-of-order insert shifts every later entry: unsorted input
    # cost O(k^2) (#223), sorted input appends. The sort is stable, so repeats
    # keep their input order: summed in it, or the last one kept.
    idx = np.where(idx < 0, idx + n, idx)
    order = np.argsort(idx, kind="stable")
    idx, val = idx[order], val[order]
    if accumulate:
        v.accumulate(idx, val)
    else:
        last = np.ones(idx.size, dtype=bool)
        last[:-1] = idx[1:] != idx[:-1]
        for i, x in zip(idx[last].tolist(), val[last].tolist()):
            v.insert(i, x)
    return v


def ell_matrix(A):
    """Convert a CSR matrix (MTL5 or scipy) to MTL5's ELL layout.

    ELL stores `nrows x max_width` slots regardless of how many are occupied,
    where `max_width` is the widest row's nnz. That regularity is what makes it
    vectorisable, and the padding is what it costs — check `padding_ratio`
    before committing to it. A single long row forces every other row to carry
    empty slots, and CSR is the better choice there.

    There is no incremental build path: MTL5's `ell_matrix` has no element
    setter, so CSR is the only way in.
    """
    A = _coerce_matrix(A)
    if isinstance(A, SparseMatrix_f32):
        return SparseMatrixELL_f32(A)
    return SparseMatrixELL_f64(A)


def from_scipy(sp_matrix):
    """Convert a scipy.sparse matrix (any format) to an MTL5 SparseMatrix.

    Non-CSR formats are converted to CSR via scipy, including CSC — MTL5 has no
    column-major container, so that conversion is real work rather than a
    relabelling. Use `coo_matrix()` to build COO directly without going through
    CSR. The result has the same dtype as the input (float32 or float64).
    """
    _ensure_scipy()
    if not _sp.issparse(sp_matrix):
        raise TypeError(f"Expected a scipy sparse matrix, got {type(sp_matrix)}")
    csr = sp_matrix.tocsr()
    data = csr.data
    # A big-endian ">f8" is float64 by name but matches no binding: convert a
    # copy, leaving the caller's matrix as it is (CodeRabbit on #304).
    if not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder("="))
    return csr_matrix(data, csr.indices, csr.indptr, csr.shape)


def to_scipy(mtl5_sparse):
    """Convert an MTL5 sparse matrix back to scipy.sparse.

    CSR and ELL come back as `csr_matrix`; COO comes back as `coo_matrix`, so a
    round trip preserves the format rather than silently compressing it — and
    with it any duplicate triplets, which `tocsr()` would have summed.
    """
    _ensure_scipy()
    if isinstance(mtl5_sparse, (SparseMatrixCOO_f32, SparseMatrixCOO_f64)):
        row, col, data = mtl5_sparse.to_coo_arrays()
        return _sp.coo_matrix((data, (row, col)), shape=mtl5_sparse.shape)
    if isinstance(mtl5_sparse, (SparseMatrixELL_f32, SparseMatrixELL_f64)):
        indices, data = mtl5_sparse.to_ell_arrays()
        keep = indices >= 0
        rows = np.repeat(np.arange(indices.shape[0]), indices.shape[1]).reshape(indices.shape)
        return _sp.coo_matrix(
            (data[keep], (rows[keep], indices[keep])), shape=mtl5_sparse.shape
        ).tocsr()
    indptr, indices, data = mtl5_sparse.to_csr_arrays()
    return _sp.csr_matrix((data, indices, indptr), shape=mtl5_sparse.shape)


def as_linear_operator(mtl5_sparse):
    """Wrap an MTL5 sparse matrix as a scipy.sparse.linalg.LinearOperator.

    Enables use with SciPy's iterative solvers (cg, gmres, bicgstab, ...)
    by providing _matvec and _rmatvec callbacks that dispatch to MTL5 SpMV.

    Both _matvec and _rmatvec dispatch to MTL5. The transpose product goes
    through `rmatvec`, which uses MTL5's own transpose view — no scipy round
    trip and no second copy of the matrix.
    """
    _ensure_scipy()

    n_rows, n_cols = mtl5_sparse.shape
    dtype = np.float64 if mtl5_sparse.dtype == "f64" else np.float32

    def matvec_fn(x: np.ndarray) -> np.ndarray:
        x_arr = np.ascontiguousarray(x.ravel(), dtype=dtype)
        y = mtl5_sparse.matvec(x_arr)
        return y.to_numpy()

    def rmatvec_fn(x: np.ndarray) -> np.ndarray:
        x_arr = np.ascontiguousarray(x.ravel(), dtype=dtype)
        return mtl5_sparse.rmatvec(x_arr).to_numpy()

    return _LinearOperator(
        shape=(n_rows, n_cols),
        matvec=matvec_fn,
        rmatvec=rmatvec_fn,
        dtype=dtype,
    )


# ===========================================================================
# Iterative solvers — public API following SciPy convention
# ===========================================================================


def _coerce_matrix(A):
    """Accept either an MTL5 SparseMatrix or a scipy sparse matrix."""
    if isinstance(A, (SparseMatrix_f32, SparseMatrix_f64)):
        return A
    if HAS_SCIPY and _sp.issparse(A):
        return from_scipy(A)
    raise TypeError(
        f"A must be an MTL5 SparseMatrix or scipy.sparse matrix, got {type(A).__name__}"
    )


def _coerce_vector(b, expected_dtype: np.dtype):
    """Materialize any input to a contiguous NumPy array of the expected dtype.

    Accepts NumPy arrays, Python sequences, or MTL5 VectorView objects, of
    shape (n,) or (n, 1), as SciPy's solvers do. The expected_dtype is the
    matrix's, and is enforced even for already-MTL5 inputs: a float64 `b` for
    a float32 `A` is rounded to float32, by design. The heavy operator of a
    Krylov solve is the product with A, and the point of a float32 A is to run
    it, and the solver around it, in float32; the dense routines, which have
    no such reason, take a float32/float64 pair to float64 instead.

    A complex `b` is refused rather than cast, which would drop its imaginary
    part and solve a different system, as is any other shape (#285).
    """
    arr = np.asarray(b.to_numpy() if hasattr(b, "to_numpy") else b)
    if np.iscomplexobj(arr):
        raise TypeError(
            f"b is complex ({arr.dtype}); the Krylov solvers take a real b, "
            f"of A's element type ({np.dtype(expected_dtype).name})"
        )
    if not (arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)):
        raise ValueError(f"b must have shape (n,) or (n, 1), got {arr.shape}")
    arr = np.ascontiguousarray(arr.ravel(), dtype=expected_dtype)
    # The solvers only read b, so a read-only array (pandas 3's to_numpy()) is
    # copied rather than refused by the zero-copy view (#116).
    return _vector(arr) if arr.flags.writeable else _vector_copy(arr)


class SolveReport(NamedTuple):
    """How a Krylov solve went: what `full_output=True` returns third.

    iterations : int
        Iterations taken.
    residual : float
        The true residual norm ||b - A x|| of the returned x, computed once
        after the solve.
    relative_residual : float
        `residual / ||b||`. It is at most `rtol`, up to rounding, when
        `info == 0`. (gmres with a preconditioner too, since MTL5 5.26: it
        tests the true residual, not ||M^-1 r||.)
    history : np.ndarray
        The norm the solver tests for convergence at each iteration, starting
        with iteration 0, so `len(history) == iterations + 1`. For most solvers
        it is the residual norm: the recurrence's residual during the
        iterations, the true residual where the solver computes one at the end,
        and ||b|| at iteration 0, since x0 = 0. tfqmr tests a quasi-residual
        bound during its iterations. gmres's inner steps report its
        least-squares estimate of the residual, scaled to the true residual
        when there is a preconditioner, and each restart cycle ends on the
        true residual. An iteration the solver didn't test holds NaN: after a breakdown
        (`info > 1`), the last one.
    """

    iterations: int
    residual: float
    relative_residual: float
    history: np.ndarray


def _check_unsupported_kwargs(callback, device):
    """Validate the callback, and the device reserved for KPU dispatch."""
    if callback is not None and not callable(callback):
        raise TypeError(f"callback must be callable, got {type(callback).__name__}")
    if device is not None and device != "cpu":
        # TODO(#7-followup): Wire up KPU dispatch via mtl5.set_backend('kpu').
        raise NotImplementedError(
            f"device='{device}' not yet supported. Currently CPU only; "
            "KPU dispatch is in development."
        )


_SOLVER_DOC = """
    Parameters
    ----------
    A : MTL5 SparseMatrix or scipy.sparse matrix
        float32 or float64. Its element type is the solver's: the solve, and
        the returned `x`, are in A's precision.
    b : array-like
        Real, of shape (n,) or (n, 1). It is converted to A's element type, so
        with a float32 A a float64 b is rounded to float32. That is by design:
        the product with A is the heavy part of each iteration, and a float32
        A is there to run it in float32. (The dense routines take a
        float32/float64 pair to float64 instead.) A complex b raises TypeError.
    rtol : float, optional
        Relative residual tolerance, finite and >= 0. None (the default) picks
        one for the element type: 1e-10 for float64, and sqrt(eps) of float32
        (about 3.5e-4) for float32, whose solvers stall near cond(A) * eps and
        would otherwise run to `maxiter` on systems they had solved (#223).
    maxiter : int
        Iteration cap, >= 0. `info` is 1 if it is reached without converging;
        `maxiter=0` returns x0 = 0.
    M : preconditioner, optional
        Any object from this module's preconditioner factories — `ilu0`,
        `ic0`, `diagonal`, `ssor`, `ilut`, `ildl`, `block_diagonal`,
        `identity` — built for A's element type (a float64 M with a float32 A
        raises TypeError). Defaults to `identity`, i.e. unpreconditioned.
    callback : callable, optional
        Called as `callback(k, rnorm)` each time the solver tests convergence:
        `k` is the iteration count, from 0, and `rnorm` the residual norm it
        tests (see `SolveReport.history`). `k` can repeat when the solver
        rechecks at the same iteration, with the true residual at the end or
        at a gmres restart. The return value is ignored. An exception raised
        in it stops the solve and propagates. The solver runs without the GIL
        and takes it back for each call, so a callback costs a few
        microseconds per iteration.
    device : str, optional
        Reserved for KPU dispatch. Currently raises NotImplementedError for
        anything other than 'cpu'.
    full_output : bool, optional
        Also return a `SolveReport`: the iteration count, the final residual
        and the residual history. False by default, which keeps the
        SciPy-style `(x, info)`.

    Returns
    -------
    x : np.ndarray
        Solution vector.
    info : int
        0 on convergence, 1 if `maxiter` was reached, and greater than 1 on a
        breakdown: 6 when a residual is not finite, for instance when `b`
        holds a NaN or an infinity (`x` is then all zeros). After a breakdown
        `x` is never left non-finite: the solve is run again to the last
        iteration whose tested residual was finite, so an `rtol=0` run that
        breaks down past machine precision still returns its converged `x`
        (#312). If that iterate is itself not finite, earlier ones are tried,
        and `x` is zeros (x0) only when none is (#319). A solve whose `x` is
        not finite at the end, such as one that overflows its element type,
        reports 6 rather than 0. The report's `iterations` and `history`
        describe the run that broke down; its `residual` is that of the
        returned `x`.
    report : SolveReport
        Only with `full_output=True`.
    """


_INT_MAX = 2**31 - 1

_DEFAULT_RTOL = {
    np.float64: 1e-10,
    # float32 reaches about cond(A) * eps (1.2e-7). sqrt(eps) is the usual
    # "half the digits" stopping point and leaves room for cond(A) up to ~1e3.
    np.float32: float(np.sqrt(np.finfo(np.float32).eps)),
}


def default_rtol(dtype):
    """The `rtol` a Krylov solver uses when given None, for an element type.

    1e-10 for float64 and sqrt(eps) of float32 (about 3.5e-4) for float32.
    `dtype` is a NumPy dtype or type, or MTL5's "f64" / "f32".
    """
    msg = f"no default rtol for {dtype!r}: the solvers take float32 or float64"
    # Strings only: an unhashable dtype (a list) raised Python's own
    # "unhashable type" from the dict lookup instead of this message (#248).
    key = {"f64": np.float64, "f32": np.float32}.get(dtype) if isinstance(dtype, str) else None
    if key is None:
        try:
            key = np.dtype(dtype).type
        except Exception:
            # A name NumPy does not know on this platform, such as "f16"
            # (float128) on macOS: the same answer as for a known one. A
            # malformed spec can raise ValueError (a duplicate structured
            # field) or OverflowError (a huge subarray shape) instead of
            # TypeError; every dtype NumPy cannot read gets this message.
            raise TypeError(msg) from None
    if key not in _DEFAULT_RTOL:
        raise TypeError(msg)
    return _DEFAULT_RTOL[key]


def _run(name, A, b, rtol, maxiter, M, callback, device, restart=30, ell=2, s=4, full_output=False):
    """Shared body: coerce, default the preconditioner and rtol, dispatch."""
    _check_unsupported_kwargs(callback, device)
    mat = _coerce_matrix(A)
    dtype = np.float64 if mat.dtype == "f64" else np.float32
    if rtol is None:
        rtol = _DEFAULT_RTOL[dtype]
    # Integers as integers, so a float maxiter is a plain TypeError rather than
    # nanobind's overload dump; the ranges are checked by _krylov (#285).
    maxiter, restart, ell, s = (operator.index(v) for v in (maxiter, restart, ell, s))
    # The C++ side takes int: past INT_MAX nanobind gave its overload dump
    # (#312), and below INT_MIN too (#319). A value that fits is checked by
    # _krylov, only for the solver that reads it; one below INT_MIN gets the
    # message _krylov gives for -1.
    for arg, v in (("maxiter", maxiter), ("restart", restart), ("ell", ell), ("s", s)):
        if v > _INT_MAX:
            raise ValueError(f"{name}: {arg} must be at most 2**31 - 1, got {v}")
        if v < -_INT_MAX - 1:
            least = ">= 0" if arg == "maxiter" else "at least 1"
            raise ValueError(f"{name}: {arg} must be {least}, got {v}")
    bv = _coerce_vector(b, dtype)
    if M is None:
        M = identity(mat)
    elif not isinstance(M, (Preconditioner_f32, Preconditioner_f64)):
        raise TypeError(
            f"M must be an mtl5.sparse preconditioner (one of {preconditioners()}), "
            f"got {type(M).__name__}. A scipy LinearOperator cannot be used here — "
            "it would have to be applied from Python once per iteration."
        )
    elif not isinstance(M, Preconditioner_f64 if dtype is np.float64 else Preconditioner_f32):
        m_dtype = "float64" if isinstance(M, Preconditioner_f64) else "float32"
        raise TypeError(
            f"M is a {m_dtype} preconditioner ({type(M).__name__}) and A is "
            f"{np.dtype(dtype).name}; build M from A, or from a matrix of A's dtype"
        )
    x_view, info, iters, resid, norm_b, history = _krylov(
        name, mat, M, bv, rtol, maxiter, restart, ell, s, callback
    )
    x = x_view.to_numpy()
    if not full_output:
        return x, info
    relative = resid / norm_b if norm_b > 0 else resid
    return x, info, SolveReport(iters, resid, relative, np.asarray(history, dtype=np.float64))


def iterative_solve(
    A,
    b,
    *,
    solver="gmres",
    rtol=None,
    maxiter=1000,
    M=None,
    callback=None,
    device=None,
    restart=30,
    ell=2,
    s=4,
    full_output=False,
):
    """Solve `A @ x = b` with any of the Krylov solvers in `solvers()`.

    The named wrappers below — `cg`, `gmres`, and the rest — are thin calls
    onto this. Use this form when the solver is chosen at runtime.

    `restart` applies to gmres, `ell` to bicgstab_ell and `s` to idr_s; each
    must be an integer of at least 1 for the solver that reads it, and is
    ignored by the others.
    """
    if solver not in solvers():
        raise ValueError(f"unknown solver {solver!r}; valid: {solvers()}")
    return _run(solver, A, b, rtol, maxiter, M, callback, device, restart, ell, s, full_output)


def _solver_doc(f):
    """Append the shared Parameters/Returns section to a solver's docstring.

    A string built with `+` in the docstring position is an expression, not a
    docstring, so `help()` would show nothing; this sets `__doc__` instead.
    """
    # rstrip + "\n": a one-line docstring would otherwise run straight into
    # "Parameters" with no blank line, and numpydoc parsers misread the section.
    f.__doc__ = (f.__doc__ or "").rstrip() + "\n" + _SOLVER_DOC
    return f


@_solver_doc
def cg(A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, full_output=False):
    """Conjugate Gradient, for symmetric positive definite systems."""
    return _run("cg", A, b, rtol, maxiter, M, callback, device, full_output=full_output)


@_solver_doc
def minres(A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, full_output=False):
    """MINRES, for symmetric systems that may be indefinite — where CG does not
    apply.
    """
    return _run("minres", A, b, rtol, maxiter, M, callback, device, full_output=full_output)


@_solver_doc
def bicgstab(
    A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, full_output=False
):
    """BiCGSTAB, for general non-symmetric systems. A good default."""
    return _run("bicgstab", A, b, rtol, maxiter, M, callback, device, full_output=full_output)


@_solver_doc
def bicgstab_ell(
    A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, ell=2, full_output=False
):
    """BiCGSTAB(ell), which smooths BiCGSTAB's irregular convergence by taking
    `ell` minimal-residual steps at a time.
    """
    return _run(
        "bicgstab_ell", A, b, rtol, maxiter, M, callback, device, ell=ell, full_output=full_output
    )


@_solver_doc
def cgs(A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, full_output=False):
    """Conjugate Gradient Squared, for non-symmetric systems. Avoids A^T but
    converges more erratically than BiCGSTAB.
    """
    return _run("cgs", A, b, rtol, maxiter, M, callback, device, full_output=full_output)


@_solver_doc
def gmres(
    A,
    b,
    *,
    rtol=None,
    maxiter=1000,
    M=None,
    callback=None,
    device=None,
    restart=30,
    full_output=False,
):
    """GMRES with restarts, for general non-symmetric systems. `restart` bounds
    the Krylov subspace, trading memory against convergence.
    """
    return _run(
        "gmres", A, b, rtol, maxiter, M, callback, device, restart=restart, full_output=full_output
    )


@_solver_doc
def idr_s(
    A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, s=4, full_output=False
):
    """IDR(s), for non-symmetric systems. Larger `s` usually means fewer
    iterations and more memory.
    """
    return _run("idr_s", A, b, rtol, maxiter, M, callback, device, s=s, full_output=full_output)


@_solver_doc
def tfqmr(A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, full_output=False):
    """Transpose-free QMR, for non-symmetric systems."""
    return _run("tfqmr", A, b, rtol, maxiter, M, callback, device, full_output=full_output)


@_solver_doc
def bicg(A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, full_output=False):
    """BiCG, for non-symmetric systems.

    Needs a preconditioner with an **exact adjoint** (`M.has_exact_adjoint`).
    BiCG and QMR are the only solvers here that apply M^-H. Every
    preconditioner has an exact adjoint except `ssor` of a non-symmetric A,
    whose adjoint is its forward solve; that pairing is refused rather than
    allowed to break down.
    """
    return _run("bicg", A, b, rtol, maxiter, M, callback, device, full_output=full_output)


@_solver_doc
def qmr(A, b, *, rtol=None, maxiter=1000, M=None, callback=None, device=None, full_output=False):
    """QMR, for non-symmetric systems. Needs a preconditioner with an exact
    adjoint — see `bicg` for why.
    """
    return _run("qmr", A, b, rtol, maxiter, M, callback, device, full_output=full_output)


# ===========================================================================
# Preconditioners — incomplete factorizations usable both standalone and
# as M= parameter in scipy iterative solvers (via as_preconditioner_lo).
# ===========================================================================


def _pc(f32_cls, f64_cls, A, *args, **kwargs):
    """Build a preconditioner of the class matching A's element type."""
    mat = _coerce_matrix(A)
    cls = f32_cls if mat.dtype == "f32" else f64_cls
    return cls(mat, *args, **kwargs)


def identity(A):
    """Identity preconditioner — a no-op, for running a solver unpreconditioned.

    This is the default when a solver is called without `M=`.
    """
    return _pc(Identity_f32, Identity_f64, A)


def diagonal(A):
    """Jacobi (diagonal) preconditioner: M = diag(A)."""
    return _pc(Diagonal_f32, Diagonal_f64, A)


def ilu0(A):
    """Incomplete LU factorization with no fill-in.

    Accepts an MTL5 or scipy sparse matrix and returns a preconditioner object
    with a `.solve(r)` method, usable as `M=` on any solver.
    """
    return _pc(ILU0_f32, ILU0_f64, A)


def ildl(A):
    """Incomplete LDL^T, for a symmetric indefinite matrix."""
    return _pc(ILDL_f32, ILDL_f64, A)


def ssor(A, omega: float = 1.0):
    """Symmetric successive over-relaxation. `omega` must lie in (0, 2)."""
    return _pc(SSOR_f32, SSOR_f64, A, omega)


def ilut(A, fill: int = 10, tau: float = 1e-4):
    """Incomplete LU with a drop threshold `tau` and at most `fill` entries
    kept per row — more accurate than ILU(0), and more expensive."""
    return _pc(ILUT_f32, ILUT_f64, A, fill, tau)


def block_diagonal(A, block_size: int):
    """Block Jacobi: invert each diagonal block of size `block_size`."""
    return _pc(BlockDiagonal_f32, BlockDiagonal_f64, A, block_size)


def ic0(A):
    """Incomplete Cholesky factorization with no fill-in (SPD matrices only).

    Accepts an MTL5 or scipy sparse matrix and returns an IC0 preconditioner
    object with a .solve(r) method.
    """
    mat = _coerce_matrix(A)
    if mat.dtype == "f32":
        return IC0_f32(mat)
    return IC0_f64(mat)


# ===========================================================================
# Sparse direct solvers
#
# The reason to reach for these over scipy.sparse.linalg.splu:
#
#   * analyze / factor / refactor is split, so a sequence of matrices sharing
#     one sparsity pattern (the circuit-transient case) pays for the ordering
#     and symbolic analysis once;
#   * the factor's precision is independent of the residual precision, so a
#     float32 factorization refined by mtl5.mixed.iterative_refine against a
#     float64 residual is a genuine mixed-precision direct solve.
# ===========================================================================


def splu(
    A,
    ordering: str = "colamd",
    threshold: float = 1.0,
    pivot_perturb: float = 0.0,
    accumulator: str | None = None,
):
    """LU-factorize a square sparse matrix (Gilbert-Peierls, threshold pivoting).

    Accepts an MTL5 or scipy sparse matrix. The dtype of `A` selects the
    precision of the factors — pass a float32 matrix to factor cheaply and
    recover accuracy with `mtl5.mixed.iterative_refine`.

    `ordering` is one of `orderings()`: "colamd" (default; column minimum
    degree, suits unsymmetric matrices), "amd" (symmetric minimum degree),
    "rcm" (bandwidth reducing), "nd" (nested dissection, for large meshes)
    or "natural" (no fill reduction).

    `threshold` is the partial-pivoting threshold: 1.0 is classic partial
    pivoting, smaller values trade stability for less fill. `pivot_perturb`,
    if nonzero, replaces a zero pivot instead of raising — check
    `.num_perturbed` afterwards.

    The returned object exposes `.solve(b)` and `.refactor(A2)`.

    `accumulator=` types the dense numeric workspace, so a float32 factor can
    accumulate its updates in float64 ("f64") or with an FMA ("fma32"/"fma64").
    The factor itself stays in the element type — only the arithmetic that
    produced it widens. This is the mixed-precision knob a fixed-precision
    library cannot offer; see `mtl5.sparse` module docs for the measurement.
    """
    mat = _coerce_matrix(A)
    cls = SparseLU_f32 if mat.dtype == "f32" else SparseLU_f64
    return cls(mat, ordering, threshold, pivot_perturb, accumulator)


def klu(
    A,
    threshold: float = 1.0,
    scale: bool = True,
    pivot_perturb: float = 0.0,
    accumulator: str | None = None,
):
    """Factor a square sparse matrix with native KLU.

    Permutes to block triangular form (Dulmage-Mendelsohn), orders each
    diagonal block with AMD, and LU-factorizes the blocks. Built for circuit
    matrices, which are highly reducible — check `.nblocks` to see how much
    structure was found.

    `scale=True` factors R*A with row equilibration for pivot stability, which
    matters most in low precision; the RHS is scaled inside `.solve()`.

    The returned object exposes `.solve(b)` and `.refactor(A2)`.

    `accumulator=` types the dense numeric workspace, so a float32 factor can
    accumulate its updates in float64 ("f64") or with an FMA ("fma32"/"fma64").
    The factor itself stays in the element type — only the arithmetic that
    produced it widens. This is the mixed-precision knob a fixed-precision
    library cannot offer; see `mtl5.sparse` module docs for the measurement.
    """
    mat = _coerce_matrix(A)
    cls = KLU_f32 if mat.dtype == "f32" else KLU_f64
    return cls(mat, threshold, scale, pivot_perturb, accumulator)


def cholesky(A, ordering: str = "amd"):
    """Cholesky factorization A = L L^T of a symmetric positive definite matrix.

    Cheaper and sparser than `splu` when it applies: it exploits symmetry and
    does no pivoting. Raises RuntimeError if A turns out not to be positive
    definite. For a symmetric matrix that may be indefinite, use `ldlt`.

    Only the lower triangle of A is read, as LAPACK's `?potrf` does with
    `uplo='L'`: the entries above the diagonal are ignored, so A may store the
    lower triangle alone (`scipy.sparse.tril(S)`). An unsymmetric A is not an
    error: it is factored as the symmetric matrix its lower triangle defines.
    `.refactor(A2)` reads A2 the same way.

    The returned object exposes `.solve(b)` and `.refactor(A2)`.
    """
    mat = _coerce_matrix(A)
    cls = SparseCholesky_f32 if mat.dtype == "f32" else SparseCholesky_f64
    return cls(mat, ordering)


def ldlt(A, ordering: str = "amd"):
    """LDL^T factorization of a symmetric matrix.

    Does not require positive definiteness, so it handles symmetric indefinite
    matrices — inspect `.diagonal()` for the inertia. It does not pivot, so a
    zero pivot raises RuntimeError.

    Only the lower triangle of A is read, as in `cholesky`: the entries above
    the diagonal are ignored, so A may store the lower triangle alone.

    The returned object exposes `.solve(b)` and `.refactor(A2)`.
    """
    mat = _coerce_matrix(A)
    cls = SparseLDLT_f32 if mat.dtype == "f32" else SparseLDLT_f64
    return cls(mat, ordering)


def qr(A, ordering: str = "colamd"):
    """Householder QR for sparse linear least squares.

    Accepts a rectangular (tall) or square matrix; `.solve(b)` returns the
    least-squares solution of min ||A x - b||_2.

    The returned object exposes `.solve(b)` and `.refactor(A2)`.
    """
    mat = _coerce_matrix(A)
    cls = SparseQR_f32 if mat.dtype == "f32" else SparseQR_f64
    return cls(mat, ordering)


def supernodal_lu(
    A,
    ordering: str = "colamd",
    threshold: float = 1.0,
    max_super: int = 64,
    scale: bool = False,
    pivot_perturb: float = 0.0,
    accumulator: str | None = None,
):
    """Supernodal LU: columns grouped into supernodes, applied as dense blocks.

    The same factorization as `splu` organised to spend its time in dense block
    updates instead of scalar sparse ones. `.nsuper` reports how many supernodes
    were formed. `scale=True` row-equilibrates first, which matters most when
    the factor precision is narrow.

    `ordering` must be "amd", "colamd", "rcm" or "nd" — the supernodal analysis
    has no natural-ordering path upstream.

    The returned object exposes `.solve(b)` and `.refactor(A2)`.

    `accumulator=` types the dense numeric workspace — see `splu`.
    """
    mat = _coerce_matrix(A)
    cls = SupernodalLU_f32 if mat.dtype == "f32" else SupernodalLU_f64
    return cls(mat, ordering, threshold, max_super, scale, pivot_perturb, accumulator)


def supernodal_ldlt(A, ordering: str = "amd", accumulator: str | None = None):
    """Supernodal LDL^T of a symmetric matrix, using dense block updates.

    Only the lower triangle of A is read, as in `cholesky`: the entries above
    the diagonal are ignored, so A may store the lower triangle alone.

    The returned object exposes `.solve(b)` and `.refactor(A2)`.

    `accumulator=` types the dense numeric workspace — see `splu`. This is the
    one factorization here whose `.refactor()` carries the policy through,
    because it re-runs the full numeric factorization rather than replaying a
    stored pivot sequence.
    """
    mat = _coerce_matrix(A)
    cls = SupernodalLDLT_f32 if mat.dtype == "f32" else SupernodalLDLT_f64
    return cls(mat, ordering, accumulator)


def ordering(A, name: str = "amd"):
    """Return a fill-reducing permutation of A as an int64 array.

    Exposed separately so an ordering can be inspected, compared, or applied
    to a scipy matrix directly (`A[p][:, p]`). See `orderings()` for the names.
    """
    return _ordering(_coerce_matrix(A), name)


def amd(A):
    """Approximate minimum degree ordering on the pattern of A + A^T."""
    return ordering(A, "amd")


def colamd(A):
    """Column approximate minimum degree ordering on the pattern of A^T A."""
    return ordering(A, "colamd")


def rcm(A):
    """Reverse Cuthill-McKee (bandwidth-reducing) ordering."""
    return ordering(A, "rcm")


def nested_dissection(A):
    """Nested dissection ordering on the pattern of A + A^T.

    Recursively splits the graph at small separators (breadth-first level
    structures) and orders each part before its separator, with AMD on
    pieces of fewer than 64 vertices. On large 2-D and 3-D meshes it gives
    less fill and much less factorization work than AMD; on small or
    irregular matrices AMD is usually as good or better.
    """
    return ordering(A, "nd")


def as_preconditioner_lo(precond, n: int, dtype=None):
    """Wrap an ILU0/IC0 preconditioner as a scipy LinearOperator.

    Use as the `M` argument to scipy.sparse.linalg.cg / gmres / bicgstab.
    The dtype is inferred from the preconditioner type by default — explicit
    dtype is only needed for unusual cases.
    """
    _ensure_scipy()

    if dtype is None:
        if isinstance(precond, (ILU0_f32, IC0_f32)):
            dtype = np.float32
        elif isinstance(precond, (ILU0_f64, IC0_f64)):
            dtype = np.float64
        else:
            raise TypeError(
                f"Unsupported preconditioner type: {type(precond).__name__}. "
                "Pass dtype= explicitly."
            )

    def matvec_fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.ascontiguousarray(r.ravel(), dtype=dtype)
        return precond.solve(r_arr).to_numpy()

    return _LinearOperator(
        shape=(n, n),
        matvec=matvec_fn,
        dtype=dtype,
    )


__all__ = [
    "GrowthError",
    "HAS_SCIPY",
    "IC0_f32",
    "IC0_f64",
    "ILU0_f32",
    "ILU0_f64",
    "KLU_f32",
    "KLU_f64",
    "SparseVector_f32",
    "SparseVector_f64",
    "SparseCholesky_f32",
    "SparseCholesky_f64",
    "SparseLDLT_f32",
    "SparseLDLT_f64",
    "SparseLU_f32",
    "SparseLU_f64",
    "SparseQR_f32",
    "SparseQR_f64",
    "SupernodalLDLT_f32",
    "SupernodalLDLT_f64",
    "SupernodalLU_f32",
    "SupernodalLU_f64",
    "SparseMatrix_f32",
    "SparseMatrix_f64",
    "SparseMatrixCOO_f32",
    "SparseMatrixCOO_f64",
    "SparseMatrixELL_f32",
    "SparseMatrixELL_f64",
    "BlockDiagonal_f32",
    "BlockDiagonal_f64",
    "Diagonal_f32",
    "Diagonal_f64",
    "ILDL_f32",
    "ILDL_f64",
    "ILUT_f32",
    "ILUT_f64",
    "Identity_f32",
    "Identity_f64",
    "Preconditioner_f32",
    "Preconditioner_f64",
    "SSOR_f32",
    "SSOR_f64",
    "SolveReport",
    "amd",
    "as_linear_operator",
    "as_preconditioner_lo",
    "bicg",
    "bicgstab",
    "bicgstab_ell",
    "block_diagonal",
    "cg",
    "cgs",
    "cholesky",
    "colamd",
    "coo_matrix",
    "csr_matrix",
    "ell_matrix",
    "sparse_vector",
    "from_scipy",
    "gmres",
    "ic0",
    "identity",
    "idr_s",
    "ildl",
    "ilu0",
    "ilut",
    "iterative_solve",
    "default_rtol",
    "klu",
    "ldlt",
    "diagonal",
    "minres",
    "ordering",
    "orderings",
    "preconditioners",
    "qmr",
    "solvers",
    "ssor",
    "tfqmr",
    "qr",
    "nested_dissection",
    "rcm",
    "splu",
    "supernodal_ldlt",
    "supernodal_lu",
    "to_scipy",
]
