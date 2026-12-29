"""Numerical properties of a matrix and of a computed solution (#166).

The measurements behind the matrix-property notebooks, for your own matrices.
Each takes float64 data (NumPy arrays, or mtl5 dense containers) and returns
NumPy values, so it can be used in a test or a script without matplotlib.
A container wider than float64 (``dd_cascade``, ``td_cascade``,
``qd_cascade``, ``posit64``) raises ``TypeError``: the measures run in
float64, and would measure its values rounded to float64 (#320).
:mod:`mtl5.plot` draws from them.

Rounding to a format
    :func:`unit_roundoff`, :func:`round_to`, :func:`rounding_error`,
    :func:`precision_profile`
Errors of a computed solution
    :func:`residual`, :func:`backward_error`,
    :func:`componentwise_backward_error`, :func:`solution_error`,
    :func:`forward_error`
Conditioning and stability
    :func:`componentwise_cond`, :func:`growth_factor`
Spectra
    :func:`inertia`, :func:`ldlt_inertia`, :func:`pseudospectrum`,
    :func:`field_of_values`, :func:`eigenvalue_condition_numbers`,
    :func:`henrici_departure`

The errors are computed so that the measurement does not limit what it
measures, across float64's range: the data are scaled by exact powers of 2
where a formula would overflow or underflow. The results themselves are
float64, so they must be representable: an error vector returned beyond about
1.8e308 overflows (forward_error's ratio does not, being formed at scale), and
a backward error below 2**-1074, the smallest subnormal, reads as 0.

:func:`residual` accumulates each component exactly and rounds it once.
:func:`solution_error` never subtracts a rounded reference: it solves
A e = b − Ax̂ with the residual and the solve both in quad-double.
"""

from __future__ import annotations

import functools
import operator

import numpy as np

import mtl5

__all__ = [
    "unit_roundoff",
    "round_to",
    "rounding_error",
    "precision_profile",
    "residual",
    "backward_error",
    "componentwise_backward_error",
    "solution_error",
    "forward_error",
    "componentwise_cond",
    "growth_factor",
    "inertia",
    "ldlt_inertia",
    "pseudospectrum",
    "field_of_values",
    "eigenvalue_condition_numbers",
    "henrici_departure",
]

# A cascade of m float64 values carries m·53 significand bits. It is not a
# format with a fixed gap above 1 (it holds 1 + 2**-k exactly for any k a
# float64 exponent reaches), so its unit roundoff is the nominal 2**-(53·m).
_CASCADE_UNIT_ROUNDOFF = {
    "dd_cascade": 2.0**-106,
    "td_cascade": 2.0**-159,
    "qd_cascade": 2.0**-212,
}


def _check_dtype(dtype: str) -> None:
    if dtype not in mtl5.dtypes():
        raise ValueError(f"unknown dtype {dtype!r}; mtl5.dtypes() lists the formats")


@functools.cache
def _saturation(dtype: str) -> tuple[float, float]:
    """Where ``dtype`` clamps, or ``(-inf, inf)`` if it does not.

    A format saturates when an infinity does not survive conversion into it:
    fixpnt and lns16 clamp it, posit and takum make it NaR. Those give their
    most negative and most positive values, the ones float64's extremes
    round to, which fixpnt does not mirror: fixpnt8 runs from -8 to 7.9375.
    A format that keeps an infinity (the IEEE ones, float64 and the
    cascades) overflows to it instead, and gives ``(-inf, inf)``: its largest
    finite value is an ordinary value, not a clamp.
    """
    inf = np.asarray(mtl5.convert(np.array([np.inf]), dtype).to_numpy(), dtype=np.float64)[0]
    if inf == np.inf:
        return -np.inf, np.inf
    big = np.finfo(np.float64).max
    lo, hi = np.asarray(mtl5.convert(np.array([-big, big]), dtype).to_numpy(), dtype=np.float64)
    return float(lo), float(hi)


# Containers that hold more than float64 does. Every measure here runs in
# float64 (or quad-double from float64 data), so given one of these it would
# measure fl64(x), not x, without a word (#320).
_WIDER_THAN_FLOAT64 = ("dd_cascade", "td_cascade", "qd_cascade", "posit64")


def _to_array(x, name: str) -> np.ndarray:
    """x as a NumPy array: an MTL5 container through to_numpy(), which a
    container wider than float64 cannot take without rounding (#320)."""
    if not hasattr(x, "to_numpy"):
        return np.asarray(x)
    dtype = getattr(x, "dtype", None)
    if dtype in _WIDER_THAN_FLOAT64:
        raise TypeError(
            f"{name} is a {dtype} container, wider than float64: mtl5.properties "
            f"evaluates in float64, so it would measure {name} rounded to float64. "
            f"Pass {name}.to_numpy() to measure that rounded value explicitly"
        )
    return np.asarray(x.to_numpy())


def _real_array(x, name: str, ndim: int | None = None) -> np.ndarray:
    # float64 for every input: f32 containers' to_numpy() returns float32, and
    # an error measure must not be evaluated in the arithmetic it measures.
    a = _to_array(x, name)
    if np.iscomplexobj(a):
        raise TypeError(f"{name} must be real")
    a = np.asarray(a, dtype=np.float64)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {a.shape}")
    return a


def _matrix(a: np.ndarray):
    """a as an MTL5 matrix. mtl5.matrix() views a C-contiguous, writable
    array; a Fortran-ordered, transposed or sliced array is made contiguous
    first, and a read-only one copied, since every caller here only reads it
    (#298: both raised TypeError)."""
    a = np.ascontiguousarray(a)
    return mtl5.matrix(a) if a.flags.writeable else mtl5.matrix_copy(a)


def _nonempty(A: np.ndarray, what: str) -> None:
    if A.shape[0] == 0:
        raise ValueError(f"A is empty (0x0): {what} is undefined for it")


def _square(A, name: str = "A", real: bool = True) -> np.ndarray:
    if real:
        a = _real_array(A, name, ndim=2)
    else:
        a = _to_array(A, name)
        if a.ndim != 2:
            raise ValueError(f"{name} must be 2-dimensional, got shape {a.shape}")
        a = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be square, got shape {a.shape}")
    return a


def _system(A, x, b):
    A = _square(A)
    x = _real_array(x, "x", ndim=1)
    b = _real_array(b, "b", ndim=1)
    if not (len(x) == len(b) == A.shape[0]):
        raise ValueError(f"shapes do not match: A {A.shape}, x {x.shape}, b {b.shape}")
    _check_finite(A=A, x=x, b=b)
    return A, x, b


def _check_finite(**arrays) -> None:
    # A NaN or inf has no error to measure: NaN/NaN would otherwise read as a
    # backward error of 0 (#247).
    for name, a in arrays.items():
        if a is not None and not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite")


def _is_symmetric(A: np.ndarray) -> bool:
    # Symmetric up to rounding: a matrix assembled in floating point can differ
    # from its transpose in the last bits.
    if A.ndim != 2 or A.shape[0] != A.shape[1] or np.iscomplexobj(A):
        return False
    tol = A.shape[0] * 2.0**-53 * (np.max(np.abs(A)) if A.size else 0.0)
    return bool(np.max(np.abs(A - A.T), initial=0.0) <= tol)


def _check_symmetric(A: np.ndarray) -> None:
    if not _is_symmetric(A):
        raise ValueError("A must be symmetric")


def _check_tol(tol) -> float:
    tol = float(tol)
    if not tol >= 0:  # also rejects NaN
        raise ValueError(f"tol must be >= 0, got {tol}")
    return tol


def _zero_tolerance(lam: np.ndarray) -> float:
    # n·u·max|λ|: the rounding error of a float64 symmetric eigensolver.
    return lam.size * 2.0**-53 * (float(np.max(np.abs(lam))) if lam.size else 0.0)


def _norm2(v: np.ndarray) -> float:
    # The 2-norm, scaled by the largest magnitude first. NumPy's norm squares
    # the entries, so a vector of 1e-200 would come back as 0.
    m = float(np.max(np.abs(v), initial=0.0))
    if m == 0.0 or not np.isfinite(m):
        return m
    return m * float(np.linalg.norm(v / m))


def _ratio(num, den):
    # num / den elementwise, with 0/0 = 0 and nonzero/0 = inf.
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = num / np.where(den > 0, den, 1.0)
    return np.where(den > 0, q, np.where(num > 0, np.inf, 0.0))


def _exponent(v: np.ndarray) -> np.ndarray:
    # The binary exponent e with |v| = m·2**e, m in [0.5, 1); 0 for v = 0.
    return np.frexp(v)[1].astype(np.int64)


def _row_scaled(A: np.ndarray, x: np.ndarray, b: np.ndarray):
    # A·diag(2**ex), 2**-ex·x and b, then each row of [A | b] scaled by 2**-k_i,
    # all by powers of 2, so the products a_ij·x_j and b_i of every row land
    # near 1 without being formed at full scale. Ax = b holds, and |r_i| and
    # (|A||x| + |b|)_i scale together, row by row. Entries more than 2**1074
    # below the largest of their row underflow, which changes nothing a
    # float64 result could show.
    ex = _exponent(x)
    # A column whose x_j is 0 contributes nothing, so it must not set a row's
    # scale (its entries could then flush the row's active ones to 0).
    A = np.where(x[None, :] != 0, A, 0.0)
    ea = np.where(A != 0, _exponent(A) + ex[None, :], np.iinfo(np.int32).min)
    eb = np.where(b != 0, _exponent(b), np.iinfo(np.int32).min)
    k = np.maximum(ea.max(axis=1, initial=np.iinfo(np.int32).min), eb)
    k = np.where(k == np.iinfo(np.int32).min, 0, k)
    # The full exponents: a row's k can exceed 1100 (2**600 · 2**600) while
    # the scaled entries are near 1, so clipping would under-scale them.
    A_s = np.ldexp(A, (ex[None, :] - k[:, None]).astype(np.int32))
    x_s = np.ldexp(x, (-ex).astype(np.int32))
    b_s = np.ldexp(b, (-k).astype(np.int32))
    return A_s, x_s, b_s


def _max_exponent(*arrays) -> int:
    # The binary exponent of the largest magnitude among the arrays; 0 if all are 0.
    m = max((float(np.max(np.abs(a), initial=0.0)) for a in arrays), default=0.0)
    return int(_exponent(m)) if m > 0 else 0


def _scaled_system(A: np.ndarray, x: np.ndarray, b: np.ndarray, t=None):
    # (2**-s A, 2**-t x, 2**-(s+t) b), with max|A| and, unless t is given,
    # max(|x|, |b|/max|A|) near 1. A x = b still holds, and x* − x scales by
    # 2**-t exactly, so a residual or solve formed from these neither
    # overflows nor underflows.
    s = _max_exponent(A)
    if t is None:
        t = max(_max_exponent(x), _max_exponent(b) - s)
    return np.ldexp(A, -s), np.ldexp(x, -t), np.ldexp(b, -(s + t)), t


def _scaled_error(A: np.ndarray, x: np.ndarray, b: np.ndarray, t=None, true_solution=True, F=None):
    # e = x* − x and (if true_solution) x*, both scaled by 2**-t, t, and F,
    # the quad-double LU of the scaled A. The scale of A does not depend on t,
    # so a caller trying a second t passes F back: one O(n³) quad-double
    # factorization per call, where each solve factored A again (#320).
    A, x, b, t = _scaled_system(A, x, b, t)
    n = len(b)
    if F is None:
        F = mtl5.lu(mtl5.convert(A, "qd_cascade"))
    M = mtl5.convert(np.hstack([np.eye(n), -A]), "qd_cascade")
    r = mtl5.matvec(M, mtl5.convert(np.concatenate([b, x]), "qd_cascade"))
    x_true = _qd_solve(F, b) if true_solution else None
    return _qd_solve(F, r), x_true, t, F


def _qd_solve(F, b) -> np.ndarray:
    # Solve with F, a quad-double LU, b float64 or already a qd vector, and
    # round x to float64.
    rhs = (
        b if hasattr(b, "to_numpy") else mtl5.convert(np.asarray(b, dtype=np.float64), "qd_cascade")
    )
    return np.asarray(F.solve(rhs).to_numpy(), dtype=np.float64)


# ---------------------------------------------------------------------------
# Rounding to a format


def unit_roundoff(dtype: str) -> float:
    """The unit roundoff u of a format: its relative rounding error just above 1.

    Probed in the format: the largest ``2**-k`` for which ``1 + 2**-k`` rounds
    to 1. For an IEEE format that is the unit roundoff everywhere in its normal
    range (``2**-53`` for ``"f64"``). Posit and takum precision tapers, so for
    them it is the value near 1 only, the best case; :func:`rounding_error`
    shows the rest of the range.

    A cascade (``dd_cascade``, ``td_cascade``, ``qd_cascade``) gets its nominal
    ``2**-(53·m)``: it is beyond a float64 probe, and it has no fixed gap above
    1 to probe. ``posit64`` is also beyond a float64 probe, so it is probed in
    its own arithmetic: ``2**-60``.
    """
    _check_dtype(dtype)
    if dtype in _CASCADE_UNIT_ROUNDOFF:
        return _CASCADE_UNIT_ROUNDOFF[dtype]
    return _probed_unit_roundoff(dtype)


@functools.cache
def _probed_unit_roundoff(dtype: str) -> float:
    # Up to 52 convert() probes; cached, as _saturation is (#298):
    # plot_singular_values asks once per format it marks.
    if dtype in _BEYOND_FLOAT64:
        return _probed_in_type(dtype)
    for k in range(1, 53):
        if mtl5.convert(np.array([1.0 + 2.0**-k]), dtype).to_numpy()[0] == 1.0:
            return 2.0**-k
    return 2.0**-53


# Formats with more precision near 1 than float64, whose 1 + 2**-k a float64
# probe cannot form: posit64 has 59 fraction bits there, and was given
# float64's 2**-53 (#298).
_BEYOND_FLOAT64 = ("posit64",)


def _probed_in_type(dtype: str) -> float:
    # 1 + 2**-k formed in the format's own arithmetic, as [1, 2**-k] . [1, 1],
    # and compared with 1 bit for bit.
    one = mtl5.convert(np.array([1.0]), dtype)._to_bits()
    ones = mtl5.convert(np.array([1.0, 1.0]), dtype)
    for k in range(1, 200):
        row = mtl5.convert(np.array([[1.0, 2.0**-k]]), dtype)
        if np.array_equal(mtl5.mixed.matvec(row, ones)._to_bits(), one):
            return 2.0**-k
    raise AssertionError(f"no unit roundoff found for {dtype}")  # pragma: no cover


def round_to(x, dtype: str) -> np.ndarray:
    """Round float64 values to ``dtype`` and return them as float64, same shape."""
    _check_dtype(dtype)
    a = _real_array(x, "x")
    y = mtl5.convert(a.ravel(), dtype).to_numpy()
    return np.asarray(y, dtype=np.float64).reshape(a.shape)


def rounding_error(x, dtype: str) -> np.ndarray:
    """The relative error of rounding each value to ``dtype``: ``|fl(x) − x| / |x|``.

    ``inf`` where the format overflows to infinity or returns NaN, 1 where it
    flushes a nonzero to 0, and NaN for an input of exactly 0.
    """
    a = _real_array(x, "x")
    y = round_to(a, dtype)
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.abs(y - a) / np.abs(a)
    return np.where(np.isfinite(y), err, np.inf)


def precision_profile(dtype: str, magnitudes, samples: int = 64, seed: int = 0) -> np.ndarray:
    """Correct decimal digits of ``dtype`` at each magnitude, the worst of ``samples``.

    At each magnitude m, ``samples`` values are drawn uniformly from [m, 2m)
    (seeded), rounded to the format, and the largest relative error is turned
    into digits: −log₁₀ of it, clipped to [0, 17]. A value that overflows,
    rounds to 0 or saturates far from itself has 0 digits.

    It is a sampled estimate of the worst case, not a bound. For ``"f64"`` the
    error is half the float64 spacing at each sample, since rounding a float64
    value to float64 is exact.
    """
    _check_dtype(dtype)
    if operator.index(samples) < 1:
        # 0 left NumPy's "zero-size array to reduction" to say so (#247).
        raise ValueError(f"samples must be >= 1, got {samples}")
    mags = _real_array(magnitudes, "magnitudes", ndim=1)
    if not np.all(np.isfinite(mags) & (mags > 0)):
        raise ValueError("magnitudes must be finite and positive")
    rng = np.random.default_rng(seed)
    with np.errstate(over="ignore"):  # samples past the float64 range become inf
        x = mags[:, None] * (1 + rng.random((1, samples)))
    if dtype == "f64":
        # Relative spacing first: halving a subnormal's spacing rounds it to 0.
        # A sample that overflows to inf has no correct digits.
        with np.errstate(invalid="ignore"):
            err = np.where(np.isfinite(x), np.spacing(x) / x / 2, np.inf)
    else:
        err = rounding_error(x, dtype)
    with np.errstate(divide="ignore"):
        return np.clip(-np.log10(err.max(axis=1)), 0, 17) + 0.0


# ---------------------------------------------------------------------------
# Errors of a computed solution


def residual(A, x, b) -> np.ndarray:
    """b − Ax, each component accumulated exactly and rounded once to float64.

    The exact accumulator of :func:`mtl5.mixed.dot`. A residual evaluated in
    float64 can round to zero below the backward errors of a float64 solve.

    Raises ``ValueError`` if A, x or b has a NaN or an inf.
    """
    A, x, b = _system(A, x, b)
    # Row i of [b | -A] dotted with [1; x], each row written into one reused
    # C-contiguous buffer: no vector and no concatenation per row (#298), and
    # O(n) extra storage, not a second n x n matrix (CodeRabbit on #306).
    row = np.empty(len(x) + 1)
    ones_x = np.concatenate([[1.0], x])
    dot = mtl5.mixed.dot
    out = np.empty(len(b))
    for i, (a_i, b_i) in enumerate(zip(A, b)):
        row[0] = b_i
        np.negative(a_i, out=row[1:])
        out[i] = dot(row, ones_x, accumulator="exact")
    return out


def backward_error(A, x, b) -> float:
    """The normwise backward error of x (Rigal and Gaches).

    η(x) = ‖b − Ax‖₂ / (‖A‖₂‖x‖₂ + ‖b‖₂), the smallest ε for which x solves
    (A + ΔA)x = b + Δb with ‖ΔA‖₂ ≤ ε‖A‖₂ and ‖Δb‖₂ ≤ ε‖b‖₂.

    It is 0 when the residual is exactly 0, including x = 0 with b = 0. The
    data are scaled by powers of 2 first, so tiny or huge data neither
    underflow nor overflow it.

    Raises ``ValueError`` if A, x or b has a NaN or an inf.
    """
    A, x, b = _system(A, x, b)
    if not np.any(x):
        # x = 0: the residual is b and the denominator ‖b‖, so eta is 1, or 0
        # when b = 0 too. Settled here, before a scale set by A could flush b.
        return 1.0 if np.any(b) else 0.0
    # eta is unchanged by (A, b) -> 2**-k (A, b) and (A, x) -> (2**t A, 2**-t x).
    # Bring max|x|, and then max(|A|, |b|), to about 1, so neither the
    # residual nor the denominator underflows or overflows.
    # Both scalings in one step, from the exponents alone: A·2**t is never
    # formed at full scale.
    t = int(_exponent(np.max(np.abs(x), initial=0.0)))
    a_max, b_max = np.max(np.abs(A), initial=0.0), np.max(np.abs(b), initial=0.0)
    ks = [int(_exponent(a_max)) + t] if a_max > 0 else []
    ks += [int(_exponent(b_max))] if b_max > 0 else []
    k = max(ks, default=0)
    A, x, b = np.ldexp(A, t - k), np.ldexp(x, -t), np.ldexp(b, -k)
    r = _norm2(residual(A, x, b))
    return float(_ratio(r, float(np.linalg.norm(A, 2)) * _norm2(x) + _norm2(b)))


def componentwise_backward_error(A, x, b) -> float:
    """The componentwise backward error of x (Oettli and Prager).

    ``ω(x) = maxᵢ |b − Ax|ᵢ / (|A||x| + |b|)ᵢ``, the smallest ε for which x
    solves (A + ΔA)x = b + Δb with ``|ΔA| ≤ ε|A|`` and ``|Δb| ≤ ε|b|``. A row whose
    denominator is 0 counts only if its residual is not. Each row is scaled by
    a power of 2 first, so huge or tiny data neither overflow nor underflow.

    Raises ``ValueError`` if A, x or b has a NaN or an inf.
    """
    A, x, b = _system(A, x, b)
    # omega is unchanged by scaling the rows of [A | b], or x against A's
    # columns, by powers of 2. Scaled so each row's terms are near 1, neither
    # the residual nor the denominator underflows or overflows.
    A, x, b = _row_scaled(A, x, b)
    r = np.abs(residual(A, x, b))
    return float(np.max(_ratio(r, np.abs(A) @ np.abs(x) + np.abs(b)), initial=0.0))


def solution_error(A, x, b) -> np.ndarray:
    """The error vector ``x* − x`` of a computed solution x, where ``Ax* = b``.

    Solved from A e = b − Ax with the residual and the solve both in
    quad-double, and only e rounded to float64. The residual is
    ``[I | −A]·[b; x]``, formed after scaling A, x and b by powers of 2 so
    that every product of two float64 values in it is exact and in range.

    That is accurate to e's own leading digits. Subtracting x from a reference
    solution rounded to float64 instead would add up to u of rounding to the
    error, and rounding the residual to float64 first could perturb e by up to
    κ(A)·u of itself.

    Raises ``ValueError`` if A, x or b has a NaN or an inf. A singular A has
    no x*, and :func:`mtl5.lu` raises ``RuntimeError`` for it: one with an
    exactly zero pivot in quad-double. An A singular only to float64's
    precision has an x*, and its error is that of the quad-double solve. An
    empty system gives an empty error vector.
    """
    A, x, b = _system(A, x, b)
    e, _, t, _ = _scaled_error(A, x, b, true_solution=False)
    return np.ldexp(e, t)


def forward_error(A, x, b, norm="2") -> float:
    """The relative forward error of a computed solution x.

    ``norm="2"`` or ``"inf"`` gives ``‖x* − x‖ / ‖x*‖`` in that norm, and
    ``norm="componentwise"`` gives ``maxᵢ |x* − x|ᵢ / |x*|ᵢ``. The error comes
    from :func:`solution_error`. x* in the denominator is solved for in
    quad-double too, not formed as x + e, which cancels when x is far off.

    Every norm gives the same answer when x* = 0: 0 if x = 0 as well, and
    ``inf`` otherwise. So does a zero component of x* in the componentwise
    norm.

    Raises ``ValueError`` if A, x or b has a NaN or an inf, and
    :func:`mtl5.lu`'s ``RuntimeError`` for a singular A, as
    :func:`solution_error` does. An empty system has error 0.
    """
    A, x, b = _system(A, x, b)
    if norm not in ("2", "inf", "componentwise"):
        raise ValueError(f"norm must be '2', 'inf' or 'componentwise', got {norm!r}")
    # e and x* scaled by the same 2**-t, so the ratio needs neither to fit in
    # float64 at full scale (x = -1e308 for x* = 1e308 has error 2e308).
    if norm == "componentwise":
        # Each quotient |e_i| / |x*_i| at x's own scale (t = 0), where a small
        # pair beside a large one stays representable; at the shared scale
        # only if that overflows.
        e, x_true, _, F = _scaled_error(A, x, b, t=0)
        if not (np.all(np.isfinite(e)) and np.all(np.isfinite(x_true))):
            e, x_true, _, _ = _scaled_error(A, x, b, F=F)
        return float(np.max(_ratio(np.abs(e), np.abs(x_true)), initial=0.0))
    e, x_true, _, _ = _scaled_error(A, x, b)
    # One power of 2 for both, so the norms stay representable and their
    # ratio is unchanged.
    m = max(np.max(np.abs(e), initial=0.0), np.max(np.abs(x_true), initial=0.0))
    k = int(_exponent(m))
    e, x_true = np.ldexp(e, -k), np.ldexp(x_true, -k)
    if norm == "2":
        num, den = _norm2(e), _norm2(x_true)
    else:
        num, den = np.max(np.abs(e), initial=0.0), np.max(np.abs(x_true), initial=0.0)
    # A quotient by 0 is inf, and 0/0 is 0, the same for every norm.
    return float(np.max(_ratio(num, den), initial=0.0))


# ---------------------------------------------------------------------------
# Conditioning


def componentwise_cond(A, x=None, b=None) -> float:
    """Skeel's componentwise condition number, in the ∞-norm.

    - ``componentwise_cond(A)``: ``cond(A) = ‖|A⁻¹||A|‖∞``. Unlike κ(A), it is
      unchanged when the rows of A are scaled.
    - ``componentwise_cond(A, x)``: ``cond(A, x) = ‖|A⁻¹||A||x|‖∞ / ‖x‖∞``, for
      perturbations of A alone.
    - ``componentwise_cond(A, x, b)``: ``‖|A⁻¹|(|A||x| + |b|)‖∞ / ‖x‖∞``, for
      perturbations of A and b, each relative to the entry it perturbs. This is
      the factor that turns the componentwise backward error ω into a bound on
      the normwise forward error.

    Both forms with x normalize by ‖x‖∞, the vector given. The bound
    ``‖x* − x‖∞ / ‖x*‖∞ ≲ componentwise_cond(A, x, b)·ω`` holds for x near x*;
    for x far from x*, multiply by ‖x‖∞ / ‖x*‖∞ to compare with
    :func:`forward_error`'s ``norm="inf"``.

    A⁻¹ is computed in float64, so the result is accurate only while κ(A)·u is
    well below 1. A, x and b are scaled by powers of 2 first, so their size
    alone neither overflows nor underflows it.

    Raises ``ValueError`` if A, x or b has a NaN or an inf, and for x = 0,
    where cond(A, x) is undefined, and for an empty A. A singular A raises
    NumPy's ``LinAlgError``.
    """
    A = _square(A)
    _nonempty(A, "the condition number")
    _check_finite(A=A)
    # cond is unchanged by A -> 2**-s A, x -> 2**-t x and b -> 2**-(s+t) b
    # (A⁻¹ scales by 2**s), so scale to entries near 1 first: |A||x| and A⁻¹
    # then neither overflow nor underflow.
    s = _max_exponent(A)
    A = np.ldexp(A, -s)
    Ai_abs = np.abs(np.linalg.inv(A))
    A_abs = np.abs(A)
    if x is None:
        if b is not None:
            raise ValueError("b needs x")
        return float(np.linalg.norm(Ai_abs @ A_abs, np.inf))
    x = _real_array(x, "x", ndim=1)
    if len(x) != A.shape[0]:
        raise ValueError(f"shapes do not match: A {A.shape}, x {x.shape}")
    _check_finite(x=x)
    if not np.any(x):
        # cond(A, x) divides by ‖x‖∞, so it is undefined at x = 0 (#247).
        raise ValueError("x must be nonzero")
    if b is not None:
        b = _real_array(b, "b", ndim=1)
        if len(b) != A.shape[0]:
            raise ValueError(f"shapes do not match: A {A.shape}, b {b.shape}")
        _check_finite(b=b)
        b = np.ldexp(b, -s)
    t = max(_max_exponent(x), _max_exponent(b) if b is not None else -(2**30))
    x = np.ldexp(x, -t)
    v = A_abs @ np.abs(x)
    if b is not None:
        v = v + np.abs(np.ldexp(b, -t))
    return float(np.linalg.norm(Ai_abs @ v, np.inf) / np.linalg.norm(x, np.inf))


# ---------------------------------------------------------------------------
# Spectra


def growth_factor(A, dtype: str = "f64") -> float:
    """The final-U growth max|U| / max|A| of LU with partial pivoting in ``dtype``.

    A is rounded to the format, factored by :func:`mtl5.lu` in its arithmetic,
    and both maxima are taken of the format's values: the rounded A, and U.
    This is ρ_U, a lower bound on Wilkinson's growth factor ρ, which takes
    the largest entry at every step of the elimination: an intermediate entry
    can exceed every entry of the final U. Partial pivoting keeps every entry
    of L at most 1 in magnitude, and ρ ≤ 2ⁿ⁻¹. Wilkinson's matrix (ones on
    the diagonal and in the last column, −1 below the diagonal) attains it,
    with ρ_U = ρ.

    It is 1.0 for an empty matrix, and infinite if an entry of U overflows
    the format. A format that saturates instead of overflowing (posit,
    fixpnt, lns16, takum) clamps an entry past its range to its largest
    value, so an entry of U at either end of the range counts as overflow
    too, where A itself stops short of that end: the growth is at least
    that large, and how much larger is lost.
    :func:`mtl5.lu` raises ``RuntimeError`` when a pivot is unusable:
    exactly zero (a matrix it finds singular), or NaN (an inf minus an inf,
    or a posit's or takum's NaR). An infinite pivot is not refused, and
    shows as an infinite growth. And ``ValueError`` is raised for an A that is not finite, that
    lies outside the format's range (where a saturating format would clamp
    it), or that is all zero once rounded to the format.
    """
    _check_dtype(dtype)
    A = _square(A)
    if not np.isfinite(A).all():
        raise ValueError("A must be finite")
    if A.shape[0] == 0:
        return 1.0
    lo, hi = _saturation(dtype)
    # A saturating format would clamp these to its range without a word.
    if (A < lo).any() or (A > hi).any():
        raise ValueError(f"A overflows {dtype}: an entry is outside [{lo:g}, {hi:g}]")
    Af = mtl5.convert(A, dtype)
    a = np.asarray(Af.to_numpy(), dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"A overflows {dtype}: it is not finite in the format")
    amax = np.abs(a).max()
    if amax == 0:
        raise ValueError(f"A is zero in {dtype}, so its growth factor is undefined")
    U = np.asarray(mtl5.lu(Af).U.to_numpy(), dtype=np.float64)
    if not np.isfinite(U).all():
        # A is finite in the format, so an inf in U, or a NaN made from one
        # (inf - inf), is overflow: the growth exceeds the format's range.
        return float("inf")
    # Saturated (#225): fixpnt8 reported 7.9375 for a growth of 16, its
    # largest value over max|A| = 1. An end of the range counts only where A
    # stops short of it: there growth reached it, while an A that holds the
    # end itself (fixpnt8's -8) has a U that may hold it unchanged. Each end
    # is compared with A's own extreme on that side, not with max|A| (#320):
    # fixpnt8's range is asymmetric, and with -8 in A, so max|A| = 8, a U
    # clamped at +7.9375 passed as a growth of 1.
    if ((U >= hi) & (hi > a.max())).any() or ((U <= lo) & (lo < a.min())).any():
        return float("inf")
    return float(np.abs(U).max() / amax)


def inertia(A, tol=None) -> tuple[int, int, int]:
    """The inertia (n₊, n₋, n₀) of a symmetric matrix, from its eigenvalues.

    An eigenvalue counts as zero when ``|λ| ≤ tol``. The default tolerance is
    ``n·u·max|λ|``, the size of the rounding error in a float64 eigensolver.
    """
    A = _square(A)
    _check_symmetric(A)
    lam = np.asarray(mtl5.eigvalsh(_matrix(A)), dtype=np.float64)
    tol = _zero_tolerance(lam) if tol is None else _check_tol(tol)
    return int((lam > tol).sum()), int((lam < -tol).sum()), int((np.abs(lam) <= tol).sum())


def ldlt_inertia(A, dtype: str = "f64") -> tuple[int, int] | None:
    """(n₊, n₋) counted from the pivots of an LDLᵀ factorization in ``dtype``.

    By Sylvester's law of inertia, the signs of D are the signs of the
    eigenvalues, so this is the inertia the format itself computes, with A
    rounded to the format first. :func:`mtl5.ldlt` does not pivot. It returns
    ``None`` when a pivot comes out exactly zero and stops the factorization.
    """
    _check_dtype(dtype)
    A = _square(A)
    _check_symmetric(A)
    try:
        d = np.asarray(mtl5.ldlt(mtl5.convert(A, dtype)).diagonal(), dtype=np.float64)
    except RuntimeError:
        return None
    return int((d > 0).sum()), int((d < 0).sum())


def pseudospectrum(A, re, im) -> np.ndarray:
    """σ_min(zI − A) on the grid z = re[j] + i·im[k], shape ``(len(im), len(re))``.

    The ε-pseudospectrum is the region where this is below ε. It is computed
    with NumPy's batched SVD, one row of the grid at a time. ``re`` and ``im``
    are 1-D; an empty A raises ``ValueError``.
    """
    A = _square(A, real=False)
    _nonempty(A, "σ_min")
    re, im = _grid(re, "re"), _grid(im, "im")
    n = A.shape[0]
    eye = np.eye(n)
    out = np.empty((len(im), len(re)))
    for k, y in enumerate(im):
        z = re + 1j * y
        out[k] = np.linalg.svd(z[:, None, None] * eye - A, compute_uv=False)[:, -1]
    return out


def _grid(v, name: str) -> np.ndarray:
    # A scalar gave TypeError from len(), and a 2-D grid a broadcast error.
    g = np.asarray(v, dtype=np.float64)
    if g.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {g.shape}")
    return g


def field_of_values(A, m: int = 240) -> np.ndarray:
    """``m`` points on the boundary of the field of values ``W(A) = {x*Ax : ‖x‖ = 1}``.

    For each angle θ, the top eigenvector of the Hermitian part of e^{iθ}A
    gives the boundary point ``x*Ax`` (Johnson's algorithm). The n x n
    Hermitian part is solved with NumPy's ``eigh``: MTL5's is real only, and
    its real 2n x 2n form [[S, −K], [K, S]] cost 8 times as much per angle
    (#298). An empty A raises ``ValueError``.
    """
    A = _square(A, real=False)
    _nonempty(A, "the field of values")
    points = np.empty(m, dtype=np.complex128)
    for j, theta in enumerate(np.linspace(0, 2 * np.pi, m, endpoint=False)):
        R = np.exp(1j * theta) * A
        H = (R + R.conj().T) / 2
        _, vecs = np.linalg.eigh(H)
        v = vecs[:, -1]
        points[j] = np.vdot(v, A @ v) / np.vdot(v, v)
    return points


def eigenvalue_condition_numbers(A, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """The eigenvalues λᵢ of A and their condition numbers s(λᵢ).

    ``s(λᵢ) = ‖xᵢ‖‖yᵢ‖ / |yᵢ*xᵢ|``, with xᵢ the right and yᵢ the left
    eigenvector.
    It is 1 for every eigenvalue of a normal matrix. A perturbation of size ε
    moves λᵢ by about s(λᵢ)·ε. ``tol`` is :func:`mtl5.eig`'s tolerance.

    A defective eigenvalue has s(λ) = ∞, but float64 cannot tell a defective
    matrix from the diagonalizable ones within rounding of it, so it shows as
    a large finite s instead. Rounding splits a Jordan block of size k by
    about u^(1/k), which gives s of about u^(−(k−1)/k): typically 1e7 to 1e8
    for k = 2 and 1e10 for k = 3, and up to 1/u (4.5e15) when the
    eigenvalues come out exactly equal, as for a triangular Jordan block.
    These are orders of magnitude, not a test for defectiveness: read a
    large s as "defective or nearly so", with no meaningful digits (#247).

    Raises ``ValueError`` for an A that is not square, and for a ``tol``
    below 0 or NaN, which :func:`mtl5.eig` took without a word (#320).
    """
    A = _square(A)
    w, V = mtl5.eig(_matrix(A), _check_tol(tol))
    V = np.asarray(V)
    Yh = np.linalg.inv(V)
    s = np.linalg.norm(V, axis=0) * np.linalg.norm(Yh, axis=1) / np.abs(np.sum(Yh.T * V, axis=0))
    return np.asarray(w), s


def henrici_departure(A) -> float:
    """Henrici's departure from normality, ``√(‖A‖²_F − Σ|λᵢ|²)``.

    It is 0 exactly when A is normal. The subtraction cancels, so the result
    is accurate only to about ``√u·‖A‖_F``: a normal matrix gives a value of that
    size rather than 0.
    """
    A = _square(A)
    m = float(np.max(np.abs(A), initial=0.0))
    if m == 0.0:
        return 0.0
    # dep(2**-k A) = 2**-k dep(A): squaring entries near 1 neither overflows
    # nor underflows.
    k = int(_exponent(m))
    A = np.ldexp(A, -k)
    lam = np.asarray(mtl5.eigvals(_matrix(A)))
    dep = np.sqrt(max(np.linalg.norm(A, "fro") ** 2 - np.sum(np.abs(lam) ** 2), 0.0))
    return float(np.ldexp(dep, k))
