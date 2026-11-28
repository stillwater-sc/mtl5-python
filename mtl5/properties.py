"""Numerical properties of a matrix and of a computed solution (#166).

The measurements behind the matrix-property notebooks, for your own matrices.
Each takes float64 data (NumPy arrays, or mtl5 dense containers) and returns
NumPy values, so it can be used in a test or a script without matplotlib.
:mod:`mtl5.plot` draws from them.

Rounding to a format
    :func:`unit_roundoff`, :func:`round_to`, :func:`rounding_error`,
    :func:`precision_profile`
Errors of a computed solution
    :func:`residual`, :func:`backward_error`,
    :func:`componentwise_backward_error`, :func:`solution_error`,
    :func:`forward_error`
Conditioning
    :func:`componentwise_cond`
Spectra
    :func:`inertia`, :func:`ldlt_inertia`, :func:`pseudospectrum`,
    :func:`field_of_values`, :func:`eigenvalue_condition_numbers`,
    :func:`henrici_departure`

The errors are computed so that the measurement does not limit what it
measures. :func:`residual` accumulates each component exactly and rounds it
once. :func:`solution_error` never subtracts a rounded reference: it solves
A e = b − Ax̂ with the residual and the solve both in quad-double.
"""

from __future__ import annotations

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


def _real_array(x, name: str, ndim: int | None = None) -> np.ndarray:
    # float64 for every input: f32 containers' to_numpy() returns float32, and
    # an error measure must not be evaluated in the arithmetic it measures.
    a = x.to_numpy() if hasattr(x, "to_numpy") else x
    a = np.asarray(a)
    if np.iscomplexobj(a):
        raise TypeError(f"{name} must be real")
    a = np.asarray(a, dtype=np.float64)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {a.shape}")
    return a


def _square(A, name: str = "A", real: bool = True) -> np.ndarray:
    if real:
        a = _real_array(A, name, ndim=2)
    else:
        a = np.asarray(A.to_numpy() if hasattr(A, "to_numpy") else A)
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
    return A, x, b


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


def _quotient(r, p_mant, p_exp, q) -> np.ndarray:
    # r / (p + q) elementwise, with p = p_mant·2**p_exp given split, so that
    # neither p nor the sum p + q is ever formed at full scale: both terms are
    # brought to the exponent of the larger one, then the quotient is scaled
    # back. 0/0 is 0 and nonzero/0 is inf.
    r, q = np.asarray(r, dtype=np.float64), np.asarray(q, dtype=np.float64)
    p_mant = np.asarray(p_mant, dtype=np.float64)
    p_exp = np.asarray(p_exp, dtype=np.int64)
    q_mant, q_exp = np.frexp(q)
    r_mant, r_exp = np.frexp(r)
    floor = np.iinfo(np.int32).min // 2
    E = np.maximum(np.where(p_mant != 0, p_exp, floor), np.where(q_mant != 0, q_exp, floor))
    d = np.ldexp(p_mant, np.maximum(p_exp - E, floor)) + np.ldexp(
        q_mant, np.maximum(q_exp - E, floor)
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.ldexp(r_mant / np.where(d > 0, d, 1.0), np.clip(r_exp - E, floor, -floor))
    return np.where(d > 0, out, np.where(r > 0, np.inf, 0.0))


def _qd_solve(A: np.ndarray, b) -> np.ndarray:
    # Solve A x = b in quad-double, b float64 or already a qd vector, and round x to float64.
    rhs = (
        b if hasattr(b, "to_numpy") else mtl5.convert(np.asarray(b, dtype=np.float64), "qd_cascade")
    )
    return np.asarray(mtl5.solve(mtl5.convert(A, "qd_cascade"), rhs).to_numpy(), dtype=np.float64)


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
    1 to probe.
    """
    _check_dtype(dtype)
    if dtype in _CASCADE_UNIT_ROUNDOFF:
        return _CASCADE_UNIT_ROUNDOFF[dtype]
    for k in range(1, 53):
        if mtl5.convert(np.array([1.0 + 2.0**-k]), dtype).to_numpy()[0] == 1.0:
            return 2.0**-k
    return 2.0**-53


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
    mags = _real_array(magnitudes, "magnitudes", ndim=1)
    if np.any(mags <= 0):
        raise ValueError("magnitudes must be positive")
    rng = np.random.default_rng(seed)
    x = mags[:, None] * (1 + rng.random((1, samples)))
    if dtype == "f64":
        # Relative spacing first: halving a subnormal's spacing rounds it to 0.
        err = np.spacing(x) / x / 2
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
    """
    A, x, b = _system(A, x, b)
    one = np.array([1.0])
    ones_x = mtl5.vector(np.concatenate([one, x]))
    return np.array(
        [
            mtl5.mixed.dot(mtl5.vector(np.concatenate([[b_i], -a_i])), ones_x, accumulator="exact")
            for a_i, b_i in zip(A, b)
        ]
    )


def backward_error(A, x, b) -> float:
    """The normwise backward error of x (Rigal and Gaches).

    η(x) = ‖b − Ax‖₂ / (‖A‖₂‖x‖₂ + ‖b‖₂), the smallest ε for which x solves
    (A + ΔA)x = b + Δb with ‖ΔA‖₂ ≤ ε‖A‖₂ and ‖Δb‖₂ ≤ ε‖b‖₂.

    It is 0 when the residual is exactly 0, including x = 0 with b = 0. The
    norms and the quotient are scaled, so tiny or huge data neither underflow
    nor overflow them.
    """
    A, x, b = _system(A, x, b)
    r = _norm2(residual(A, x, b))
    ma, ea = np.frexp(float(np.linalg.norm(A, 2)))
    mx, ex = np.frexp(_norm2(x))
    return float(_quotient(r, ma * mx, ea + ex, _norm2(b)))


def componentwise_backward_error(A, x, b) -> float:
    """The componentwise backward error of x (Oettli and Prager).

    ``ω(x) = maxᵢ |b − Ax|ᵢ / (|A||x| + |b|)ᵢ``, the smallest ε for which x
    solves (A + ΔA)x = b + Δb with ``|ΔA| ≤ ε|A|`` and ``|Δb| ≤ ε|b|``. A row whose
    denominator is 0 counts only if its residual is not. |A||x| is formed
    scaled, so huge or tiny data neither overflow nor underflow the quotient.
    """
    A, x, b = _system(A, x, b)
    r = np.abs(residual(A, x, b))
    sa = float(np.max(np.abs(A), initial=0.0))
    sx = float(np.max(np.abs(x), initial=0.0))
    if sa == 0.0 or sx == 0.0:
        t, e_s = np.zeros(len(b)), 0
    else:
        # |A||x| = sa·sx·t, with t = (|A|/sa)(|x|/sx) at most n.
        t = (np.abs(A) / sa) @ (np.abs(x) / sx)
        (ma, ea), (mx, ex) = np.frexp(sa), np.frexp(sx)
        t, e_s = t * (ma * mx), ea + ex
    t_mant, t_exp = np.frexp(t)
    return float(np.max(_quotient(r, t_mant, t_exp + e_s, np.abs(b)), initial=0.0))


def solution_error(A, x, b) -> np.ndarray:
    """The error vector ``x* − x`` of a computed solution x, where ``Ax* = b``.

    Solved from A e = b − Ax with the residual and the solve both in
    quad-double, and only e rounded to float64. The residual is
    ``[I | −A]·[b; x]``, in which every product of two float64 values is exact.

    That is accurate to e's own leading digits. Subtracting x from a reference
    solution rounded to float64 instead would add up to u of rounding to the
    error, and rounding the residual to float64 first could perturb e by up to
    κ(A)·u of itself.
    """
    A, x, b = _system(A, x, b)
    n = len(b)
    M = mtl5.convert(np.hstack([np.eye(n), -A]), "qd_cascade")
    r = mtl5.matvec(M, mtl5.convert(np.concatenate([b, x]), "qd_cascade"))
    return _qd_solve(A, r)


def forward_error(A, x, b, norm="2") -> float:
    """The relative forward error of a computed solution x.

    ``norm="2"`` or ``"inf"`` gives ``‖x* − x‖ / ‖x*‖`` in that norm, and
    ``norm="componentwise"`` gives ``maxᵢ |x* − x|ᵢ / |x*|ᵢ``. The error comes
    from :func:`solution_error`. x* in the denominator is solved for in
    quad-double too, not formed as x + e, which cancels when x is far off.

    Every norm gives the same answer when x* = 0: 0 if x = 0 as well, and
    ``inf`` otherwise. So does a zero component of x* in the componentwise
    norm.
    """
    A, x, b = _system(A, x, b)
    if norm not in ("2", "inf", "componentwise"):
        raise ValueError(f"norm must be '2', 'inf' or 'componentwise', got {norm!r}")
    e = solution_error(A, x, b)
    x_true = _qd_solve(A, b)
    if norm == "2":
        num, den = _norm2(e), _norm2(x_true)
    elif norm == "inf":
        num, den = float(np.max(np.abs(e), initial=0.0)), float(np.max(np.abs(x_true), initial=0.0))
    else:
        num, den = np.abs(e), np.abs(x_true)
    # A quotient by 0 is inf, and 0/0 is 0, the same for every norm.
    zero = np.zeros_like(np.asarray(den, dtype=np.float64))
    return float(np.max(_quotient(num, zero, zero.astype(np.int64), den), initial=0.0))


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

    A⁻¹ is computed in float64, so the result is accurate only while κ(A)·u is
    well below 1.
    """
    A = _square(A)
    Ai_abs = np.abs(np.linalg.inv(A))
    A_abs = np.abs(A)
    if x is None:
        if b is not None:
            raise ValueError("b needs x")
        return float(np.linalg.norm(Ai_abs @ A_abs, np.inf))
    x = _real_array(x, "x", ndim=1)
    v = A_abs @ np.abs(x)
    if b is not None:
        v = v + np.abs(_real_array(b, "b", ndim=1))
    return float(np.linalg.norm(Ai_abs @ v, np.inf) / np.linalg.norm(x, np.inf))


# ---------------------------------------------------------------------------
# Spectra


def inertia(A, tol=None) -> tuple[int, int, int]:
    """The inertia (n₊, n₋, n₀) of a symmetric matrix, from its eigenvalues.

    An eigenvalue counts as zero when ``|λ| ≤ tol``. The default tolerance is
    ``n·u·max|λ|``, the size of the rounding error in a float64 eigensolver.
    """
    A = _square(A)
    _check_symmetric(A)
    lam = np.asarray(mtl5.eigvalsh(mtl5.matrix(A)), dtype=np.float64)
    if tol is None:
        tol = _zero_tolerance(lam)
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
    with NumPy's batched SVD, one row of the grid at a time.
    """
    A = _square(A, real=False)
    re = np.asarray(re, dtype=np.float64)
    im = np.asarray(im, dtype=np.float64)
    n = A.shape[0]
    eye = np.eye(n)
    out = np.empty((len(im), len(re)))
    for k, y in enumerate(im):
        z = re + 1j * y
        out[k] = np.linalg.svd(z[:, None, None] * eye - A, compute_uv=False)[:, -1]
    return out


def field_of_values(A, m: int = 240) -> np.ndarray:
    """``m`` points on the boundary of the field of values ``W(A) = {x*Ax : ‖x‖ = 1}``.

    For each angle θ, the top eigenvector of the Hermitian part of e^{iθ}A
    gives the boundary point ``x*Ax`` (Johnson's algorithm). The Hermitian part
    S + iK is solved as the real symmetric [[S, −K], [K, S]] with
    :func:`mtl5.eigh`.
    """
    A = _square(A, real=False)
    n = A.shape[0]
    points = np.empty(m, dtype=np.complex128)
    for j, theta in enumerate(np.linspace(0, 2 * np.pi, m, endpoint=False)):
        R = np.exp(1j * theta) * A
        H = (R + R.conj().T) / 2
        S, K = H.real, H.imag
        _, vecs = mtl5.eigh(mtl5.matrix(np.block([[S, -K], [K, S]])))
        top = np.asarray(vecs)[:, -1]
        v = top[:n] + 1j * top[n:]
        points[j] = np.vdot(v, A @ v) / np.vdot(v, v)
    return points


def eigenvalue_condition_numbers(A, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """The eigenvalues λᵢ of A and their condition numbers s(λᵢ).

    ``s(λᵢ) = ‖xᵢ‖‖yᵢ‖ / |yᵢ*xᵢ|``, with xᵢ the right and yᵢ the left
    eigenvector.
    It is 1 for every eigenvalue of a normal matrix. A perturbation of size ε
    moves λᵢ by about s(λᵢ)·ε. ``tol`` is :func:`mtl5.eig`'s tolerance.
    """
    A = _real_array(A, "A", ndim=2)
    w, V = mtl5.eig(mtl5.matrix(A), tol)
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
    A = _real_array(A, "A", ndim=2)
    lam = np.asarray(mtl5.eigvals(mtl5.matrix(A)))
    return float(np.sqrt(max(np.linalg.norm(A, "fro") ** 2 - np.sum(np.abs(lam) ** 2), 0.0)))
