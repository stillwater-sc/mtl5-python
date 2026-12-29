"""Plots of matrix properties across number systems (#166).

The figures of the matrix-property notebooks, for your own matrices. Each
function draws on the axes it is given (``ax=``), or on new axes, and returns
them. The numbers come from :mod:`mtl5.properties`.

``plot_singular_values``
    σᵢ/σ₁ of A, and of A rounded to each format, against unit roundoff lines.
``plot_spectrum``
    The eigenvalues, coloured by sign for a symmetric matrix, with the inertia.
``plot_pseudospectrum``
    Contours of σ_min(zI − A) around the eigenvalues.
``plot_magnitudes``
    A heatmap of ``log₁₀|M|``.
``plot_precision``
    Correct digits against magnitude, one curve per format.

matplotlib is needed (``pip install 'mtl5[notebooks]'``), but only when a
function is called: importing this module does not import it.

The style is the notebooks': recessive axes, and colour by format family
(IEEE, posit, takum, cascade) with formats grouped by width, so no panel has
more than three series. :func:`use_style` applies it to pyplot, and
:func:`rc_params` returns it for :func:`matplotlib.rc_context`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

import mtl5
from mtl5 import properties

__all__ = [
    "SURFACE",
    "INK",
    "INK_2",
    "RULE",
    "SERIES",
    "BLUES",
    "FORMATS",
    "FORMATS_BY_WIDTH",
    "FAMILY_COLOR",
    "FAMILY_MARKER",
    "family",
    "rc_params",
    "use_style",
    "plot_singular_values",
    "plot_spectrum",
    "plot_pseudospectrum",
    "plot_magnitudes",
    "plot_precision",
]

# The palette: surface, text inks and rule, four categorical hues in a fixed
# order (validated for colour-vision deficiency), and a sequential blue ramp.
SURFACE = "#fcfcfb"
INK, INK_2, RULE = "#0b0b0b", "#52514e", "#a9a8a3"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
# Light to dark.
BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e")

#: Colour of each format family.
FAMILY_COLOR = {"IEEE": SERIES[0], "posit": SERIES[1], "takum": SERIES[2], "cascade": SERIES[3]}
#: Marker of each format family, so a family is not told by colour alone.
FAMILY_MARKER = {"IEEE": "o", "posit": "s", "takum": "^", "cascade": "D"}
#: The formats of #166, grouped by width.
FORMATS_BY_WIDTH = {
    "16 bits": ("fp16", "posit16", "takum16"),
    "32 bits": ("f32", "posit32", "takum32"),
    "64 bits and more": ("f64", "dd_cascade"),
}
#: The formats of #166, narrowest first.
FORMATS = tuple(name for group in FORMATS_BY_WIDTH.values() for name in group)

# Sign colours for a spectrum: positive, negative, zero.
_SIGN_COLOR = {"positive": SERIES[0], "negative": SERIES[1], "zero": INK_2}


def family(dtype: str) -> str:
    """The family of a format: ``"IEEE"``, ``"posit"``, ``"takum"``, ``"cascade"``, ``"other"``."""
    if dtype in ("fp8", "fp16", "cfloat32", "f32", "f64"):
        return "IEEE"
    for prefix in ("posit", "takum"):
        if dtype.startswith(prefix):
            return prefix
    if dtype.endswith("_cascade"):
        return "cascade"
    return "other"


def _style_of(dtype: str) -> dict:
    fam = family(dtype)
    return {"color": FAMILY_COLOR.get(fam, INK_2), "marker": FAMILY_MARKER.get(fam, "x")}


def rc_params() -> dict:
    """The matplotlib rcParams of the notebooks' style."""
    return {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": "#d8d7d2",
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e8e7e2",
        "grid.linewidth": 0.8,
        "text.color": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "font.size": 10,
        "figure.dpi": 120,
    }


def use_style() -> None:
    """Apply :func:`rc_params` to pyplot's global rcParams."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(rc_params())


def _axes(ax):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    _, ax = plt.subplots(layout="constrained")
    return ax


def _eigvals(a: np.ndarray) -> np.ndarray:
    # MTL5's eigenvalue bindings are real; a complex matrix goes to NumPy.
    if np.iscomplexobj(a):
        return np.linalg.eigvals(a)
    return np.asarray(mtl5.eigvals(properties._matrix(a)))


def _level_label(value: float) -> str:
    # A contour at 10**v: "1e-2" for an integer v, the value itself otherwise.
    v = float(np.log10(value))
    return f"1e{round(v)}" if abs(v - round(v)) < 1e-9 else f"{value:.2g}"


def _dense(A) -> np.ndarray:
    a = A.to_numpy() if hasattr(A, "to_numpy") else A
    return np.asarray(a)


def plot_singular_values(
    A,
    dtypes: Sequence[str] = (),
    unit_roundoffs: Sequence[str] = ("fp16", "f32", "f64"),
    label_unit_roundoffs: bool = True,
    ax=None,
):
    """σᵢ/σ₁ of A on a log axis, with a dashed line at each format's unit roundoff.

    With ``dtypes``, A is also rounded to each format and the singular values
    of the rounded matrix are drawn, so you can see where each format replaces
    the spectrum with rounding noise. The singular values are computed in
    float64, which holds every format's values exactly. A itself is then the
    dashed grey reference curve.

    ``unit_roundoffs`` are the formats whose u is marked, labelled at the right
    edge unless ``label_unit_roundoffs`` is false. A must be real: the formats
    are real, and so is MTL5's SVD.
    """
    a = np.asarray(_dense(A))
    if np.iscomplexobj(a):
        raise TypeError("plot_singular_values needs a real matrix")
    a = a.astype(np.float64)
    s = mtl5.svdvals(properties._matrix(a))
    if s.size == 0 or s[0] == 0:
        raise ValueError("σᵢ/σ₁ is undefined for a zero matrix")
    # Round to every format before drawing anything: a format that overflows
    # (or flushes to NaN) has no singular values to show.
    rounded = {}
    for name in dtypes:
        r = properties.round_to(a, name)
        if not np.all(np.isfinite(r)):
            raise ValueError(f"A rounded to {name} is not finite: an entry is out of its range")
        # A saturating format (fixpnt, lns16, posit, takum) clamps an entry
        # past its range instead, and the curve drawn was of the clamped
        # matrix: fixpnt8 drew [0.079, 0.01] for diag(100, 1) (#320).
        lo, hi = properties._saturation(name)
        if (a < lo).any() or (a > hi).any():
            raise ValueError(
                f"A is outside {name}'s range [{lo:g}, {hi:g}]: the format would clamp an entry"
            )
        rounded[name] = mtl5.svdvals(properties._matrix(r))
    # The unit roundoffs too, which raise for an unknown format: everything
    # that can raise comes before _axes(None) makes a figure (#298, #320).
    marks = [(name, properties.unit_roundoff(name)) for name in unit_roundoffs]
    ax = _axes(ax)
    i = np.arange(1, len(s) + 1)
    if dtypes:
        ax.semilogy(
            i, s / s[0], color=RULE, linewidth=1.5, linestyle="--", label="A (float64)", zorder=2
        )
        for name, r in rounded.items():
            ax.semilogy(
                i, r / s[0], markersize=3.5, linewidth=1.5, label=name, zorder=3, **_style_of(name)
            )
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    else:
        ax.semilogy(i, s / s[0], color=SERIES[0], linewidth=2, marker="o", markersize=3.5, zorder=3)
    for name, u in marks:
        ax.axhline(u, color=RULE, linewidth=1, linestyle="--", zorder=1)
        if label_unit_roundoffs:
            ax.text(len(s) + 1, u, f"{name} u", va="center", ha="left", fontsize=8, color=INK_2)
    ax.set_xlabel("index i")
    ax.set_ylabel("σᵢ / σ₁")
    return ax


def plot_spectrum(A, tol=None, ax=None):
    """The eigenvalues of A.

    A symmetric matrix gets a strip plot on the real line, coloured by sign,
    with its inertia (n₊, n₋, n₀) in the title; ``tol`` is
    :func:`mtl5.properties.inertia`'s. Any other matrix, a complex one
    included, gets its eigenvalues in the complex plane. MTL5's eigensolvers
    are real, so a complex matrix's eigenvalues come from NumPy.
    """
    a = np.asarray(_dense(A))
    if not np.iscomplexobj(a):
        a = a.astype(np.float64)
    # Everything that can raise comes before the figure: _axes(None) makes a
    # pyplot figure, which a later error left open (#298).
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A must be square, got shape {a.shape}")
    symmetric = properties._is_symmetric(a)
    if symmetric:
        lam = np.asarray(mtl5.eigvalsh(properties._matrix(a)), dtype=np.float64)
        t = properties._zero_tolerance(lam) if tol is None else properties._check_tol(tol)
    else:
        w = _eigvals(a)
    ax = _axes(ax)
    if symmetric:
        sign = np.where(lam > t, "positive", np.where(lam < -t, "negative", "zero"))
        npos, nneg, nzero = (int((sign == k).sum()) for k in ("positive", "negative", "zero"))
        for key, count in (("negative", nneg), ("zero", nzero), ("positive", npos)):
            pick = sign == key
            if pick.any():
                ax.scatter(
                    lam[pick],
                    np.zeros(pick.sum()),
                    s=40,
                    color=_SIGN_COLOR[key],
                    edgecolor=SURFACE,
                    linewidth=1,
                    label=f"{key} ({count})",
                    zorder=3,
                )
        ax.axvline(0, color=RULE, linewidth=1, linestyle=":", zorder=1)
        ax.set_yticks([])
        ax.set_xlabel("eigenvalue λ")
        ax.set_title(f"inertia (n₊, n₋, n₀) = ({npos}, {nneg}, {nzero})", fontsize=10)
        if len(lam):  # a 0x0 matrix has no points to label, and legend() warns
            ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=3)
    else:
        ax.scatter(w.real, w.imag, s=30, color=SERIES[0], edgecolor=SURFACE, linewidth=1, zorder=3)
        ax.axhline(0, color=RULE, linewidth=1, linestyle=":", zorder=1)
        ax.set_xlabel("Re λ")
        ax.set_ylabel("Im λ")
    return ax


def plot_pseudospectrum(A, re=None, im=None, levels=(-1, -2, -3, -4), points: int = 101, ax=None):
    """Contours of log₁₀ σ_min(zI − A) at ``levels``, with the eigenvalues.

    The ε-pseudospectrum is the region inside the contour at log₁₀ ε. Without
    ``re`` and ``im`` the grid spans the eigenvalues, padded by a quarter of
    their extent (at least 1), with ``points`` points a side. The axes are
    equal-aspect, since distances in the plane are the point.
    """
    a = np.asarray(_dense(A))
    a = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A must be square, got shape {a.shape}")
    if a.shape[0] == 0:
        raise ValueError("A is empty (0x0): it has no pseudospectrum to plot")
    w = _eigvals(a)
    if re is None or im is None:
        lo = np.array([w.real.min(), w.imag.min()])
        hi = np.array([w.real.max(), w.imag.max()])
        pad = max(0.25 * float(np.max(hi - lo)), 1.0)
        re = np.linspace(lo[0] - pad, hi[0] + pad, points) if re is None else re
        im = np.linspace(lo[1] - pad, hi[1] + pad, points) if im is None else im
    re, im = properties._grid(re, "re"), properties._grid(im, "im")
    # contour needs two points a side, and raised after the figure was made,
    # leaving it open (#320).
    if len(re) < 2 or len(im) < 2:
        raise ValueError(
            f"re and im need at least 2 points each to draw contours, got {len(re)} and {len(im)}"
        )
    smin = properties.pseudospectrum(a, re, im)
    levels = sorted(levels)
    ax = _axes(ax)
    ramp = [BLUES[max(0, 7 - 2 * i)] for i in range(len(levels))][::-1]
    # Contour σ_min itself at 10**level: log10 would turn a grid point on an
    # eigenvalue (σ_min = 0) into -inf, which matplotlib masks, and the
    # smallest contours around it would vanish.
    cs = ax.contour(re, im, smin, levels=[10.0**v for v in levels], colors=ramp, linewidths=1.3)
    ax.clabel(cs, fmt=_level_label, fontsize=7)
    ax.scatter(
        w.real, w.imag, s=22, color=SERIES[1], marker="D", edgecolor=SURFACE, linewidth=1, zorder=3
    )
    ax.set_xlim(re[0], re[-1])
    ax.set_ylim(im[0], im[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("Re z")
    ax.set_ylabel("Im z")
    return ax


def plot_magnitudes(M, title: str | None = None, colorbar: bool = True, ax=None):
    """A heatmap of ``log₁₀|M|``, exact zeros left blank.

    Shows where a matrix's magnitudes sit, to compare with the range a format
    holds (:func:`plot_precision`).
    """
    import matplotlib.pyplot as plt

    # Promote before abs: abs(int8(-128)) and abs(complex64(3e38+3e38j))
    # overflow in their own types. Complex data keeps its imaginary part.
    a = np.asarray(_dense(M))
    if np.iscomplexobj(a):
        # log10|z| from components scaled by 2**-k: |z| itself can overflow
        # (1.3e308 + 1.3e308j) while both components are finite.
        a = a.astype(np.complex128)
        big = np.maximum(np.abs(a.real), np.abs(a.imag))
        k = np.where(big > 0, np.frexp(big)[1], 0)
        m = np.abs(np.ldexp(a.real, -k) + 1j * np.ldexp(a.imag, -k))
        shift = k * np.log10(2.0)
    else:
        m, shift = np.abs(a.astype(np.float64)), 0.0
    # matshow takes a 2-D array only, and raised after the figure was made,
    # leaving it open (#320).
    if a.ndim != 2:
        raise ValueError(f"M must be 2-dimensional, got shape {a.shape}")
    with np.errstate(divide="ignore"):
        logm = np.ma.masked_invalid(np.where(m == 0, np.nan, np.log10(m) + shift))
    # A copy with the bad colour set: Colormap.set_bad, which changes the
    # colormap in place, is pending deprecation (#313).
    cmap = plt.get_cmap("Blues").with_extremes(bad=SURFACE)
    ax = _axes(ax)  # after the data, which can raise (#298)
    image = ax.matshow(logm, cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if title is not None:
        ax.set_title(title, loc="left", fontsize=10)
    if colorbar:
        ax.figure.colorbar(image, ax=ax, shrink=0.8, label="log₁₀ magnitude")
    return ax


def plot_precision(
    dtypes: Sequence[str] = FORMATS_BY_WIDTH["16 bits"],
    magnitudes=None,
    samples: int = 64,
    seed: int = 0,
    ax=None,
):
    """Correct decimal digits against magnitude, one curve per format.

    From :func:`mtl5.properties.precision_profile`: the worst of ``samples``
    seeded values at each magnitude, an estimate rather than a bound. The
    default magnitudes run from 10⁻⁵⁰ to 10⁵⁰, four per decade.
    """
    mags = (
        np.logspace(-50, 50, 401)
        if magnitudes is None
        else np.asarray(magnitudes, dtype=np.float64)
    )
    # Every profile before the figure, which a bad dtype left open (#298).
    profiles = {
        name: properties.precision_profile(name, mags, samples=samples, seed=seed)
        for name in dtypes
    }
    ax = _axes(ax)
    for name, digits in profiles.items():
        ax.semilogx(mags, digits, color=_style_of(name)["color"], linewidth=2, label=name)
    ax.axvline(1, color=RULE, linestyle=":", linewidth=1)
    ax.set_ylim(-0.5, 17)
    ax.set_xlabel("magnitude |x|")
    ax.set_ylabel("correct decimal digits")
    if profiles:  # an empty legend warns
        ax.legend(frameon=False, fontsize=8)
    return ax
