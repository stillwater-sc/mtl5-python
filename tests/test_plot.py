"""Tests for mtl5.plot (#166): each figure's artists hold the numbers of mtl5.properties."""

from __future__ import annotations

import numpy as np
import pytest

import mtl5
from mtl5 import properties as P

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from mtl5 import plot as mp  # noqa: E402

# A deprecation in matplotlib fails these tests while the old call still
# works: Colormap.set_bad's pending deprecation only warned (#313).
pytestmark = [
    pytest.mark.filterwarnings("error::PendingDeprecationWarning"),
    pytest.mark.filterwarnings("error::matplotlib.MatplotlibDeprecationWarning"),
]

g = mtl5.generators


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "dtype, fam",
    [
        ("fp16", "IEEE"),
        ("f64", "IEEE"),
        ("posit32", "posit"),
        ("takum16", "takum"),
        ("dd_cascade", "cascade"),
        ("lns16", "other"),
    ],
)
def test_family(dtype, fam):
    assert mp.family(dtype) == fam


def test_formats_are_bound_types():
    assert set(mp.FORMATS) <= set(mtl5.dtypes())
    assert len(mp.FORMATS) == 8


def test_use_style():
    with matplotlib.rc_context():
        mp.use_style()
        assert plt.rcParams["axes.facecolor"] == mp.rc_params()["axes.facecolor"]


def test_singular_values():
    A = g.randsvd(12, 12, 1e6, 3, seed=1)
    s = mtl5.svdvals(A)
    fig, ax = plt.subplots()
    assert mp.plot_singular_values(A, ax=ax) is ax
    assert np.allclose(ax.lines[0].get_ydata(), s / s[0])
    us = sorted(line.get_ydata()[0] for line in ax.lines[1:])
    assert us == sorted(P.unit_roundoff(d) for d in ("fp16", "f32", "f64"))


def test_singular_values_of_rounded_matrices():
    A = g.randsvd(12, 12, 1e6, 3, seed=1).to_numpy()
    ax = mp.plot_singular_values(A, dtypes=("fp16",), unit_roundoffs=())
    s = mtl5.svdvals(mtl5.matrix(A))
    r = mtl5.svdvals(mtl5.matrix(P.round_to(A, "fp16")))
    reference, fp16 = ax.lines
    assert np.allclose(reference.get_ydata(), s / s[0])
    assert np.allclose(fp16.get_ydata(), r / s[0])
    assert fp16.get_label() == "fp16"
    assert fp16.get_color() == mp.FAMILY_COLOR["IEEE"]


def test_spectrum_of_symmetric_matrix_shows_inertia():
    A = g.randsym(8, [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], seed=2)
    ax = mp.plot_spectrum(A)
    assert ax.get_title() == "inertia (n₊, n₋, n₀) = (5, 2, 1)"
    plotted = np.sort(np.concatenate([c.get_offsets()[:, 0] for c in ax.collections]))
    assert np.allclose(plotted, np.sort(mtl5.eigvalsh(A)))


def test_spectrum_of_nonsymmetric_matrix_is_in_the_plane():
    A = g.frank(6)
    ax = mp.plot_spectrum(A)
    w = mtl5.eigvals(A)
    pts = ax.collections[0].get_offsets()
    assert np.allclose(np.sort(pts[:, 0]), np.sort(w.real))


def test_pseudospectrum():
    A = np.array([[1.0, 10.0], [0.0, 2.0]])
    re, im = np.linspace(0, 3, 31), np.linspace(-1.5, 1.5, 31)
    ax = mp.plot_pseudospectrum(A, re, im, levels=(-1, 0))
    assert ax.get_xlim() == (0.0, 3.0)
    eig = ax.collections[-1].get_offsets()
    assert np.allclose(np.sort(eig[:, 0]), [1.0, 2.0])


def test_pseudospectrum_default_grid_covers_the_eigenvalues():
    ax = mp.plot_pseudospectrum(g.frank(5).to_numpy(), points=21)
    w = mtl5.eigvals(g.frank(5))
    lo, hi = ax.get_xlim()
    assert lo < w.real.min() and hi > w.real.max()


def test_magnitudes_leave_zeros_blank():
    M = np.array([[1.0, 0.0], [1e-8, 100.0]])
    ax = mp.plot_magnitudes(M, title="M")
    data = ax.images[0].get_array()
    assert data.mask[0, 1]
    assert np.allclose(data[~data.mask], [0.0, -8.0, 2.0])
    assert ax.get_title(loc="left") == "M"


def test_precision():
    mags = np.logspace(-10, 10, 21)
    ax = mp.plot_precision(("fp16", "posit16"), magnitudes=mags)
    assert [line.get_label() for line in ax.lines[:2]] == ["fp16", "posit16"]
    assert np.array_equal(ax.lines[0].get_ydata(), P.precision_profile("fp16", mags))


def test_magnitudes_of_complex_entries():
    # |i| = 1, so log10 is 0: a cast to float64 before abs would blank it.
    ax = mp.plot_magnitudes(np.array([[1j, 0.0], [100.0, -1e-3j]]))
    data = ax.images[0].get_array()
    assert data.mask[0, 1] and not data.mask[0, 0]
    assert np.allclose(data[~data.mask], [0.0, 2.0, -3.0])


def test_spectrum_of_complex_matrix():
    A = np.array([[1j, 1.0], [0.0, 2.0]])
    pts = mp.plot_spectrum(A).collections[0].get_offsets()
    assert np.allclose(sorted(map(tuple, pts)), [(0.0, 1.0), (2.0, 0.0)])


def test_pseudospectrum_of_complex_matrix_keeps_the_imaginary_part():
    re, im = np.linspace(-1, 1, 21), np.linspace(0, 2, 21)
    ax = mp.plot_pseudospectrum(np.array([[1j]]), re, im, levels=(-1,))
    assert np.allclose(ax.collections[-1].get_offsets(), [[0.0, 1.0]])


def test_singular_values_rejects_complex():
    with pytest.raises(TypeError, match="real"):
        mp.plot_singular_values(np.array([[1j]]))


def test_magnitudes_of_integer_data():
    # abs(int8(-128)) overflows to -128 before a cast; promoted first it is 128.
    ax = mp.plot_magnitudes(np.array([[-128, 1]], dtype=np.int8))
    data = ax.images[0].get_array()
    assert not data.mask.any()
    assert np.allclose(data, [[np.log10(128.0), 0.0]])


def test_pseudospectrum_labels_fractional_levels():
    re, im = np.linspace(-2, 2, 41), np.linspace(-2, 2, 41)
    # Circles of radius 10**-0.5 and 1 around the eigenvalue 0.
    ax = mp.plot_pseudospectrum(np.array([[0.0]]), re, im, levels=(-0.5, 0))
    labels = {t.get_text() for t in ax.texts}
    assert labels == {"0.32", "1e0"}


def test_pseudospectrum_contours_around_an_eigenvalue_on_the_grid():
    # The origin is a grid point and an eigenvalue: σ_min = 0 there. Its log
    # would be -inf, masked, and the 1e-2 contour (the only point inside it)
    # would vanish.
    re = im = np.linspace(-1, 1, 101)
    ax = mp.plot_pseudospectrum(np.array([[0.0]]), re, im, levels=(-1.7,))
    assert len(ax.collections[0].get_paths()[0].vertices) > 0


def test_spectrum_rejects_negative_tol():
    with pytest.raises(ValueError, match="tol"):
        mp.plot_spectrum(np.array([[0.0]]), tol=-1)


def test_singular_values_of_zero_matrix():
    with pytest.raises(ValueError, match="zero matrix"):
        mp.plot_singular_values(np.zeros((2, 2)))


def test_singular_values_reject_a_format_that_overflows():
    # 1e5 is past fp16's range; nothing is drawn.
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="fp16"):
        mp.plot_singular_values(np.array([[1e5]]), dtypes=("fp16",), ax=ax)
    assert not ax.lines


def test_magnitudes_of_complex64_near_its_limit():
    ax = mp.plot_magnitudes(np.array([[3e38 + 3e38j]], dtype=np.complex64))
    data = ax.images[0].get_array()
    assert not data.mask.any()
    assert data[0, 0] == pytest.approx(np.log10(np.hypot(3e38, 3e38)), rel=1e-6)


def test_magnitudes_of_complex_entries_whose_modulus_overflows():
    # |1.3e308 + 1.3e308j| is past float64's range; its log10 is about 308.26.
    ax = mp.plot_magnitudes(np.array([[1.3e308 + 1.3e308j, 1.0]]))
    data = ax.images[0].get_array()
    assert not data.mask.any()
    assert data[0, 0] == pytest.approx(np.log10(1.3) + 308 + 0.5 * np.log10(2.0), rel=1e-12)


# --- #298 --------------------------------------------------------------------


def _forms(A):
    ro = np.array(A)
    ro.flags.writeable = False
    # Every other row and column of a larger array: neither C- nor
    # F-contiguous ("T" is F-contiguous, like "F"; #313).
    big = np.zeros((2 * A.shape[0], 2 * A.shape[1]), dtype=A.dtype)
    big[::2, ::2] = A
    strided = big[::2, ::2]
    assert not strided.flags.c_contiguous and not strided.flags.f_contiguous
    return {
        "F": np.asfortranarray(A),
        "T": np.ascontiguousarray(A.T).T,
        "read-only": ro,
        "strided": strided,
    }


@pytest.mark.parametrize("form", ["F", "T", "read-only", "strided"])
def test_spectrum_and_singular_values_take_any_layout(form):
    """mtl5.matrix() needs a C-contiguous, writable array (#298)."""
    S = np.array([[2.0, 1.0], [1.0, -1.0]])
    G = np.array([[1.0, 2.0], [0.0, 3.0]])
    mp.plot_spectrum(_forms(S)[form])
    mp.plot_spectrum(_forms(G)[form])
    ax = mp.plot_singular_values(_forms(G)[form], dtypes=("fp16",))
    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        mtl5.svdvals(mtl5.matrix(G.copy())) / mtl5.svdvals(mtl5.matrix(G.copy()))[0],
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: mp.plot_spectrum(np.ones((2, 3))),
        lambda: mp.plot_spectrum(np.eye(2), tol=-1.0),
        lambda: mp.plot_pseudospectrum(np.zeros((0, 0))),
        lambda: mp.plot_pseudospectrum(np.eye(2), re=np.zeros((2, 2)), im=[0.0]),
        lambda: mp.plot_magnitudes(np.array(["a"])),
        lambda: mp.plot_precision(("not-a-format",)),
    ],
    ids=[
        "spectrum-shape",
        "spectrum-tol",
        "pseudo-empty",
        "pseudo-grid",
        "magnitudes",
        "precision",
    ],
)
def test_a_failed_call_leaves_no_figure(call):
    """_axes(None) made the figure before the input was checked (#298)."""
    plt.close("all")
    with pytest.raises((ValueError, TypeError)):
        call()
    assert plt.get_fignums() == []


def test_pseudospectrum_of_an_empty_matrix_is_refused():
    with pytest.raises(ValueError, match="empty"):
        mp.plot_pseudospectrum(np.zeros((0, 0)))


def test_pseudospectrum_of_a_jordan_block_on_an_explicit_grid():
    J = np.diag(np.ones(4)) + np.diag(np.ones(3), 1)
    re, im = np.linspace(0, 2, 41), np.linspace(-1, 1, 41)
    ax = mp.plot_pseudospectrum(J, re=re, im=im, levels=(-2, -4))
    assert ax.get_xlim() == (0.0, 2.0) and ax.get_ylim() == (-1.0, 1.0)
    # The eigenvalue marker sits at 1, the only eigenvalue, four times over.
    offsets = ax.collections[-1].get_offsets()
    np.testing.assert_allclose(np.asarray(offsets)[:, 0], 1.0, atol=1e-3)


def test_pseudospectrum_of_a_complex_diagonal():
    ax = mp.plot_pseudospectrum(np.diag([1j, -1j, 2.0]), points=31)
    xs = np.asarray(ax.collections[-1].get_offsets())
    assert sorted(map(tuple, np.round(xs, 12))) == [(0.0, -1.0), (0.0, 1.0), (2.0, 0.0)]


def test_singular_values_without_labels_and_custom_roundoffs():
    A = g.hilbert(6).to_numpy()
    ax = mp.plot_singular_values(A, unit_roundoffs=("posit16", "f32"), label_unit_roundoffs=False)
    assert len(ax.texts) == 0
    marked = sorted(line.get_ydata()[0] for line in ax.lines[1:])
    assert marked == sorted([P.unit_roundoff("posit16"), P.unit_roundoff("f32")])
    ax = mp.plot_singular_values(A, unit_roundoffs=("posit16",))
    assert [t.get_text() for t in ax.texts] == ["posit16 u"]


def test_precision_f64_shortcut_and_empty_dtypes():
    mags = np.logspace(-3, 3, 7)
    ax = mp.plot_precision(("f64",), magnitudes=mags)
    digits = ax.lines[0].get_ydata()
    assert np.all((digits > 15.5) & (digits < 16.3))  # half float64's spacing
    ax = mp.plot_precision((), magnitudes=mags)
    assert [line for line in ax.lines if line.get_label() == "f64"] == []


def test_precision_samples_and_seed():
    mags = np.logspace(-2, 2, 5)
    one = mp.plot_precision(("posit16",), magnitudes=mags, samples=1, seed=1).lines[0].get_ydata()
    many = (
        mp.plot_precision(("posit16",), magnitudes=mags, samples=256, seed=1).lines[0].get_ydata()
    )
    again = (
        mp.plot_precision(("posit16",), magnitudes=mags, samples=256, seed=1).lines[0].get_ydata()
    )
    np.testing.assert_array_equal(many, again)
    assert np.all(many <= one)  # more samples find a worse case, never a better one
    np.testing.assert_array_equal(many, P.precision_profile("posit16", mags, samples=256, seed=1))


def test_spectrum_of_an_empty_matrix_draws_no_legend(recwarn):
    ax = mp.plot_spectrum(np.zeros((0, 0)))
    assert ax.get_legend() is None
    assert not [w for w in recwarn if "legend" in str(w.message)]


def test_plot_magnitudes_does_not_call_the_deprecated_set_bad(monkeypatch):
    """Colormap.set_bad is pending deprecation on recent matplotlib; the one
    here may not warn yet, so it is made to, for a call from mtl5.plot
    itself (matplotlib's own with_extremes still calls it here; #313)."""
    import sys
    import warnings
    from pathlib import Path

    from matplotlib.colors import Colormap

    real = Colormap.set_bad

    def set_bad(self, *args, **kwargs):
        caller = Path(sys._getframe(1).f_code.co_filename)
        if caller == Path(mp.__file__):
            warnings.warn("Colormap.set_bad is pending deprecation", PendingDeprecationWarning, 2)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Colormap, "set_bad", set_bad)
    ax = mp.plot_magnitudes(np.array([[0.0, 2.0], [3.0, 0.0]]))
    cmap = ax.images[0].get_cmap()
    assert matplotlib.colors.to_hex(cmap.get_bad()) == matplotlib.colors.to_hex(mp.SURFACE)


# --- #320 --------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["fixpnt8", "posit8"])
def test_singular_values_reject_a_format_that_saturates(dtype):
    """fixpnt8 clamps 100 to 7.9375 and drew the clamped matrix's [0.079,
    0.01]; only an overflow to inf was refused."""
    plt.close("all")
    with pytest.raises(ValueError, match=rf"outside {dtype}'s range"):
        mp.plot_singular_values(
            np.diag([1e20, 1.0]) if dtype == "posit8" else np.diag([100.0, 1.0]), dtypes=(dtype,)
        )
    assert plt.get_fignums() == []


def test_singular_values_within_a_saturating_range_are_drawn():
    ax = mp.plot_singular_values(np.diag([4.0, 1.0]), dtypes=("fixpnt8",))
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [1.0, 0.25])


@pytest.mark.parametrize(
    "call",
    [
        lambda: mp.plot_singular_values(np.eye(2), unit_roundoffs=("bogus",)),
        lambda: mp.plot_magnitudes(np.array([1.0, 2.0])),
        lambda: mp.plot_magnitudes(np.ones((2, 2, 2))),
        lambda: mp.plot_pseudospectrum(np.eye(2), re=[0.0], im=[0.0, 1.0]),
        lambda: mp.plot_pseudospectrum(np.eye(2), re=[0.0, 1.0], im=[]),
    ],
    ids=["unit-roundoff", "magnitudes-1d", "magnitudes-3d", "pseudo-one-point", "pseudo-empty-im"],
)
def test_more_failed_calls_leave_no_figure(call):
    """These raised after _axes(None) had made the figure (#320)."""
    plt.close("all")
    with pytest.raises((ValueError, TypeError)):
        call()
    assert plt.get_fignums() == []


def test_pseudospectrum_with_only_re_given():
    """im is filled in around the eigenvalues; re is kept as given."""
    re = np.linspace(-3.0, 3.0, 13)
    ax = mp.plot_pseudospectrum(np.diag([1.0, -1.0]) + np.diag([0.5], 1), re=re, points=9)
    assert ax.get_xlim() == (re[0], re[-1])
    lo, hi = ax.get_ylim()
    assert lo < 0 < hi


def test_pseudospectrum_with_only_im_given():
    im = np.linspace(-2.0, 2.0, 9)
    ax = mp.plot_pseudospectrum(np.diag([3.0, -1.0]), im=im, points=11)
    assert ax.get_ylim() == (im[0], im[-1])
    lo, hi = ax.get_xlim()
    assert lo < -1.0 and hi > 3.0


def test_pseudospectrum_with_no_levels_draws_only_the_eigenvalues():
    ax = mp.plot_pseudospectrum(np.diag([1.0, -1.0]), levels=(), points=9)
    assert len(ax.collections[-1].get_offsets()) == 2  # the eigenvalue markers


def test_pseudospectrum_contours_sit_where_they_belong_on_a_non_square_grid(monkeypatch):
    """A normal A has σ_min(zI − A) = the distance to its spectrum, so the
    contour at 10**0 is the unit circle around each eigenvalue. The grid is
    not square, and A not symmetric under re <-> im, so a transposed σ_min
    would put the circles in the wrong place."""
    A = np.diag([2.0, -0.5])
    re = np.linspace(-2.0, 4.0, 241)
    im = np.linspace(-1.5, 1.5, 121)
    sets = []
    real = matplotlib.axes.Axes.contour
    monkeypatch.setattr(
        matplotlib.axes.Axes, "contour", lambda *a, **k: sets.append(real(*a, **k)) or sets[-1]
    )
    mp.plot_pseudospectrum(A, re=re, im=im, levels=(0,))
    (cs,) = sets
    # A ContourSet is a Collection from Matplotlib 3.8; 3.7, which the extras
    # allow, keeps one collection per level (local CodeRabbit review).
    paths = (
        cs.get_paths()
        if hasattr(cs, "get_paths")
        else [p for c in cs.collections for p in c.get_paths()]
    )
    z = np.concatenate([p.vertices for p in paths if len(p.vertices)])
    z = z[:, 0] + 1j * z[:, 1]
    d = np.minimum(np.abs(z - 2.0), np.abs(z + 0.5))
    assert len(z) > 100
    np.testing.assert_allclose(d, 1.0, atol=0.03)
