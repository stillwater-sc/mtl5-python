"""Tests for mtl5.plot (#166): each figure's artists hold the numbers of mtl5.properties."""

from __future__ import annotations

import numpy as np
import pytest

import mtl5
from mtl5 import properties as P

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from mtl5 import plot as mp  # noqa: E402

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
