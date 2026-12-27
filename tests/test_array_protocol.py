"""np.asarray() on the dense containers (#17).

What has to hold is the difference between the two kinds of container: a
native one hands NumPy a view of its own storage, a Universal one a float64
copy, and asking the second for no copy is an error rather than a silent copy.

The ``copy=False`` tests call ``__array__`` directly: ``np.asarray`` gained
``copy=`` only in NumPy 2.0, and the package supports NumPy 1.24.
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5

X = np.arange(1.0, 7.0).reshape(2, 3)

NATIVE = [
    np.float32,
    np.float64,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint32,
    np.complex64,
    np.complex128,
]
UNIVERSAL = list(mtl5._UNIVERSAL_DTYPES)
WIDE = ["dd_cascade", "td_cascade", "qd_cascade", "posit64"]


class TestNative:
    @pytest.mark.parametrize("dt", NATIVE)
    def test_matrix_is_a_view_of_the_borrowed_array(self, dt):
        X_ = X.astype(dt)
        a = np.asarray(mtl5.matrix(X_))
        assert a.dtype == dt and a.shape == X.shape
        assert np.shares_memory(a, X_)

    @pytest.mark.parametrize("dt", NATIVE)
    def test_vector_is_a_view_of_the_borrowed_array(self, dt):
        x = X[0].astype(dt)
        a = np.asarray(mtl5.vector(x))
        assert a.dtype == dt
        assert np.shares_memory(a, x)

    def test_owning_matrix_converts(self):
        """A container that owns its storage, here a product, converts too."""
        C = mtl5.matrix(X) @ mtl5.matrix(X.T.copy())
        np.testing.assert_allclose(np.asarray(C), X @ X.T)

    def test_writes_through_the_view_reach_the_container(self):
        M = mtl5.matrix_copy(X)
        np.asarray(M)[0, 0] = -1.0
        assert M[0, 0] == -1.0

    def test_copy_true_detaches(self):
        X_ = X.copy()
        a = np.array(mtl5.matrix(X_), copy=True)
        assert not np.shares_memory(a, X_)

    def test_copy_false_is_honoured(self):
        X_ = X.copy()
        assert np.shares_memory(mtl5.matrix(X_).__array__(copy=False), X_)

    def test_dtype_request_converts(self):
        a = np.asarray(mtl5.matrix(X), dtype=np.float32)
        assert a.dtype == np.float32
        np.testing.assert_array_equal(a, X.astype(np.float32))

    def test_dtype_request_without_copy_raises(self):
        with pytest.raises(ValueError, match="needs a copy"):
            mtl5.matrix(X).__array__(np.float32, copy=False)


class TestUniversal:
    @pytest.mark.parametrize("name", UNIVERSAL)
    def test_matrix_converts_to_float64(self, name):
        P = mtl5.convert(X, name)
        a = np.asarray(P)
        assert a.dtype == np.float64 and a.shape == X.shape
        np.testing.assert_array_equal(a, P.to_numpy())

    def test_vector_converts_to_float64(self):
        p = mtl5.convert(X[0].copy(), "posit16")
        np.testing.assert_array_equal(np.asarray(p), p.to_numpy())

    def test_copy_false_raises(self):
        with pytest.raises(ValueError, match="to_universal"):
            mtl5.convert(X, "posit16").__array__(copy=False)

    def test_dtype_request(self):
        assert np.asarray(mtl5.convert(X, "posit16"), dtype=np.float32).dtype == np.float32


def test_every_dense_class_has_the_protocol():
    """Each class answers np.asarray, with the kind of answer its storage
    allows: a view of the same dtype, or a float64 copy (#302: this checked
    only hasattr)."""
    names = [n for n in dir(mtl5._core) if n.startswith(("DenseVector_", "DenseMatrix_"))]
    assert names
    for n in names:
        cls = getattr(mtl5._core, n)
        sfx = n.split("_", 1)[1]
        native = next((dt for dt in NATIVE if mtl5.vector(np.zeros(1, dt)).dtype == sfx), None)
        if native is not None:
            x = np.ones((2, 2) if n.startswith("DenseMatrix") else 2, native)
            c = (mtl5.matrix if x.ndim == 2 else mtl5.vector)(x)
            assert type(c) is cls
            a = np.asarray(c)
            assert a.dtype == native and np.shares_memory(a, x)
        else:
            x = np.ones((2, 2)) if n.startswith("DenseMatrix") else np.ones(2)
            c = mtl5.convert(x, sfx)
            assert type(c) is cls
            a = np.asarray(c)
            assert a.dtype == np.float64
            np.testing.assert_array_equal(a, x)


class TestGaps302:
    @pytest.mark.parametrize("name", UNIVERSAL)
    def test_copy_true_on_universal(self, name):
        P = mtl5.convert(X, name)
        a = np.array(P, copy=True)
        b = np.array(P, copy=True)
        a[0, 0] = 99.0
        assert b[0, 0] != 99.0 and P[0, 0] != 99.0

    @pytest.mark.parametrize("dt", NATIVE)
    def test_empty_native(self, dt):
        for shape in ((0,), (0, 3), (3, 0)):
            x = np.zeros(shape, dt)
            c = (mtl5.matrix if x.ndim == 2 else mtl5.vector)(x)
            a = np.asarray(c)
            assert a.shape == shape and a.dtype == dt

    @pytest.mark.parametrize("name", UNIVERSAL)
    def test_empty_universal(self, name):
        for shape in ((0,), (0, 3), (3, 0)):
            a = np.asarray(mtl5.convert(np.zeros(shape), name))
            assert a.shape == shape and a.dtype == np.float64

    def test_a_read_only_borrowed_array(self):
        """matrix_copy/vector_copy of a read-only array own their storage, so
        np.asarray gives a writable array that does not reach the original."""
        r = X.copy()
        r.flags.writeable = False
        a = np.asarray(mtl5.matrix_copy(r))
        assert a.flags.writeable and not np.shares_memory(a, r)
        a[0, 0] = -5.0
        assert r[0, 0] == X[0, 0]
        with pytest.raises(TypeError, match="read-only"):
            mtl5.matrix(r)

    @pytest.mark.parametrize("name", WIDE)
    def test_wide_types_lose_digits_under_asarray_and_say_so(self, name):
        """np.asarray of a cascade gives float64: documented, and to_universal
        is the bit-exact way (#302)."""
        third = mtl5.generators.hilbert(3, dtype=name)  # entries evaluated in the type
        a = np.asarray(third)
        assert a.dtype == np.float64 and a[0, 2] == 1 / 3  # rounded to float64
        for doc in (type(third).__doc__, type(third).to_numpy.__doc__):
            assert "to_universal" in doc and "53 bits" in doc

    @pytest.mark.parametrize("name", ["posit32", "fp16", "lns16"])
    def test_narrow_types_do_not_claim_a_loss(self, name):
        doc = type(mtl5.convert(X, name)).__doc__
        assert "to_universal" in doc and "53 bits" not in doc


def test_sparse_does_not_densify():
    """np.asarray on a sparse matrix would densify it without saying so."""
    sp = pytest.importorskip("scipy.sparse")
    import mtl5.sparse as msp

    S = msp.from_scipy(sp.random(5, 4, density=0.4, format="csr", random_state=0))
    assert not hasattr(S, "__array__")
