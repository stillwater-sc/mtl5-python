"""PyTorch and JAX arrays take the same routes as NumPy ones (#312).

#303 routed narrow integers, float16 and strided arrays for dot and norm, and
refused a b of another dtype in a factor's solve, but for np.ndarray only: a
torch float64 b for a float32 factor was still converted silently, and a torch
int16 dot gave nanobind's overload dump. CPU arrays of those frameworks are now
taken through NumPy, zero-copy.
"""

from __future__ import annotations

import numpy as np
import pytest

import mtl5


@pytest.fixture(params=["torch", "jax"])
def framework(request):
    if request.param == "torch":
        torch = pytest.importorskip("torch")

        def make(a):
            return torch.from_numpy(np.ascontiguousarray(a))

        def strided(a):
            return torch.from_numpy(np.ascontiguousarray(a))[::2]

        yield make, strided
        return
    jnp = pytest.importorskip("jax.numpy")
    jax = pytest.importorskip("jax")
    # Set for these tests only: left on, it leaked into any later JAX test.
    was = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)

    def make_jax(a):
        return jnp.asarray(a)

    yield make_jax, None
    jax.config.update("jax_enable_x64", was)


class TestDotAndNorm:
    @pytest.mark.parametrize("dt", [np.int8, np.int16, np.uint8, np.int32, np.int64])
    def test_integers_widen_exactly(self, framework, dt):
        make, _ = framework
        top = int(np.iinfo(dt).max) if np.dtype(dt).itemsize <= 2 else 2**20 + 1
        x = np.array([top, top, 1], dt)
        exact = 2 * top**2 + 1
        assert mtl5.dot(make(x), make(x)) == float(exact)
        assert mtl5.norm(make(x)) == pytest.approx(np.sqrt(float(exact)), rel=1e-15)

    def test_float16(self, framework):
        make, _ = framework
        x = np.array([0.5, 3.0], np.float16)
        assert mtl5.dot(make(x), make(x)) == 9.25

    def test_a_strided_tensor(self, framework):
        _, strided = framework
        if strided is None:
            pytest.skip("JAX arrays are not strided views")
        x = np.full(21, 32767, np.int16)
        x[-1] = 1
        t = strided(x)  # ten 32767s and a 1
        assert mtl5.dot(t, t) == float(10 * 32767**2 + 1)

    def test_by_keyword(self, framework):
        """A tensor passed by keyword takes the NumPy route too (#319: only
        positional arguments were tested)."""
        make, _ = framework
        x = np.array([3, 4], np.int16)
        assert mtl5.dot(a=make(x), b=make(x)) == 25.0
        assert mtl5.norm(x=make(x)) == 5.0

    def test_floats_match_numpy(self, framework):
        make, _ = framework
        x = np.random.default_rng(0).standard_normal(50)
        assert mtl5.dot(make(x), make(x)) == pytest.approx(float(x @ x), rel=1e-14)


class TestFactorSolve:
    @pytest.mark.parametrize("factor", [mtl5.lu, mtl5.cholesky])
    def test_another_dtype_is_refused(self, framework, factor):
        make, _ = framework
        f = factor(np.eye(3, dtype=np.float32))
        with pytest.raises(TypeError, match="b must be float32"):
            f.solve(make(np.array([1 + 1e-12, 2, 3])))

    @pytest.mark.parametrize("factor", [mtl5.lu, mtl5.cholesky])
    def test_its_own_dtype_solves(self, framework, factor):
        make, _ = framework
        f = factor(np.eye(3) * 2)
        np.testing.assert_allclose(f.solve(make(np.array([2.0, 4, 6]))).to_numpy(), [1, 2, 3])

    def test_qr_solve(self, framework):
        make, _ = framework
        f = mtl5.qr(np.eye(3) * 2)
        np.testing.assert_allclose(f.solve(make(np.array([2.0, 4, 6]))).to_numpy(), [1, 2, 3])


def test_a_tensor_that_requires_grad_is_left_to_the_binding():
    """NumPy cannot import it through DLPack; it is passed on as it is, and the
    binding takes it, as before."""
    torch = pytest.importorskip("torch")
    t = torch.ones(3, dtype=torch.float64, requires_grad=True)
    assert mtl5.dot(t, t) == 3.0
