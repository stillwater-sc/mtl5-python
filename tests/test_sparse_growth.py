"""Pivot growth and rcond of the sparse LU factorizations (#188, MTL5 #951).

``splu`` and ``klu`` report SuiteSparse's two cheap checks:

- ``rcond()``: min |u_kk| / max |u_kk| over U's diagonal (KLU: over every
  diagonal block's U), as ``klu_rcond``;
- ``rgrowth``: the reciprocal pivot growth, as ``klu_rgrowth``. For ``splu``
  it is ``rgrowth(A)``, the minimum over U's columns k of
  max |A(:, q[k])| / max |U(:, k)|, capped at 1. KLU's ``rgrowth()`` takes the
  same ratios on its row-scaled, permuted B, block by block.

Each is checked against the same formula evaluated on the factors the binding
exposes, and on the case it exists for: a refactor whose new values make a
kept pivot tiny. KLU's checked refactor, ``refactor(A, min_rgrowth=g)``
(MTL5 issue 946), raises ``mtl5.sparse.GrowthError`` on that case.
"""

from __future__ import annotations

import numpy as np
import pytest

sp = pytest.importorskip("scipy.sparse")

from test_sparse_factors import reducible, unsymmetric  # noqa: E402

import mtl5.sparse as ms  # noqa: E402
from mtl5 import properties  # noqa: E402


def colmax(M: np.ndarray) -> np.ndarray:
    return np.abs(M).max(axis=0)


def diag_ratio(U: np.ndarray) -> float:
    d = np.abs(np.diag(U))
    return d.min() / d.max()


def wilkinson(n: int) -> np.ndarray:
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1.0
    return W


class TestSparseLU:
    @pytest.mark.parametrize("ordering", ["natural", "colamd", "amd"])
    def test_rcond_is_the_pivot_ratio(self, ordering):
        A = ms.from_scipy(unsymmetric())
        F = ms.splu(A, ordering=ordering)
        assert F.rcond() == diag_ratio(ms.to_scipy(F.U).toarray())

    @pytest.mark.parametrize("ordering", ["natural", "colamd"])
    def test_rgrowth_is_the_column_ratio(self, ordering):
        S = unsymmetric()
        F = ms.splu(ms.from_scipy(S), ordering=ordering)
        U = ms.to_scipy(F.U).toarray()
        expected = min(1.0, (colmax(S.toarray())[F.col_perm] / colmax(U)).min())
        assert F.rgrowth(ms.from_scipy(S)) == expected
        assert 0.0 < expected < 1.0  # the cap does not decide this case

    def test_wilkinson_growth_is_reciprocal(self):
        # Every column of W has max 1, and U's last column reaches 2**(n-1).
        n = 20
        W = wilkinson(n)
        F = ms.splu(ms.from_scipy(sp.csr_matrix(W)), ordering="natural")
        assert F.rgrowth(ms.from_scipy(sp.csr_matrix(W))) == 2.0 ** -(n - 1)
        assert properties.growth_factor(W) == 2.0 ** (n - 1)

    def test_a_refactor_that_shrinks_a_kept_pivot(self):
        # Factored with 2 as the first pivot; the refactor keeps that pivot
        # position for values that make it 1e-12.
        A0 = ms.from_scipy(sp.csr_matrix([[2.0, 1.0], [1.0, 1.0]]))
        A1 = ms.from_scipy(sp.csr_matrix([[1e-12, 1.0], [1.0, 1.0]]))
        F = ms.splu(A0, ordering="natural")
        assert F.rgrowth(A0) == 1.0
        F.refactor(A1)
        assert F.rgrowth(A1) < 1e-11
        assert F.rcond() < 1e-11
        assert ms.splu(A1, ordering="natural").rgrowth(A1) == 1.0  # a fresh factor re-pivots

    def test_f32(self):
        A = ms.from_scipy(unsymmetric().astype(np.float32))
        F = ms.splu(A)
        assert isinstance(F.rcond(), float) and isinstance(F.rgrowth(A), float)
        assert 0.0 < F.rgrowth(A) <= 1.0

    def test_rgrowth_rejects_another_size(self):
        F = ms.splu(ms.from_scipy(unsymmetric(40)))
        with pytest.raises(ValueError, match="dimensions"):
            F.rgrowth(ms.from_scipy(unsymmetric(41)))


class TestKLU:
    @staticmethod
    def blocks(k):
        B = ms.to_scipy(k.B).toarray()
        for i in range(k.nblocks):
            blk = k.block(i)
            s0, s1 = blk["start"], blk["stop"]
            yield B[s0:s1, s0:s1], blk

    @pytest.mark.parametrize("scale", [True, False])
    def test_rcond_spans_every_block(self, scale):
        A, _ = reducible()
        k = ms.klu(A, scale=scale)
        d = np.concatenate(
            [np.abs(np.diag(ms.to_scipy(b["U"]).toarray())) for _, b in self.blocks(k)]
        )
        assert k.rcond() == d.min() / d.max()

    @pytest.mark.parametrize("scale", [True, False])
    def test_rgrowth_is_the_blockwise_column_ratio(self, scale):
        A, _ = reducible()
        k = ms.klu(A, scale=scale)
        ratios = [
            colmax(Bi)[b["col_perm"]] / colmax(ms.to_scipy(b["U"]).toarray())
            for Bi, b in self.blocks(k)
        ]
        assert k.rgrowth() == min(1.0, np.concatenate(ratios).min())

    def test_a_refactor_that_shrinks_a_kept_pivot(self):
        A0 = ms.from_scipy(sp.csr_matrix([[2.0, 1.0], [1.0, 1.0]]))
        A1 = ms.from_scipy(sp.csr_matrix([[1e-12, 1.0], [1.0, 1.0]]))
        k = ms.klu(A0, scale=False)
        assert k.rgrowth() == 1.0
        k.refactor(A1)
        assert k.rgrowth() < 1e-11
        assert ms.klu(A1, scale=False).rgrowth() == 1.0


class TestCheckedKLURefactor:
    """``klu.refactor(A, min_rgrowth=g)``, MTL5 issue 946's checked refactor."""

    A0 = [[2.0, 1.0], [1.0, 1.0]]
    A1 = [[1e-12, 1.0], [1.0, 1.0]]  # makes the kept pivot 1e-12

    @staticmethod
    def mat(rows, dtype=np.float64):
        return ms.from_scipy(sp.csr_matrix(np.asarray(rows, dtype=dtype)))

    def test_rejects_a_pivot_that_no_longer_fits(self):
        k = ms.klu(self.mat(self.A0), scale=False)
        with pytest.raises(ms.GrowthError, match="below min_rgrowth 1.000000e-08") as info:
            k.refactor(self.mat(self.A1), min_rgrowth=1e-8)
        assert isinstance(info.value, RuntimeError)
        unchecked = ms.klu(self.mat(self.A0), scale=False)
        unchecked.refactor(self.mat(self.A1))
        assert info.value.rgrowth == unchecked.rgrowth() < 1e-11

    def test_a_rejected_refactor_keeps_the_old_values(self):
        k = ms.klu(self.mat(self.A0), scale=False)
        with pytest.raises(ms.GrowthError):
            k.refactor(self.mat(self.A1), min_rgrowth=1e-8)
        assert k.rgrowth() == 1.0
        np.testing.assert_allclose(k.solve(np.array([3.0, 2.0])).to_numpy(), [1.0, 1.0])

    def test_the_spice_loop(self):
        # Catch it and factor afresh: the fresh factor re-pivots.
        k = ms.klu(self.mat(self.A0), scale=False)
        A1 = self.mat(self.A1)
        try:
            k.refactor(A1, min_rgrowth=1e-8)
        except ms.GrowthError:
            k = ms.klu(A1, scale=False)
        assert k.rgrowth() == 1.0
        x = k.solve(np.array([1.0, 2.0])).to_numpy()
        np.testing.assert_allclose(np.asarray(self.A1) @ x, [1.0, 2.0], rtol=1e-12)

    def test_accepts_a_refactor_that_fits(self):
        A, _ = reducible()
        k = ms.klu(A)
        A2 = A.copy()
        A2.data = A2.data * np.random.default_rng(4).uniform(0.9, 1.1, A2.nnz)
        k.refactor(ms.from_scipy(A2), min_rgrowth=1e-8)  # no raise
        b = np.ones(A.shape[0])
        assert np.abs(A2 @ k.solve(b).to_numpy() - b).max() < 1e-10

    def test_the_default_checks_nothing(self):
        k = ms.klu(self.mat(self.A0), scale=False)
        k.refactor(self.mat(self.A1))
        k.refactor(self.mat(self.A0), min_rgrowth=0.0)
        k.refactor(self.mat(self.A1), min_rgrowth=0.0)
        assert k.rgrowth() < 1e-11

    def test_nan_values_are_rejected(self):
        k = ms.klu(self.mat(self.A0), scale=False)
        with pytest.raises(ms.GrowthError) as info:
            k.refactor(self.mat([[np.nan, 1.0], [1.0, 1.0]]), min_rgrowth=1e-8)
        assert np.isnan(info.value.rgrowth)
        assert k.rgrowth() == 1.0

    def test_a_zero_pivot_is_not_a_growth_error(self):
        k = ms.klu(self.mat(self.A0), scale=False)
        # A0's pattern, with the kept pivot stored as an explicit 0.0:
        # sp.csr_matrix from a dense array would drop it.
        zero = sp.csr_matrix(([0.0, 1.0, 1.0, 1.0], [0, 1, 0, 1], [0, 2, 4]), shape=(2, 2))
        assert zero.nnz == 4
        with pytest.raises(RuntimeError, match="zero pivot") as info:
            k.refactor(ms.from_scipy(zero), min_rgrowth=1e-8)
        assert not isinstance(info.value, ms.GrowthError)

    def test_f32(self):
        k = ms.klu(self.mat(self.A0, np.float32), scale=False)
        with pytest.raises(ms.GrowthError) as info:
            k.refactor(self.mat([[1e-6, 1.0], [1.0, 1.0]], np.float32), min_rgrowth=1e-4)
        assert info.value.rgrowth == pytest.approx(1e-6, rel=1e-3)

    def test_f32_rounds_the_threshold_up(self):
        # 1.00000001 is 1.0 in float32, which a growth of exactly 1 passes.
        k = ms.klu(self.mat(self.A0, np.float32), scale=False)
        assert k.rgrowth() == 1.0
        with pytest.raises(ms.GrowthError):
            k.refactor(self.mat(self.A0, np.float32), min_rgrowth=1.00000001)
        # 1e-50 is 0 in float32, which would check nothing and accept NaN.
        with pytest.raises(ms.GrowthError):
            k.refactor(self.mat([[np.nan, 1.0], [1.0, 1.0]], np.float32), min_rgrowth=1e-50)
        assert k.rgrowth() == 1.0

    @pytest.mark.parametrize("bad", [-1e-8, float("nan")])
    def test_rejects_a_bad_threshold(self, bad):
        k = ms.klu(self.mat(self.A0), scale=False)
        with pytest.raises(ValueError, match="min_rgrowth must be >= 0"):
            k.refactor(self.mat(self.A1), min_rgrowth=bad)
        assert k.rgrowth() == 1.0
