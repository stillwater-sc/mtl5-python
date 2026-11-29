"""Transposed solves and the condition estimate of splu and klu (MTL5 issue 946).

- ``solve_transpose(b)`` solves ``A^T x = b`` with the stored factors. For KLU,
  B^T is block lower triangular and the row scaling is undone.
- ``condest(A)`` estimates the 1-norm condition number
  ``||A||_1 ||inv(A)||_1``, as SuiteSparse's ``klu_condest``: Hager's method
  with Higham's refinements. It is a lower bound, exact or within a factor of
  3 in practice.

Each is checked against NumPy on the dense matrix, which is exact enough at
these sizes.
"""

from __future__ import annotations

import numpy as np
import pytest

sp = pytest.importorskip("scipy.sparse")

from test_sparse_factors import reducible, unsymmetric  # noqa: E402

import mtl5.sparse as ms  # noqa: E402


def kappa1(S) -> float:
    D = S.toarray().astype(np.float64)
    return np.linalg.norm(D, 1) * np.linalg.norm(np.linalg.inv(D), 1)


def laplacian_1d(n: int):
    return sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)).tocsr()


def factor(kind: str, S, **kw):
    A = ms.from_scipy(S)
    return (ms.splu(A, **kw) if kind == "splu" else ms.klu(A, **kw)), A


KINDS = ["splu", "klu"]


class TestSolveTranspose:
    @pytest.mark.parametrize("ordering", ["natural", "colamd", "amd"])
    def test_splu(self, ordering):
        S = unsymmetric()
        F = ms.splu(ms.from_scipy(S), ordering=ordering)
        b = np.random.default_rng(1).standard_normal(S.shape[0])
        x = F.solve_transpose(b).to_numpy()
        assert np.abs(S.T @ x - b).max() < 1e-12
        # Not the solve with A: the matrix is unsymmetric.
        assert np.abs(F.solve(b).to_numpy() - x).max() > 1e-3

    @pytest.mark.parametrize("scale", [True, False])
    def test_klu_spans_the_blocks(self, scale):
        S, nblocks = reducible()
        k = ms.klu(ms.from_scipy(S), scale=scale)
        assert k.nblocks == nblocks > 1  # the coupling between blocks is exercised
        b = np.random.default_rng(2).standard_normal(S.shape[0])
        x = k.solve_transpose(b).to_numpy()
        np.testing.assert_allclose(S.T @ x, b, atol=1e-10)
        np.testing.assert_allclose(x, np.linalg.solve(S.toarray().T, b), rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize("kind", KINDS)
    def test_f32(self, kind):
        S = unsymmetric().astype(np.float32)
        F, _ = factor(kind, S)
        b = np.ones(S.shape[0])
        x = F.solve_transpose(b)
        assert x.dtype == "f32"
        assert np.abs(S.T.astype(np.float64) @ x.to_numpy() - b).max() < 1e-3

    @pytest.mark.parametrize("kind", KINDS)
    def test_after_refactor(self, kind):
        S = unsymmetric()
        F, _ = factor(kind, S)
        S2 = S.copy()
        S2.data = S2.data * np.random.default_rng(3).uniform(0.5, 1.5, S2.nnz)
        F.refactor(ms.from_scipy(S2))
        b = np.ones(S.shape[0])
        assert np.abs(S2.T @ F.solve_transpose(b).to_numpy() - b).max() < 1e-10

    @pytest.mark.parametrize("kind", KINDS)
    def test_rejects_another_length(self, kind):
        F, _ = factor(kind, unsymmetric(40))
        with pytest.raises(ValueError, match="solve_transpose: RHS length 41"):
            F.solve_transpose(np.ones(41))


class TestCondest:
    @pytest.mark.parametrize("kind", KINDS)
    def test_exact_on_the_1d_laplacian(self, kind):
        # MTL5's own check: order 200, kappa_1 = 2.0e4.
        S = laplacian_1d(200)
        F, A = factor(kind, S)
        assert F.condest(A) == pytest.approx(kappa1(S), rel=1e-12)
        assert F.condest(A) == pytest.approx(20200.0, rel=1e-12)

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_lower_bound_within_3(self, kind, seed):
        S = unsymmetric(seed=seed)
        F, A = factor(kind, S)
        est, exact = F.condest(A), kappa1(S)
        assert exact / 3 <= est <= exact * (1 + 1e-10)

    @pytest.mark.parametrize("scale", [True, False])
    def test_klu_takes_the_unscaled_matrix(self, scale):
        S, _ = reducible()
        k = ms.klu(ms.from_scipy(S), scale=scale)
        est, exact = k.condest(ms.from_scipy(S)), kappa1(S)
        assert exact / 3 <= est <= exact * (1 + 1e-10)

    @pytest.mark.parametrize("kind", KINDS)
    def test_scale_invariant(self, kind):
        # Range-safe: the probes are scaled to A, so a matrix of 1e-200 entries
        # has the condition number of its unscaled twin, not an overflow.
        S = laplacian_1d(50)
        F, A = factor(kind, S)
        tiny = S * 1e-200
        Ft, At = factor(kind, tiny)
        assert Ft.condest(At) == pytest.approx(F.condest(A), rel=1e-12)

    @pytest.mark.parametrize("kind", KINDS)
    def test_after_refactor(self, kind):
        S = laplacian_1d(100)
        F, _ = factor(kind, S)
        S2 = S.copy()
        S2.setdiag(np.linspace(2.0, 40.0, 100))  # the same pattern, better conditioned
        A2 = ms.from_scipy(S2)
        F.refactor(A2)
        assert F.condest(A2) == pytest.approx(kappa1(S2), rel=1e-10)
        assert F.condest(A2) < kappa1(S) / 10

    def test_flags_what_rcond_cannot(self):
        # The diagnostics guide's caveat: rcond() is not a condition number.
        # A matrix with equal pivots can be badly conditioned.
        n = 30
        S = sp.csr_matrix(np.eye(n) + np.diag(np.full(n - 1, -2.0), 1))
        F, A = factor("splu", S, ordering="natural")
        assert F.rcond() == 1.0
        assert F.condest(A) == pytest.approx(kappa1(S), rel=1e-10)
        assert F.condest(A) > 1e8

    @pytest.mark.parametrize("kind", KINDS)
    def test_f32(self, kind):
        S = laplacian_1d(50).astype(np.float32)
        F, A = factor(kind, S)
        c = F.condest(A)
        assert isinstance(c, float)
        assert c == pytest.approx(kappa1(S), rel=1e-4)

    @pytest.mark.parametrize("kind", KINDS)
    def test_rejects_another_size(self, kind):
        F, _ = factor(kind, unsymmetric(40))
        with pytest.raises(ValueError, match="dimensions"):
            F.condest(ms.from_scipy(unsymmetric(41)))
