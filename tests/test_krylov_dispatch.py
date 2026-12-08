"""Krylov solver / preconditioner dispatch.

Ten solvers and eight preconditioners compose freely, because the
preconditioner is type-erased rather than being a template parameter of each
solver. The alternative — instantiating the cross product — would be 160 copies
of a full iterative solver.

Two classes here carry most of the weight:

  * `TestEveryPairingConverges` walks the grid against a known solution. A
    solver that returns `info = 0` and the wrong vector is the failure this
    whole file exists to catch, so every case checks the answer, not the status.
  * `TestBicgQmrNeedAnExactAdjoint` pins the one guard. Those two are the only
    solvers that apply M⁻ᴴ. Every preconditioner computes a real adjoint except
    SSOR, whose adjoint is its forward solve — exact when A is symmetric, wrong
    otherwise. `TestAdjointIdentity` checks the adjoints themselves.
"""

from __future__ import annotations

import numpy as np
import pytest

sp = pytest.importorskip("scipy.sparse")
import mtl5.sparse as ms  # noqa: E402

# Non-symmetric solvers, and the ones needing symmetry.
SYMMETRIC_SOLVERS = ["cg", "minres"]
GENERAL_SOLVERS = ["bicgstab", "bicgstab_ell", "cgs", "gmres", "idr_s", "tfqmr"]
ADJOINT_SOLVERS = ["bicg", "qmr"]  # apply M^T
ALWAYS_SYMMETRIC_PC = ["identity", "diagonal", "ic0", "ildl"]
A_DEPENDENT_PC = ["ilu0", "ssor", "ilut"]
# Non-symmetric for a non-symmetric A, but with a real M^-H (#107).
EXACT_ADJOINT_PC = ["ilu0", "ilut", "block_diagonal"]


def laplacian(k=10, nonsym=False):
    """2-D Laplacian; `nonsym` skews the forward couplings so A != A^T."""
    n = k * k
    A = sp.lil_matrix((n, n))
    for i in range(k):
        for j in range(k):
            r = i * k + j
            A[r, r] = 4.0
            if i:
                A[r, r - k] = -1.0
            if i + 1 < k:
                A[r, r + k] = -0.5 if nonsym else -1.0
            if j:
                A[r, r - 1] = -1.0
            if j + 1 < k:
                A[r, r + 1] = -0.5 if nonsym else -1.0
    return A.tocsr()


def system(nonsym=False, k=10):
    A = laplacian(k, nonsym)
    rng = np.random.default_rng(0)
    x_true = rng.standard_normal(A.shape[0])
    return A, x_true, A @ x_true


def make_pc(name, A):
    if name == "block_diagonal":
        return ms.block_diagonal(A, 4)
    return getattr(ms, name)(A)


class TestEveryPairingConverges:
    """The grid. Each case asserts the answer, not just `info == 0`."""

    @pytest.mark.parametrize("solver", SYMMETRIC_SOLVERS)
    @pytest.mark.parametrize("pc", ALWAYS_SYMMETRIC_PC + A_DEPENDENT_PC)
    def test_symmetric_system(self, solver, pc):
        A, x_true, b = system()
        x, info = getattr(ms, solver)(A, b, M=make_pc(pc, A), rtol=1e-12, maxiter=5000)
        assert info == 0, f"{solver}+{pc} did not converge"
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("solver", GENERAL_SOLVERS)
    @pytest.mark.parametrize("pc", A_DEPENDENT_PC)
    def test_non_symmetric_system(self, solver, pc):
        A, x_true, b = system(nonsym=True)
        x, info = getattr(ms, solver)(A, b, M=make_pc(pc, A), rtol=1e-12, maxiter=5000)
        assert info == 0, f"{solver}+{pc} did not converge"
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("solver", GENERAL_SOLVERS)
    @pytest.mark.parametrize("pc", ALWAYS_SYMMETRIC_PC[:2])
    def test_non_symmetric_system_weak_preconditioners(self, solver, pc):
        """tfqmr included: it stagnated here unpreconditioned and with a
        diagonal preconditioner until MTL5 5.24.0 restored its u recurrence
        (MTL5 #731)."""
        A, x_true, b = system(nonsym=True)
        x, info = getattr(ms, solver)(A, b, M=make_pc(pc, A), rtol=1e-12, maxiter=5000)
        assert info == 0, f"{solver}+{pc} did not converge"
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    def test_block_diagonal(self):
        A, x_true, b = system()
        x, info = ms.cg(A, b, M=ms.block_diagonal(A, 4), rtol=1e-12)
        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    def test_a_preconditioner_actually_helps(self):
        """If ILU(0) did not reduce the iteration count, the preconditioner
        would not be reaching the solver at all."""
        A, _, b = system(k=14)
        _, _, plain = ms.cg(A, b, rtol=1e-12, maxiter=5000, full_output=True)
        _, _, precond = ms.cg(A, b, M=ms.ilu0(A), rtol=1e-12, maxiter=5000, full_output=True)
        assert precond.iterations < plain.iterations, (precond, plain)


class TestBicgQmrNeedAnExactAdjoint:
    """bicg and qmr apply M^-H. Every preconditioner here has an exact adjoint
    except SSOR of a non-symmetric A, whose adjoint_solve is its forward solve,
    so that one pairing is refused rather than allowed to break down (#107)."""

    @pytest.mark.parametrize("solver", ADJOINT_SOLVERS)
    @pytest.mark.parametrize("pc", ALWAYS_SYMMETRIC_PC[:2])
    def test_symmetric_preconditioners_are_allowed(self, solver, pc):
        A, x_true, b = system(nonsym=True)
        x, info = getattr(ms, solver)(A, b, M=make_pc(pc, A), rtol=1e-12, maxiter=5000)
        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("solver", ADJOINT_SOLVERS)
    @pytest.mark.parametrize("pc", EXACT_ADJOINT_PC)
    def test_non_symmetric_preconditioners_with_a_real_adjoint_converge(self, solver, pc):
        """Refused before #107, although MTL5 computes their adjoints exactly."""
        A, x_true, b = system(nonsym=True)
        M = make_pc(pc, A)
        assert not M.is_symmetric
        assert M.has_exact_adjoint
        x, info = getattr(ms, solver)(A, b, M=M, rtol=1e-12, maxiter=5000)
        assert info == 0, f"{solver}+{pc} did not converge"
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("solver", ADJOINT_SOLVERS)
    def test_ssor_is_refused_on_a_non_symmetric_matrix(self, solver):
        A, _, b = system(nonsym=True)
        with pytest.raises(ValueError, match="exact adjoint"):
            getattr(ms, solver)(A, b, M=ms.ssor(A))

    @pytest.mark.parametrize("solver", ADJOINT_SOLVERS)
    @pytest.mark.parametrize("pc", A_DEPENDENT_PC + ["block_diagonal"])
    def test_every_kind_is_allowed_when_a_is_symmetric(self, solver, pc):
        """The guard is on the preconditioner built from this A, not on its
        kind: SSOR of a symmetric matrix is symmetric, and works."""
        A, x_true, b = system(nonsym=False)
        M = make_pc(pc, A)
        assert M.has_exact_adjoint
        x, info = getattr(ms, solver)(A, b, M=M, rtol=1e-12, maxiter=5000)
        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    def test_the_message_names_a_way_forward(self):
        A, _, b = system(nonsym=True)
        with pytest.raises(ValueError, match="bicgstab"):
            ms.bicg(A, b, M=ms.ssor(A))


class TestAdjointIdentity:
    """<M^-1 b, c> == <b, M^-H c>, through the bindings. A preconditioner whose
    adjoint_solve were its forward solve fails this on a non-symmetric A — which
    is what SSOR does, and what the others did before MTL5 fixed them."""

    @staticmethod
    def _gap(M, n, seed=1):
        rng = np.random.default_rng(seed)
        b, c = rng.standard_normal(n), rng.standard_normal(n)
        lhs = np.dot(M.solve(b).to_numpy(), c)
        rhs = np.dot(b, M.adjoint_solve(c).to_numpy())
        return abs(lhs - rhs) / max(abs(lhs), abs(rhs))

    @pytest.mark.parametrize("pc", ALWAYS_SYMMETRIC_PC + EXACT_ADJOINT_PC)
    def test_exact_adjoints_satisfy_it_on_a_non_symmetric_matrix(self, pc):
        A = laplacian(nonsym=True)
        M = make_pc(pc, A)
        assert M.has_exact_adjoint
        assert self._gap(M, A.shape[0]) < 1e-12

    def test_ssor_fails_it_on_a_non_symmetric_matrix(self):
        """What has_exact_adjoint = False means, measured."""
        A = laplacian(nonsym=True)
        M = ms.ssor(A)
        assert not M.has_exact_adjoint
        assert self._gap(M, A.shape[0]) > 1e-3

    def test_ssor_satisfies_it_on_a_symmetric_matrix(self):
        A = laplacian(nonsym=False)
        M = ms.ssor(A)
        assert M.has_exact_adjoint
        assert self._gap(M, A.shape[0]) < 1e-12

    def test_adjoint_solve_takes_a_vector_view(self):
        """solve returns a VectorView, so its result must feed adjoint_solve."""
        A = laplacian(nonsym=True)
        M = ms.ilu0(A)
        b = np.random.default_rng(2).standard_normal(A.shape[0])
        y = M.solve(b)
        np.testing.assert_array_equal(
            M.adjoint_solve(y).to_numpy(), M.adjoint_solve(y.to_numpy()).to_numpy()
        )

    def test_adjoint_solve_checks_the_dimension(self):
        M = ms.ilu0(laplacian(4))
        with pytest.raises(ValueError, match="dimension"):
            M.adjoint_solve(np.ones(3))


class TestSolverDocstrings:
    @pytest.mark.parametrize("solver", SYMMETRIC_SOLVERS + GENERAL_SOLVERS + ADJOINT_SOLVERS)
    def test_help_shows_the_docstring(self, solver):
        """Each solver's own text and the shared Parameters section reach
        __doc__, which help() and inspect read."""
        doc = getattr(ms, solver).__doc__
        assert doc and "Parameters" in doc

    @pytest.mark.parametrize("solver", ADJOINT_SOLVERS)
    def test_adjoint_solvers_document_the_requirement(self, solver):
        assert "exact adjoint" in " ".join(getattr(ms, solver).__doc__.split())


class TestSymmetryDetection:
    @pytest.mark.parametrize("pc", ALWAYS_SYMMETRIC_PC)
    def test_structurally_symmetric_kinds(self, pc):
        """These are symmetric whatever A is."""
        A = laplacian(6, nonsym=True)
        assert make_pc(pc, A).is_symmetric

    @pytest.mark.parametrize("pc", A_DEPENDENT_PC)
    def test_a_dependent_kinds_follow_the_matrix(self, pc):
        assert make_pc(pc, laplacian(6, nonsym=False)).is_symmetric
        assert not make_pc(pc, laplacian(6, nonsym=True)).is_symmetric

    @pytest.mark.parametrize("pc", ALWAYS_SYMMETRIC_PC + EXACT_ADJOINT_PC)
    def test_exact_adjoint_whatever_the_matrix(self, pc):
        assert make_pc(pc, laplacian(6, nonsym=True)).has_exact_adjoint

    def test_ssor_adjoint_follows_the_matrix(self):
        assert ms.ssor(laplacian(6, nonsym=False)).has_exact_adjoint
        assert not ms.ssor(laplacian(6, nonsym=True)).has_exact_adjoint

    def test_kind_and_n_are_reported(self):
        A = laplacian(6)
        M = ms.ilu0(A)
        assert M.kind == "ilu0"
        assert M.n == 36
        assert "ILU0_f64" in repr(M)


class TestPreconditionerFactories:
    @pytest.mark.parametrize("pc", ALWAYS_SYMMETRIC_PC + A_DEPENDENT_PC)
    def test_each_applies(self, pc):
        A = laplacian(6)
        M = make_pc(pc, A)
        r = np.ones(A.shape[0])
        out = M.solve(r).to_numpy()
        assert out.shape == r.shape
        assert np.all(np.isfinite(out))

    def test_float32(self):
        A = laplacian(6).astype(np.float32)
        assert "f32" in repr(ms.ilu0(A))

    def test_ssor_omega_is_validated(self):
        A = laplacian(6)
        with pytest.raises(ValueError, match="omega"):
            ms.ssor(A, omega=2.5)

    def test_block_size_is_validated(self):
        A = laplacian(6)
        with pytest.raises(ValueError, match="block_size"):
            ms.block_diagonal(A, 0)

    def test_ilut_parameters_change_the_factor(self):
        A = laplacian(8)
        loose = ms.ilut(A, fill=1, tau=1e-1)
        tight = ms.ilut(A, fill=40, tau=1e-12)
        r = np.ones(A.shape[0])
        assert not np.allclose(loose.solve(r).to_numpy(), tight.solve(r).to_numpy())


class TestSolverSurface:
    def test_solvers_and_preconditioners_are_listed(self):
        assert len(ms.solvers()) == 10
        assert len(ms.preconditioners()) == 8
        for name in ms.solvers():
            assert hasattr(ms, name), f"{name} not exposed"
            assert name in ms.__all__

    def test_iterative_solve_dispatches_by_name(self):
        A, x_true, b = system(nonsym=True)
        for name in GENERAL_SOLVERS:  # all converge with a real preconditioner
            x, info = ms.iterative_solve(A, b, solver=name, M=ms.ilu0(A), rtol=1e-12)
            assert info == 0
            np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    def test_unknown_solver(self):
        A, _, b = system()
        with pytest.raises(ValueError, match="unknown solver"):
            ms.iterative_solve(A, b, solver="jacobi")

    def test_m_defaults_to_identity(self):
        A, x_true, b = system()
        x, info = ms.cg(A, b, rtol=1e-12)
        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    def test_a_non_preconditioner_m_is_refused(self):
        A, _, b = system()
        with pytest.raises(TypeError, match="mtl5.sparse preconditioner"):
            ms.cg(A, b, M="ilu0")

    def test_solver_specific_parameters(self):
        A, x_true, b = system(nonsym=True)
        for kwargs in ({"restart": 10}, {"restart": 50}):
            x, info = ms.gmres(A, b, M=ms.ilu0(A), rtol=1e-12, **kwargs)
            assert info == 0
            np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)
        for ell in (1, 2, 4):
            x, info = ms.bicgstab_ell(A, b, M=ms.ilu0(A), rtol=1e-12, ell=ell)
            np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)
        for s in (1, 4, 8):
            x, info = ms.idr_s(A, b, M=ms.ilu0(A), rtol=1e-12, s=s)
            np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    def test_size_mismatch_is_refused(self):
        A, _, b = system()
        with pytest.raises(ValueError, match="does not match"):
            ms.cg(A, b, M=ms.ilu0(laplacian(4)))

    def test_device_still_reserved(self):
        A, _, b = system()
        with pytest.raises(NotImplementedError):
            ms.cg(A, b, device="kpu")


class TestBackwardCompatibility:
    """cg/gmres/bicgstab predate this and must keep working unchanged."""

    @pytest.mark.parametrize("solver", ["cg", "gmres", "bicgstab"])
    def test_positional_call_without_m(self, solver):
        A, x_true, b = system()
        x, info = getattr(ms, solver)(A, b)
        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-6)

    def test_scipy_matrix_input(self):
        A, x_true, b = system()
        x, info = ms.cg(sp.csr_matrix(A), b, M=ms.ilu0(A), rtol=1e-12)
        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-6, atol=1e-8)

    def test_preconditioners_still_refine(self):
        """mtl5.mixed.iterative_refine drives a factorization through
        .factor().solve(); ILU(0) and IC(0) moved into the new hierarchy, so
        this checks the overloads followed them."""
        import mtl5

        A, _, b = system()
        for M in (ms.ilu0(A), ms.ic0(A)):
            x, info = mtl5.mixed.iterative_refine(ms.from_scipy(A), M, b, max_iter=30)
            assert x.shape == b.shape
            assert "iters" in info


def laplacian_1d(n, dtype):
    off = -np.ones(n - 1)
    return sp.diags([off, 2.0 * np.ones(n), off], [-1, 0, 1], format="csr").astype(dtype)


ALL_SOLVERS = SYMMETRIC_SOLVERS + GENERAL_SOLVERS + ADJOINT_SOLVERS


class TestDefaultRtolFollowsTheDtype:
    """#223: rtol defaulted to 1e-10 for float32 too, below what float32 can
    reach, so most solvers ran to maxiter and reported info=1 on a system
    they had solved (gmres: 1000 iterations, relative residual 2.1e-5)."""

    def test_the_defaults(self):
        assert ms.default_rtol(np.float64) == 1e-10
        assert ms.default_rtol("f64") == 1e-10
        assert ms.default_rtol(np.float32) == pytest.approx(np.sqrt(np.finfo(np.float32).eps))
        assert ms.default_rtol(np.dtype("float32")) == ms.default_rtol("f32")
        with pytest.raises(TypeError, match="float32 or float64"):
            ms.default_rtol(np.float16)

    @pytest.mark.parametrize(
        "dtype",
        [np.int32, np.int64, "int32", np.complex64, np.complex128, "complex128", "f16", "fp16"],
    )
    def test_no_default_for_other_types(self, dtype):
        # "f16" is float128 where NumPy has it and unknown where it does not
        # (macOS); "fp16" is MTL5's half, a name NumPy never knows. Both are
        # refused the same way.
        with pytest.raises(TypeError, match="float32 or float64"):
            ms.default_rtol(dtype)

    @pytest.mark.parametrize(
        "dtype",
        [[1], {"a": 1}, [("x", "f8"), ("x", "f8")], {"a": ("f8", 2**70)}],
        ids=["list", "dict", "duplicate-field", "huge-shape"],
    )
    def test_an_unhashable_dtype_gets_the_same_message(self, dtype):
        # The duplicate field is NumPy's ValueError and the huge shape its
        # OverflowError, not TypeError (CodeRabbit).
        # #248: the name lookup raised Python's own "unhashable type" first.
        with pytest.raises(TypeError, match="no default rtol for"):
            ms.default_rtol(dtype)

    @pytest.mark.parametrize("solver", ALL_SOLVERS)
    def test_every_solver_converges_in_float32(self, solver):
        n = 50
        A = laplacian_1d(n, np.float32)
        x_true = np.linspace(1.0, 2.0, n).astype(np.float32)
        b = (A @ x_true).astype(np.float32)
        x, info, rep = ms.iterative_solve(A, b, solver=solver, full_output=True)
        assert info == 0, f"{solver}: info={info} after {rep.iterations} iterations"
        rtol = ms.default_rtol(np.float32)
        assert rep.relative_residual <= rtol * (1 + 1e-3)
        # The forward error is at most cond(A) times the relative residual
        # (2-norms), and cond(A) is about 1e3 here, so float32's default rtol
        # of 3.5e-4 allows about 0.35. The residual is recomputed in float64:
        # the solver's recurrence can drift from the true one.
        A64, x64, b64 = A.astype(np.float64), x.astype(np.float64), b.astype(np.float64)
        cond = np.linalg.cond(A64.toarray())
        assert 1e3 < cond < 1.1e3
        true_res = np.linalg.norm(b64 - A64 @ x64) / np.linalg.norm(b64)
        assert true_res <= rtol * 1.01
        fwd = np.linalg.norm(x64 - x_true) / np.linalg.norm(x_true)
        assert fwd <= cond * true_res * (1 + 1e-6)

    @pytest.mark.parametrize("solver", ["cg", "gmres", "bicgstab"])
    def test_named_wrappers_default_too(self, solver):
        A = laplacian_1d(50, np.float32)
        _, info = getattr(ms, solver)(A, np.ones(50, np.float32))
        assert info == 0

    def test_float64_default_is_unchanged(self):
        A = laplacian_1d(50, np.float64)
        b = np.ones(50)
        _, info, rep = ms.cg(A, b, full_output=True)
        assert info == 0
        assert rep.relative_residual <= 1e-10 * (1 + 1e-6)

    def test_an_explicit_rtol_still_wins(self):
        """1e-10 is out of float32's reach, so honouring it means running to
        maxiter, which the default no longer does."""
        A = laplacian_1d(50, np.float32)
        b = np.ones(50, np.float32)
        _, info, rep = ms.gmres(A, b, rtol=1e-10, maxiter=200, full_output=True)
        assert (info, rep.iterations) == (1, 200)
        _, info = ms.gmres(A, b, maxiter=200)
        assert info == 0


class TestFloat32Preconditioners:
    @pytest.mark.parametrize("pc", ["diagonal", "ic0", "ildl", "ilu0", "ssor", "ilut"])
    @pytest.mark.parametrize("solver", ["cg", "gmres", "bicgstab", "qmr"])
    def test_converges(self, pc, solver):
        A = laplacian_1d(50, np.float32)
        x_true = np.linspace(1.0, 2.0, 50).astype(np.float32)
        b = (A @ x_true).astype(np.float32)
        x, info = ms.iterative_solve(A, b, solver=solver, M=getattr(ms, pc)(A))
        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=0.05)

    def test_block_diagonal(self):
        A = laplacian_1d(50, np.float32)
        _, info = ms.gmres(A, np.ones(50, np.float32), M=ms.block_diagonal(A, 5))
        assert info == 0


class TestFactorizationPreconditionerFailures:
    @pytest.mark.parametrize("pc", ["ilu0", "ic0", "ildl"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_zero_pivot(self, pc, dtype):
        A = sp.csr_matrix(
            np.array([[0.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]], dtype=dtype)
        )
        with pytest.raises(RuntimeError, match="zero or missing diagonal"):
            getattr(ms, pc)(A)

    def test_non_square_a_with_a_square_preconditioner(self):
        """The solver's own check, behind the preconditioner's."""
        M = ms.identity(sp.eye(3, format="csr"))
        with pytest.raises(ValueError, match="A must be square"):
            ms.gmres(sp.csr_matrix(np.ones((3, 4))), np.ones(3), M=M)
