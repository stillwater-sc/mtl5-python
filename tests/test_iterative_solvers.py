"""Tests for MTL5 iterative solvers and preconditioners."""

import numpy as np
import numpy.testing as npt
import pytest

scipy_sparse = pytest.importorskip("scipy.sparse")
from scipy.sparse.linalg import cg as scipy_cg  # noqa: E402

import mtl5  # noqa: F401, E402
import mtl5.sparse as msp  # noqa: E402


@pytest.fixture
def spd_poisson_1d():
    """1D Poisson matrix: tridiagonal SPD with 4 on diagonal, -1 off-diagonal."""
    n = 30
    diag = 4.0 * np.ones(n)
    off = -1.0 * np.ones(n - 1)
    A = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    return scipy_sparse.csr_matrix(A)


@pytest.fixture
def nonsymmetric_diag_dom():
    """Random non-symmetric diagonally dominant matrix."""
    rng = np.random.default_rng(123)
    n = 25
    A = rng.standard_normal((n, n))
    A += n * np.eye(n)  # diagonally dominant
    return scipy_sparse.csr_matrix(A)


class TestCG:
    def test_cg_converges_on_spd(self, spd_poisson_1d):
        n = spd_poisson_1d.shape[0]
        b = np.ones(n)
        x, info = msp.cg(spd_poisson_1d, b)
        assert info == 0
        residual = np.linalg.norm(spd_poisson_1d @ x - b)
        assert residual < 1e-8

    def test_cg_accepts_mtl5_matrix(self, spd_poisson_1d):
        A = msp.from_scipy(spd_poisson_1d)
        b = np.ones(A.shape[0])
        x, info = msp.cg(A, b)
        assert info == 0
        residual = np.linalg.norm(spd_poisson_1d @ x - b)
        assert residual < 1e-8

    def test_cg_matches_scipy(self, spd_poisson_1d):
        b = np.arange(1.0, spd_poisson_1d.shape[0] + 1.0)
        x_mtl5, info_mtl5 = msp.cg(spd_poisson_1d, b, rtol=1e-12)
        x_scipy, info_scipy = scipy_cg(spd_poisson_1d, b, rtol=1e-12)
        assert info_mtl5 == 0 and info_scipy == 0
        npt.assert_allclose(x_mtl5, x_scipy, rtol=1e-6)

    def test_cg_max_iter_returns_info_1(self):
        # Build a system unlikely to converge in 1 iteration
        n = 50
        rng = np.random.default_rng(0)
        A = rng.standard_normal((n, n))
        A = scipy_sparse.csr_matrix(A @ A.T + n * np.eye(n))
        b = rng.standard_normal(n)
        _x, info = msp.cg(A, b, rtol=1e-15, maxiter=1)
        assert info == 1  # exceeded max_iter


class TestGMRES:
    def test_gmres_on_nonsymmetric(self, nonsymmetric_diag_dom):
        n = nonsymmetric_diag_dom.shape[0]
        b = np.ones(n)
        x, info = msp.gmres(nonsymmetric_diag_dom, b, rtol=1e-10, maxiter=200)
        assert info == 0
        residual = np.linalg.norm(nonsymmetric_diag_dom @ x - b)
        assert residual < 1e-6

    def test_gmres_accepts_mtl5_matrix(self, nonsymmetric_diag_dom):
        A = msp.from_scipy(nonsymmetric_diag_dom)
        b = np.ones(A.shape[0])
        x, info = msp.gmres(A, b, maxiter=200)
        assert info == 0


class TestBiCGSTAB:
    def test_bicgstab_on_nonsymmetric(self, nonsymmetric_diag_dom):
        n = nonsymmetric_diag_dom.shape[0]
        b = np.ones(n)
        x, info = msp.bicgstab(nonsymmetric_diag_dom, b, rtol=1e-10, maxiter=200)
        assert info == 0
        residual = np.linalg.norm(nonsymmetric_diag_dom @ x - b)
        assert residual < 1e-6


class TestPreconditioners:
    def test_ilu0_solve(self, spd_poisson_1d):
        A = msp.from_scipy(spd_poisson_1d)
        precond = msp.ilu0(A)
        n = A.shape[0]
        r = np.ones(n)
        z = precond.solve(r)
        # Verify (LU) z ≈ r
        z_arr = z.to_numpy()
        assert z_arr.shape == (n,)
        # The result should be a meaningful vector (not all zeros)
        assert np.linalg.norm(z_arr) > 0

    def test_ilu0_accepts_scipy(self, spd_poisson_1d):
        precond = msp.ilu0(spd_poisson_1d)
        z = precond.solve(np.ones(spd_poisson_1d.shape[0]))
        assert z.to_numpy().shape == (spd_poisson_1d.shape[0],)

    def test_ic0_on_spd(self, spd_poisson_1d):
        precond = msp.ic0(spd_poisson_1d)
        z = precond.solve(np.ones(spd_poisson_1d.shape[0]))
        assert z.to_numpy().shape == (spd_poisson_1d.shape[0],)

    def test_repr(self, spd_poisson_1d):
        ilu = msp.ilu0(spd_poisson_1d)
        ic = msp.ic0(spd_poisson_1d)
        assert "ILU0" in repr(ilu)
        assert "IC0" in repr(ic)


class TestPreconditionedScipyCG:
    def test_ilu0_as_M_in_scipy_cg(self, spd_poisson_1d):
        """Use MTL5's ILU0 as preconditioner in scipy.sparse.linalg.cg."""
        n = spd_poisson_1d.shape[0]
        precond = msp.ilu0(spd_poisson_1d)
        M = msp.as_preconditioner_lo(precond, n)

        b = np.ones(n)
        x_pc, info_pc = scipy_cg(spd_poisson_1d, b, M=M, rtol=1e-10, maxiter=200)
        x_no_pc, info_no_pc = scipy_cg(spd_poisson_1d, b, rtol=1e-10, maxiter=200)
        assert info_pc == 0
        assert info_no_pc == 0
        # Both should reach the same solution
        npt.assert_allclose(x_pc, x_no_pc, rtol=1e-6)

    def test_ic0_as_M_in_scipy_cg(self, spd_poisson_1d):
        n = spd_poisson_1d.shape[0]
        precond = msp.ic0(spd_poisson_1d)
        M = msp.as_preconditioner_lo(precond, n)

        b = np.arange(1.0, n + 1.0)
        x, info = scipy_cg(spd_poisson_1d, b, M=M, rtol=1e-10, maxiter=200)
        assert info == 0
        residual = np.linalg.norm(spd_poisson_1d @ x - b)
        assert residual < 1e-6

    def test_ilu0_f32_as_M_in_scipy_cg(self, spd_poisson_1d):
        """Exercise the float32 preconditioner path end-to-end."""
        A_f32 = spd_poisson_1d.astype(np.float32)
        n = A_f32.shape[0]
        precond = msp.ilu0(A_f32)
        # dtype is inferred from the preconditioner type
        M = msp.as_preconditioner_lo(precond, n)
        assert M.dtype == np.float32

        b = np.ones(n, dtype=np.float32)
        x, info = scipy_cg(A_f32, b, M=M, rtol=1e-6, maxiter=200)
        assert info == 0
        residual = np.linalg.norm(A_f32 @ x - b)
        assert residual < 1e-3


class TestSolverErrors:
    def test_cg_non_square_raises(self):
        A = scipy_sparse.csr_matrix(np.ones((3, 4)))
        with pytest.raises(ValueError):
            msp.cg(A, np.ones(3))

    def test_dimension_mismatch_raises(self, spd_poisson_1d):
        with pytest.raises(ValueError):
            msp.cg(spd_poisson_1d, np.ones(5))  # wrong b length

    def test_invalid_matrix_type(self):
        with pytest.raises(TypeError):
            msp.cg(np.eye(3), np.ones(3))  # dense numpy not allowed


class TestEntryValidation:
    """The Krylov entry points check b, M and the solver parameters themselves
    (#285). Before, a complex b lost its imaginary part, any 2-D b was raveled,
    a negative maxiter or a NaN rtol was accepted, idr_s(s=-1) ran with s
    wrapped to a huge size_t, and bicgstab_ell(ell=-1) crashed."""

    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    def test_complex_b_is_refused(self, spd_poisson_1d, dtype):
        b = (np.ones(30) + 1j * np.ones(30)).astype(dtype)
        with pytest.raises(TypeError, match="complex"):
            msp.cg(spd_poisson_1d, b)

    def test_a_column_b_is_accepted_as_scipy_does(self, spd_poisson_1d):
        b = np.arange(30.0)
        x_col, info = msp.cg(spd_poisson_1d, b.reshape(30, 1))
        assert info == 0
        assert x_col.shape == (30,)
        npt.assert_array_equal(x_col, msp.cg(spd_poisson_1d, b)[0])

    @pytest.mark.parametrize("shape", [(15, 2), (1, 30), (30, 1, 1), ()])
    def test_other_shapes_of_b_are_refused(self, spd_poisson_1d, shape):
        with pytest.raises(ValueError, match="shape"):
            msp.cg(spd_poisson_1d, np.ones(shape))

    def test_m_of_the_other_dtype_is_a_readable_type_error(self, spd_poisson_1d):
        A32 = spd_poisson_1d.astype(np.float32)
        with pytest.raises(TypeError, match="float64 preconditioner"):
            msp.cg(A32, np.ones(30, np.float32), M=msp.diagonal(spd_poisson_1d))
        with pytest.raises(TypeError, match="float32 preconditioner"):
            msp.cg(spd_poisson_1d, np.ones(30), M=msp.diagonal(A32))

    def test_float64_b_with_a_float32_a_is_solved_in_float32(self, spd_poisson_1d):
        """By design: the solver keeps A's precision and rounds b to it."""
        A32 = spd_poisson_1d.astype(np.float32)
        b = np.full(30, 1.0 / 3.0)
        x, info = msp.cg(A32, b)
        assert info == 0
        assert x.dtype == np.float32
        npt.assert_array_equal(x, msp.cg(A32, b.astype(np.float32))[0])

    @pytest.mark.parametrize("rtol", [-1.0, np.nan, np.inf, -np.inf])
    def test_bad_rtol_is_refused(self, spd_poisson_1d, rtol):
        with pytest.raises(ValueError, match="rtol"):
            msp.cg(spd_poisson_1d, np.ones(30), rtol=rtol)

    def test_rtol_zero_runs_to_maxiter(self, spd_poisson_1d):
        _, info = msp.cg(spd_poisson_1d, np.ones(30), rtol=0.0, maxiter=5)
        assert info == 1

    @pytest.mark.parametrize(
        "solver",
        [
            "cg",
            "minres",
            "bicgstab",
            "bicgstab_ell",
            "tfqmr",
            "idr_s",
            "cgs",
            "gmres",
            "bicg",
            "qmr",
        ],
    )
    def test_rtol_zero_keeps_a_finite_solution(self, solver):
        """rtol=0 runs each solver past machine precision into a breakdown.
        bicgstab_ell's left x all NaN although it had reached 3.5e-16; x is
        now the last iterate whose residual was finite (#312)."""
        rng = np.random.default_rng(0)
        M = rng.standard_normal((6, 6))
        if solver in ("cg", "minres"):  # these need a symmetric A (#319 added them)
            M = M + M.T
        A = scipy_sparse.csr_matrix(M + 6 * np.eye(6))
        x, info = msp.iterative_solve(A, np.ones(6), solver=solver, rtol=0.0, maxiter=200)
        assert np.isfinite(x).all(), (solver, info)
        assert np.linalg.norm(A @ x - 1) < 1e-13, (solver, info)

    @pytest.mark.parametrize(("e", "info"), [(126, 6), (125, 0)])
    def test_an_x_that_overflows_is_not_converged(self, e, info):
        """float32 cg of [[0.25]] x = [2**e] converges in MTL5's scaled system;
        x = 2**(e + 2) overflows float32 for e = 126 when it is unscaled. The
        non-finite x is replaced by zeros, and that is not reported as 0,
        converged (CodeRabbit on #314)."""
        A = scipy_sparse.csr_matrix(np.array([[0.25]], np.float32))
        x, got = msp.cg(A, np.array([2.0**e], np.float32))
        assert got == info
        assert np.isfinite(x).all()
        if info == 0:
            assert x[0] == np.float32(2.0 ** (e + 2))

    @pytest.mark.parametrize("solver", ["cg", "gmres"])
    def test_an_earlier_finite_iterate_is_returned(self, solver):
        """float32 diag(0.25, 0.5) x = [2**126, 2**119]: x overflows at the
        last iteration although the residual tested there was finite, so the
        rerun to that iteration rebuilt the same x, and zeros were returned
        (#319). The iterate one step earlier is finite, and is returned."""
        A = scipy_sparse.csr_matrix(np.diag([0.25, 0.5]).astype(np.float32))
        b = np.array([2.0**126, 2.0**119], np.float32)
        x, info, report = getattr(msp, solver)(A, b, full_output=True)
        assert info == 6
        assert np.isfinite(x).all() and (x != 0).all(), x
        assert report.relative_residual < 0.01
        assert report.iterations == 2  # the run that broke down

    def test_the_rerun_does_not_call_the_callback(self):
        """The breakdown rerun runs without the callback (#312): it is called
        once per iteration of the run the caller asked for, no more (#319)."""
        rng = np.random.default_rng(0)
        A = scipy_sparse.csr_matrix(rng.standard_normal((6, 6)) + 6 * np.eye(6))
        calls = []
        x, info, report = msp.bicgstab_ell(
            A,
            np.ones(6),
            rtol=0.0,
            maxiter=200,
            callback=lambda k, r: calls.append(k),
            full_output=True,
        )
        assert info > 1 and np.isfinite(x).all()
        # A rerun with the callback would start again from iteration 0.
        assert calls == sorted(calls) and calls.count(0) == 1, calls
        assert max(calls) == report.iterations

    @pytest.mark.parametrize("arg", ["maxiter", "restart", "ell", "s"])
    def test_below_int_min_is_refused(self, spd_poisson_1d, arg):
        """Below -2**31 nanobind gave its overload dump too (#319); the value
        gets the message _krylov gives for -1."""
        solver = {"restart": "gmres", "ell": "bicgstab_ell", "s": "idr_s"}.get(arg, "cg")
        least = ">= 0" if arg == "maxiter" else "at least 1"
        with pytest.raises(ValueError, match=rf"{arg} must be {least}, got -2147483649"):
            msp.iterative_solve(spd_poisson_1d, np.ones(30), solver=solver, **{arg: -(2**31) - 1})

    @pytest.mark.parametrize("arg", ["maxiter", "restart", "ell", "s"])
    def test_past_int_max_is_refused(self, spd_poisson_1d, arg):
        """The C++ side takes int: 2**31 gave nanobind's overload dump (#312)."""
        solver = {"restart": "gmres", "ell": "bicgstab_ell", "s": "idr_s"}.get(arg, "cg")
        with pytest.raises(ValueError, match=rf"{arg} must be at most 2\*\*31 - 1"):
            msp.iterative_solve(spd_poisson_1d, np.ones(30), solver=solver, **{arg: 2**31})

    @pytest.mark.parametrize("maxiter", [-1, -5])
    def test_negative_maxiter_is_refused(self, spd_poisson_1d, maxiter):
        with pytest.raises(ValueError, match="maxiter"):
            msp.cg(spd_poisson_1d, np.ones(30), maxiter=maxiter)

    def test_maxiter_zero_returns_x0(self, spd_poisson_1d):
        x, info, report = msp.cg(spd_poisson_1d, np.ones(30), maxiter=0, full_output=True)
        assert info == 1
        assert report.iterations == 0
        npt.assert_array_equal(x, np.zeros(30))

    def test_a_float_maxiter_is_a_plain_type_error(self, spd_poisson_1d):
        with pytest.raises(TypeError, match="integer"):
            msp.cg(spd_poisson_1d, np.ones(30), maxiter=2.5)

    @pytest.mark.parametrize(
        ("solver", "kw"),
        [
            ("gmres", "restart"),
            ("bicgstab_ell", "ell"),
            ("idr_s", "s"),
        ],
    )
    @pytest.mark.parametrize("value", [0, -1])
    def test_solver_parameters_below_one_are_refused(
        self, nonsymmetric_diag_dom, solver, kw, value
    ):
        with pytest.raises(ValueError, match=f"{kw} must be at least 1"):
            msp.iterative_solve(nonsymmetric_diag_dom, np.ones(25), solver=solver, **{kw: value})

    def test_a_parameter_is_checked_only_for_its_solver(self, spd_poisson_1d):
        """iterative_solve documents restart, ell and s as ignored by the
        solvers that do not read them."""
        _, info = msp.iterative_solve(
            spd_poisson_1d, np.ones(30), solver="cg", restart=0, ell=0, s=0
        )
        assert info == 0

    @pytest.mark.parametrize("solver", msp.solvers())
    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_b_gives_info_6(self, nonsymmetric_diag_dom, solver, bad):
        b = np.ones(25)
        b[3] = bad
        x, info = msp.iterative_solve(nonsymmetric_diag_dom, b, solver=solver)
        assert info == 6
        npt.assert_array_equal(x, np.zeros(25))

    @pytest.mark.parametrize("solver", msp.solvers())
    def test_zero_b_converges_at_once(self, nonsymmetric_diag_dom, solver):
        x, info, report = msp.iterative_solve(
            nonsymmetric_diag_dom, np.zeros(25), solver=solver, full_output=True
        )
        assert info == 0
        assert report.iterations == 0
        npt.assert_array_equal(x, np.zeros(25))


class TestPreconditionerSolveInput:
    """PCBase.solve / adjoint_solve take any 1-D array of the right length: a
    non-contiguous or read-only one is copied, and one of the other float
    dtype converted to the preconditioner's, as the solvers convert b."""

    @pytest.fixture
    def pc(self, spd_poisson_1d):
        return msp.ilu0(spd_poisson_1d)

    @pytest.mark.parametrize("method", ["solve", "adjoint_solve"])
    def test_non_contiguous(self, pc, method):
        r = np.arange(60.0)[::2]
        expected = getattr(pc, method)(np.ascontiguousarray(r)).to_numpy()
        npt.assert_array_equal(getattr(pc, method)(r).to_numpy(), expected)

    @pytest.mark.parametrize("method", ["solve", "adjoint_solve"])
    def test_read_only(self, pc, method):
        r = np.arange(30.0)
        expected = getattr(pc, method)(r).to_numpy()
        r.flags.writeable = False
        npt.assert_array_equal(getattr(pc, method)(r).to_numpy(), expected)

    @pytest.mark.parametrize("method", ["solve", "adjoint_solve"])
    def test_other_float_dtype(self, spd_poisson_1d, pc, method):
        r = np.arange(30.0)
        expected = getattr(pc, method)(r).to_numpy()
        got = getattr(pc, method)(r.astype(np.float32)).to_numpy()
        assert got.dtype == np.float64
        npt.assert_array_equal(got, expected)  # arange is exact in float32
        pc32 = msp.ilu0(spd_poisson_1d.astype(np.float32))
        assert getattr(pc32, method)(r).to_numpy().dtype == np.float32

    def test_wrong_length(self, pc):
        with pytest.raises(ValueError, match="dimension"):
            pc.solve(np.ones(29))


class TestPreconditionerOutlivesItsMatrix:
    """Only SSOR keeps a reference to A, so only SSOR holds a copy of it; every
    other kind is built from the caller's matrix and keeps nothing of it but
    its own factors (#285). A preconditioner built from a temporary must still
    work once that temporary is gone."""

    @pytest.mark.parametrize(
        "factory", ["identity", "diagonal", "ilu0", "ic0", "ildl", "ssor", "ilut", "block_diagonal"]
    )
    def test_built_from_a_temporary(self, spd_poisson_1d, factory):
        import gc

        def build():
            A = msp.from_scipy(spd_poisson_1d.copy())
            args = (5,) if factory == "block_diagonal" else ()
            return getattr(msp, factory)(A, *args)

        M = build()
        gc.collect()
        # Reuse the freed memory with other values, so a dangling reference
        # reads them, not a copy of the same matrix that happened to survive
        # (#312: rebuilding the same 30x30 values could not tell).
        decoys = [msp.from_scipy(spd_poisson_1d * (7.0 + k)) for k in range(8)]
        x, info = msp.cg(spd_poisson_1d, np.ones(30), M=M)
        assert info == 0
        npt.assert_allclose(spd_poisson_1d @ x, np.ones(30), rtol=1e-8)
        ref = getattr(msp, factory)(
            msp.from_scipy(spd_poisson_1d), *((5,) if factory == "block_diagonal" else ())
        )
        r = np.linspace(1, 2, 30)
        npt.assert_array_equal(M.solve(r).to_numpy(), ref.solve(r).to_numpy())
        del decoys
