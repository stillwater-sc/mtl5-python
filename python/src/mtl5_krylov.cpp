// mtl5-python -- Krylov solver / preconditioner dispatch.
//
// MTL5 has 10 Krylov solvers and 8 preconditioners, and every solver takes the
// preconditioner as a template parameter. Binding the cross product directly
// would be 10 x 8 x 2 dtypes = 160 instantiations of a full iterative solver.
//
// Instead the preconditioner is type-erased once. `PCBase<T>` is an abstract
// base with virtual apply/apply_adjoint; `PCRef<T>` is the thin value adapter
// that satisfies MTL5's `M.solve(x, b)` / `M.adjoint_solve(x, b)` contract by
// forwarding through that base. Every solver is then instantiated exactly once
// per element type against `PCRef<T>` -- 10 x 2 = 20 -- and any preconditioner
// can be handed to any solver at runtime. The virtual call costs nothing
// measurable next to a sparse triangular solve.
//
// It also hides an upstream inconsistency that would otherwise leak into the
// Python surface: `identity`, `diagonal`, `ssor` and `block_diagonal` are
// templated on the *matrix* type while `ilu_0`, `ic_0`, `ilut` and `ildl` are
// templated on the *value* type.
//
// **bicg and qmr need a preconditioner whose adjoint is exact.** They are the
// only two that call `M.adjoint_solve`. Every kind bound here applies a real
// M^-H -- ilu_0 and block_diagonal since MTL5 5.9.0 (mtl5#397, #399), ilut since
// 5.19.0 (mtl5#599) -- except ssor, whose adjoint_solve delegates to solve. That
// is exact when A is symmetric and wrong when it is not, and bicg/qmr then break
// down rather than converge. So each preconditioner records whether its adjoint
// is exact, and bicg/qmr refuse a non-symmetric SSOR rather than return a
// plausible wrong answer.
//
// Before 5.19.0 the same held for every A-dependent kind, and the guard refused
// all of them on a non-symmetric A. Measured then on a non-symmetric 144x144
// system: bicg + ilu_0 reached rel_err 2.9e+00. The MTL5 floor in CMakeLists.txt
// is 5.19.0, which is what lets ilut be trusted here.
//
// (Two separate upstream bugs in this area were found and fixed while building
// this: stillwater-sc/mtl5#392 -- bicg computed rho from the wrong vectors and
// worked only with the identity preconditioner -- and the qmr preconditioner
// application it turned up alongside.)

#include "mtl5_types.hpp"
#include "mtl5_sparse_refine.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <mtl/itl/iteration/basic_iteration.hpp>
#include <mtl/itl/krylov/bicg.hpp>
#include <mtl/itl/krylov/bicgstab.hpp>
#include <mtl/itl/krylov/bicgstab_ell.hpp>
#include <mtl/itl/krylov/cg.hpp>
#include <mtl/itl/krylov/cgs.hpp>
#include <mtl/itl/krylov/gmres.hpp>
#include <mtl/itl/krylov/idr_s.hpp>
#include <mtl/itl/krylov/minres.hpp>
#include <mtl/itl/krylov/qmr.hpp>
#include <mtl/itl/krylov/tfqmr.hpp>
#include <mtl/itl/pc/block_diagonal.hpp>
#include <mtl/itl/pc/diagonal.hpp>
#include <mtl/itl/pc/ic_0.hpp>
#include <mtl/itl/pc/identity.hpp>
#include <mtl/itl/pc/ildl.hpp>
#include <mtl/itl/pc/ilu_0.hpp>
#include <mtl/itl/pc/ilut.hpp>
#include <mtl/itl/pc/ssor.hpp>
#include <mtl/operation/matrix_properties.hpp>
#include <mtl/operation/mult.hpp>

#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <vector>
#include <stdexcept>
#include <string>
#include <tuple>

using namespace nb::literals;

namespace {

namespace pc = mtl::itl::pc;

template <typename T> using SMat = mtl::mat::compressed2D<T>;
template <typename T> using Vec  = mtl::vec::dense_vector<T>;

// ---------------------------------------------------------------------------
// Type-erased preconditioner
// ---------------------------------------------------------------------------
template <typename T>
struct PCBase {
    virtual ~PCBase() = default;
    virtual void apply(Vec<T>& x, const Vec<T>& b) const = 0;
    virtual void apply_adjoint(Vec<T>& x, const Vec<T>& b) const = 0;
    /// Whether M == M^T. Informational: what bicg and qmr need is
    /// has_exact_adjoint().
    virtual bool is_symmetric() const = 0;
    /// Whether apply_adjoint applies M^-H. bicg and qmr require it.
    virtual bool has_exact_adjoint() const = 0;
    virtual std::size_t size() const = 0;
    virtual const char* kind() const = 0;
};

/// The value type MTL5's solvers see. Forwards to the erased base, so each
/// solver is instantiated once per element type rather than once per pairing.
template <typename T>
struct PCRef {
    const PCBase<T>* p;
    template <typename X, typename B> void solve(X& x, const B& b) const {
        p->apply(x, b);
    }
    template <typename X, typename B> void adjoint_solve(X& x, const B& b) const {
        p->apply_adjoint(x, b);
    }
};

/// Kinds whose adjoint_solve is their forward solve, and so is M^-H only when M
/// is symmetric. Every other kind bound here applies a real M^-H.
template <typename PCType> inline constexpr bool adjoint_is_solve = false;
template <typename M, typename Acc>
inline constexpr bool adjoint_is_solve<pc::ssor<M, Acc>> = true;

/// Kinds that keep a reference to the matrix they were built from and read it
/// on every apply. pc::ssor does: its symmetric_sor smoother stores
/// `const Matrix&`. Every other kind bound here copies what it needs out of A
/// (a diagonal, dense blocks, or incomplete factors) in its constructor.
template <typename PCType> inline constexpr bool keeps_matrix_reference = false;
template <typename M, typename Acc>
inline constexpr bool keeps_matrix_reference<pc::ssor<M, Acc>> = true;

template <typename PCType, typename T>
struct PCImpl : PCBase<T> {
    // A kind that keeps a reference to A (keeps_matrix_reference) is built from
    // a copy held here, because the Python matrix a caller passes is often a
    // temporary (mtl5.sparse coerces scipy input), so borrowing would dangle.
    // The other kinds are built from the caller's A and A_ stays empty: copying
    // the whole matrix for them, the identity included, doubled the memory of
    // every solve (#285). Declared first so it outlives pc_.
    static constexpr bool stores_A = keeps_matrix_reference<PCType>;
    SMat<T> A_;
    PCType pc_;
    std::size_t n;          // named for sparse_refine_through, which reads M.n
    bool sym_;
    const char* kind_;

    template <typename... Args>
    PCImpl(const SMat<T>& A, bool sym, const char* kind, Args&&... args)
        : A_(stores_A ? SMat<T>(A) : SMat<T>()),
          pc_(stores_A ? static_cast<const SMat<T>&>(A_) : A,
              std::forward<Args>(args)...),
          n(A.num_rows()), sym_(sym), kind_(kind) {}

    void apply(Vec<T>& x, const Vec<T>& b) const override { pc_.solve(x, b); }
    void apply_adjoint(Vec<T>& x, const Vec<T>& b) const override {
        pc_.adjoint_solve(x, b);
    }
    bool is_symmetric() const override { return sym_; }
    bool has_exact_adjoint() const override {
        return !adjoint_is_solve<PCType> || sym_;
    }
    std::size_t size() const override { return n; }
    const char* kind() const override { return kind_; }

    // Kept so mtl5.mixed.iterative_refine, which drives a factorization through
    // .factor().solve(x, b), can take a preconditioner unchanged.
    const PCType& factor() const { return pc_; }
};

// ---------------------------------------------------------------------------
// Solvers
// ---------------------------------------------------------------------------
enum class Solver {
    cg, bicg, bicgstab, bicgstab_ell, cgs, gmres, idr_s, minres, qmr, tfqmr
};

Solver parse_solver(const std::string& s) {
    if (s == "cg")           return Solver::cg;
    if (s == "bicg")         return Solver::bicg;
    if (s == "bicgstab")     return Solver::bicgstab;
    if (s == "bicgstab_ell") return Solver::bicgstab_ell;
    if (s == "cgs")          return Solver::cgs;
    if (s == "gmres")        return Solver::gmres;
    if (s == "idr_s")        return Solver::idr_s;
    if (s == "minres")       return Solver::minres;
    if (s == "qmr")          return Solver::qmr;
    if (s == "tfqmr")        return Solver::tfqmr;
    throw std::invalid_argument(
        "unknown solver '" + s + "'; valid: cg, bicg, bicgstab, bicgstab_ell, "
        "cgs, gmres, idr_s, minres, qmr, tfqmr");
}

/// bicg and qmr are the only solvers that use the adjoint of the
/// preconditioner. Refuse one whose adjoint is not exact -- today only SSOR of a
/// non-symmetric A -- rather than return the plausible-looking wrong answer that
/// combination produces.
void require_exact_adjoint(Solver s, const PCBase<double>* pcd,
                           const PCBase<float>* pcf, const std::string& name) {
    const bool exact = pcd ? pcd->has_exact_adjoint() : pcf->has_exact_adjoint();
    const char* kind = pcd ? pcd->kind() : pcf->kind();
    if (exact) return;
    if (s != Solver::bicg && s != Solver::qmr) return;
    throw std::invalid_argument(
        name + " needs a preconditioner with an exact adjoint, and '" + kind +
        "' does not have one for this matrix. bicg and qmr are the only solvers "
        "here that apply M^-H. MTL5's SSOR implements adjoint_solve as solve, "
        "which is exact only when A is symmetric; on a non-symmetric A the "
        "solver breaks down rather than converging. Use bicgstab, gmres, cgs, "
        "idr_s, bicgstab_ell or tfqmr with SSOR, or pair bicg/qmr with ilu0, "
        "ilut, block_diagonal, diagonal or identity.");
}

// ---------------------------------------------------------------------------
// Recording iteration controller (#147)
// ---------------------------------------------------------------------------
/// basic_iteration that keeps the residual norm of every iteration and can
/// hand each one to a Python callable.
///
/// MTL5's solvers are templated on the controller and call it through its
/// concrete type, so redefining finished() here is enough; cyclic_iteration in
/// MTL5 does the same to print. Every solver reports through finished(): once
/// before its first step (iteration 0), once per iteration, and sometimes again
/// at the same iteration count -- the true residual after a recurrence's
/// estimate (cg, tfqmr, minres), or the residual at a GMRES restart. A repeated
/// test replaces that iteration's entry, so the history holds one value per
/// iteration, the last the solver saw.
///
/// The value is whatever norm the solver tests, which is not always ||b - Ax||.
/// For most solvers it is: iteration 0 is ||b||, since x0 = 0. MTL5's GMRES is
/// left-preconditioned and tests ||M^-1 (b - Ax)||, so its history starts at
/// ||M^-1 b||; its inner steps report the least-squares estimate of that norm.
/// run_solver therefore computes the true final residual itself.
///
/// A solver that breaks down advances the count and calls fail() without a
/// last finished(), so run_solver pads the history to iterations + 1 with NaN.
///
/// The callback runs with the GIL taken back for the call. If it raises, the
/// exception is kept, the controller reports itself finished so the solver
/// stops at once, and run_solver re-raises it once the GIL is held again.
template <typename T>
class recording_iteration : public mtl::itl::basic_iteration<T> {
    using base = mtl::itl::basic_iteration<T>;

public:
    template <typename V>
    recording_iteration(const V& r0, int max_iter, T rtol, nb::callable* callback)
        : base(r0, max_iter, rtol), callback_(callback) {}

    template <typename V>
        requires (!std::is_arithmetic_v<V>)
    bool finished(const V& r) {
        return finished(static_cast<T>(mtl::two_norm(r)));
    }

    bool finished(T r) {
        if (error_) return true;  // a callback raised: stop, and stay stopped
        const bool done = base::finished(r);
        const auto k = static_cast<std::size_t>(this->i_);
        const double value = static_cast<double>(r);
        if (history_.size() == k + 1) {
            history_.back() = value;
        } else {
            // An iteration the solver didn't test has no residual: NaN.
            history_.resize(k, std::numeric_limits<double>::quiet_NaN());
            history_.push_back(value);
        }
        if (callback_ != nullptr) {
            nb::gil_scoped_acquire gil;
            try {
                (*callback_)(this->i_, value);
            } catch (...) {
                error_ = std::current_exception();
                this->fail(-1, "callback raised");
                return true;
            }
        }
        return done;
    }

    const std::vector<double>& history() const { return history_; }
    std::exception_ptr callback_error() const { return error_; }

private:
    nb::callable* callback_;
    std::vector<double> history_;
    std::exception_ptr error_;
};

/// What _krylov returns: x, info, iterations, the true final residual
/// ||b - Ax||, ||b||, and the norm the solver tested at each iteration.
template <typename T>
using SolveResult =
    std::tuple<VectorView<T>, int, int, double, double, std::vector<double>>;

template <typename T>
SolveResult<T>
run_solver(Solver which, const SMat<T>& A, const PCBase<T>& M,
           const Vec<T>& b, T rtol, int maxiter, int restart, int ell, int s,
           nb::callable* callback)
{
    const PCRef<T> Mref{&M};
    auto solve = [&](Vec<T>& x, recording_iteration<T>& iter) {
        nogil guard;
        switch (which) {
            case Solver::cg:       return mtl::itl::cg(A, x, b, Mref, iter);
            case Solver::bicg:     return mtl::itl::bicg(A, x, b, Mref, iter);
            case Solver::bicgstab: return mtl::itl::bicgstab(A, x, b, Mref, iter);
            case Solver::cgs:      return mtl::itl::cgs(A, x, b, Mref, iter);
            case Solver::minres:   return mtl::itl::minres(A, x, b, Mref, iter);
            case Solver::qmr:      return mtl::itl::qmr(A, x, b, Mref, iter);
            case Solver::tfqmr:    return mtl::itl::tfqmr(A, x, b, Mref, iter);
            case Solver::gmres:    return mtl::itl::gmres(A, x, b, Mref, iter, restart);
            case Solver::idr_s:    return mtl::itl::idr_s(A, x, b, Mref, iter, s);
            case Solver::bicgstab_ell:
                return mtl::itl::bicgstab_ell(A, x, b, Mref, iter, ell);
        }
        return 0;
    };
    Vec<T> x(A.num_rows(), T{0});
    recording_iteration<T> iter(b, maxiter, rtol, callback);
    int info = solve(x, iter);
    if (auto err = iter.callback_error()) std::rethrow_exception(err);

    // A breakdown can leave x non-finite: bicgstab_ell with rtol=0 runs its
    // residual into the denormals and divides 0 by 0, and returned x all NaN
    // although it had reached 3.5e-16 (#312). The solvers are deterministic,
    // so the solve is run again, without the callback, to the last iteration
    // whose tested residual was finite (or an earlier one, below), and that
    // iterate is returned; info
    // still reports the breakdown. With a non-finite b that is x0, zeros.
    bool finite = true;
    for (std::size_t i = 0; i < x.size() && finite; ++i)
        finite = std::isfinite(static_cast<double>(x[i]));
    if (!finite) {
        const auto& h = iter.history();
        int last = -1;
        for (std::size_t k = 0; k < h.size(); ++k)
            if (std::isfinite(h[k])) last = static_cast<int>(k);
        // x can go non-finite at an iteration whose tested residual was
        // finite (an overflow, or a GMRES update that breaks down after the
        // test), so the rerun to `last` rebuilds the same x. Earlier
        // iterations are then tried, one back and then halving, so the reruns
        // stay O(log last); zeros (x0) only when none is finite (#319).
        Vec<T> x2(A.num_rows(), T{0});
        bool found = false;
        for (int k = last, tries = 0; k > 0 && !found; k = tries++ == 0 ? k - 1 : k / 2) {
            Vec<T> xk(A.num_rows(), T{0});
            recording_iteration<T> again(b, k, rtol, nullptr);
            solve(xk, again);
            found = true;
            for (std::size_t i = 0; i < xk.size() && found; ++i)
                found = std::isfinite(static_cast<double>(xk[i]));
            if (found) x2 = std::move(xk);
        }
        x = std::move(x2);
        // A non-finite x after info == 0 is no convergence: float32 cg of
        // [[0.25]] x = [2**126] converges in the scaled system and overflows
        // unscaling it (CodeRabbit on #314). Report it as the non-finite
        // breakdown, 6; other breakdown codes are kept.
        if (info == 0) info = 6;
    }

    // The true residual, once: the solver's own final norm is preconditioned
    // for GMRES, and a breakdown leaves it at the last test.
    double true_resid = 0.0, norm_b = 0.0;
    {
        nogil guard;
        Vec<T> Ax(A.num_rows());
        mtl::mult(A, x, Ax);
        for (std::size_t i = 0; i < b.size(); ++i) {
            const double bi = static_cast<double>(b[i]);
            const double ri = bi - static_cast<double>(Ax[i]);
            true_resid += ri * ri;
            norm_b += bi * bi;
        }
    }
    std::vector<double> history = iter.history();
    history.resize(static_cast<std::size_t>(iter.iterations()) + 1,
                   std::numeric_limits<double>::quiet_NaN());
    return {VectorView<T>(std::move(x)), info, static_cast<int>(iter.iterations()),
            std::sqrt(true_resid), std::sqrt(norm_b), std::move(history)};
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------
template <typename T>
void register_preconditioners(nb::module_& m) {
    const std::string suffix = std::string("_") + type_suffix<T>();

    nb::class_<PCBase<T>>(m, ("Preconditioner" + suffix).c_str(),
        "Base class for the preconditioners accepted as M= by the Krylov solvers")
        .def_prop_ro("n", [](const PCBase<T>& p) { return p.size(); })
        .def_prop_ro("kind", [](const PCBase<T>& p) { return p.kind(); })
        .def_prop_ro("is_symmetric", [](const PCBase<T>& p) { return p.is_symmetric(); },
                     "Whether M == M^T.")
        .def_prop_ro("has_exact_adjoint",
                     [](const PCBase<T>& p) { return p.has_exact_adjoint(); },
                     "Whether adjoint_solve applies M^-H exactly. bicg and qmr "
                     "require it. True for every kind except SSOR of a "
                     "non-symmetric matrix, whose adjoint is its forward solve.")
        .def("solve", [](const PCBase<T>& p, const VectorView<T>& b) {
            if (b.vec.size() != p.size())
                throw std::invalid_argument("solve: dimension mismatch");
            Vec<T> x(p.size()), bb(p.size());
            for (std::size_t i = 0; i < p.size(); ++i) bb[i] = b.vec[i];
            {
                nogil guard;
                p.apply(x, bb);
            }
            return VectorView<T>(std::move(x));
        }, "b"_a, "Apply the preconditioner: solve M x = b")
        .def("solve", [](const PCBase<T>& p,
                         nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> b) {
            if (b.shape(0) != p.size())
                throw std::invalid_argument("solve: dimension mismatch");
            Vec<T> x(p.size()), bb(p.size());
            for (std::size_t i = 0; i < p.size(); ++i) bb[i] = b.data()[i];
            {
                nogil guard;
                p.apply(x, bb);
            }
            return VectorView<T>(std::move(x));
        }, "b"_a)
        .def("adjoint_solve", [](const PCBase<T>& p, const VectorView<T>& b) {
            if (b.vec.size() != p.size())
                throw std::invalid_argument("adjoint_solve: dimension mismatch");
            Vec<T> x(p.size()), bb(p.size());
            for (std::size_t i = 0; i < p.size(); ++i) bb[i] = b.vec[i];
            {
                nogil guard;
                p.apply_adjoint(x, bb);
            }
            return VectorView<T>(std::move(x));
        }, "b"_a, "Apply the adjoint: solve M^H x = b. Exact only when "
                  "has_exact_adjoint is true.")
        .def("adjoint_solve", [](const PCBase<T>& p,
                                 nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> b) {
            if (b.shape(0) != p.size())
                throw std::invalid_argument("adjoint_solve: dimension mismatch");
            Vec<T> x(p.size()), bb(p.size());
            for (std::size_t i = 0; i < p.size(); ++i) bb[i] = b.data()[i];
            {
                nogil guard;
                p.apply_adjoint(x, bb);
            }
            return VectorView<T>(std::move(x));
        }, "b"_a)
        // Report the concrete class (ILU0_f64, SSOR_f64, ...) rather than the
        // erased base, which is what a caller sees and constructs.
        .def("__repr__", [](nb::handle self) {
            const PCBase<T>& p = nb::cast<const PCBase<T>&>(self);
            std::string cls = nb::cast<std::string>(self.type().attr("__name__"));
            return "mtl5.sparse." + cls + "(n=" + std::to_string(p.size()) +
                   (p.is_symmetric() ? ", symmetric" : ", non-symmetric") + ")";
        });
}

void require_square(const SMat<double>&) {}

/// Whether this preconditioner will be symmetric. For the kinds whose structure
/// follows A, that is a property of A and is settled once, at construction.
template <typename T>
bool pc_symmetry(const SMat<T>& A, bool always) {
    if (always) return true;
    nogil guard;
    return mtl::is_symmetric(A);
}

template <typename PCType, typename T>
nb::class_<PCImpl<PCType, T>, PCBase<T>> pc_class(nb::module_& m,
                                                  const char* py_name,
                                                  const char* doc) {
    const std::string name = std::string(py_name) + "_" + type_suffix<T>();
    return nb::class_<PCImpl<PCType, T>, PCBase<T>>(m, name.c_str(), doc);
}

/// The single-argument kinds: constructed from A alone.
template <typename PCType, typename T>
void bind_simple_pc(nb::module_& m, const char* py_name, const char* kind,
                    bool always_symmetric, const char* doc) {
    using Impl = PCImpl<PCType, T>;
    pc_class<PCType, T>(m, py_name, doc)
        .def("__init__", [kind, always_symmetric](Impl* self, const SMat<T>& A) {
            if (A.num_rows() != A.num_cols())
                throw std::invalid_argument("preconditioner: matrix must be square");
            const bool sym = pc_symmetry(A, always_symmetric);
            nogil guard;
            new (self) Impl(A, sym, kind);
        }, "A"_a);
}

template <typename T>
void register_solvers(nb::module_& m) {
    m.def("_krylov", [](const std::string& solver, const SMat<T>& A,
                        const PCBase<T>& M, const VectorView<T>& b,
                        double rtol, int maxiter, int restart, int ell, int s,
                        std::optional<nb::callable> callback) {
        const Solver which = parse_solver(solver);
        if (A.num_rows() != A.num_cols())
            throw std::invalid_argument(solver + ": A must be square");
        if (A.num_rows() != b.vec.size())
            throw std::invalid_argument(solver + ": A.num_rows must equal len(b)");
        if (M.size() != A.num_rows())
            throw std::invalid_argument(
                solver + ": preconditioner size " + std::to_string(M.size()) +
                " does not match A (" + std::to_string(A.num_rows()) + ")");
        // MTL5 takes ell and s as std::size_t, so a negative int wrapped to a
        // huge one: bicgstab_ell(ell=-1) crashed and idr_s(s=-1) ran (#285).
        // Each is checked only for the solver that reads it.
        if (!(std::isfinite(rtol) && rtol >= 0.0))
            throw std::invalid_argument(
                solver + ": rtol must be finite and >= 0, got " + std::to_string(rtol));
        if (maxiter < 0)
            throw std::invalid_argument(
                solver + ": maxiter must be >= 0, got " + std::to_string(maxiter));
        if (which == Solver::gmres && restart < 1)
            throw std::invalid_argument(
                solver + ": restart must be at least 1, got " + std::to_string(restart));
        if (which == Solver::bicgstab_ell && ell < 1)
            throw std::invalid_argument(
                solver + ": ell must be at least 1, got " + std::to_string(ell));
        if (which == Solver::idr_s && s < 1)
            throw std::invalid_argument(
                solver + ": s must be at least 1, got " + std::to_string(s));
        if constexpr (std::is_same_v<T, double>)
            require_exact_adjoint(which, &M, nullptr, solver);
        else
            require_exact_adjoint(which, nullptr, &M, solver);

        Vec<T> bb(b.vec.size());
        for (std::size_t i = 0; i < b.vec.size(); ++i) bb[i] = b.vec[i];
        return run_solver<T>(which, A, M, bb, static_cast<T>(rtol), maxiter,
                             restart, ell, s, callback ? &*callback : nullptr);
    }, "solver"_a, "A"_a, "M"_a, "b"_a, "rtol"_a, "maxiter"_a,
       "restart"_a = 30, "ell"_a = 2, "s"_a = 4, "callback"_a = nb::none(),
       "Internal Krylov dispatch — use mtl5.sparse.cg() and friends. Returns "
       "(x, info, iterations, residual, norm_b, history): residual is the "
       "true ||b - Ax||, history the norm the solver tested at each "
       "iteration from 0.");
}

template <typename T>
void register_for(nb::module_& m) {
    register_preconditioners<T>(m);

    // Structurally symmetric regardless of A.
    bind_simple_pc<pc::identity<SMat<T>>, T>(m, "Identity", "identity", true,
        "Identity preconditioner -- a no-op, for running a solver unpreconditioned");
    bind_simple_pc<pc::diagonal<SMat<T>>, T>(m, "Diagonal", "diagonal", true,
        "Jacobi / diagonal preconditioner");
    bind_simple_pc<pc::ic_0<T>, T>(m, "IC0", "ic0", true,
        "Incomplete Cholesky with no fill-in, for symmetric positive definite A");
    bind_simple_pc<pc::ildl<T>, T>(m, "ILDL", "ildl", true,
        "Incomplete LDL^T, for symmetric indefinite A");

    // Symmetric only when A is; settled at construction.
    bind_simple_pc<pc::ilu_0<T>, T>(m, "ILU0", "ilu0", false,
        "Incomplete LU with no fill-in");

    using SSORImpl = PCImpl<pc::ssor<SMat<T>>, T>;
    pc_class<pc::ssor<SMat<T>>, T>(m, "SSOR",
        "Symmetric successive over-relaxation")
        .def("__init__", [](SSORImpl* self, const SMat<T>& A, double omega) {
            if (A.num_rows() != A.num_cols())
                throw std::invalid_argument("SSOR: matrix must be square");
            if (!(omega > 0.0 && omega < 2.0))
                throw nb::value_error("SSOR: omega must lie in (0, 2)");
            const bool sym = pc_symmetry(A, false);
            nogil guard;
            new (self) SSORImpl(A, sym, "ssor", static_cast<T>(omega));
        }, "A"_a, "omega"_a = 1.0);

    using ILUTImpl = PCImpl<pc::ilut<T>, T>;
    pc_class<pc::ilut<T>, T>(m, "ILUT",
        "Incomplete LU with a drop threshold and a fill limit per row")
        .def("__init__", [](ILUTImpl* self, const SMat<T>& A, std::size_t fill,
                            double tau) {
            if (A.num_rows() != A.num_cols())
                throw std::invalid_argument("ILUT: matrix must be square");
            const bool sym = pc_symmetry(A, false);
            nogil guard;
            new (self) ILUTImpl(A, sym, "ilut", fill, static_cast<T>(tau));
        }, "A"_a, "fill"_a = 10, "tau"_a = 1e-4);

    using BDImpl = PCImpl<pc::block_diagonal<SMat<T>>, T>;
    pc_class<pc::block_diagonal<SMat<T>>, T>(m, "BlockDiagonal",
        "Block Jacobi with a fixed block size")
        .def("__init__", [](BDImpl* self, const SMat<T>& A, std::size_t block_size) {
            if (A.num_rows() != A.num_cols())
                throw std::invalid_argument("BlockDiagonal: matrix must be square");
            if (block_size == 0)
                throw nb::value_error("BlockDiagonal: block_size must be >= 1");
            const bool sym = pc_symmetry(A, false);
            nogil guard;
            new (self) BDImpl(A, sym, "block_diagonal", block_size);
        }, "A"_a, "block_size"_a);

    register_solvers<T>(m);
}

}  // namespace

// ===========================================================================
void register_krylov(nb::module_& m) {
    register_for<float>(m);
    register_for<double>(m);

    m.def("solvers", []() {
        return std::vector<std::string>{
            "cg", "bicg", "bicgstab", "bicgstab_ell", "cgs",
            "gmres", "idr_s", "minres", "qmr", "tfqmr"};
    }, "The Krylov solvers available to mtl5.sparse.iterative_solve()");

    // mtl5.mixed.iterative_refine refines through anything exposing .n and
    // .factor().solve(x, b). ILU(0) and IC(0) moved into this TU, so their
    // overloads are re-registered here rather than left dangling.
    nb::module_ mx = nb::borrow<nb::module_>(m.attr("mixed"));
    mx.def("iterative_refine",
           &sparse_refine_through<PCImpl<pc::ilu_0<double>, double>>,
           "A"_a, "M"_a, "b"_a, "max_iter"_a = 20, "rel_tol"_a = nb::none(),
           "scaled"_a = false, "patience"_a = 3);
    mx.def("iterative_refine",
           &sparse_refine_through<PCImpl<pc::ic_0<double>, double>>,
           "A"_a, "M"_a, "b"_a, "max_iter"_a = 20, "rel_tol"_a = nb::none(),
           "scaled"_a = false, "patience"_a = 3);

    m.def("preconditioners", []() {
        return std::vector<std::string>{
            "identity", "diagonal", "ic0", "ildl",
            "ilu0", "ssor", "ilut", "block_diagonal"};
    }, "The preconditioners accepted as M=");
}
