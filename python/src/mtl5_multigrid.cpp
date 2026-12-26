// mtl5-python -- smoothers, grid transfer, and multigrid.
//
// Three groups, and one shape decision in each.
//
// **Smoothers** are seven class templates upstream (jacobi, gauss_seidel and
// sor, each of the latter two with backward and symmetric variants). They share
// one interface -- `x = M(x, b)`, a relaxation sweep in place -- so they are
// bound as a single `smooth(A, x, b, kind=...)` rather than seven classes.
// Construction scans A for its diagonal, which costs about two thirds of a
// sweep (2.7 ms against 4.3 ms at n = 2^20), so a smoother is built once per
// smooth() call and once per level per cycle call, never per sweep (#223).
//
// **Grid transfer** is bound as-is, plus a `galerkin(R, A, P)` that upstream
// does not provide. Building the coarse operator is what multigrid's own
// constructor asks for, and the obvious spelling -- `R * A * P` -- goes through
// operator* on two compressed2D, which returns a *dense* matrix. At fine-grid
// size that is exactly the intermediate you cannot afford, so `galerkin` forms
// the triple product staying sparse throughout.
//
// **multigrid** takes level matrices, restrictors, prolongators, a smoother
// factory and a coarse solver. Handing all five to Python would put the burden
// of building a consistent hierarchy on the caller, so `multigrid_1d(A, ...)`
// builds it: standard 1-D coarsening, Galerkin coarse operators, the chosen
// smoother at every level, and a direct solve on the coarsest level (a sparse
// LU factored once, at build time; see Multigrid::coarse_lu). The raw
// constructor stays unbound until there is a caller who needs a hierarchy this
// does not produce.
//
// Note mg/multigrid.hpp is not self-contained -- it uses `A * x` without
// including mat/operators.hpp (stillwater-sc/mtl5#401), so that include comes
// first below and must stay there until the fix lands.

#include "mtl5_types.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <mtl/mat/inserter.hpp>
#include <mtl/mat/operators.hpp>   // must precede multigrid.hpp -- mtl5#401
#include <mtl/itl/mg/multigrid.hpp>
#include <mtl/itl/mg/prolongation.hpp>
#include <mtl/itl/mg/restriction.hpp>
#include <mtl/itl/smoother/gauss_seidel.hpp>
#include <mtl/itl/smoother/jacobi.hpp>
#include <mtl/itl/smoother/sor.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/sparse/factorization/sparse_lu.hpp>
#include <mtl/sparse/ordering/amd.hpp>

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nb::literals;

namespace {

namespace sm = mtl::itl::smoother;
namespace mg = mtl::itl::mg;

using SMat = mtl::mat::compressed2D<double>;
using Vec  = mtl::vec::dense_vector<double>;

const char* const kSmootherHelp =
    "valid smoothers: 'jacobi', 'gauss_seidel', 'backward_gauss_seidel', "
    "'symmetric_gauss_seidel', 'sor', 'backward_sor', 'symmetric_sor'";

bool is_sor_family(const std::string& kind) {
    return kind == "sor" || kind == "backward_sor" || kind == "symmetric_sor";
}

/// Refuse parameters the smoothers would accept and then diverge on. SOR
/// converges only for 0 < omega < 2 (Kahan), and outside it the iterates grow
/// with every sweep instead of failing. Called before the GIL is released.
void check_omega(const std::string& kind, double omega) {
    if (is_sor_family(kind) && !(omega > 0.0 && omega < 2.0))
        throw std::invalid_argument(
            "'" + kind + "' needs 0 < omega < 2, got " + std::to_string(omega));
}

/// One relaxation sweep, in place on x.
using SmoothFn = std::function<void(Vec&, const Vec&)>;

/// Smoothers built since the module loaded, read by mg._smoother_builds():
/// the tests pin that a cycle call builds one per level whatever its cycles
/// and sweeps (#223, #235). A timing test could not tell that from one per
/// sweep, which costs only about 1.7x as much.
std::atomic<std::size_t> g_smoother_builds{0};

/// Build the named smoother for A once. The result is copyable, as
/// mg::multigrid needs (it copies what the factory returns), and its copies
/// share one smoother. It keeps a reference to A, which must outlive it.
SmoothFn make_smoother(const std::string& kind, const SMat& A, double omega) {
    g_smoother_builds.fetch_add(1, std::memory_order_relaxed);
    auto wrap = [](auto ptr) -> SmoothFn {
        return [ptr](Vec& x, const Vec& b) { (*ptr)(x, b); };
    };
    if (kind == "jacobi")                 return wrap(std::make_shared<sm::jacobi<SMat>>(A));
    if (kind == "gauss_seidel")           return wrap(std::make_shared<sm::gauss_seidel<SMat>>(A));
    if (kind == "backward_gauss_seidel")  return wrap(std::make_shared<sm::backward_gauss_seidel<SMat>>(A));
    if (kind == "symmetric_gauss_seidel") return wrap(std::make_shared<sm::symmetric_gauss_seidel<SMat>>(A));
    if (kind == "sor")                    return wrap(std::make_shared<sm::sor<SMat>>(A, omega));
    if (kind == "backward_sor")           return wrap(std::make_shared<sm::backward_sor<SMat>>(A, omega));
    if (kind == "symmetric_sor")          return wrap(std::make_shared<sm::symmetric_sor<SMat>>(A, omega));
    throw std::invalid_argument("unknown smoother '" + kind + "'; " + kSmootherHelp);
}

/// Run `sweeps` relaxation sweeps of the named smoother, in place on x.
void apply_smoother(const std::string& kind, const SMat& A, Vec& x, const Vec& b,
                    int sweeps, double omega) {
    const SmoothFn s = make_smoother(kind, A, omega);
    for (int i = 0; i < sweeps; ++i) s(x, b);
}

/// Sparse triple product R * A * P, formed without a dense intermediate.
SMat galerkin(const SMat& R, const SMat& A, const SMat& P) {
    // All four conditions, not just the chaining ones: the result and the row
    // buffer below are nc x nc, indexed by P's column indices, so a P with
    // more columns than R has rows wrote past both.
    if (A.num_rows() != A.num_cols() || R.num_cols() != A.num_rows() ||
        A.num_cols() != P.num_rows() || P.num_cols() != R.num_rows())
        throw std::invalid_argument(
            "galerkin: shapes must chain as R(c x f) A(f x f) P(f x c); got R " +
            std::to_string(R.num_rows()) + "x" + std::to_string(R.num_cols()) +
            ", A " + std::to_string(A.num_rows()) + "x" + std::to_string(A.num_cols()) +
            ", P " + std::to_string(P.num_rows()) + "x" + std::to_string(P.num_cols()));
    const std::size_t nc = R.num_rows();
    // (RA)(i, :) = sum_k R(i,k) * A(k, :), accumulated in a dense row buffer
    // that is nc-wide only after the second product, so nothing fine-sized is
    // materialised in full.
    const auto& rs = R.ref_major(); const auto& ri = R.ref_minor(); const auto& rv = R.ref_data();
    const auto& as = A.ref_major(); const auto& ai = A.ref_minor(); const auto& av = A.ref_data();
    const auto& ps = P.ref_major(); const auto& pi = P.ref_minor(); const auto& pv = P.ref_data();

    SMat out(nc, nc);
    {
        mtl::mat::inserter<SMat> ins(out);
        std::vector<double> row(nc, 0.0);
        std::vector<std::size_t> touched;
        for (std::size_t i = 0; i < nc; ++i) {
            touched.clear();
            for (std::size_t kk = rs[i]; kk < rs[i + 1]; ++kk) {
                const std::size_t k = ri[kk];
                const double rik = rv[kk];
                for (std::size_t mm = as[k]; mm < as[k + 1]; ++mm) {
                    const std::size_t mcol = ai[mm];
                    const double a = rik * av[mm];
                    // ...then straight through P, so the fine index never
                    // reaches the buffer.
                    for (std::size_t pp = ps[mcol]; pp < ps[mcol + 1]; ++pp) {
                        const std::size_t j = pi[pp];
                        if (row[j] == 0.0) touched.push_back(j);
                        row[j] += a * pv[pp];
                    }
                }
            }
            for (std::size_t j : touched)
                if (row[j] != 0.0) { ins[i][j] << row[j]; row[j] = 0.0; }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Multigrid, with the hierarchy built for the caller
// ---------------------------------------------------------------------------
struct Multigrid {
    std::vector<SMat> levels, restrictors, prolongators;
    std::string smoother;
    double omega;
    int nu_pre, nu_post;
    std::size_t n;
    /// The coarsest level, factored once by build_1d. The coarse solve used to
    /// be a fixed 200 smoother sweeps, which solves a level of a few rows but
    /// not the 255 rows the default n_levels=3 leaves at n = 1023: the V-cycle
    /// then converged at 0.93 per cycle instead of about 0.1 (#286). Shared, so
    /// copies of the hierarchy reuse one factor. Empty when the coarsest level
    /// is singular (an LU without a usable pivot), and then the sweeps remain.
    std::shared_ptr<const mtl::sparse::factorization::lu_numeric<double>> coarse_lu;

    /// Rebuilt per call: mg::multigrid holds references into the vectors above
    /// and captures the factory lambdas, so keeping one alive across calls
    /// would mean pinning all of that. The smoothers are built here, once per
    /// level, and reused by every sweep of every cycle in the call; building
    /// one per sweep cost about two thirds of a sweep each time (#223).
    template <typename F>
    void with_solver(F&& f) {
        const std::string kind = smoother;
        const double w = omega;
        // mg::multigrid passes its own copy of each level, which lives as
        // long as the solver, so the smoother's reference to it stays valid.
        auto factory = [kind, w](const SMat& M) { return make_smoother(kind, M, w); };
        const SmoothFn coarse_sweep = coarse_lu ? SmoothFn{}
                                                : make_smoother(kind, levels.back(), w);
        auto coarse = [lu = coarse_lu, coarse_sweep](Vec& x, const Vec& b) {
            if (lu) { lu->solve(x, b); return; }
            for (int i = 0; i < 200; ++i) coarse_sweep(x, b);
        };
        mg::multigrid<double> solver(levels, restrictors, prolongators,
                                     factory, coarse, nu_pre, nu_post);
        f(solver);
    }
};

Multigrid build_1d(const SMat& A, int n_levels, const std::string& smoother,
                   double omega, int nu_pre, int nu_post) {
    if (A.num_rows() != A.num_cols())
        throw std::invalid_argument("multigrid_1d: A must be square");
    if (n_levels < 2)
        throw nb::value_error("multigrid_1d: n_levels must be at least 2");
    if (nu_pre < 0 || nu_post < 0)
        throw nb::value_error("multigrid_1d: nu_pre and nu_post must be >= 0");
    check_omega(smoother, omega);
    // Validate the smoother name up front rather than on the first cycle.
    { Vec probe_x(1, 0.0), probe_b(1, 0.0); SMat one(1, 1);
      { mtl::mat::inserter<SMat> ins(one); ins[0][0] << 1.0; }
      apply_smoother(smoother, one, probe_x, probe_b, 1, omega); }

    // Full-weighting restriction maps 2 m + 1 fine points onto m coarse ones, so
    // an even A cannot be coarsened at all. Said here, rather than left to
    // make_restriction_1d's message, which names a parameter the caller never
    // passed (#286).
    if (A.num_rows() >= 4 && A.num_rows() % 2 == 0)
        throw std::invalid_argument(
            "multigrid_1d: A must have an odd number of rows (2^k - 1 coarsens "
            "k - 2 times, down to 3), got " + std::to_string(A.num_rows()));

    Multigrid M;
    M.smoother = smoother; M.omega = omega;
    M.nu_pre = nu_pre; M.nu_post = nu_post; M.n = A.num_rows();
    M.levels.push_back(A);
    for (int l = 1; l < n_levels; ++l) {
        const SMat& fine = M.levels.back();
        if (fine.num_rows() < 4) break;         // no useful coarsening left
        if (fine.num_rows() % 2 == 0) break;    // even: cannot be coarsened
        SMat R = mg::make_restriction_1d(fine.num_rows());
        SMat P = mg::make_prolongation_1d(R.num_rows());
        M.levels.push_back(galerkin(R, fine, P));
        M.restrictors.push_back(std::move(R));
        M.prolongators.push_back(std::move(P));
    }
    if (M.levels.size() < 2)
        throw nb::value_error(
            "multigrid_1d: the matrix is too small to coarsen; needs at least "
            "4 rows");
    {
        namespace fact = mtl::sparse::factorization;
        const SMat& coarsest = M.levels.back();
        nogil guard;
        try {
            auto sym = fact::sparse_lu_symbolic(coarsest, mtl::sparse::ordering::amd{});
            M.coarse_lu = std::make_shared<const fact::lu_numeric<double>>(
                fact::sparse_lu_numeric(coarsest, sym));
        } catch (const std::runtime_error&) {
            // A singular coarsest level (from a singular A): keep the sweeps,
            // which is what this did before, rather than refuse the hierarchy.
        }
    }
    return M;
}

}  // namespace

// ===========================================================================
void register_multigrid(nb::module_& m) {
    nb::module_ g = m.def_submodule(
        "mg", "Smoothers, grid transfer operators and multigrid");

    g.def("smooth", [](const SMat& A, const VectorView<double>& x,
                       const VectorView<double>& b, const std::string& kind,
                       int sweeps, double omega) {
        if (A.num_rows() != A.num_cols())
            throw std::invalid_argument("smooth: A must be square");
        if (x.vec.size() != A.num_rows() || b.vec.size() != A.num_rows())
            throw std::invalid_argument("smooth: x and b must match A");
        if (sweeps < 1) throw nb::value_error("smooth: sweeps must be >= 1");
        check_omega(kind, omega);
        Vec out(A.num_rows()), rhs(A.num_rows());
        for (std::size_t i = 0; i < A.num_rows(); ++i) {
            out[i] = x.vec[i];
            rhs[i] = b.vec[i];
        }
        {
            nogil guard;
            apply_smoother(kind, A, out, rhs, sweeps, omega);
        }
        return VectorView<double>(std::move(out));
    }, "A"_a, "x"_a, "b"_a, "kind"_a = "gauss_seidel", "sweeps"_a = 1,
       "omega"_a = 1.0,
       "Run relaxation sweeps of `kind` on A x = b, starting from x. Returns "
       "the updated x; the input is not modified. `omega` applies to the SOR "
       "variants, which need 0 < omega < 2, and is ignored by the others.");

    g.def("smoothers", []() {
        return std::vector<std::string>{
            "jacobi", "gauss_seidel", "backward_gauss_seidel",
            "symmetric_gauss_seidel", "sor", "backward_sor", "symmetric_sor"};
    }, "The smoothers accepted by smooth() and multigrid_1d()");

    g.def("_smoother_builds", []() {
        return g_smoother_builds.load(std::memory_order_relaxed);
    }, "Smoothers constructed since import; a test hook, not a public API.");

    g.def("make_restriction_1d", &mg::make_restriction_1d, "n_fine"_a,
          "Full-weighting restriction from n_fine to (n_fine - 1) / 2 points");
    g.def("make_prolongation_1d", &mg::make_prolongation_1d, "n_coarse"_a,
          "Linear interpolation from n_coarse to 2 * n_coarse + 1 points");

    g.def("restrict", [](const SMat& R, const VectorView<double>& v) {
        if (R.num_cols() != v.vec.size())
            throw std::invalid_argument("restrict: R.num_cols must equal len(v)");
        Vec in(v.vec.size());
        for (std::size_t i = 0; i < v.vec.size(); ++i) in[i] = v.vec[i];
        nogil guard;
        return VectorView<double>(mg::restrict(R, in));
    }, "R"_a, "v"_a, "Restrict a fine-grid vector to the coarse grid");

    g.def("prolongate", [](const SMat& P, const VectorView<double>& v) {
        if (P.num_cols() != v.vec.size())
            throw std::invalid_argument("prolongate: P.num_cols must equal len(v)");
        Vec in(v.vec.size());
        for (std::size_t i = 0; i < v.vec.size(); ++i) in[i] = v.vec[i];
        nogil guard;
        return VectorView<double>(mg::prolongate(P, in));
    }, "P"_a, "v"_a, "Interpolate a coarse-grid vector to the fine grid");

    g.def("galerkin", [](const SMat& R, const SMat& A, const SMat& P) {
        nogil guard;
        return galerkin(R, A, P);
    }, "R"_a, "A"_a, "P"_a,
       "Coarse-grid operator R A P, formed sparsely. Spelling it as R @ A @ P "
       "instead would go through a sparse-times-sparse product that returns a "
       "dense matrix, materialising a fine-sized intermediate.");

    // -- the hierarchy ------------------------------------------------------
    nb::class_<Multigrid>(g, "Multigrid",
        "A multigrid hierarchy built by multigrid_1d()")
        .def_prop_ro("n", [](const Multigrid& M) { return M.n; })
        .def_prop_ro("n_levels", [](const Multigrid& M) { return M.levels.size(); })
        .def_prop_ro("level_sizes", [](const Multigrid& M) {
            std::vector<std::size_t> out;
            for (const auto& L : M.levels) out.push_back(L.num_rows());
            return out;
        }, "Rows at each level, finest first")
        .def_prop_ro("smoother", [](const Multigrid& M) { return M.smoother; })
        .def_prop_ro("coarse_solve", [](const Multigrid& M) {
            return std::string(M.coarse_lu ? "lu" : "sweeps");
        }, "How the coarsest level is solved: 'lu', a sparse LU factored once "
           "when the hierarchy was built, or 'sweeps', 200 smoother sweeps, when "
           "that level is singular")
        .def("vcycle", [](Multigrid& M, const VectorView<double>& x,
                          const VectorView<double>& b, int cycles) {
            if (x.vec.size() != M.n || b.vec.size() != M.n)
                throw std::invalid_argument("vcycle: x and b must match the hierarchy");
            if (cycles < 1) throw nb::value_error("vcycle: cycles must be >= 1");
            Vec xx(M.n), bb(M.n);
            for (std::size_t i = 0; i < M.n; ++i) { xx[i] = x.vec[i]; bb[i] = b.vec[i]; }
            {
                nogil guard;
                M.with_solver([&](auto& s) {
                    for (int c = 0; c < cycles; ++c) s.vcycle(xx, bb);
                });
            }
            return VectorView<double>(std::move(xx));
        }, "x"_a, "b"_a, "cycles"_a = 1, "Run V-cycles, returning the updated x")
        .def("wcycle", [](Multigrid& M, const VectorView<double>& x,
                          const VectorView<double>& b, int cycles) {
            if (x.vec.size() != M.n || b.vec.size() != M.n)
                throw std::invalid_argument("wcycle: x and b must match the hierarchy");
            if (cycles < 1) throw nb::value_error("wcycle: cycles must be >= 1");
            Vec xx(M.n), bb(M.n);
            for (std::size_t i = 0; i < M.n; ++i) { xx[i] = x.vec[i]; bb[i] = b.vec[i]; }
            {
                nogil guard;
                M.with_solver([&](auto& s) {
                    for (int c = 0; c < cycles; ++c) s.wcycle(xx, bb);
                });
            }
            return VectorView<double>(std::move(xx));
        }, "x"_a, "b"_a, "cycles"_a = 1,
           "Run W-cycles -- two coarse-grid corrections per level instead of "
           "one, which costs more per cycle and is more robust")
        .def("__repr__", [](const Multigrid& M) {
            std::string s = "mtl5.mg.Multigrid(n=" + std::to_string(M.n) +
                            ", levels=" + std::to_string(M.levels.size()) +
                            ", smoother='" + M.smoother + "')";
            return s;
        });

    g.def("multigrid_1d", &build_1d, "A"_a, "n_levels"_a = 3,
          "smoother"_a = "gauss_seidel", "omega"_a = 1.0,
          "nu_pre"_a = 2, "nu_post"_a = 2,
          "Build a geometric multigrid hierarchy for a 1-D-structured matrix.\n\n"
          "Coarsens with standard 1-D full-weighting restriction and linear "
          "interpolation, forming each coarse operator as the Galerkin product "
          "R A P. Each coarsening maps 2 m + 1 rows onto m, so A must have an "
          "odd number of rows (at least 4): an even A raises ValueError. 2^k - 1 "
          "rows coarsen k - 2 times, down to 3 (15 gives 15, 7, 3). Coarsening stops early at a level "
          "with fewer than 4 rows or an even number of them, so n_levels is an "
          "upper bound -- check `level_sizes`. The coarsest level is solved "
          "directly, by a sparse LU factored here, once (`coarse_solve` is "
          "'lu'); if that level is singular it falls back to 200 smoother "
          "sweeps ('sweeps'). `nu_pre` and `nu_post` (the smoothing sweeps "
          "before and after each coarse-grid correction) must be >= 0, and an "
          "SOR smoother needs 0 < omega < 2.");
}
