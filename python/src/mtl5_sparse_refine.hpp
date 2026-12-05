#pragma once
// Sparse iterative refinement, bound once for every factorization kind.
//
// mtl::sparse::iterative_refine drives any object exposing solve(dx, r), so the
// binding is generic over a wrapper type that provides factor(). That covers
// the ILU(0)/IC(0) preconditioners and the sparse direct factorizations alike.
//
// The interesting case is a factor whose Value is NARROWER than the residual
// precision: lu_numeric::solve casts the RHS down to its own Value, solves, and
// writes back, so a float32 (or lower) factorization refined against a float64
// residual is the mixed-precision workflow with no extra machinery.
//
// `converged` by default (#223). MTL5 sets it only when a positive rel_tol on
// ||r||inf / ||b||inf is met, and that ratio's floor grows with ||A|| ||x|| /
// ||b||, so no fixed rel_tol means "solved" for every system. With rel_tol
// left at None (or 0) the refinement runs until it stops improving (MTL5's rel_tol =
// 0) and `converged` reports whether the normwise backward error of the result,
// ||r|| / (||A|| ||x|| + ||b||), is at most float64's epsilon: the result is
// then the exact solution of a system within rounding of the given one. An
// explicit rel_tol keeps MTL5's stopping test and its meaning of `converged`.

#include "mtl5_types.hpp"

#include <nanobind/stl/optional.h>

#include <mtl/sparse/iterative_refine.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

/// Shared lock on a direct factorization's `mtx` (see FactorLock in
/// mtl5_sparse_direct.cpp), so a concurrent refactor() cannot replace the
/// factor mid-refinement. The preconditioners have no refactor and no mutex,
/// so for them this is an empty lock.
template <typename Wrap>
std::shared_lock<std::shared_mutex> factor_read_lock(const Wrap& M) {
    if constexpr (requires { M.mtx; })
        return std::shared_lock<std::shared_mutex>(M.mtx);
    else
        return {};
}

/// The backward error at or below which a default refinement reports converged.
inline constexpr double kRefineBackwardTol = std::numeric_limits<double>::epsilon();

inline bool all_finite(const double* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

/// `converged` as reported to Python: MTL5's flag when the caller gave a
/// positive rel_tol, otherwise the backward-error test described at the top.
/// An explicit 0 was the old default and MTL5 reads it as "no test", so it
/// counts as None rather than as a flag that can never be set.
inline bool refine_converged(const std::optional<double>& rel_tol, bool mtl_converged,
                             double backward_error) {
    if (rel_tol && *rel_tol > 0.0) return mtl_converged;
    return std::isfinite(backward_error) && backward_error <= kRefineBackwardTol;
}

/// max() that keeps a NaN. std::max(m, NaN) returns m, which is how MTL5's
/// normwise_backward_error reports 0 for an all-NaN x.
inline double nan_max(double m, double v) { return (v > m || std::isnan(v)) ? v : m; }

/// Normwise backward error ||b - A x||inf / (||A||inf ||x||inf + ||b||inf),
/// in double, for any matrix given as a row visitor: rows(i, f) calls
/// f(a_ij, j) for each stored entry of row i.
///
/// NaN, never 0, when it cannot be computed. A non-finite input gives NaN.
/// When a norm or the denominator overflows -- entries near the double range,
/// or a factor that does not match A driving x huge -- the ratio rnorm / inf
/// would be 0 and look converged. That case is redone with A scaled by
/// alpha and x by beta (powers of two, exact): the residual and the
/// denominator both scale by alpha * beta, so the ratio is unchanged and the
/// scaled norms are at most n. If even that overflows, the result is NaN.
template <typename Rows>
double backward_error_from_rows(std::size_t n, Rows&& rows, const double* x,
                                const double* b) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    if (!all_finite(x, n) || !all_finite(b, n)) return nan;
    auto pass = [&](double alpha, double beta) {
        double rnorm = 0.0, anorm = 0.0, xnorm = 0.0, bnorm = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double ax = 0.0, rowsum = 0.0;
            rows(i, [&](double a, std::size_t j) {
                a *= alpha;
                ax += a * (beta * x[j]);
                rowsum += std::abs(a);
            });
            const double bi = (alpha * beta) * b[i];
            rnorm = nan_max(rnorm, std::abs(bi - ax));
            anorm = nan_max(anorm, rowsum);
            xnorm = nan_max(xnorm, std::abs(beta * x[i]));
            bnorm = nan_max(bnorm, std::abs(bi));
        }
        return std::pair<double, double>(rnorm, anorm * xnorm + bnorm);
    };
    auto [rnorm, denom] = pass(1.0, 1.0);
    if (!std::isfinite(rnorm) || !std::isfinite(denom)) {
        double amax = 0.0, xmax = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            rows(i, [&](double a, std::size_t) { amax = nan_max(amax, std::abs(a)); });
            xmax = std::max(xmax, std::abs(x[i]));
        }
        if (!std::isfinite(amax)) return nan;
        int ea = 0, ex = 0;
        std::frexp(amax, &ea);
        std::frexp(xmax, &ex);
        std::tie(rnorm, denom) = pass(std::ldexp(1.0, -ea), std::ldexp(1.0, -ex));
        if (!std::isfinite(rnorm) || !std::isfinite(denom)) return nan;
    }
    return denom > 0.0 ? rnorm / denom : rnorm;
}

/// The backward error of a sparse system; see backward_error_from_rows.
inline double sparse_backward_error(const mtl::mat::compressed2D<double>& A,
                                    const mtl::vec::dense_vector<double>& x,
                                    const mtl::vec::dense_vector<double>& b) {
    const auto& st = A.ref_major(); const auto& ix = A.ref_minor(); const auto& v = A.ref_data();
    return backward_error_from_rows(
        A.num_rows(),
        [&](std::size_t i, auto&& f) {
            for (std::size_t k = st[i]; k < st[i + 1]; ++k) f(v[k], ix[k]);
        },
        x.size() ? &x[0] : nullptr, b.size() ? &b[0] : nullptr);
}

/// Refine x for A x = b through `M`, returning (x, info).
template <typename Wrap>
std::pair<nb::ndarray<nb::numpy, double, nb::ndim<1>>, nb::dict>
sparse_refine_through(const mtl::mat::compressed2D<double>& A, const Wrap& M,
                      nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> b_np,
                      int max_iter, std::optional<double> rel_tol, bool scaled,
                      int patience) {
    const std::size_t n = A.num_rows();
    if (A.num_cols() != n)
        throw std::invalid_argument("iterative_refine: A must be square");
    if (b_np.shape(0) != n)
        throw std::invalid_argument("iterative_refine: len(b) must match A");
    if (M.n != n)
        throw std::invalid_argument(
            "iterative_refine: factorization size " + std::to_string(M.n) +
            " does not match A (" + std::to_string(n) + ")");
    if (patience < 1)
        throw std::invalid_argument("iterative_refine: patience must be >= 1");
    if (rel_tol && !(*rel_tol >= 0.0))
        throw std::invalid_argument("iterative_refine: rel_tol must be >= 0 (or None)");
    const double* bp = b_np.data();
    // A NaN or inf in A or b gave an all-NaN x reported with rel_residual 0.
    if (!all_finite(bp, n) || !all_finite(A.ref_data().data(), A.nnz()))
        throw std::invalid_argument("iterative_refine: A and b must be finite");

    mtl::sparse::refine_options opt;
    opt.max_iter = max_iter;
    opt.rel_tol  = rel_tol.value_or(0.0);
    opt.scaled   = scaled;
    opt.patience = patience;

    double* buf = new double[n];
    mtl::sparse::refine_result res;
    double bwd = 0.0;
    try {
        nogil guard;
        auto lock = factor_read_lock(M);
        mtl::vec::dense_vector<double> b(n), x(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) b[i] = bp[i];
        res = mtl::sparse::iterative_refine(A, M.factor(), b, x, opt);
        for (std::size_t i = 0; i < n; ++i)
            if (!std::isfinite(x[i]))
                throw std::runtime_error(
                    "iterative_refine: the solution is not finite; the "
                    "factorization overflowed or broke down");
        bwd = sparse_backward_error(A, x, b);
        for (std::size_t i = 0; i < n; ++i) buf[i] = x[i];
    } catch (...) {
        delete[] buf;   // no capsule owns it yet
        throw;
    }

    std::size_t shape[1] = { n };
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    auto out = nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, 1, shape, owner);
    nb::dict d;
    d["iters"]        = res.iters;
    d["rel_residual"] = res.rel_residual;
    d["converged"]      = refine_converged(rel_tol, res.converged, bwd);
    d["backward_error"] = bwd;
    return std::make_pair(out, d);
}

inline const char* const kRefineDoc =
    "Refine a solution of A x = b through a factorization M exposing solve(). "
    "A and b are float64 and must be finite; M may be a narrower precision, "
    "which is the mixed-precision workflow. Returns (x, info), info holding "
    "iters, rel_residual (||r||inf / ||b||inf), backward_error (||r||inf / "
    "(||A||inf ||x||inf + ||b||inf)) and converged.\n\n"
    "With rel_tol=None (the default) or 0, refinement runs until it stops improving "
    "(patience) or max_iter, and converged means backward_error <= float64 "
    "epsilon. A rel_tol > 0 instead stops once rel_residual <= rel_tol, and "
    "converged means that happened.";
