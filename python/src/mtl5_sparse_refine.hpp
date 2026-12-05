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

/// Normwise backward error ||b - A x||inf / (||A||inf ||x||inf + ||b||inf) of
/// a sparse system, in double. NaN when x is not finite: MTL5's dense version
/// takes the norms with std::max, which drops a NaN and would report 0.
inline double sparse_backward_error(const mtl::mat::compressed2D<double>& A,
                                    const mtl::vec::dense_vector<double>& x,
                                    const mtl::vec::dense_vector<double>& b) {
    const std::size_t n = A.num_rows();
    const auto& st = A.ref_major(); const auto& ix = A.ref_minor(); const auto& v = A.ref_data();
    double rnorm = 0.0, anorm = 0.0, xnorm = 0.0, bnorm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return std::numeric_limits<double>::quiet_NaN();
        double ax = 0.0, rowsum = 0.0;
        for (std::size_t k = st[i]; k < st[i + 1]; ++k) {
            ax += v[k] * x[ix[k]];
            rowsum += std::abs(v[k]);
        }
        rnorm = std::max(rnorm, std::abs(b[i] - ax));
        anorm = std::max(anorm, rowsum);
        xnorm = std::max(xnorm, std::abs(x[i]));
        bnorm = std::max(bnorm, std::abs(b[i]));
    }
    const double denom = anorm * xnorm + bnorm;
    return denom > 0.0 ? rnorm / denom : rnorm;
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
