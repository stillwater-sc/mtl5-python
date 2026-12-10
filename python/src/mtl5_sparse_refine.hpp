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
// ||r|| / (||A|| ||x|| + ||b||), is at most float64's epsilon: the result then
// exactly solves (A + dA) x = b + db with ||dA|| <= eps ||A|| and
// ||db|| <= eps ||b|| (a normwise bound, not an entrywise one). An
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
#include <vector>

/// The symmetric matrix that A's lower triangle defines: L + L^T - diag(A),
/// with L = tril(A). The strictly upper entries of A are not read.
///
/// The symmetric factorizations (Cholesky, LDL^T, supernodal LDL^T) take their
/// pattern from P A P^T and their values from its lower triangle, so on their
/// own they read a mix of A's two triangles that depends on the fill-reducing
/// ordering P, and they raise on a matrix that stores only one triangle (#274).
/// Factoring this matrix instead gives them LAPACK's ?potrf convention: the
/// lower triangle is the matrix, whatever the ordering.
///
/// Each row of the result is sorted: row r holds A's row r up to the diagonal,
/// then A's column r below the diagonal, in row order.
template <typename T>
mtl::mat::compressed2D<T> lower_symmetric(const mtl::mat::compressed2D<T>& A) {
    using SMat = mtl::mat::compressed2D<T>;
    using size_type = typename SMat::size_type;
    const std::size_t n = A.num_rows();
    const auto& st = A.ref_major();
    const auto& ix = A.ref_minor();
    const auto& v  = A.ref_data();
    // lower[r]: entries of row r with column <= r. upper[r]: entries (i, r)
    // with i > r, which become (r, i).
    std::vector<size_type> lower(n, 0), upper(n, 0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = st[i]; k < st[i + 1]; ++k) {
            const std::size_t j = ix[k];
            if (j <= i) ++lower[i];
            if (j < i) ++upper[j];
        }
    std::vector<size_type> starts(n + 1, 0);
    for (std::size_t r = 0; r < n; ++r) starts[r + 1] = starts[r] + lower[r] + upper[r];
    const std::size_t nnz = starts[n];
    std::vector<size_type> idx(nnz);
    std::vector<T> val(nnz);
    std::vector<size_type> next(n);  // where row r's next mirrored entry goes
    for (std::size_t r = 0; r < n; ++r) next[r] = starts[r] + lower[r];
    for (std::size_t i = 0; i < n; ++i) {
        size_type at = starts[i];
        for (std::size_t k = st[i]; k < st[i + 1]; ++k) {
            const std::size_t j = ix[k];
            if (j > i) continue;
            idx[at] = static_cast<size_type>(j);
            val[at] = v[k];
            ++at;
            if (j < i) {
                idx[next[j]] = static_cast<size_type>(i);
                val[next[j]] = v[k];
                ++next[j];
            }
        }
    }
    return SMat(n, n, nnz, starts.data(), idx.data(), val.data());
}

/// Whether a factorization wrapper reads only A's lower triangle: it declares
/// `static constexpr bool lower_triangle = true`. iterative_refine then
/// computes its residuals with lower_symmetric(A), the matrix it factored.
template <typename Wrap>
inline constexpr bool reads_lower_triangle = requires { requires Wrap::lower_triangle; };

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

/// v * 2^e, exactly as std::ldexp rounds it, but a multiply when 2^e is a
/// normal double (`f` is then 2^e, else 0).
inline double scale2(double v, int e, double f) { return f != 0.0 ? v * f : std::ldexp(v, e); }
inline double pow2_or_zero(int e) { return (e >= -1000 && e <= 1000) ? std::ldexp(1.0, e) : 0.0; }

/// Exponent of the leading bit plus one (std::frexp's), or 0 for 0.
inline int exponent_of(double v) {
    int e = 0;
    if (v != 0.0) std::frexp(v, &e);
    return e;
}

/// Normwise backward error ||b - A x||inf / (||A||inf ||x||inf + ||b||inf),
/// in double, for any matrix given as a row visitor: rows(i, f) calls
/// f(a_ij, j) for each stored entry of row i. NaN if an input is not finite.
///
/// Computed on scaled copies so that it neither overflows nor underflows
/// into a wrong answer. Unscaled, a denominator that overflows made the ratio
/// rnorm / inf = 0, a perfect solution, and A x and ||A|| ||x|| that
/// underflow made it 0 / 0 -> 0 as well. A is scaled by 2^sa, x by 2^sx and b
/// by 2^(sa + sx), all powers of two, so the residual and the denominator
/// scale by the same 2^(sa + sx) and the ratio is unchanged. The exponents are
/// chosen so that every scaled entry is at most 1 and the larger of
/// ||A|| ||x|| and ||b|| is about 1: nothing overflows (the scaled norms are
/// at most n), and whatever underflows is below the rounding of the dominant
/// term. For ordinary inputs the scaling is exact and the result unchanged.
template <typename Rows>
double backward_error_from_rows(std::size_t n, Rows&& rows, const double* x,
                                const double* b) {
    if (!all_finite(x, n) || !all_finite(b, n)) return std::numeric_limits<double>::quiet_NaN();
    double amax = 0.0, xmax = 0.0, bmax = 0.0;
    bool a_finite = true;
    for (std::size_t i = 0; i < n; ++i) {
        rows(i, [&](double a, std::size_t) {
            if (!std::isfinite(a)) a_finite = false;
            else amax = std::max(amax, std::abs(a));
        });
        xmax = std::max(xmax, std::abs(x[i]));
        bmax = std::max(bmax, std::abs(b[i]));
    }
    if (!a_finite) return std::numeric_limits<double>::quiet_NaN();

    const bool has_ax = amax > 0.0 && xmax > 0.0;
    if (!has_ax && bmax == 0.0) return 0.0;   // A x = 0 and b = 0: r = 0
    const int ea = exponent_of(amax), ex = exponent_of(xmax), eb = exponent_of(bmax);
    int sa = -ea, sx = -ex, sb = -eb;
    if (has_ax) {
        const int k = bmax > 0.0 ? std::max(ea + ex, eb) : ea + ex;
        sx = -(k - ea);
        sb = -k;   // = sa + sx
    }
    // Without A x the denominator's first term is 0 whatever x's scale, so
    // A, x and b are each brought to about 1 independently.
    const double fa = pow2_or_zero(sa), fx = pow2_or_zero(sx), fb = pow2_or_zero(sb);

    double rnorm = 0.0, anorm = 0.0, xnorm = 0.0, bnorm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double ax = 0.0, rowsum = 0.0;
        rows(i, [&](double a, std::size_t j) {
            a = scale2(a, sa, fa);
            ax += a * scale2(x[j], sx, fx);
            rowsum += std::abs(a);
        });
        const double bi = scale2(b[i], sb, fb);
        rnorm = std::max(rnorm, std::abs(bi - ax));
        anorm = std::max(anorm, rowsum);
        xnorm = std::max(xnorm, std::abs(scale2(x[i], sx, fx)));
        bnorm = std::max(bnorm, std::abs(bi));
    }
    const double denom = anorm * xnorm + bnorm;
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
    // The symmetric factorizations factor the matrix A's lower triangle
    // defines, so the residuals must use it too (#274).
    std::optional<mtl::mat::compressed2D<double>> sym;
    if constexpr (reads_lower_triangle<Wrap>) sym.emplace(lower_symmetric(A));
    const mtl::mat::compressed2D<double>& Ar = sym ? *sym : A;

    const double* bp = b_np.data();
    // A NaN or inf in A or b gave an all-NaN x reported with rel_residual 0.
    if (!all_finite(bp, n) || !all_finite(Ar.ref_data().data(), Ar.nnz()))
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
        res = mtl::sparse::iterative_refine(Ar, M.factor(), b, x, opt);
        for (std::size_t i = 0; i < n; ++i)
            if (!std::isfinite(x[i]))
                throw std::runtime_error(
                    "iterative_refine: the solution is not finite; the "
                    "factorization overflowed or broke down");
        bwd = sparse_backward_error(Ar, x, b);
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
