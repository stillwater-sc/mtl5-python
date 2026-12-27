// mtl5-python -- the rest of the dense surface: eigen/SVD, BLAS levels 2 and 3,
// and the property predicates (MTL5 epics #202, #229, #244).
//
// The eigen and SVD entry points mirror numpy.linalg deliberately -- eigvals /
// eig / eigvalsh / eigh / svd / svdvals with the same return shapes -- because
// that is the vocabulary a caller already has. They return NumPy arrays rather
// than MTL5 containers: these are analysis results you read, not operands you
// chain, and the general eigenproblem is complex, which the MTL5 container
// bindings do not cover.
//
// Element types are float32/float64 here. The eigensolvers are available for
// custom number types upstream (the in-house QR path serves them), but the
// tolerance defaults and convergence behaviour want their own validation pass
// before being exposed for posit and friends.
//
// SVD was withheld on first release: mtl::svd / detail::singular_values
// returned all-NaN singular values for ~30% of ordinary symmetric matrices and
// was off by up to 143% on sigma_max for many of the rest
// (stillwater-sc/mtl5#337). Fixed upstream in MTL5 e437e4b/0cee70f and
// re-verified here before binding -- the same 200-matrix scan now shows 0 NaN
// cases and a worst sigma_max identity error of 5.8e-15, down from 1.427e+00.

#include "mtl5_types.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

// svd.hpp forms products with operator*, which lives here rather than being
// pulled in by svd.hpp itself.
#include <mtl/operation/operators.hpp>
#include <mtl/mat/operators.hpp>

#include <mtl/operation/svd.hpp>
#include <mtl/operation/eigenvalue.hpp>
#include <mtl/operation/eigenvalue_symmetric.hpp>
#include <mtl/operation/matrix_properties.hpp>
#include <mtl/operation/vector_properties.hpp>
#include <mtl/operation/factorization_properties.hpp>
#include <mtl/operation/spectral_properties.hpp>
#include <mtl/operation/ger.hpp>
#include <mtl/operation/symv.hpp>
#include <mtl/operation/trmv.hpp>
#include <mtl/operation/trsv.hpp>
#include <mtl/operation/trmm.hpp>
#include <mtl/operation/trsm.hpp>
#include <mtl/operation/symm.hpp>
#include <mtl/operation/syrk.hpp>
#include <mtl/operation/syr2k.hpp>

#include <complex>
#include <cmath>
#include <cstdio>
#include <limits>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nb::literals;

namespace {

// ---------------------------------------------------------------------------
// NumPy handoff helpers. Each allocates, fills, and hands ownership to a
// capsule; the GIL is held throughout, so no nogil regions here.
// ---------------------------------------------------------------------------
nb::ndarray<nb::numpy, double, nb::ndim<1>> to_numpy_1d(const std::vector<double>& v) {
    double* buf = new double[v.size()];
    for (std::size_t i = 0; i < v.size(); ++i) buf[i] = v[i];
    std::size_t shape[1] = { v.size() };
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, 1, shape, owner);
}

nb::ndarray<nb::numpy, std::complex<double>, nb::ndim<1>>
to_numpy_1d(const std::vector<std::complex<double>>& v) {
    auto* buf = new std::complex<double>[v.size()];
    for (std::size_t i = 0; i < v.size(); ++i) buf[i] = v[i];
    std::size_t shape[1] = { v.size() };
    nb::capsule owner(buf, [](void* p) noexcept {
        delete[] static_cast<std::complex<double>*>(p);
    });
    return nb::ndarray<nb::numpy, std::complex<double>, nb::ndim<1>>(buf, 1, shape, owner);
}

template <typename Scalar, typename Fill>
nb::ndarray<nb::numpy, Scalar, nb::ndim<2>>
make_numpy_2d(std::size_t rows, std::size_t cols, Fill&& fill) {
    Scalar* buf = new Scalar[rows * cols];
    fill(buf);
    std::size_t shape[2] = { rows, cols };
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<Scalar*>(p); });
    return nb::ndarray<nb::numpy, Scalar, nb::ndim<2>>(buf, 2, shape, owner);
}

// ===========================================================================
// Eigenvalues and SVD
// ===========================================================================
template <typename T>
void register_eigen(nb::module_& m) {
    using MV = MatrixView<T>;

    auto square = [](const MV& A, const char* who) {
        if (A.mat.num_rows() != A.mat.num_cols())
            throw std::invalid_argument(std::string(who) + ": matrix must be square");
    };
    // eigh and eigvalsh read the whole matrix on the assumption it is
    // symmetric: a non-symmetric A gave eigenvalues of neither triangle, with
    // no warning, from n = 3 up (#302). NumPy's eigh reads one triangle by
    // design; this one cannot, so it refuses an A that is not symmetric to
    // sqrt(eps) of its largest entry, which a product such as X @ X.T, exact
    // up to rounding, passes.
    auto symmetric = [square](const MV& A, const char* who) {
        square(A, who);
        const auto& M = A.mat;
        const std::size_t n = M.num_rows();
        double amax = 0.0, worst = 0.0;
        std::size_t wi = 0, wj = 0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const double a = std::abs(static_cast<double>(M(i, j)));
                // A NaN or inf makes the comparisons below meaningless (a NaN
                // max is overwritten by the next finite entry): refused first,
                // as eigen_symmetric would (local CodeRabbit review).
                if (!std::isfinite(a))
                    throw std::invalid_argument(
                        std::string(who) + ": A has a NaN or infinite entry at [" +
                        std::to_string(i) + ", " + std::to_string(j) + "]");
                if (a > amax) amax = a;
                if (j > i) {
                    const double d = std::abs(static_cast<double>(M(i, j)) -
                                              static_cast<double>(M(j, i)));
                    if (d > worst) { worst = d; wi = i; wj = j; }
                }
            }
        const double tol = std::sqrt(static_cast<double>(std::numeric_limits<T>::epsilon())) * amax;
        if (!(worst <= tol)) {
            char nums[96];
            std::snprintf(nums, sizeof nums, "%.3g, above sqrt(eps) * max|A| = %.3g", worst, tol);
            throw std::invalid_argument(
                std::string(who) + ": A is not symmetric: |A[" + std::to_string(wi) + ", " +
                std::to_string(wj) + "] - A[" + std::to_string(wj) + ", " + std::to_string(wi) +
                "]| = " + nums + ". Use mtl5.eig for a general matrix, or pass (A + A.T) / 2.");
        }
    };

    m.def("eigvals", [square](const MV& A_mv, double tol) {
        square(A_mv, "eigvals");
        const std::size_t n = A_mv.mat.num_rows();
        std::vector<std::complex<double>> out(n);
        {
            nogil guard;
            auto eigs = mtl::eigenvalue(A_mv.mat, static_cast<T>(tol));
            for (std::size_t i = 0; i < n; ++i)
                out[i] = std::complex<double>(static_cast<double>(eigs[i].real()),
                                              static_cast<double>(eigs[i].imag()));
        }
        return to_numpy_1d(out);
    }, "A"_a, "tol"_a = 1e-10,
       "Eigenvalues of a general square matrix, as a complex array");

    m.def("eig", [square](const MV& A_mv, double tol) {
        square(A_mv, "eig");
        const std::size_t n = A_mv.mat.num_rows();
        std::vector<std::complex<double>> w(n);
        std::vector<std::complex<double>> V(n * n);
        {
            nogil guard;
            auto res = mtl::eigen(A_mv.mat, static_cast<T>(tol));
            for (std::size_t i = 0; i < n; ++i)
                w[i] = std::complex<double>(static_cast<double>(res.eigenvalues[i].real()),
                                            static_cast<double>(res.eigenvalues[i].imag()));
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c)
                    V[r * n + c] = std::complex<double>(
                        static_cast<double>(res.eigenvectors(r, c).real()),
                        static_cast<double>(res.eigenvectors(r, c).imag()));
        }
        auto Vn = make_numpy_2d<std::complex<double>>(n, n, [&](std::complex<double>* buf) {
            for (std::size_t i = 0; i < n * n; ++i) buf[i] = V[i];
        });
        return std::make_pair(to_numpy_1d(w), Vn);
    }, "A"_a, "tol"_a = 1e-10,
       "Eigenvalues and right eigenvectors of a general square matrix, as "
       "(w, V) complex arrays with V's columns the eigenvectors");

    m.def("eigvalsh", [symmetric](const MV& A_mv, double tol) {
        symmetric(A_mv, "eigvalsh");
        const std::size_t n = A_mv.mat.num_rows();
        std::vector<double> out(n);
        {
            nogil guard;
            auto eigs = mtl::eigenvalue_symmetric(A_mv.mat, static_cast<T>(tol));
            for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(eigs[i]);
        }
        return to_numpy_1d(out);
    }, "A"_a, "tol"_a = 1e-10,
       "Eigenvalues of a symmetric matrix, real and ascending. A that is not "
       "symmetric, to sqrt(eps) of its largest entry, raises ValueError.");

    m.def("eigh", [symmetric](const MV& A_mv, double tol) {
        symmetric(A_mv, "eigh");
        const std::size_t n = A_mv.mat.num_rows();
        std::vector<double> w(n), V(n * n);
        {
            nogil guard;
            auto res = mtl::eigen_symmetric(A_mv.mat, static_cast<T>(tol));
            for (std::size_t i = 0; i < n; ++i) w[i] = static_cast<double>(res.eigenvalues[i]);
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c)
                    V[r * n + c] = static_cast<double>(res.eigenvectors(r, c));
        }
        auto Vn = make_numpy_2d<double>(n, n, [&](double* buf) {
            for (std::size_t i = 0; i < n * n; ++i) buf[i] = V[i];
        });
        return std::make_pair(to_numpy_1d(w), Vn);
    }, "A"_a, "tol"_a = 1e-10,
       "Eigenvalues and eigenvectors of a symmetric matrix, as (w, Q) with "
       "A = Q diag(w) Q^T. Unlike NumPy's eigh, which reads one triangle, A "
       "must be symmetric, to sqrt(eps) of its largest entry, or it raises "
       "ValueError; use eig for a general matrix.");

    m.def("svd", [](const MV& A_mv, double tol, bool full_matrices) {
        const std::size_t rows = A_mv.mat.num_rows(), cols = A_mv.mat.num_cols();
        const std::size_t k = rows < cols ? rows : cols;
        // full_matrices=False is the thin SVD: U is rows x k and V cols x k,
        // so a tall A never forms the rows x rows U (#269).
        const std::size_t ucols = full_matrices ? rows : k;
        const std::size_t vcols = full_matrices ? cols : k;
        std::vector<double> Ud(rows * ucols), sd(k), Vd(cols * vcols);
        // One-sided Jacobi cannot orthogonalise below the element type's
        // epsilon, so a smaller tol never converged: the default 1e-10 made
        // every float32 svd raise "did not converge in 60 sweeps" (#269). Such
        // a tol is raised to epsilon, MTL5's own default; float64's default
        // 1e-10 is above its epsilon and unchanged.
        const T t = std::max(static_cast<T>(tol), std::numeric_limits<T>::epsilon());
        {
            nogil guard;
            auto copy_out = [&](const auto& U, const auto& V) {
                for (std::size_t r = 0; r < rows; ++r)
                    for (std::size_t c = 0; c < ucols; ++c)
                        Ud[r * ucols + c] = static_cast<double>(U(r, c));
                for (std::size_t r = 0; r < cols; ++r)
                    for (std::size_t c = 0; c < vcols; ++c)
                        Vd[r * vcols + c] = static_cast<double>(V(r, c));
            };
            if (full_matrices) {
                auto [U, S, V] = mtl::svd(A_mv.mat, t);
                // MTL5 hands back S as a matrix; NumPy's convention is the
                // vector of singular values, so take the diagonal.
                for (std::size_t i = 0; i < k; ++i) sd[i] = static_cast<double>(S(i, i));
                copy_out(U, V);
            } else {
                mtl::mat::dense2D<T> U, V;
                mtl::vec::dense_vector<T> s;
                mtl::svd(A_mv.mat, U, s, V, t);
                for (std::size_t i = 0; i < k; ++i) sd[i] = static_cast<double>(s[i]);
                copy_out(U, V);
            }
        }
        auto Un = make_numpy_2d<double>(rows, ucols, [&](double* b) {
            for (std::size_t i = 0; i < rows * ucols; ++i) b[i] = Ud[i];
        });
        auto Vn = make_numpy_2d<double>(cols, vcols, [&](double* b) {
            for (std::size_t i = 0; i < cols * vcols; ++i) b[i] = Vd[i];
        });
        return std::make_tuple(Un, to_numpy_1d(sd), Vn);
    }, "A"_a, "tol"_a = 1e-10, "full_matrices"_a = true,
       "Singular value decomposition, returned as (U, s, V) with s the vector "
       "of singular values (NumPy's convention, not MTL5's diagonal matrix), "
       "A = U[:, :k] diag(s) V[:, :k]^T for k = min(m, n), in both modes. "
       "With full_matrices=True (the default, as in NumPy) U "
       "is m x m and V n x n. With full_matrices=False, the thin SVD, U is m x k "
       "and V n x k for k = min(m, n): for a tall A that avoids forming the "
       "m x m U. Note V, not NumPy's Vh. A tol below the element type's "
       "epsilon is raised to epsilon, so float32 converges.");

    m.def("svdvals", [](const MV& A_mv) {
        std::vector<double> out;
        {
            nogil guard;
            auto sv = mtl::detail::singular_values(A_mv.mat);
            out.resize(sv.size());
            for (std::size_t i = 0; i < sv.size(); ++i) out[i] = static_cast<double>(sv[i]);
        }
        return to_numpy_1d(out);
    }, "A"_a, "Singular values only — cheaper than the full svd()");
}

// ===========================================================================
// BLAS levels 2 and 3
//
// Every one writes into a caller-supplied output, matching the BLAS contract
// (and MTL5's signatures) rather than allocating. That is the point of these:
// accumulating into an existing C is what makes them useful.
// ===========================================================================
/// Whether two element ranges share memory. Two views of one NumPy array are
/// distinct objects with one buffer, so an identity test would miss them.
template <typename T>
bool overlaps(const T* a, std::size_t na, const T* b, std::size_t nb) {
    if (na == 0 || nb == 0) return false;
    const auto lo_a = reinterpret_cast<std::uintptr_t>(a);
    const auto lo_b = reinterpret_cast<std::uintptr_t>(b);
    return lo_a < lo_b + nb * sizeof(T) && lo_b < lo_a + na * sizeof(T);
}

template <typename T>
bool overlaps(const mtl::mat::dense2D<T>& X, const mtl::mat::dense2D<T>& Y) {
    return overlaps(X.data(), X.num_rows() * X.num_cols(), Y.data(), Y.num_rows() * Y.num_cols());
}

template <typename T>
bool overlaps(const mtl::mat::dense2D<T>& X, const mtl::vec::dense_vector<T>& y) {
    return overlaps(X.data(), X.num_rows() * X.num_cols(), y.data(), y.size());
}

template <typename T>
bool overlaps(const mtl::vec::dense_vector<T>& x, const mtl::mat::dense2D<T>& Y) {
    return overlaps(Y, x);
}

template <typename T>
bool overlaps(const mtl::vec::dense_vector<T>& x, const mtl::vec::dense_vector<T>& y) {
    return overlaps(x.data(), x.size(), y.data(), y.size());
}

/// An input that shares memory with the output it is read alongside: the
/// routine writes the output while it still reads the input, so syrk(1, C, 1,
/// C) read entries of C it had already updated (#269). Such an input is read
/// from a copy, taken before the routine starts. `copy` holds it.
/// The copy is element by element into fresh storage: the containers' default
/// copy constructor may keep an external (NumPy) buffer rather than copy it.
template <typename T>
void deep_copy(const mtl::mat::dense2D<T>& in, std::optional<mtl::mat::dense2D<T>>& out) {
    out.emplace(in.num_rows(), in.num_cols());
    for (std::size_t r = 0; r < in.num_rows(); ++r)
        for (std::size_t c = 0; c < in.num_cols(); ++c) (*out)(r, c) = in(r, c);
}

template <typename T>
void deep_copy(const mtl::vec::dense_vector<T>& in, std::optional<mtl::vec::dense_vector<T>>& out) {
    out.emplace(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) (*out)[i] = in[i];
}

template <typename X, typename Out>
const X& unaliased(const X& in, const Out& out, std::optional<X>& copy) {
    if (!overlaps(in, out)) return in;
    deep_copy(in, copy);
    return *copy;
}

/// A triangular solve divides by the diagonal, so an exact zero there gives inf
/// or NaN with no error, as in reference BLAS. LAPACK's trtrs and SciPy's
/// solve_triangular refuse it; so does this, naming the 0-based row (#269).
template <typename T>
void require_nonzero_diagonal(const mtl::mat::dense2D<T>& A, std::size_t n, const char* fn) {
    for (std::size_t i = 0; i < n; ++i)
        if (A(i, i) == T(0))
            throw std::invalid_argument(std::string(fn) +
                                        ": singular matrix: the diagonal is zero at row " +
                                        std::to_string(i));
}

template <typename T>
void register_blas(nb::module_& m) {
    using MV = MatrixView<T>;
    using VV = VectorView<T>;
    using Mat = mtl::mat::dense2D<T>;
    using Vec = mtl::vec::dense_vector<T>;

    m.def("ger", [](double alpha, const VV& x, const VV& y, MV& A) {
        if (A.mat.num_rows() != x.vec.size() || A.mat.num_cols() != y.vec.size())
            throw std::invalid_argument("ger: A must be len(x) x len(y)");
        // MTL5's loop writes A(i, j) while later iterations still read x and
        // y, so an x or y that views A read updated entries (#275).
        std::optional<Vec> xc, yc;
        const Vec& xs = unaliased(x.vec, A.mat, xc);
        const Vec& ys = unaliased(y.vec, A.mat, yc);
        nogil guard;
        mtl::ger(static_cast<T>(alpha), xs, ys, A.mat);
    }, "alpha"_a, "x"_a, "y"_a, "A"_a,
       "Rank-1 update in place: A += alpha * x y^T");

    m.def("symv", [](double alpha, const MV& A, const VV& x, double beta, VV& y) {
        if (A.mat.num_rows() != A.mat.num_cols())
            throw std::invalid_argument("symv: A must be square");
        if (A.mat.num_cols() != x.vec.size() || A.mat.num_rows() != y.vec.size())
            throw std::invalid_argument("symv: dimension mismatch");
        nogil guard;
        std::optional<Mat> Ac;
        std::optional<Vec> xc;
        mtl::symv(static_cast<T>(alpha), unaliased(A.mat, y.vec, Ac), unaliased(x.vec, y.vec, xc),
                  static_cast<T>(beta), y.vec);
    }, "alpha"_a, "A"_a, "x"_a, "beta"_a, "y"_a,
       "Symmetric matrix-vector product in place: y = alpha*A*x + beta*y");

    m.def("trmv", [](const MV& A, VV& x, bool upper, bool unit_diag) {
        if (A.mat.num_rows() != A.mat.num_cols() || A.mat.num_cols() != x.vec.size())
            throw std::invalid_argument("trmv: A must be square and match len(x)");
        nogil guard;
        mtl::trmv(A.mat, x.vec, upper, unit_diag);
    }, "A"_a, "x"_a, "upper"_a = true, "unit_diag"_a = false,
       "Triangular matrix-vector product in place: x = A*x");

    m.def("trsv", [](const MV& A, VV& x, bool upper, bool unit_diag) {
        if (A.mat.num_rows() != A.mat.num_cols() || A.mat.num_cols() != x.vec.size())
            throw std::invalid_argument("trsv: A must be square and match len(x)");
        if (!unit_diag) require_nonzero_diagonal(A.mat, x.vec.size(), "trsv");
        nogil guard;
        std::optional<Mat> Ac;
        mtl::trsv(unaliased(A.mat, x.vec, Ac), x.vec, upper, unit_diag);
    }, "A"_a, "x"_a, "upper"_a = true, "unit_diag"_a = false,
       "Triangular solve in place: x = A^-1 x. An exact zero on A's diagonal "
       "raises ValueError, as LAPACK's trtrs and SciPy's solve_triangular do "
       "(reference BLAS would return inf or NaN).");

    m.def("trmm", [](double alpha, const MV& A, MV& B, bool upper, bool unit_diag) {
        if (A.mat.num_rows() != A.mat.num_cols() || A.mat.num_cols() != B.mat.num_rows())
            throw std::invalid_argument("trmm: A must be square with num_cols == B.num_rows");
        nogil guard;
        std::optional<Mat> Ac;
        mtl::trmm(static_cast<T>(alpha), unaliased(A.mat, B.mat, Ac), B.mat, upper, unit_diag);
    }, "alpha"_a, "A"_a, "B"_a, "upper"_a = true, "unit_diag"_a = false,
       "Triangular matrix-matrix product in place: B = alpha*A*B");

    m.def("trsm", [](double alpha, const MV& A, MV& B, bool upper, bool unit_diag) {
        if (A.mat.num_rows() != A.mat.num_cols() || A.mat.num_cols() != B.mat.num_rows())
            throw std::invalid_argument("trsm: A must be square with num_cols == B.num_rows");
        // alpha == 0: X = 0, and reference BLAS sets B to zero without reading
        // A, so a singular A is no error there. MTL5's generic path would form
        // 0 / 0 on a zero diagonal; its ?trsm path zeroes B. Done here, before
        // the diagonal check, so every backend agrees (CodeRabbit on #271).
        if (static_cast<T>(alpha) == T(0)) {
            nogil guard;
            for (std::size_t r = 0; r < B.mat.num_rows(); ++r)
                for (std::size_t c = 0; c < B.mat.num_cols(); ++c) B.mat(r, c) = T(0);
            return;
        }
        if (!unit_diag) require_nonzero_diagonal(A.mat, A.mat.num_rows(), "trsm");
        nogil guard;
        std::optional<Mat> Ac;
        mtl::trsm(static_cast<T>(alpha), unaliased(A.mat, B.mat, Ac), B.mat, upper, unit_diag);
    }, "alpha"_a, "A"_a, "B"_a, "upper"_a = true, "unit_diag"_a = false,
       "Triangular solve with multiple RHS in place: solve A X = alpha*B. An "
       "exact zero on A's diagonal raises ValueError, as in trsv.");

    m.def("symm", [](double alpha, const MV& A, const MV& B, double beta, MV& C) {
        if (A.mat.num_rows() != A.mat.num_cols())
            throw std::invalid_argument("symm: A must be square");
        if (A.mat.num_cols() != B.mat.num_rows() ||
            C.mat.num_rows() != A.mat.num_rows() || C.mat.num_cols() != B.mat.num_cols())
            throw std::invalid_argument("symm: dimension mismatch");
        nogil guard;
        std::optional<Mat> Ac, Bc;
        mtl::symm(static_cast<T>(alpha), unaliased(A.mat, C.mat, Ac), unaliased(B.mat, C.mat, Bc),
                  static_cast<T>(beta), C.mat);
    }, "alpha"_a, "A"_a, "B"_a, "beta"_a, "C"_a,
       "Symmetric matrix-matrix product in place: C = alpha*A*B + beta*C");

    m.def("syrk", [](double alpha, const MV& A, double beta, MV& C) {
        if (C.mat.num_rows() != A.mat.num_rows() || C.mat.num_cols() != A.mat.num_rows())
            throw std::invalid_argument("syrk: C must be A.num_rows x A.num_rows");
        nogil guard;
        std::optional<Mat> Ac;
        mtl::syrk(static_cast<T>(alpha), unaliased(A.mat, C.mat, Ac), static_cast<T>(beta), C.mat);
    }, "alpha"_a, "A"_a, "beta"_a, "C"_a,
       "Symmetric rank-k update in place: C = alpha*A*A^T + beta*C "
       "(both triangles written)");

    m.def("syr2k", [](double alpha, const MV& A, const MV& B, double beta, MV& C) {
        if (A.mat.num_rows() != B.mat.num_rows() || A.mat.num_cols() != B.mat.num_cols())
            throw std::invalid_argument("syr2k: A and B must have the same shape");
        if (C.mat.num_rows() != A.mat.num_rows() || C.mat.num_cols() != A.mat.num_rows())
            throw std::invalid_argument("syr2k: C must be A.num_rows x A.num_rows");
        nogil guard;
        std::optional<Mat> Ac, Bc;
        mtl::syr2k(static_cast<T>(alpha), unaliased(A.mat, C.mat, Ac), unaliased(B.mat, C.mat, Bc),
                   static_cast<T>(beta), C.mat);
    }, "alpha"_a, "A"_a, "B"_a, "beta"_a, "C"_a,
       "Symmetric rank-2k update in place: C = alpha*(A*B^T + B*A^T) + beta*C");
}

// ===========================================================================
// Property predicates
//
// Cheap structural checks and the factorization/spectral-backed ones, which
// are not cheap -- the spectral ones run an eigensolve. The docstrings say
// which is which so a caller does not put an O(n^3) query inside a loop by
// accident.
// ===========================================================================
template <typename T>
void register_predicates(nb::module_& m) {
    using MV = MatrixView<T>;
    using VV = VectorView<T>;

    // -- structural, O(n^2) or less ------------------------------------------
    m.def("is_square", [](const MV& A) { return mtl::is_square(A.mat); }, "A"_a);
    m.def("is_empty",  [](const MV& A) { return mtl::is_empty(A.mat); }, "A"_a);
    m.def("is_symmetric", [](const MV& A, double tol) {
        nogil guard; return mtl::is_symmetric(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);
    m.def("is_hermitian", [](const MV& A, double tol) {
        nogil guard; return mtl::is_hermitian(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);
    m.def("is_upper_triangular", [](const MV& A, double tol) {
        nogil guard; return mtl::is_upper_triangular(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);
    m.def("is_lower_triangular", [](const MV& A, double tol) {
        nogil guard; return mtl::is_lower_triangular(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);
    m.def("is_triangular", [](const MV& A, double tol) {
        nogil guard; return mtl::is_triangular(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);
    m.def("is_diagonal", [](const MV& A, double tol) {
        nogil guard; return mtl::is_diagonal(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);
    m.def("is_banded", [](const MV& A, std::size_t kl, std::size_t ku, double tol) {
        nogil guard; return mtl::is_banded(A.mat, kl, ku, static_cast<T>(tol));
    }, "A"_a, "kl"_a, "ku"_a, "tol"_a = 0.0);
    m.def("is_diagonally_dominant", [](const MV& A, bool strict) {
        nogil guard; return mtl::is_diagonally_dominant(A.mat, strict);
    }, "A"_a, "strict"_a = false);

    // -- orthogonality, O(n^3): each forms a product ------------------------
    m.def("is_orthogonal", [](const MV& A, double tol) {
        nogil guard; return mtl::is_orthogonal(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = -1.0, "A^T A == I. O(n^3): forms the product.");
    m.def("is_unitary", [](const MV& A, double tol) {
        nogil guard; return mtl::is_unitary(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = -1.0, "A^H A == I. O(n^3).");
    m.def("is_normal", [](const MV& A, double tol) {
        nogil guard; return mtl::is_normal(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = -1.0, "A A^H == A^H A. O(n^3).");

    // -- factorization-backed, O(n^3) ---------------------------------------
    m.def("is_spd", [](const MV& A, double sym_tol) {
        nogil guard; return mtl::is_spd(A.mat, static_cast<T>(sym_tol));
    }, "A"_a, "sym_tol"_a = 0.0,
       "Symmetric positive definite. O(n^3): attempts a Cholesky on a copy.");
    m.def("is_positive_definite", [](const MV& A, double sym_tol) {
        nogil guard; return mtl::is_positive_definite(A.mat, static_cast<T>(sym_tol));
    }, "A"_a, "sym_tol"_a = 0.0);
    m.def("is_singular", [](const MV& A, double tol) {
        nogil guard; return mtl::is_singular(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0, "O(n^3): runs an LU on a copy.");
    m.def("is_nonsingular", [](const MV& A, double tol) {
        nogil guard; return mtl::is_nonsingular(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);
    m.def("is_invertible", [](const MV& A, double tol) {
        nogil guard; return mtl::is_invertible(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = 0.0);

    // -- spectral, O(n^3) via an SVD or an eigensolve ------------------------
    m.def("spectral_radius", [](const MV& A) {
        nogil guard; return static_cast<double>(mtl::spectral_radius(A.mat));
    }, "A"_a, "Largest |eigenvalue|. O(n^3).");
    m.def("condition_number", [](const MV& A) {
        nogil guard; return static_cast<double>(mtl::condition_number(A.mat));
    }, "A"_a, "2-norm condition number sigma_max/sigma_min via SVD. O(n^3).");
    m.def("rcond", [](const MV& A) {
        nogil guard; return static_cast<double>(mtl::rcond(A.mat));
    }, "A"_a,
       "Reciprocal condition number sigma_min/sigma_max, in [0,1]. Safer than "
       "condition_number when the matrix may be singular. O(n^3).");
    m.def("numerical_rank", [](const MV& A, double tol) {
        nogil guard; return mtl::numerical_rank(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = -1.0,
       "Singular values above a threshold; the default is the standard "
       "max(m,n)*eps*sigma_max cutoff. O(n^3).");
    m.def("nullity", [](const MV& A, double tol) {
        nogil guard; return mtl::nullity(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = -1.0, "min(m,n) - numerical_rank. O(n^3).");
    m.def("is_indefinite", [](const MV& A, double tol) {
        nogil guard; return mtl::is_indefinite(A.mat, static_cast<T>(tol));
    }, "A"_a, "tol"_a = -1.0);
    m.def("inertia", [](const MV& A, double tol) {
        mtl::inertia_t in;
        {
            nogil guard;
            in = mtl::inertia(A.mat, static_cast<T>(tol));
        }
        nb::dict d;
        d["positive"] = in.positive;
        d["negative"] = in.negative;
        d["zero"]     = in.zero;
        return d;
    }, "A"_a, "tol"_a = -1.0,
       "Sylvester inertia as {positive, negative, zero} eigenvalue counts. "
       "O(n^3): runs the symmetric eigensolver.");

    // -- vector predicates ---------------------------------------------------
    m.def("is_zero", [](const VV& v, double tol) {
        nogil guard; return mtl::is_zero(v.vec, static_cast<T>(tol));
    }, "x"_a, "tol"_a = 0.0);
    m.def("is_finite", [](const VV& v) {
        nogil guard; return mtl::is_finite(v.vec);
    }, "x"_a);
    m.def("has_nan", [](const VV& v) {
        nogil guard; return mtl::has_nan(v.vec);
    }, "x"_a);
    m.def("has_inf", [](const VV& v) {
        nogil guard; return mtl::has_inf(v.vec);
    }, "x"_a);
    // These three take a RELATIVE tolerance defaulting to 128*eps upstream, not
    // the -1 "auto" sentinel the matrix-side predicates use. Passing -1 here
    // would make every comparison `<= -1` and so always false. Omitting the
    // argument defers to MTL5's own default.
    m.def("is_normalized", [](const VV& v, std::optional<double> tol) {
        nogil guard;
        return tol ? mtl::is_normalized(v.vec, static_cast<T>(*tol))
                   : mtl::is_normalized(v.vec);
    }, "x"_a, "tol"_a = nb::none(),
       "Unit two-norm to within tol (default: 128 * epsilon, relative)");
    m.def("is_unit", [](const VV& v, std::optional<double> tol) {
        nogil guard;
        return tol ? mtl::is_unit(v.vec, static_cast<T>(*tol)) : mtl::is_unit(v.vec);
    }, "x"_a, "tol"_a = nb::none());
    m.def("is_orthogonal_to", [](const VV& u, const VV& v, std::optional<double> tol) {
        if (u.vec.size() != v.vec.size())
            throw std::invalid_argument("is_orthogonal_to: vectors must have the same length");
        nogil guard;
        return tol ? mtl::is_orthogonal_to(u.vec, v.vec, static_cast<T>(*tol))
                   : mtl::is_orthogonal_to(u.vec, v.vec);
    }, "u"_a, "v"_a, "tol"_a = nb::none());
}

}  // namespace

// ===========================================================================
void register_dense_ops(nb::module_& m) {
    // float64 first so it wins overload resolution for a plain Python float
    // argument; the float32 overloads then bind the f32 containers.
    register_eigen<double>(m);
    register_eigen<float>(m);
    register_blas<double>(m);
    register_blas<float>(m);
    register_predicates<double>(m);
    register_predicates<float>(m);
}
