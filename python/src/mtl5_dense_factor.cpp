// mtl5-python -- dense factorizations beyond LU and Cholesky.
//
// QR and LQ (Householder), LDL^T, and Bunch-Kaufman LDL^T. All follow the
// factorization-object shape the rest of the package uses: construct once,
// solve many times.
//
// Type coverage is deliberately uneven:
//
//   QR / LQ / Bunch-Kaufman   float32, float64
//   LDL^T / Cholesky          float32, float64, and every Universal type
//
// LDL^T and Cholesky reach into the Universal types because that is the
// comparison mtl5-python#18 asks for -- Cholesky versus LDL^T for a UKF
// covariance update across number systems, where the question is which one
// survives a matrix that drifts out of positive-definiteness in low precision.
//
// Bunch-Kaufman stays float-only: its pivot record follows the LAPACK `int`
// ipiv convention, and the 2x2 pivot arithmetic has not been exercised against
// tapered-precision types.

#include "mtl5_types.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <mtl/operation/qr.hpp>
#include <mtl/operation/lq.hpp>
#include <mtl/operation/ldlt.hpp>
#include <mtl/operation/ldlt_bk.hpp>
#include <mtl/operation/cholesky.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace nb::literals;

namespace {

/// Native types hand back the zero-copy view wrapper the rest of the package
/// returns; the Universal types are bound as bare containers, so they hand back
/// the container. Keeps `.solve()` consistent with `mtl5.solve` for each family.
template <typename T>
auto wrap_vector(mtl::vec::dense_vector<T>&& v) {
    if constexpr (uses_view_wrapper_v<T>)
        return VectorView<T>(std::move(v));
    else
        return std::move(v);
}

template <typename T>
auto wrap_matrix(mtl::mat::dense2D<T>&& m) {
    if constexpr (uses_view_wrapper_v<T>)
        return MatrixView<T>(std::move(m));
    else
        return std::move(m);
}

/// Copy a bound matrix (view wrapper or bare container) into an owning dense2D.
template <typename T, typename Src>
mtl::mat::dense2D<T> owned_copy(const Src& src) {
    const auto& A = [&]() -> const mtl::mat::dense2D<T>& {
        if constexpr (uses_view_wrapper_v<T>) return src.mat;
        else                                   return src;
    }();
    mtl::mat::dense2D<T> out(A.num_rows(), A.num_cols());
    for (std::size_t r = 0; r < A.num_rows(); ++r)
        for (std::size_t c = 0; c < A.num_cols(); ++c)
            out(r, c) = A(r, c);
    return out;
}

/// The Python-facing argument type for a matrix of element type T.
template <typename T>
using MatArg = std::conditional_t<uses_view_wrapper_v<T>, MatrixView<T>, mtl::mat::dense2D<T>>;

/// ...and for a vector.
template <typename T>
using VecArg = std::conditional_t<uses_view_wrapper_v<T>,
                                  VectorView<T>, mtl::vec::dense_vector<T>>;

template <typename T>
const mtl::vec::dense_vector<T>& as_vector(const VecArg<T>& v) {
    if constexpr (uses_view_wrapper_v<T>) return v.vec;
    else                                   return v;
}

/// "reduced" or "complete", NumPy's names for qr's mode; true for reduced.
inline bool parse_mode(const std::string& mode, const char* fn) {
    if (mode == "reduced") return true;
    if (mode == "complete") return false;
    throw std::invalid_argument(std::string(fn) + ": mode must be 'reduced' or 'complete', got '" +
                                mode + "'");
}

/// The first `cols` columns of the identity, rows x cols.
template <typename T>
mtl::mat::dense2D<T> eye_columns(std::size_t rows, std::size_t cols) {
    mtl::mat::dense2D<T> E(rows, cols);
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j) E(i, j) = (i == j) ? T(1) : T(0);
    return E;
}

/// Q_k = H_0^H ... H_{k-1}^H E, for the reflectors stored below the diagonal of
/// `F` (column j's reflector in column j) and E the first `cols` columns of the
/// identity: the first `cols` columns of the product. qr_extract_Q builds the
/// same product on the whole identity, so with cols < m this is its leading
/// columns, formed without the m x m matrix (#269). The loop is
/// qr_extract_Q's, column start included: columns before j are still columns
/// of the identity, which H_j^H leaves alone.
template <typename T>
mtl::mat::dense2D<T> leading_q_columns(const mtl::mat::dense2D<T>& F,
                                       const mtl::vec::dense_vector<T>& tau, std::size_t cols,
                                       bool reflector_in_row) {
    const std::size_t m = reflector_in_row ? F.num_cols() : F.num_rows();
    const std::size_t k = tau.size();
    auto Q = eye_columns<T>(m, cols);
    for (std::size_t jj = 0; jj < k; ++jj) {
        const std::size_t j = k - 1 - jj;
        const std::size_t len = m - j;
        mtl::vec::dense_vector<T> v(len);
        v(0) = T(1);
        for (std::size_t i = 1; i < len; ++i) v(i) = reflector_in_row ? F(j, j + i) : F(j + i, j);
        mtl::apply_householder_left(Q, v, mtl::functor::scalar::conj<T>::apply(tau(j)), j, j);
    }
    return Q;
}

// ===========================================================================
// QR — Householder, for least squares and orthogonalization
// ===========================================================================
template <typename T>
struct QRFactor {
    mtl::mat::dense2D<T> QR;                  // Householder vectors + R
    mtl::vec::dense_vector<T> tau;
    std::size_t nrows, ncols;
    bool reduced;   // Q is m x n and R n x n; otherwise m x m and m x n
};

template <typename T>
void register_qr(nb::module_& m) {
    using Wrap = QRFactor<T>;
    const std::string name = std::string("QRFactor_") + type_suffix<T>();

    nb::class_<Wrap>(m, name.c_str())
        .def("__init__", [](Wrap* self, const MatArg<T>& A_in, const std::string& mode) {
            const bool reduced = parse_mode(mode, "qr");
            auto A = owned_copy<T>(A_in);
            const std::size_t m_ = A.num_rows(), n_ = A.num_cols();
            if (m_ < n_)
                throw std::invalid_argument(
                    "qr: needs num_rows >= num_cols (overdetermined or square)");
            mtl::vec::dense_vector<T> tau;
            {
                nogil guard;
                mtl::qr_factor(A, tau);
            }
            new (self) Wrap{std::move(A), std::move(tau), m_, n_, reduced};
        }, "A"_a, "mode"_a = "reduced",
           "Householder QR factorization A = Q R. mode='reduced' (the default, "
           "as in NumPy) gives Q m x n and R n x n; mode='complete' gives Q m x m "
           "and R m x n.")
        .def_prop_ro("mode", [](const Wrap& s) { return s.reduced ? "reduced" : "complete"; })
        .def_prop_ro("shape", [](const Wrap& s) {
            return std::pair<std::size_t, std::size_t>(s.nrows, s.ncols);
        })
        .def_prop_ro("dtype", [](const Wrap&) { return type_suffix<T>(); })
        .def_prop_ro("Q", [](const Wrap& s) {
            mtl::mat::dense2D<T> Q;
            {
                nogil guard;
                Q = s.reduced ? leading_q_columns<T>(s.QR, s.tau, s.ncols, false)
                              : mtl::qr_extract_Q(s.QR, s.tau);
            }
            return wrap_matrix<T>(std::move(Q));
        }, "The orthogonal factor Q, formed explicitly from the reflectors: m x n "
           "with orthonormal columns in the reduced mode, m x m in the complete one")
        .def_prop_ro("R", [](const Wrap& s) {
            const std::size_t rows = s.reduced ? s.ncols : s.nrows;
            mtl::mat::dense2D<T> R(rows, s.ncols);
            {
                nogil guard;
                for (std::size_t i = 0; i < rows; ++i)
                    for (std::size_t j = 0; j < s.ncols; ++j)
                        R(i, j) = (j >= i) ? s.QR(i, j) : T(0);
            }
            return wrap_matrix<T>(std::move(R));
        }, "The upper triangular factor R: n x n in the reduced mode, m x n in "
           "the complete one")
        .def("solve", [](const Wrap& s, const VecArg<T>& b_in) {
            const auto& b = as_vector<T>(b_in);
            if (b.size() != s.nrows)
                throw std::invalid_argument(
                    "qr.solve: RHS length " + std::to_string(b.size()) +
                    " does not match the row count " + std::to_string(s.nrows));
            // The back substitution divides by R's diagonal, so an exact zero
            // there gave inf or NaN with no error (#269). A rank-deficient A
            // whose R has a tiny but nonzero diagonal still solves.
            for (std::size_t i = 0; i < s.ncols; ++i)
                if (s.QR(i, i) == T(0))
                    throw std::invalid_argument(
                        "qr.solve: R is singular: its diagonal is zero at row " +
                        std::to_string(i) + ", so A does not have full column rank");
            mtl::vec::dense_vector<T> x(s.ncols);
            {
                nogil guard;
                mtl::qr_solve(s.QR, s.tau, x, b);
            }
            return wrap_vector<T>(std::move(x));
        }, "b"_a,
           ("Least-squares solution of min ||A x - b||_2. An exact zero on R's "
           "diagonal raises ValueError. QR does not pivot columns, so it does not "
           "detect a numerically rank-deficient A: ones((3, 2)) has R[1, 1] = "
           "1.6e-16 and solves to [1.3e-16, 1.0], a least-squares solution but "
           "not the minimum-norm [0.5, 0.5]; mtl5.svd gives that one. " +
           std::string(uses_view_wrapper_v<T>
                           ? "b is a 1-D MTL5 vector or NumPy array of the factor's dtype."
                           : "b is a 1-D MTL5 vector of the factor's dtype; NumPy has no "
                             "dtype for it, so convert b first with mtl5.convert().")).c_str())
        .def("__repr__", [name](const Wrap& s) {
            return "mtl5." + name + "(shape=(" + std::to_string(s.nrows) + ", " +
                   std::to_string(s.ncols) + "))";
        });
}

// ===========================================================================
// LQ — the row-space counterpart of QR
// ===========================================================================
template <typename T>
struct LQFactor {
    mtl::mat::dense2D<T> LQ;
    mtl::vec::dense_vector<T> tau;
    std::size_t nrows, ncols;
    bool reduced;   // L is m x k and Q k x n, k = min(m, n); otherwise m x n, n x n
};

template <typename T>
void register_lq(nb::module_& m) {
    using Wrap = LQFactor<T>;
    const std::string name = std::string("LQFactor_") + type_suffix<T>();

    nb::class_<Wrap>(m, name.c_str())
        .def("__init__", [](Wrap* self, const MatArg<T>& A_in, const std::string& mode) {
            const bool reduced = parse_mode(mode, "lq");
            auto A = owned_copy<T>(A_in);
            const std::size_t m_ = A.num_rows(), n_ = A.num_cols();
            mtl::vec::dense_vector<T> tau;
            {
                nogil guard;
                mtl::lq_factor(A, tau);
            }
            new (self) Wrap{std::move(A), std::move(tau), m_, n_, reduced};
        }, "A"_a, "mode"_a = "reduced",
           "Householder LQ factorization A = L Q. With k = min(m, n), "
           "mode='reduced' (the default, as for qr) gives L m x k and Q k x n; "
           "mode='complete' gives L m x n and Q n x n.")
        .def_prop_ro("mode", [](const Wrap& s) { return s.reduced ? "reduced" : "complete"; })
        .def_prop_ro("shape", [](const Wrap& s) {
            return std::pair<std::size_t, std::size_t>(s.nrows, s.ncols);
        })
        .def_prop_ro("dtype", [](const Wrap&) { return type_suffix<T>(); })
        .def_prop_ro("L", [](const Wrap& s) {
            const std::size_t k = s.nrows < s.ncols ? s.nrows : s.ncols;
            const std::size_t cols = s.reduced ? k : s.ncols;
            mtl::mat::dense2D<T> L(s.nrows, cols);
            {
                nogil guard;
                for (std::size_t i = 0; i < s.nrows; ++i)
                    for (std::size_t j = 0; j < cols; ++j)
                        L(i, j) = (j <= i) ? s.LQ(i, j) : T(0);
            }
            return wrap_matrix<T>(std::move(L));
        }, "The lower triangular factor L: m x k in the reduced mode, m x n in "
           "the complete one")
        .def_prop_ro("Q", [](const Wrap& s) {
            const std::size_t k = s.nrows < s.ncols ? s.nrows : s.ncols;
            mtl::mat::dense2D<T> Q;
            {
                nogil guard;
                if (s.reduced) {
                    // Q = H_{k-1} ... H_0, so its first k rows are the
                    // adjoint of the first k columns of Q^H = H_0^H ...
                    // H_{k-1}^H, which leading_q_columns forms without the
                    // n x n matrix.
                    auto P = leading_q_columns<T>(s.LQ, s.tau, k, true);
                    Q = mtl::mat::dense2D<T>(k, s.ncols);
                    for (std::size_t i = 0; i < k; ++i)
                        for (std::size_t j = 0; j < s.ncols; ++j)
                            Q(i, j) = mtl::functor::scalar::conj<T>::apply(P(j, i));
                } else {
                    Q = mtl::lq_extract_Q(s.LQ, s.tau);
                }
            }
            return wrap_matrix<T>(std::move(Q));
        }, "The orthogonal factor Q: k x n with orthonormal rows in the reduced "
           "mode, n x n in the complete one")
        .def("__repr__", [name](const Wrap& s) {
            return "mtl5." + name + "(shape=(" + std::to_string(s.nrows) + ", " +
                   std::to_string(s.ncols) + "))";
        });
}

// ===========================================================================
// LDL^T — symmetric, no square roots, so it tolerates a matrix that Cholesky
// rejects. The diagonal D carries the inertia.
// ===========================================================================
template <typename T>
struct LDLTFactor {
    mtl::mat::dense2D<T> LD;   // strict lower = L (unit diagonal), diagonal = D
    std::size_t n;
};

template <typename T>
void register_ldlt(nb::module_& m) {
    using Wrap = LDLTFactor<T>;
    const std::string name = std::string("LDLTFactor_") + type_suffix<T>();

    nb::class_<Wrap>(m, name.c_str())
        .def("__init__", [](Wrap* self, const MatArg<T>& A_in) {
            auto A = owned_copy<T>(A_in);
            if (A.num_rows() != A.num_cols())
                throw std::invalid_argument("ldlt: matrix must be square");
            const std::size_t n_ = A.num_rows();
            int info = 0;
            {
                nogil guard;
                info = mtl::ldlt_factor(A);
            }
            if (info != 0)
                throw std::runtime_error(
                    "ldlt: zero pivot in D at index " + std::to_string(info - 1) +
                    ". LDL^T does not pivot; use bunch_kaufman() for a symmetric "
                    "matrix that needs pivoting.");
            new (self) Wrap{std::move(A), n_};
        }, "A"_a,
           "LDL^T factorization of a symmetric matrix. Unlike Cholesky it takes "
           "no square roots, so it tolerates an indefinite matrix — but it does "
           "not pivot, so a zero pivot raises.")
        .def_prop_ro("n", [](const Wrap& s) { return s.n; })
        .def_prop_ro("shape", [](const Wrap& s) {
            return std::pair<std::size_t, std::size_t>(s.n, s.n);
        })
        .def_prop_ro("dtype", [](const Wrap&) { return type_suffix<T>(); })
        .def("diagonal", [](const Wrap& s) {
            // D as float64 regardless of element type: this is the number you
            // inspect for inertia, and a Python float is the useful form.
            double* buf = new double[s.n];
            for (std::size_t i = 0; i < s.n; ++i)
                buf[i] = static_cast<double>(s.LD(i, i));
            std::size_t shape[1] = { s.n };
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
            return nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, 1, shape, owner);
        }, "The diagonal D, as float64 (rounded, for a type wider than float64). "
           "Its signs are the inertia: any negative entry means A is indefinite, "
           "which is exactly the case Cholesky cannot handle.")
        .def_prop_ro("L", [](const Wrap& s) {
            return wrap_matrix<T>(lower_factor(s.LD, true));
        }, "The unit lower triangular factor L of A = L D L^T, as a new matrix")
        .def("solve", [](const Wrap& s, const VecArg<T>& b_in) {
            const auto& b = as_vector<T>(b_in);
            if (b.size() != s.n)
                throw std::invalid_argument(
                    "ldlt.solve: RHS length " + std::to_string(b.size()) +
                    " does not match factor size " + std::to_string(s.n));
            mtl::vec::dense_vector<T> x(s.n);
            {
                nogil guard;
                mtl::ldlt_solve(s.LD, x, b);
            }
            return wrap_vector<T>(std::move(x));
        }, "b"_a, "Solve A x = b via the LDL^T factor")
        .def("__repr__", [name](const Wrap& s) {
            return "mtl5." + name + "(n=" + std::to_string(s.n) + ")";
        });
}

// ===========================================================================
// Bunch-Kaufman LDL^T — symmetric indefinite WITH pivoting, so it survives
// matrices that plain LDL^T rejects on a zero pivot.
//
// Withheld on first release: mtl::ldlt_bk returned a wrong solution whenever it
// applied a pivot interchange, under info == 0 (stillwater-sc/mtl5#335). Fixed
// upstream in MTL5 9f8f619 and re-verified here before binding — the minimal
// reproducer went from 6.3e-1 to 4.2e-17 backward error, and a 400-matrix sweep
// classified by pivot pattern is now 400/400 correct where it was 85/400.
// ===========================================================================
template <typename T>
struct BKFactor {
    mtl::mat::dense2D<T> LD;
    mtl::bk_pivot_info pivots;
    std::size_t n;
};

template <typename T>
void register_bunch_kaufman(nb::module_& m) {
    using Wrap = BKFactor<T>;
    const std::string name = std::string("BunchKaufmanFactor_") + type_suffix<T>();

    nb::class_<Wrap>(m, name.c_str())
        .def("__init__", [](Wrap* self, const MatArg<T>& A_in) {
            auto A = owned_copy<T>(A_in);
            if (A.num_rows() != A.num_cols())
                throw std::invalid_argument("bunch_kaufman: matrix must be square");
            const std::size_t n_ = A.num_rows();
            mtl::bk_pivot_info piv;
            int info = 0;
            {
                nogil guard;
                info = mtl::ldlt_bk_factor(A, piv);
            }
            if (info != 0)
                throw std::runtime_error(
                    "bunch_kaufman: singular block at index " + std::to_string(info - 1));
            new (self) Wrap{std::move(A), std::move(piv), n_};
        }, "A"_a,
           "Bunch-Kaufman LDL^T of a symmetric matrix: LDL^T with 1x1 and 2x2 "
           "block pivoting, so it handles indefinite matrices that plain ldlt() "
           "rejects on a zero pivot.")
        .def_prop_ro("n", [](const Wrap& s) { return s.n; })
        .def_prop_ro("shape", [](const Wrap& s) {
            return std::pair<std::size_t, std::size_t>(s.n, s.n);
        })
        .def_prop_ro("dtype", [](const Wrap&) { return type_suffix<T>(); })
        // A method, not a property: nanobind applies reference_internal to
        // properties, which collides with the capsule that already owns the
        // returned buffer. Matches LDLTFactor.diagonal().
        .def("ipiv", [](const Wrap& s) {
            // LAPACK convention: a positive entry is a 1x1 pivot, and a pair of
            // equal negative entries marks a 2x2 block.
            const std::size_t k = s.pivots.ipiv.size();
            int64_t* buf = new int64_t[k];
            for (std::size_t i = 0; i < k; ++i)
                buf[i] = static_cast<int64_t>(s.pivots.ipiv[i]);
            std::size_t shape[1] = { k };
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
            return nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(buf, 1, shape, owner);
        }, "Pivot record in LAPACK ipiv convention")
        .def("solve", [](const Wrap& s, const VecArg<T>& b_in) {
            const auto& b = as_vector<T>(b_in);
            if (b.size() != s.n)
                throw std::invalid_argument(
                    "bunch_kaufman.solve: RHS length " + std::to_string(b.size()) +
                    " does not match factor size " + std::to_string(s.n));
            mtl::vec::dense_vector<T> x(s.n);
            {
                nogil guard;
                mtl::ldlt_bk_solve(s.LD, s.pivots, x, b);
            }
            return wrap_vector<T>(std::move(x));
        }, "b"_a, "Solve A x = b via the Bunch-Kaufman factor")
        .def("__repr__", [name](const Wrap& s) {
            return "mtl5." + name + "(n=" + std::to_string(s.n) + ")";
        });
}

// ===========================================================================
// Cholesky for the Universal types
//
// float32/float64 Cholesky is already bound in mtl5_module.cpp; this adds the
// same factorization for the Universal element types so #18 can put Cholesky
// and LDL^T side by side in the same precision.
// ===========================================================================
template <typename T>
void register_universal_cholesky(nb::module_& m) {
    using Mat = mtl::mat::dense2D<T>;
    using Vec = mtl::vec::dense_vector<T>;
    struct Wrap {
        Mat L;
        std::size_t n;
    };
    const std::string name = std::string("CholeskyFactor_") + type_suffix<T>();

    nb::class_<Wrap>(m, name.c_str())
        .def("__init__", [](Wrap* self, const Mat& A_in) {
            if (A_in.num_rows() != A_in.num_cols())
                throw std::invalid_argument("cholesky: matrix must be square");
            const std::size_t n_ = A_in.num_rows();
            Mat L(n_, n_);
            int info = 0;
            {
                nogil guard;
                for (std::size_t r = 0; r < n_; ++r)
                    for (std::size_t c = 0; c < n_; ++c) L(r, c) = A_in(r, c);
                info = mtl::cholesky_factor(L);
            }
            if (info != 0)
                throw std::runtime_error(
                    "cholesky: matrix is not symmetric positive definite "
                    "(failure at row " + std::to_string(info - 1) + ")");
            new (self) Wrap{std::move(L), n_};
        }, "A"_a, "Cholesky factorization of an SPD matrix")
        .def_prop_ro("n", [](const Wrap& s) { return s.n; })
        .def_prop_ro("dtype", [](const Wrap&) { return type_suffix<T>(); })
        .def_prop_ro("L", [](const Wrap& s) { return lower_factor(s.L, false); },
                     "The lower triangular factor L of A = L L^T, as a new matrix")
        .def("solve", [](const Wrap& s, const Vec& b) {
            if (b.size() != s.n)
                throw std::invalid_argument("cholesky.solve: dimension mismatch");
            Vec x(s.n);
            {
                nogil guard;
                mtl::cholesky_solve(s.L, x, b);
            }
            return x;
        }, "b"_a, "Solve A x = b using the Cholesky factor")
        .def("__repr__", [name](const Wrap& s) {
            return "mtl5." + name + "(n=" + std::to_string(s.n) + ")";
        });
}

template <typename T>
void register_float_only(nb::module_& m) {
    register_qr<T>(m);
    register_lq<T>(m);
    register_bunch_kaufman<T>(m);
}

// The Universal element types, in one place. EVERY dense factorization
// instantiates over exactly this set, so coverage cannot drift apart again --
// which it had: cholesky and ldlt kept hand-copied lists that stopped at lns32
// and so missed the five types added in #70, while lq and bunch_kaufman were
// never extended past float/double at all (#73).
//
// Adding a number type means adding one line here and nothing else.
template <template <typename> class Reg>
void for_each_universal(nb::module_& m) {
    (Reg<fp8>{}(m), Reg<fp16>{}(m),
     Reg<posit8>{}(m), Reg<posit16>{}(m), Reg<posit32>{}(m), Reg<posit64>{}(m),
     Reg<fixpnt8>{}(m), Reg<fixpnt16>{}(m),
     Reg<lns16>{}(m), Reg<lns32>{}(m),
     Reg<cfloat32>{}(m), Reg<takum16>{}(m), Reg<takum32>{}(m),
     Reg<dd_cascade>{}(m), Reg<td_cascade>{}(m), Reg<qd_cascade>{}(m));
}

template <typename T>
struct QRRegistrar {
    void operator()(nb::module_& m) const { register_qr<T>(m); }
};

template <typename T>
struct LQRegistrar {
    void operator()(nb::module_& m) const { register_lq<T>(m); }
};

template <typename T>
struct LDLTRegistrar {
    void operator()(nb::module_& m) const { register_ldlt<T>(m); }
};

template <typename T>
struct CholeskyRegistrar {
    void operator()(nb::module_& m) const { register_universal_cholesky<T>(m); }
};

template <typename T>
struct BunchKaufmanRegistrar {
    void operator()(nb::module_& m) const { register_bunch_kaufman<T>(m); }
};

}  // namespace

// ===========================================================================
void register_dense_factorizations(nb::module_& m) {
    register_float_only<float>(m);
    register_float_only<double>(m);

    // QR and LQ for complex, but not Bunch-Kaufman. MTL5 gained a complex
    // Householder in aa3b52c, and both factorizations were verified to give the
    // right answer, not merely to compile: on a 4x2 complex matrix
    // ||QR - A|| = 1.4e-15 and ||Q^H Q - I|| = 4.4e-16, and qr_solve's
    // least-squares residual is orthogonal to range(A) to 3.5e-15, which is
    // what confirms it applies Q^H rather than Q^T. Complex cholesky and
    // ldlt_bk still do not compile upstream.
    register_qr<c64>(m);
    register_qr<c128>(m);
    register_lq<c64>(m);
    register_lq<c128>(m);

    // QR over the Universal types (#69). Householder needs only sqrt and the
    // arithmetic operators, so every bound type compiles and, above 16 bits,
    // factorizes usefully: on an 8x8 in-range matrix, ||QR-A||/||A|| is 5.8e-8
    // for posit32, 3.1e-8 for takum32, 2.3e-5 for lns32 and 1.1e-16 for the
    // cascades, against 3.3e-16 for double.
    //
    // The narrow types are registered too -- comparing number systems is the
    // point of #69, and a format failing is a result. On the 8x8 fixture with
    // MTL5 5.22.0, fixpnt16 is coarse but honest (residual 1.5e-2), and the
    // 8-bit formats are not usable (posit8 0.044, fp8 0.10, fixpnt8 0.11).
    // Before 5.22.0, fp8, fixpnt8 and fixpnt16 failed SILENTLY: MTL5's
    // reflector used Parlett's sign, which these types cannot hold, so it fell
    // back to the identity. qr_extract_Q then returned the exact identity and
    // R the upper triangle of A, a perfect ||Q^T Q - I|| == 0 from a
    // meaningless factorization. MTL5 5.22.0 takes dlarfg's sign (MTL5 #675),
    // which keeps every |v(i)| <= 1. Covered in
    // tests/test_universal_factorizations.py so a return to the silent
    // identity fails loudly.
    for_each_universal<QRRegistrar>(m);

    // LQ and Bunch-Kaufman over the Universal types (#73). LQ is the row-space
    // counterpart of QR and shares its Householder machinery, so it inherits
    // QR's behaviour exactly — including the fp8/fixpnt8 degeneracy above.
    // Bunch-Kaufman needed no more than the same instantiation: its 1x1/2x2
    // block pivoting is comparisons and arithmetic, nothing a number system
    // has to opt into.
    //
    // These were float32/float64 only for no reason anyone recorded. That left
    // "which factorization works for which number system" answered by accident
    // rather than chosen, which is the opposite of what #18 and #69 are for.
    for_each_universal<LQRegistrar>(m);
    for_each_universal<BunchKaufmanRegistrar>(m);

    // LDL^T everywhere — the point of #18 is comparing number systems.
    register_ldlt<float>(m);
    register_ldlt<double>(m);
    for_each_universal<LDLTRegistrar>(m);

    // Cholesky for the Universal types only; float32/float64 already have it.
    for_each_universal<CholeskyRegistrar>(m);
}
